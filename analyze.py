#!/usr/bin/env python3
"""
analyze -- every relevancy-map measurement, redone with parked cars accounted for.

Input: the file capture.py writes (frames, depth, ground truth, and HALO's
accumulated relevancy grid recorded alongside them).

Why it is redone.  Ground truth (/sim/dynamic_objects_poses) lists only the
driving vehicles.  The scene also holds ~90 parked ones, so earlier numbers
counted relevancy firing on a parked car -- which is correct behaviour -- as a
false positive.  Here every pixel is put in one of these disjoint classes:

    moving      within 2.5 m of a driving vehicle (ground truth)
    parked      a raised, vehicle-shaped object present in >= 90% of frames
    building    any other persistently raised object
    road        where driving vehicles go, flat, and >= 10 m from a driving
                vehicle and >= 6 m from a parked one (a 4.62 m patch smears)
    flat_other  other flat ground (grass, pavement)
    ring        the margins left between those (reported, never mixed in)

What it reports
  1. how many parked vehicles there are, with a picture to check by eye
  2. which text prompt HALO's grid was built with (by correlation)
  3. moving vs parked, per-frame vs accumulated grid -- the cleanest test of
     the EMA: same object class, same scene, the only difference is motion
  4. what the "false positives" really are, by class
  5. car-vs-road separability (AUC), whole frame and tiled
  6. the forgetting curve of the grid, on road away from parked cars

Usage:  python3 analyze.py capture.npz [out_dir]
        python3 analyze.py capture.npz --cars 1,2,5-9   (parked_check.png 里确认是车的编号)
        (stop sem_gridmap_node first: it needs the GPU memory)
"""
import json
import os
import sys

import numpy as np

import halo_core as hc

VEH_TOP = 1.46          # measured car height (m): depth of a roof = road - 1.46
R_MOVING = 2.5          # m, a driving vehicle's footprint radius
R_NEAR_MOVING = 10.0    # m, road this close to a driving vehicle is not "empty"
R_NEAR_PARKED = 6.0     # m, a 4.62 m patch smears a parked car this far
R_ROAD = 2.0            # m, road = disks of this radius along driving paths
FLAT = 0.3              # m, below this height the ground counts as flat
HOT = 0.8               # "red" threshold, as in every earlier figure
CLASSES = ['moving', 'parked', 'building', 'road', 'flat_other', 'ring']
AGE_EDGES = [0.0, 2.0, 5.0, 10.0, 20.0, 60.0, np.inf]
WARMUP_S = 30.0         # let the grid and the visit history fill first


def load(path):
    d = np.load(path, allow_pickle=False)
    cap = {k: d[k] for k in d.files}
    g = cap['grid_geom']
    cap['geom'] = hc.GridGeom(float(g[0]), float(g[1]), float(g[2]), int(g[3]), int(g[4]))
    return cap


def disk(radius_px):
    r = int(np.ceil(radius_px))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) <= radius_px ** 2, r


def stamp(mask, u, v, ker):
    """OR a disk kernel into mask at (u, v)."""
    k, r = ker
    ui, vi = int(round(u)), int(round(v))
    y0, y1, x0, x1 = vi - r, vi + r + 1, ui - r, ui + r + 1
    ky0, kx0 = max(0, -y0), max(0, -x0)
    y0c, x0c = max(0, y0), max(0, x0)
    y1c, x1c = min(mask.shape[0], y1), min(mask.shape[1], x1)
    if y1c <= y0c or x1c <= x0c:
        return
    mask[y0c:y1c, x0c:x1c] |= k[ky0:ky0 + (y1c - y0c), kx0:kx0 + (x1c - x0c)]


def stamp_value(arr, u, v, ker, value):
    k, r = ker
    ui, vi = int(round(u)), int(round(v))
    y0, x0 = vi - r, ui - r
    ky0, kx0 = max(0, -y0), max(0, -x0)
    y0c, x0c = max(0, y0), max(0, x0)
    y1c, x1c = min(arr.shape[0], vi + r + 1), min(arr.shape[1], ui + r + 1)
    if y1c <= y0c or x1c <= x0c:
        return
    sub = k[ky0:ky0 + (y1c - y0c), kx0:kx0 + (x1c - x0c)]
    arr[y0c:y1c, x0c:x1c][sub] = value


def gt_at(cap, t):
    k = int(np.clip(np.searchsorted(cap['gt_t'], t), 0, len(cap['gt_t']) - 1))
    return cap['gt_xy'][k]


def grid_at(cap, t):
    k = int(np.clip(np.searchsorted(cap['grid_t'], t), 0, len(cap['grid_t']) - 1))
    if k > 0 and abs(cap['grid_t'][k - 1] - t) < abs(cap['grid_t'][k] - t):
        k -= 1
    return cap['grids'][k].astype(np.float32), float(cap['grid_t'][k])


# ------------------------------------------------------------------- statics
def parse_ids(text):
    """'1,3,5-8' -> [1, 3, 5, 6, 7, 8]"""
    out = []
    for part in str(text).replace(' ', '').split(','):
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


MATCH_LIKE_M = 2.5      # m: a candidate this close to a previously confirmed car IS that car


def find_parked(cap, out_dir, keep=None, like=None):
    """Persistent, vehicle-shaped raised objects across all frames.

    Geometry alone cannot tell a parked car from a tree or a rooftop unit of
    the same size, so the candidates are numbered in parked_check.png and a
    person lists which ones are cars (keep = [numbers]).  Without that list
    the 'parked' class is unconfirmed and the report says so.

    like = [(x, y), ...] from an earlier confirmed run of the same scene:
    candidates within MATCH_LIKE_M of a confirmed car are kept automatically,
    so the person does not have to relabel after re-recording."""
    stack, roads, flat_share = [], [], []
    for dep in cap['depth']:
        m, road, h = hc.raised_mask(dep, 0.4, 5.0)
        stack.append(m)
        roads.append(road)
        flat_share.append(float(np.mean(np.abs(h) < FLAT)))
    depth_ref = np.median(cap['depth'], axis=0)
    acc, rej, persistent = hc.static_vehicle_blobs(np.array(stack), depth_ref)
    acc = sorted(acc, key=lambda b: (round(b.v / 40), b.u))     # numbered row by row
    cand = acc
    like_info = None
    if like is not None:
        if keep is not None:
            raise SystemExit('--cars 和 --cars-like 只能用一个')
        ref = np.asarray(like, float).reshape(-1, 2)
        pose = cap['pose']
        keep, used = [], np.zeros(len(ref), bool)
        for i, b in enumerate(cand, start=1):
            x, y = hc.pixel_to_ground(b.u, b.v, b.d, pose)
            d = np.hypot(ref[:, 0] - x, ref[:, 1] - y)
            j = int(np.argmin(d)) if len(d) else -1
            if j >= 0 and d[j] < MATCH_LIKE_M:
                keep.append(i)
                used[j] = True
        like_info = (len(keep), len(ref), int((~used).sum()))
    if keep is not None:
        bad = [i for i in keep if not 1 <= i <= len(cand)]
        if bad:
            raise SystemExit(f'--cars 里的编号 {bad} 不存在 (候选只有 1-{len(cand)})')
        acc = [cand[i - 1] for i in keep]
    road_depth = float(np.median(roads))
    building = hc.clean_mask(np.array([hc.raised_mask(d, 0.4, 1000.0)[0]
                                       for d in cap['depth']]).mean(axis=0) >= 0.9)
    save_parked_png(cap, cand, rej, out_dir, keep)
    return dict(acc=acc, cand=cand, confirmed=keep is not None, like_info=like_info, rej=rej,
                persistent=persistent, building=building,
                road_depth=road_depth, flat_share=float(np.median(flat_share)),
                depth_ref=depth_ref)


def save_parked_png(cap, cand, rej, out_dir, keep=None, scale=2):
    """Candidates numbered at 2x size, so a person can say which are cars."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    rgb = np.median(cap['rgb'], axis=0).astype(np.uint8)
    im = Image.fromarray(rgb).resize((hc.W * scale, hc.H * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    s = scale
    for b in rej:
        d.rectangle([s * (b.u - b.bw / 2), s * (b.v - b.bh / 2), s * (b.u + b.bw / 2),
                     s * (b.v + b.bh / 2)], outline=(255, 0, 255), width=1)
    kept = set(keep) if keep is not None else None
    for i, b in enumerate(cand, start=1):
        col = (0, 255, 255) if kept is None or i in kept else (255, 140, 0)
        box = [s * (b.u - b.bw / 2) - 2, s * (b.v - b.bh / 2) - 2,
               s * (b.u + b.bw / 2) + 2, s * (b.v + b.bh / 2) + 2]
        d.rectangle(box, outline=col, width=2)
        tx, ty = box[2] + 2, box[1] - 2
        d.rectangle([tx - 1, ty, tx + 7 * len(str(i)) + 1, ty + 11], fill=(0, 0, 0))
        d.text((tx, ty), str(i), fill=col)
    msg = (f'cyan = candidate, numbered ({len(cand)})   magenta = rejected by shape ({len(rej)})'
           if kept is None else
           f'cyan = confirmed car ({len(kept)})   orange = not a car ({len(cand) - len(kept)})')
    d.rectangle([0, 0, 8 * len(msg), 16], fill=(0, 0, 0))
    d.text((6, 3), msg, fill=(255, 255, 0))
    im.save(os.path.join(out_dir, 'parked_check.png'))


# ----------------------------------------------------------------- classes
def road_mask(cap, road_depth, gpp):
    m = np.zeros((hc.H, hc.W), bool)
    ker = disk(R_ROAD / gpp)
    step = max(1, int(len(cap['gt_t']) / max(1, (cap['gt_t'][-1] - cap['gt_t'][0]) * 10)))
    for xy in cap['gt_xy'][::step]:
        u, v = hc.ground_to_pixel(xy[:, 0], xy[:, 1], cap['pose'], d=road_depth)
        for uu, vv in zip(np.atleast_1d(u), np.atleast_1d(v)):
            if -10 <= uu < hc.W + 10 and -10 <= vv < hc.H + 10:
                stamp(m, uu, vv, ker)
    return m


def classes_for(t, dep, cap, st, road, gpp):
    """Disjoint per-pixel class masks for one moment."""
    pose = cap['pose']
    gt = gt_at(cap, t)
    u, v = hc.ground_to_pixel(gt[:, 0], gt[:, 1], pose, d=st['road_depth'] - VEH_TOP)
    moving = np.zeros((hc.H, hc.W), bool)
    near_moving = np.zeros((hc.H, hc.W), bool)
    k_mov, k_near = disk(R_MOVING / gpp), disk(R_NEAR_MOVING / gpp)
    for uu, vv in zip(u, v):
        stamp(moving, uu, vv, k_mov)
        stamp(near_moving, uu, vv, k_near)
    parked = np.zeros((hc.H, hc.W), bool)
    near_parked = np.zeros((hc.H, hc.W), bool)
    k_np = disk(R_NEAR_PARKED / gpp)
    for b in st['acc']:
        stamp(parked, b.u, b.v, disk(max(b.bh, b.bw) / 2 + 1.0 / gpp))
        stamp(near_parked, b.u, b.v, k_np)
    h = st['road_depth'] - np.asarray(dep, np.float64)
    flat = np.abs(h) < FLAT
    out = {}
    taken = np.zeros((hc.H, hc.W), bool)
    for name, m in (('moving', moving),
                    ('parked', parked),
                    ('building', st['building']),
                    ('road', road & flat & ~near_moving & ~near_parked),
                    ('flat_other', flat & ~road & ~near_moving & ~near_parked)):
        m = m & ~taken
        out[name] = m
        taken |= m
    out['ring'] = ~taken
    return out, (u, v)


# ------------------------------------------------------------------ analysis
class Acc:
    """Pixel-weighted sums per (source, class)."""

    def __init__(self):
        self.s, self.n, self.hot = {}, {}, {}

    def add(self, src, cls, vals):
        vals = vals[np.isfinite(vals)]
        k = (src, cls)
        self.s[k] = self.s.get(k, 0.0) + float(vals.sum())
        self.n[k] = self.n.get(k, 0) + int(vals.size)
        self.hot[k] = self.hot.get(k, 0) + int((vals > HOT).sum())

    def mean(self, src, cls):
        n = self.n.get((src, cls), 0)
        return self.s[(src, cls)] / n if n else float('nan')

    def hot_frac(self, src, cls):
        n = self.n.get((src, cls), 0)
        return self.hot[(src, cls)] / n if n else float('nan')

    def hot_share(self, src):
        tot = sum(self.hot.get((src, c), 0) for c in CLASSES)
        return {c: (self.hot.get((src, c), 0) / tot if tot else float('nan')) for c in CLASSES}


def prompt_check(perframe_by_prompt, grid_maps, keep_masks):
    """Which prompt's per-frame relevancy, averaged over time, matches the grid?"""
    out = {}
    G = np.array(grid_maps)
    n = np.isfinite(G).sum(axis=0)
    g = np.where(n > 0, np.nansum(G, axis=0) / np.maximum(n, 1), np.nan)   # no empty-slice warning
    keep = np.all(np.array(keep_masks), axis=0) & np.isfinite(g)
    for name, maps in perframe_by_prompt.items():
        pf = np.mean(np.array([hc.upsample_nearest(m) for m in maps]), axis=0)
        a, b = pf[keep], g[keep]
        out[name] = float(np.corrcoef(a, b)[0, 1]) if a.size > 100 and a.std() > 0 and b.std() > 0 \
            else float('nan')
    return out


def decay_curve(cap, st, road, gpp, baseline):
    """Grid value on road vs time since a driving vehicle last covered it."""
    pose = cap['pose']
    last = np.full((hc.H, hc.W), -np.inf)
    ker = disk(R_MOVING / gpp)
    k_near = disk(R_NEAR_MOVING / gpp)
    near_parked = np.zeros((hc.H, hc.W), bool)
    for b in st['acc']:
        stamp(near_parked, b.u, b.v, disk(R_NEAR_PARKED / gpp))
    flat_ref = np.abs(st['road_depth'] - st['depth_ref']) < FLAT
    usable = road & ~near_parked & flat_ref
    gt_t, gt_xy = cap['gt_t'], cap['gt_xy']
    stride = max(1, int(round(len(gt_t) / max(1.0, (gt_t[-1] - gt_t[0]) * 10))))
    gi = 0
    nb = len(AGE_EDGES) - 1
    s, n, sa = np.zeros(nb + 1), np.zeros(nb + 1), np.zeros(nb + 1)
    for k, tg in enumerate(cap['grid_t']):
        while gi < len(gt_t) and gt_t[gi] <= tg:
            xy = gt_xy[gi]
            u, v = hc.ground_to_pixel(xy[:, 0], xy[:, 1], pose, d=st['road_depth'] - VEH_TOP)
            for uu, vv in zip(u, v):
                if -20 <= uu < hc.W + 20 and -20 <= vv < hc.H + 20:
                    stamp_value(last, uu, vv, ker, gt_t[gi])
            gi += stride
        if tg - cap['grid_t'][0] < WARMUP_S:
            continue
        G = hc.grid_at_pixels(cap['grids'][k].astype(np.float32), cap['geom'], pose,
                              st['depth_ref'])
        now = gt_at(cap, tg)
        cur = np.zeros((hc.H, hc.W), bool)
        u, v = hc.ground_to_pixel(now[:, 0], now[:, 1], pose, d=st['road_depth'] - VEH_TOP)
        for uu, vv in zip(u, v):
            stamp(cur, uu, vv, k_near)
        m = usable & ~cur & np.isfinite(G)
        age = tg - last[m]
        val = G[m]
        idx = np.where(np.isinf(age), nb, np.clip(np.digitize(age, AGE_EDGES) - 1, 0, nb - 1))
        np.add.at(s, idx, val)
        np.add.at(n, idx, 1)
        np.add.at(sa, idx, np.where(np.isinf(age), 0.0, age))
    mean = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    mage = np.where(n > 0, sa / np.maximum(n, 1), np.nan)
    res = dict(edges=AGE_EDGES, mean=mean.tolist(), n=n.astype(int).tolist(),
               mean_age=mage.tolist(), baseline=baseline)
    res['tau'] = fit_tau(mean[:nb], mage[:nb], n[:nb], baseline)
    asym = mean[4] if n[4] > 200 else (mean[3] if n[3] > 200 else np.nan)
    res['baseline_asymptote'] = float(asym) if np.isfinite(asym) else float('nan')
    res['tau_asymptote'] = fit_tau(mean[:nb], mage[:nb], n[:nb], asym) if np.isfinite(asym) \
        else dict(tau=float('nan'), points=0)
    return res


def fit_tau(mean, mage, n, baseline):
    """Exponential fit of (value - baseline) against mean age, normalised to
    the first bin; only bins with enough pixels and a clearly positive residual."""
    if not np.isfinite(mean[0]) or mean[0] - baseline <= 1e-6:
        return dict(tau=float('nan'), points=0)
    r = (np.asarray(mean) - baseline) / (mean[0] - baseline)
    ok = np.isfinite(r) & (r > 0.02) & (np.asarray(n) > 200) & np.isfinite(mage)
    if ok.sum() < 3:
        return dict(tau=float('nan'), points=int(ok.sum()), residual=r.tolist())
    slope, _ = np.polyfit(np.asarray(mage)[ok], np.log(r[ok]), 1)
    tau = -1.0 / slope if slope < 0 else float('inf')
    return dict(tau=float(tau), half_life=float(tau * np.log(2)), points=int(ok.sum()),
                residual=r.tolist())


def run_analysis(cap, enc, out_dir, prompt_sets, log=print, keep=None, like=None):
    os.makedirs(out_dir, exist_ok=True)
    pose = cap['pose']
    gpp = float(pose[2]) / hc.FX
    R = {}

    # 1. parked vehicles
    st = find_parked(cap, out_dir, keep, like)
    R['parked_count'] = len(st['acc'])
    R['parked_like'] = st['like_info']
    R['parked_candidates'] = len(st['cand'])
    R['parked_confirmed'] = st['confirmed']
    R['parked_rejected'] = len(st['rej'])
    R['parked_xy'] = [[float(c) for c in hc.pixel_to_ground(b.u, b.v, b.d, pose)]
                      for b in st['acc']]
    R['road_depth'] = st['road_depth']
    R['flat_share'] = st['flat_share']
    road = road_mask(cap, st['road_depth'], gpp)

    # pass 1: gather everything per frame
    rng = np.random.default_rng(0)
    nframes = len(cap['frame_t'])
    if nframes == 0:
        raise SystemExit('capture 里没有帧')
    frames = []
    for f in range(nframes):
        t, rgb, dep = float(cap['frame_t'][f]), cap['rgb'][f], cap['depth'][f]
        grid, _ = grid_at(cap, t)
        cls, (mu, mv) = classes_for(t, dep, cap, st, road, gpp)
        pts = {'moving': [], 'parked': [(b.u, b.v) for b in st['acc']], 'road': []}
        others = np.c_[mu, mv]
        for i, (uu, vv) in enumerate(zip(mu, mv)):
            if not (40 <= uu < hc.W - 40 and 40 <= vv < hc.H - 40):
                continue
            dd = np.hypot(others[:, 0] - uu, others[:, 1] - vv)
            dd[i] = np.inf
            if dd.min() >= R_NEAR_MOVING / gpp:        # else two blobs would merge
                pts['moving'].append((uu, vv))
        ry, rx = np.nonzero(cls['road'][40:-40, 40:-40])
        if ry.size:
            pick = rng.choice(ry.size, min(10, ry.size), replace=False)
            pts['road'] = [(rx[i] + 40, ry[i] + 40) for i in pick]
        frames.append(dict(
            t=t, rgb=rgb, cls=cls, mu=mu, mv=mv, pts=pts,
            maps=enc.relevancy_many(rgb, prompt_sets),
            tl=enc.relevancy_tiled(rgb, prompt_sets['ours']),
            gd=hc.grid_at_pixels(grid, cap['geom'], pose, dep)))
    R['n_frames'] = nframes

    # pass 2: which prompt built the grid?  (compare like with like after this)
    corr = prompt_check({k: [fr['maps'][k] for fr in frames] for k in prompt_sets},
                        [fr['gd'] for fr in frames],
                        [~(fr['cls']['moving'] | fr['cls']['ring']) for fr in frames])
    R['prompt_corr'] = corr
    best = max(corr, key=lambda k: corr[k] if np.isfinite(corr[k]) else -9.0)
    R['prompt_best'] = best

    # pass 3: class statistics, single frame (matching prompt) vs grid
    acc = Acc()
    for fr in frames:
        pf = hc.upsample_nearest(fr['maps'][best])
        for c in CLASSES:
            acc.add('pf', c, pf[fr['cls'][c]])
            acc.add('gd', c, fr['gd'][fr['cls'][c]])
    R['class_mean'] = {s: {c: acc.mean(s, c) for c in CLASSES} for s in ('pf', 'gd')}
    R['class_hot'] = {s: {c: acc.hot_frac(s, c) for c in CLASSES} for s in ('pf', 'gd')}
    R['hot_share'] = {s: acc.hot_share(s) for s in ('pf', 'gd')}
    R['class_pixels'] = {c: acc.n.get(('pf', c), 0) // nframes for c in CLASSES}

    # pass 4: one value per object, at its own centre
    #   pf/gd: single frame vs grid, both with the matching prompt
    #   pfo/tl: single frame with OUR prompt, whole frame vs tiled
    obj = {f'{s}_{k}': [] for s in ('pf', 'gd', 'pfo', 'tl') for k in ('moving', 'parked', 'road')}
    for fr in frames:
        for kind, pts in fr['pts'].items():
            for (u, v) in pts:
                obj['pf_' + kind].append(hc.value_at_pixel(fr['maps'][best], u, v))
                obj['gd_' + kind].append(float(fr['gd'][int(np.clip(v, 0, hc.H - 1)),
                                                        int(np.clip(u, 0, hc.W - 1))]))
                obj['pfo_' + kind].append(hc.value_at_pixel(fr['maps']['ours'], u, v))
                obj['tl_' + kind].append(hc.value_at_pixel(fr['tl'], u, v))
    om = {k: np.array(v, float) for k, v in obj.items()}
    R['obj_mean'] = {k: float(np.nanmean(v)) if np.isfinite(v).any() else float('nan')
                     for k, v in om.items()}
    R['obj_n'] = {k: int(np.isfinite(v).sum()) for k, v in om.items()}
    R['auc'] = {f'{s}_{k}_vs_road': hc.auc(om[f'{s}_{k}'], om[f'{s}_road'])
                for s in ('pf', 'gd', 'pfo', 'tl') for k in ('moving', 'parked')}

    # pass 5: forgetting curve, against what empty road looks like in one frame
    R['decay'] = decay_curve(cap, st, road, gpp, R['class_mean']['pf']['road'])

    save_compare_png(frames[nframes // 2], best, st, out_dir)
    report(R, log)
    with open(os.path.join(out_dir, 'results.json'), 'w') as fh:
        json.dump(R, fh, indent=2, default=float)
    return R


def save_compare_png(fr, best, st, out_dir):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return

    def jet(x):
        x = np.clip(np.nan_to_num(x, nan=0.0), 0, 1)
        r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
        return (np.stack([r, g, b], -1) * 255).astype(np.uint8)

    pf = hc.upsample_nearest(fr['maps'][best])
    gd = fr['gd'].copy()
    panels = [fr['rgb'], jet(pf), jet(gd)]
    gd_img = panels[2]
    gd_img[~np.isfinite(fr['gd'])] = 40
    im = Image.fromarray(np.concatenate(panels, axis=1))
    d = ImageDraw.Draw(im)
    for off in (0, hc.W, 2 * hc.W):
        for u, v in zip(fr['mu'], fr['mv']):
            d.ellipse([u + off - 9, v - 9, u + off + 9, v + 9], outline=(255, 255, 255), width=2)
        for b in st['acc']:
            d.rectangle([b.u + off - b.bw / 2, b.v - b.bh / 2, b.u + off + b.bw / 2,
                         b.v + b.bh / 2], outline=(0, 255, 255), width=1)
    d.text((6, 6), 'camera', fill=(255, 255, 0))
    d.text((hc.W + 6, 6), f'single frame (prompt: {best})', fill=(255, 255, 0))
    d.text((2 * hc.W + 6, 6), 'HALO accumulated grid', fill=(255, 255, 0))
    d.text((6, hc.H - 16), 'white circle = driving vehicle   cyan box = parked vehicle',
           fill=(255, 255, 255))
    im.save(os.path.join(out_dir, 'compare.png'))


def ema_answerable(om, margin=0.05):
    """Is there a car signal in the grid's prompt at all?  Only then can the
    grid tell us how well it keeps or forgets cars."""
    return (np.isfinite(om.get('pf_moving', np.nan)) and np.isfinite(om.get('pf_road', np.nan))
            and om['pf_moving'] > om['pf_road'] + margin)


def report(R, log=print):
    pc = R['prompt_corr']
    log('\n================ 结果 ================')
    log(f'帧数 {R["n_frames"]}   路面深度 {R["road_depth"]:.2f} m   '
        f'平地像素占 {100 * R["flat_share"]:.0f}%')
    log('\n1. 停放车辆')
    if R.get('parked_confirmed'):
        log(f'   人工确认是车 {R["parked_count"]} 个 (候选 {R["parked_candidates"]} 个, '
            f'形状不符被拒绝 {R["parked_rejected"]} 个)')
        li = R.get('parked_like')
        if li:
            got, total, lost = li
            log(f'   (按坐标沿用上次确认的标注: 对上 {got}/{total}' +
                (f', 有 {lost} 辆上次的车这次没找到 -- 打开 parked_check.png 看看' if lost
                 else '') + ')')
    else:
        log(f'   候选 {R["parked_candidates"]} 个 (形状不符被拒绝 {R["parked_rejected"]} 个)')
        log('   !! 未经人工确认: 几何上分不出车和同样大小的树、楼顶设备.')
        log('      下面所有 parked 的数字都不可信. 打开 parked_check.png, 把是车的编号')
        log('      写下来, 用 --cars 1,2,5-9 重跑 (不用重录)')

    log('\n2. HALO 网格用的是哪个提示词 (逐帧 relevancy 的时间平均 vs 网格, 相关系数)')
    for k, v in sorted(pc.items(), key=lambda kv: -kv[1] if np.isfinite(kv[1]) else 9):
        log(f'   {k:>14s}  r = {v:.3f}' + ('   <- 最吻合' if k == R['prompt_best'] else ''))
    if R['prompt_best'] != 'ours':
        log('   !! 网格不是用我们的提示词建的; 下面的网格对比改用最吻合的提示词')

    om = R['obj_mean']
    log('\n3. 同一种物体, 只差在动不动  (每个物体中心处的 relevancy 均值)')
    log(f'   {"":>10s}{"单帧":>10s}{"累积网格":>12s}{"网格/单帧":>12s}')
    for k in ('moving', 'parked', 'road'):
        a, b = om['pf_' + k], om['gd_' + k]
        log(f'   {k:>10s}{a:10.3f}{b:12.3f}{(b / a if a else float("nan")):11.2f}x'
            f'   (n = {R["obj_n"]["pf_" + k]})')
    ratio_m = om['gd_moving'] / om['pf_moving'] if om['pf_moving'] else float('nan')
    ratio_p = om['gd_parked'] / om['pf_parked'] if om['pf_parked'] else float('nan')
    if ema_answerable(om):
        log(f'   -> 累积网格保留了停放车辆信号的 {100 * ratio_p:.0f}%, '
            f'行驶车辆的 {100 * ratio_m:.0f}%')
    else:
        log(f'   !! 用网格的提示词 ({R["prompt_best"]}), 单帧里车的分数不高于空马路:')
        log('      网格里本来就没有"车"的信号, 这一节和第 6 节回答不了 EMA 的问题.')
        log('      要回答, 需让 HALO 用"车"的提示词建图后重录.')

    log('\n4. 超过 0.8 的像素都落在哪一类 (这才是"假阳性"的真实构成)')
    hs = R['hot_share']
    log(f'   {"":>12s}{"单帧":>10s}{"累积网格":>12s}')
    for c in CLASSES:
        log(f'   {c:>12s}{100 * hs["pf"][c]:9.1f}%{100 * hs["gd"][c]:11.1f}%')
    for src, lab in (('pf', '单帧'), ('gd', '累积网格')):
        old = hs[src]['moving']
        new = hs[src]['moving'] + hs[src]['parked']
        log(f'   {lab}: 只算行驶车辆的精确率 {100 * old:.2f}%  ->  '
            f'把停放车辆也算对 {100 * new:.2f}%')

    a = R['auc']
    log('\n5. 车 vs 空马路 的可分性 (AUC; 0.5 = 瞎猜, 1 = 完全分开)')
    log(f'   {"":>22s}{"行驶车辆":>10s}{"停放车辆":>10s}')
    log(f'   {"单帧 整幅 (我们的提示词)":>22s}{a["pfo_moving_vs_road"]:10.3f}'
        f'{a["pfo_parked_vs_road"]:10.3f}')
    log(f'   {"单帧 切块2x2 (同上)":>22s}{a["tl_moving_vs_road"]:10.3f}'
        f'{a["tl_parked_vs_road"]:10.3f}')
    log(f'   {"单帧 (网格的提示词)":>22s}{a["pf_moving_vs_road"]:10.3f}'
        f'{a["pf_parked_vs_road"]:10.3f}')
    log(f'   {"累积网格":>22s}{a["gd_moving_vs_road"]:10.3f}{a["gd_parked_vs_road"]:10.3f}')

    dc = R['decay']
    if not ema_answerable(om):
        log('\n6. 累积网格的遗忘曲线: 跳过 (网格里没有车的信号, 见第 3 节)')
        return
    log('\n6. 累积网格的遗忘曲线 (马路上, 远离停放车辆; 按"车离开多久"分箱)')
    names = ['0-2s', '2-5s', '5-10s', '10-20s', '20-60s', '>60s', '从未']
    log(f'   基线 = 单帧空马路均值 {dc["baseline"]:.3f}')
    for i, nm in enumerate(names):
        m, n = dc['mean'][i], dc['n'][i]
        if n:
            log(f'   {nm:>8s}  均值 {m:.3f}  平均年龄 {dc["mean_age"][i]:6.1f}s  像素 {n}')
    t1, t2 = dc['tau'], dc['tau_asymptote']
    if np.isfinite(t1.get('tau', np.nan)):
        log(f'   时间常数 tau = {t1["tau"]:.1f} s, 半衰期 {t1["half_life"]:.1f} s '
            f'(以单帧空路为基线, {t1["points"]} 个点)')
    else:
        log(f'   时间常数无法拟合 (可用点 {t1.get("points", 0)} 个)')
    if np.isfinite(t2.get('tau', np.nan)):
        log(f'   时间常数 tau = {t2["tau"]:.1f} s (以网格自身 20-60s 渐近值 '
            f'{dc["baseline_asymptote"]:.3f} 为基线, 作稳健性对照)')


def load_like(path):
    import json
    with open(path) as f:
        xy = json.load(f).get('parked_xy')
    if not xy:
        raise SystemExit(f'{path} 里没有 parked_xy (要用确认过 --cars 的那次结果)')
    return xy


def main():
    import argparse
    ap = argparse.ArgumentParser(description='HALO relevancy measurements, parked cars accounted for')
    ap.add_argument('capture')
    ap.add_argument('out_dir', nargs='?', default=None)
    ap.add_argument('--cars', default=None,
                    help='parked_check.png 里确认是车的编号, 例如 1,2,5-9')
    ap.add_argument('--cars-like', default=None, dest='cars_like',
                    help='上次确认过的 results.json, 按坐标自动沿用其停放车辆标注')
    a = ap.parse_args()
    path = a.capture
    out_dir = a.out_dir or os.path.join(os.path.dirname(path) or '.', 'analysis')
    keep = parse_ids(a.cars) if a.cars else None
    like = load_like(a.cars_like) if a.cars_like else None
    print(f'analyze {hc.VERSION}   输入 {path}   输出 {out_dir}')
    cap = load(path)
    print(f'帧 {len(cap["frame_t"])}  网格快照 {len(cap["grid_t"])}  '
          f'真值样本 {len(cap["gt_t"])}  时长 {cap["gt_t"][-1] - cap["gt_t"][0]:.0f}s')
    try:
        import subprocess
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free',
                              '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10).stdout
        free_mib = float(out.split()[0])
    except Exception:
        free_mib = None
    if free_mib is not None and free_mib < 4000:
        raise SystemExit(f'GPU 只剩 {free_mib:.0f} MiB, 编码器需要约 4 GB.\n'
                         f'先停掉 HALO 的建图节点:  pkill -f sem_gridmap_node   再重跑')
    from halo_encoder import HaloEncoder, CANDIDATE_PROMPTS
    enc = HaloEncoder()
    enc.selftest()
    free = enc.free_vram_gb()
    print(f'显存剩余 {free:.1f} GB' if free is not None else '没有 GPU')
    run_analysis(cap, enc, out_dir, CANDIDATE_PROMPTS, keep=keep, like=like)
    print(f'\n图: {out_dir}/parked_check.png  {out_dir}/compare.png')
    print(f'数: {out_dir}/results.json')


if __name__ == '__main__':
    main()
