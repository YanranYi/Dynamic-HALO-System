#!/usr/bin/env python3
"""
prompt_free -- can a single query word work WITHOUT hand-written background
words?  Ablation of scoring rules on a recorded capture, judged against the
confirmed parked-car labels and the simulator's moving-car ground truth.

Scoring variants (all see the same patch features and the same query):
  raw      cos(feature, query)              -- the HALO paper's IV.A as written
  handbg   softmax vs hand-picked background words -- the HALO code; reference
  lerf     softmax vs LERF's canonical negatives ("object things stuff texture")
  vocab    softmax vs a fixed generic aerial vocabulary (no scene knowledge)
  znorm    raw, standardized over each frame's own patches
  mapres   hard version of ours: project out the top principal components of
           the map's features.  Kept as a cautionary ablation: when the
           queried class covers enough of the scene, PCA absorbs it and the
           projection deletes the signal being looked for.
  white    OURS: whitened relevancy under the map's own feature distribution.
           mu and Sigma come from the patches of the first half of the
           recording; both the patch (f - mu) and the query (t - mu) are
           mapped through (Sigma + lambda I)^(-1/2) before the cosine.  High-
           variance directions (road, grass, roofs, the shared "aerial"
           context) are softly compressed in proportion to how much of the
           scene they explain, so nothing is ever fully deleted, and the
           query needs no background words at all.
  autobg   OURS, the recipe that won on real features: the map's k-means
           prototypes each pick the 2 words of a fixed offline vocabulary
           they match best ("the map writes its own background prompts"),
           words semantically entangled with the query (centered text
           similarity > 0.25, e.g. "red car" for query "car") are dropped,
           and the usual softmax runs with those words.  Zero configuration,
           and the chosen words double as a readable scene summary.
  proto    OURS, discrete flavour: cos(f, query) minus cos(nearest big scene
           prototype, query); prototypes are k-means centroids of first-half
           patches, and only clusters holding >= 5% of patches count as
           background, so a rare queried class cannot become its own negative.

Metrics:
  AUC        moving / parked car vs empty road (1 = perfectly separable)
  阈值迁移    threshold fitted on the FIRST half of the recording, applied to
             the second half (TPR / FPR there), and ONE threshold shared by
             several wordings of the query vs each wording's own best (F1 gap)

Usage:
  python3 prompt_free.py capture_car.npz --cars-like /root/halo/v2_results/analysis/results.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc   # noqa: E402
import analyze as an     # noqa: E402

QUERY = 'a car seen from above'
WORDINGS = [QUERY, 'car', 'vehicle']            # same concept, different words
HAND_BG = ['building rooftop', 'asphalt road', 'green grass']
LERF_BG = ['object', 'things', 'stuff', 'texture']
VOCAB = ['asphalt road', 'grass', 'building', 'rooftop', 'tree', 'parking lot',
         'sidewalk', 'road intersection', 'crosswalk', 'sports field', 'water',
         'shadow on the ground', 'pavement', 'bare ground', 'bushes', 'stadium',
         'playground', 'lane markings', 'garden', 'dirt path', 'fence', 'wall',
         'shipping container', 'air conditioning unit', 'chimney', 'solar panel']
VARIANTS = ['raw', 'handbg', 'lerf', 'vocab', 'znorm', 'mapres', 'white', 'proto', 'autobg']
PCS = 4            # principal components removed by the hard variant
LAM_SCALE = 1.0    # white: lambda = LAM_SCALE * mean eigenvalue
PROTOS = 8         # k-means prototypes
PROTO_MIN = 0.05   # a cluster below this share of patches is not "background"
SIM_MAX = 0.6      # vocab words this close to the query (centered cos) are dropped
AUTOBG_GUARD = 0.25  # autobg: selected words closer than this to the query are dropped


norm_rows = hc.norm_rows        # one implementation, shared with the live system
kmeans = hc.kmeans


class Scorer:
    """Per-frame coarse score maps for every variant, one query at a time."""

    def __init__(self, patches_fit, texts, seed=0):
        """(texts is kept on self.t; autobg needs _vecs and vocab_full.)"""
        """patches_fit: (N, C) normalized patch features from the FIRST half
        of the recording only, so later frames are honestly 'unseen'.
        texts: dict name -> (n, C) text embeddings."""
        self.t = texts
        self.mu = patches_fit.mean(0)
        d = patches_fit - self.mu
        cov = (d.T @ d) / len(d)
        w, V = np.linalg.eigh(cov)
        self.Vf = V
        order = np.argsort(w)[::-1]
        self.Vtop = V[:, order[:PCS]]                      # hard variant
        self.var_share = float(w[order[:PCS]].sum() / w.sum())
        lam = LAM_SCALE * float(w.mean())
        self.invs = 1.0 / np.sqrt(np.maximum(w, 0) + lam)  # white
        self.mu_t = norm_rows(np.asarray(texts['_vecs'], np.float64)).mean(0)
        self.ab = hc.AutoBG(np.asarray(texts['vocab_full'], np.float64),
                            bank_mean=self.mu_t, protos=PROTOS,
                            min_share=PROTO_MIN, guard=AUTOBG_GUARD,
                            seed=seed).fit(patches_fit, sub=6000)
        self.C = self.ab.C
        self.proto_shares = self.ab.proto_shares

    def autobg_words(self, q):
        """Indices into VOCAB chosen for query q (after the synonym guard)."""
        return self.ab.words_for(np.asarray(self.t[q], np.float64)[0])

    def phi(self, X):
        """The whitening map (Sigma + lambda I)^(-1/2) applied to rows."""
        return (X @ self.Vf) * self.invs

    def maps(self, feat, q):
        """feat: (C, h, w) one frame; q: query name -> dict variant -> (h, w)."""
        Cc, h, w = feat.shape
        v = norm_rows(feat.reshape(Cc, -1).T)             # (P, C)
        tq = self.t[q]                                    # (1, C)
        cos = (v @ norm_rows(tq).T)[:, 0]
        out = {'raw': cos}
        for name in ('handbg', 'lerf', 'vocab'):
            out[name] = hc.relevancy_from_features(feat, np.vstack([tq, self.t[name]]), 1)
        out['znorm'] = (cos - cos.mean()) / (cos.std() + 1e-8)
        d = v - self.mu
        r = norm_rows(d - (d @ self.Vtop) @ self.Vtop.T)
        out['mapres'] = (r @ norm_rows(tq).T)[:, 0]
        dw = norm_rows(self.phi(d))
        # the query is normalized FIRST, so patch mean and query sit on the
        # same unit sphere and their shared context cancels in the subtraction
        tw = norm_rows(self.phi(norm_rows(tq) - self.mu))
        out['white'] = (dw @ tw.T)[:, 0]
        near = (v @ self.C.T).argmax(1)
        out['proto'] = cos - (self.C[near] @ norm_rows(tq).T)[:, 0]
        bg = np.asarray(self.t['vocab_full'], np.float32)[self.autobg_words(q)]
        out['autobg'] = hc.relevancy_from_features(feat, np.vstack([tq, bg]), 1)
        return {k: np.asarray(m).reshape(h, w) for k, m in out.items()}


def sample(m, u, v, ph, pw):
    """Cars: max over the 3x3 coarse cells around (u, v) -- half-a-patch
    localisation slack.  Road keeps the CENTER cell only (see sample_c):
    a 3x3 max would pick up any car one patch away and poison the negatives."""
    j, i = int(u // pw), int(v // ph)
    return float(m[max(0, i - 1):i + 2, max(0, j - 1):j + 2].max())


def sample_c(m, u, v, ph, pw):
    return float(m[int(v // ph), int(u // pw)])


def collect(cap, st, enc, log=print):
    """Frames, sample points and features; reuses analyze's class geometry."""
    pose = cap['pose']
    gpp = float(pose[2]) / hc.FX
    road = an.road_mask(cap, st['road_depth'], gpp)
    rng = np.random.default_rng(0)
    par_px = [(b.u, b.v) for b in st['acc']]
    frames = []
    for f in range(len(cap['frame_t'])):
        t, rgb, dep = float(cap['frame_t'][f]), cap['rgb'][f], cap['depth'][f]
        cls, (mu, mv) = an.classes_for(t, dep, cap, st, road, gpp)
        mov = []
        for i, (uu, vv) in enumerate(zip(mu, mv)):
            if not (40 <= uu < hc.W - 40 and 40 <= vv < hc.H - 40):
                continue
            dd = np.hypot(mu - uu, mv - vv)
            dd[i] = np.inf
            if dd.min() >= an.R_NEAR_MOVING / gpp:
                mov.append((uu, vv))
        ry, rx = np.nonzero(cls['road'][40:-40, 40:-40])
        rd = []
        if ry.size:
            # road points at least 10 m from ANY vehicle, moving or parked
            cars = np.array([(u, v) for u, v in zip(mu, mv)] + par_px, float)
            margin = 10.0 / gpp
            order = rng.permutation(ry.size)
            for i in order:
                u, v = rx[i] + 40, ry[i] + 40
                if len(cars) == 0 or np.hypot(cars[:, 0] - u, cars[:, 1] - v).min() > margin:
                    rd.append((u, v))
                    if len(rd) == 10:
                        break
        frames.append(dict(t=t, rgb=rgb, feat=enc.features(rgb), mov=mov, rd=rd))
        if (f + 1) % 12 == 0:
            log(f'  特征 {f + 1}/{len(cap["frame_t"])} 帧')
    par = [(b.u, b.v) for b in st['acc']]
    return frames, par


EXTRA_PROBES = ['a truck seen from above', 'bus', 'red car', 'white car',
                'pedestrian', 'a parking lot full of cars', 'empty asphalt road',
                'road with lane markings']


def texts_for(enc):
    T = {}
    allw = list(dict.fromkeys(WORDINGS + HAND_BG + LERF_BG + VOCAB + EXTRA_PROBES))
    T['_names'] = allw
    T['_vecs'] = np.asarray(enc.text(allw), np.float32)
    for w in WORDINGS:
        T[w] = np.asarray(enc.text([w]), np.float32)
    T['handbg'] = np.asarray(enc.text(HAND_BG), np.float32)
    T['lerf'] = np.asarray(enc.text(LERF_BG), np.float32)
    voc = np.asarray(enc.text(VOCAB), np.float32)
    T['vocab_full'] = voc
    T['vocab_names'] = VOCAB
    allt = np.vstack([voc, T[QUERY]])
    cen = norm_rows(allt - allt.mean(0))     # shared context removed before
    keep = (cen[:-1] @ cen[-1]) < SIM_MAX    # comparing: only true synonyms drop
    T['vocab'] = voc[keep]
    T['vocab_dropped'] = [w for w, k in zip(VOCAB, keep) if not k]
    return T


def write_dump(path, frames, par, fit, T, half):
    """The real features behind the benchmark, small enough to hand around:
    3x3 patch features at every car sample, center features at road samples,
    a background-patch subsample, and text embeddings for ~40 words.  Enough
    to design and rank scoring rules offline, away from the GPU."""
    rng = np.random.default_rng(1)
    C = frames[0]['feat'].shape[0]

    def cells9(feat, u, v):
        h, w = feat.shape[1:]
        i = min(max(int(v // (hc.H // h)), 1), h - 2)
        j = min(max(int(u // (hc.W // w)), 1), w - 2)
        return feat[:, i - 1:i + 2, j - 1:j + 2].reshape(C, 9).T
    mov3, mov_h, par3, par_h, rd1, rd_h = [], [], [], [], [], []
    for fi, fr in enumerate(frames):
        hid = int(fi >= half)
        for u, v in fr['mov']:
            mov3.append(cells9(fr['feat'], u, v))
            mov_h.append(hid)
        if fi % 4 == 0:                   # parked cars are static; every 4th frame
            for u, v in par:
                par3.append(cells9(fr['feat'], u, v))
                par_h.append(hid)
        for u, v in fr['rd']:
            rd1.append(cells9(fr['feat'], u, v)[4])
            rd_h.append(hid)
    sub = fit[rng.choice(len(fit), min(5000, len(fit)), replace=False)]
    np.savez_compressed(
        path, version=np.array(hc.VERSION), query=np.array(QUERY),
        wordings=np.array(WORDINGS),
        mov3=np.array(mov3, np.float16), mov_half=np.array(mov_h, np.uint8),
        par3=np.array(par3, np.float16), par_half=np.array(par_h, np.uint8),
        rd1=np.array(rd1, np.float16), rd_half=np.array(rd_h, np.uint8),
        fit=sub.astype(np.float16),
        text_names=np.array(T['_names']), text_vecs=T['_vecs'].astype(np.float16))


def youden(pos, neg):
    """Threshold maximizing TPR - FPR."""
    vals = np.unique(np.concatenate([pos, neg]))
    best, th = -9, vals[0]
    for v in vals:
        s = (pos >= v).mean() - (neg >= v).mean()
        if s > best:
            best, th = s, v
    return th


def f1(pos, neg, th):
    tp = (pos >= th).sum()
    fp = (neg >= th).sum()
    fn = (pos < th).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def run(cap, enc, out_dir, keep=None, like=None, dump=None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    st = an.find_parked(cap, out_dir, keep, like)
    if not st['confirmed']:
        raise SystemExit('这个评测需要干净的停放车辆标注: 加 --cars 或 --cars-like')
    log(f'停放车辆标注: {len(st["acc"])} 辆' +
        (f' (坐标匹配 {st["like_info"][0]}/{st["like_info"][1]})' if st['like_info'] else ''))
    frames, par = collect(cap, st, enc, log)
    T = texts_for(enc)
    if T['vocab_dropped']:
        log(f'通用词表中与查询同义、被剔除: {T["vocab_dropped"]}')
    half = len(frames) // 2
    fit = np.concatenate([norm_rows(fr['feat'].reshape(fr['feat'].shape[0], -1).T)
                          for fr in frames[:half]])
    if dump:
        write_dump(dump, frames, par, fit, T, half)
        log(f'真实特征已导出: {dump}  ({os.path.getsize(dump) / 1e6:.1f} MB)')
    sc = Scorer(fit, T)
    log(f'地图统计: 前 {half} 帧的 {len(fit)} 个 patch; 硬投影去掉的前 {PCS} 个主成分'
        f'解释 {100 * sc.var_share:.0f}% 方差; 白化 lambda = 平均特征值; '
        f'大簇原型 {len(sc.C)}/{PROTOS} 个 (份额 '
        + ', '.join(f'{100 * s:.0f}%' for s in sorted(sc.proto_shares, reverse=True)) + ')')
    names = T['vocab_names']
    log(f'autobg: 地图为查询 "{QUERY}" 选出的背景词 = '
        + ', '.join(names[j] for j in sc.autobg_words(QUERY)))
    ph, pw = hc.H // frames[0]['feat'].shape[1], hc.W // frames[0]['feat'].shape[2]

    S = {w: {k: dict(mov=[[], []], par=[[], []], rd=[[], []]) for k in VARIANTS}
         for w in WORDINGS}
    for fi, fr in enumerate(frames):
        halfid = int(fi >= half)
        for w in WORDINGS:
            mp = sc.maps(fr['feat'], w)
            for k in VARIANTS:
                m = mp[k]
                S[w][k]['mov'][halfid] += [sample(m, u, v, ph, pw) for u, v in fr['mov']]
                S[w][k]['par'][halfid] += [sample(m, u, v, ph, pw) for u, v in par]
                S[w][k]['rd'][halfid] += [sample_c(m, u, v, ph, pw) for u, v in fr['rd']]

    R = dict(version=hc.VERSION, query=QUERY, wordings=WORDINGS, n_frames=len(frames),
             n_parked=len(st['acc']), var_share=sc.var_share, table={})
    log(f'\n================ 免背景词打分对比  (查询: "{QUERY}") ================')
    log(f'{"":10s}{"AUC 行驶":>9s}{"AUC 停放":>9s}{"后半段 TPR":>11s}{"后半段 FPR":>11s}'
        f'{"换措辞 F1 损失":>14s}')
    for k in VARIANTS:
        d = S[QUERY][k]
        mov = [np.array(d['mov'][h]) for h in (0, 1)]
        parr = [np.array(d['par'][h]) for h in (0, 1)]
        rd = [np.array(d['rd'][h]) for h in (0, 1)]
        a_m = hc.auc(np.concatenate(mov), np.concatenate(rd))
        a_p = hc.auc(np.concatenate(parr), np.concatenate(rd))
        th = youden(np.concatenate([mov[0], parr[0]]), rd[0])
        tpr = float((np.concatenate([mov[1], parr[1]]) >= th).mean())
        fpr = float((rd[1] >= th).mean())
        gaps = []
        pool = {w: (np.concatenate(S[w][k]['mov'] + S[w][k]['par']),
                    np.concatenate(S[w][k]['rd'])) for w in WORDINGS}
        cand = np.unique(np.concatenate([np.concatenate(pv) for pv in pool.values()]))
        cand = cand[:: max(1, len(cand) // 200)]
        shared = max(cand, key=lambda v: np.mean([f1(p, n, v) for p, n in pool.values()]))
        for w in WORDINGS:
            p, n = pool[w]
            gaps.append(f1(p, n, youden(p, n)) - f1(p, n, shared))
        gap = float(np.mean(gaps))
        R['table'][k] = dict(auc_moving=a_m, auc_parked=a_p, tpr2=tpr, fpr2=fpr,
                             wording_f1_gap=gap, threshold=float(th))
        log(f'{k:10s}{a_m:>9.3f}{a_p:>9.3f}{100 * tpr:>10.1f}%{100 * fpr:>10.1f}%'
            f'{gap:>14.3f}')
    log('\n读法: AUC 看"认不认得出车"; TPR/FPR 看"前半段定的阈值到后半段还灵不灵";')
    log('     F1 损失看"换一种说法还用同一个阈值要亏多少" (越小越稳).')
    save_png(frames[len(frames) // 2], sc, out_dir)
    with open(os.path.join(out_dir, 'prompt_free.json'), 'w') as f:
        json.dump(R, f, indent=1, default=float)
    log(f'图: {out_dir}/variants.png   数: {out_dir}/prompt_free.json')
    return R


def save_png(fr, sc, out_dir):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    mp = sc.maps(fr['feat'], QUERY)
    tiles = [('camera', None)] + [(k, mp[k]) for k in VARIANTS]
    W0, H0 = 320, 240
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    im = Image.new('RGB', (cols * W0, rows * H0))
    d = ImageDraw.Draw(im)
    for i, (name, m) in enumerate(tiles):
        x0, y0 = (i % cols) * W0, (i // cols) * H0
        if m is None:
            tile = Image.fromarray(fr['rgb']).resize((W0, H0))
        else:
            z = (m - m.min()) / (m.max() - m.min() + 1e-9)
            r = (255 * np.clip(1.5 * z - 0.25, 0, 1)).astype(np.uint8)
            b = (255 * np.clip(1.0 - 1.5 * z, 0, 1)).astype(np.uint8)
            g = (255 * (1 - np.abs(z - 0.5) * 2) * 0.7).astype(np.uint8)
            tile = Image.fromarray(np.stack([r, g, b], -1)).resize((W0, H0), Image.NEAREST)
        im.paste(tile, (x0, y0))
        d.rectangle([x0, y0, x0 + 8 * len(name) + 8, y0 + 14], fill=(0, 0, 0))
        d.text((x0 + 4, y0 + 2), name, fill=(255, 255, 0))
    im.save(os.path.join(out_dir, 'variants.png'))


def main():
    ap = argparse.ArgumentParser(description='background-word-free scoring ablation')
    ap.add_argument('capture')
    ap.add_argument('--out', default=None)
    ap.add_argument('--cars', default=None)
    ap.add_argument('--cars-like', default=None, dest='cars_like')
    ap.add_argument('--dump', default=None, help='把评测用的真实特征存成 npz (约 25 MB)')
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.capture) or '.', 'prompt_free')
    print(f'prompt_free {hc.VERSION}   输入 {a.capture}   输出 {out}')
    cap = an.load(a.capture)
    keep = an.parse_ids(a.cars) if a.cars else None
    like = an.load_like(a.cars_like) if a.cars_like else None
    try:
        import subprocess
        free = float(subprocess.run(['nvidia-smi', '--query-gpu=memory.free',
                                     '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=10
                                    ).stdout.split()[0])
        if free < 4000:
            raise SystemExit(f'GPU 只剩 {free:.0f} MiB; 先 pkill -f sem_gridmap_node')
    except (OSError, ValueError, IndexError):
        pass
    from halo_encoder import HaloEncoder
    enc = HaloEncoder()
    enc.selftest()
    run(cap, enc, out, keep=keep, like=like, dump=a.dump)


if __name__ == '__main__':
    main()
