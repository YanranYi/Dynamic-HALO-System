#!/usr/bin/env python3
"""
Tests for analyze.py on a synthetic capture whose answers are known.

The synthetic capture has looping traffic, parked cars, buildings and grass,
and an accumulated grid built the way HALO builds it: pixels projected to 1 m
ground cells, averaged per cell, blended by an EMA with alpha = 0.1 at 1.5 Hz.
That EMA has a known forgetting time constant,

    tau = -1 / (1.5 * ln(1 - 0.1)) = 6.33 s,

so the decay measurement can be checked against theory, not just run.

A mock encoder stands in for RADIO: it reads the class of each pixel from its
colour and returns patch-level relevancy (any vehicle in a patch -> 0.85), for
our prompt and for two decoy prompts with different patterns, so the prompt
detection has a right answer too.

Usage:  python3 test_analyze.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc  # noqa: E402
import analyze as an    # noqa: E402

FAILS = []
POSE = np.array([60.0, -150.0, 120.0])
CAR_L, CAR_W, CAR_H = 4.5, 1.8, 1.5
ALPHA, GRID_HZ = 0.1, 1.5
TAU_THEORY = -1.0 / (GRID_HZ * np.log(1 - ALPHA))

# lanes: ('y', x_fixed, lo, hi) = cars move along y at fixed x; ('x', y_fixed, ...) along x
LANES = [('y', 20.0, -235.0, -75.0), ('y', 60.0, -235.0, -75.0), ('y', 100.0, -235.0, -75.0),
         ('x', -110.0, -5.0, 125.0), ('x', -190.0, -5.0, 125.0)]
# moving cars: (lane index, speed, starting offset along the lane)
CARS = [(0, 7.0, 0.0), (0, 7.0, 85.0), (1, 8.0, 30.0), (2, 6.0, 0.0), (2, 6.0, 85.0),
        (3, 9.0, 10.0), (4, 7.0, 0.0), (4, 7.0, 65.0)]
PARKED = [(85.0, -72.0), (85.0, -78.0), (85.0, -84.0),
          (35.0, -144.0), (35.0, -150.0), (35.0, -156.0),
          (115.0, -225.0), (109.0, -225.0)]
BUILDINGS = [(10.0, -80.0, 12.0, 12.0, 20.0), (70.0, -230.0, 14.0, 10.0, 25.0)]

C_MOVING, C_PARKED = (220, 60, 50), (40, 90, 200)
C_BUILD, C_GRASS, C_ROAD, C_SHADOW = (200, 180, 150), (70, 140, 60), (100, 100, 100), (55, 55, 55)


def check(name, ok, detail=''):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        FAILS.append(name)


def car_state(t):
    out = []
    for li, v, off in CARS:
        ax, fixed, lo, hi = LANES[li]
        s = lo + (off + v * t) % (hi - lo)
        if ax == 'y':
            out.append((fixed, s, CAR_W, CAR_L))      # x, y, size along x, along y
        else:
            out.append((s, fixed, CAR_L, CAR_W))
    return out


def raster(depth, rgb, x, y, lx, ly, h, color):
    d = POSE[2] - h
    u0, v0 = hc.ground_to_pixel(x + lx / 2, y + ly / 2, POSE, d=d)
    u1, v1 = hc.ground_to_pixel(x - lx / 2, y - ly / 2, POSE, d=d)
    ua, ub = max(0, int(round(min(u0, u1)))), min(hc.W, int(round(max(u0, u1))))
    va, vb = max(0, int(round(min(v0, v1)))), min(hc.H, int(round(max(v0, v1))))
    if ua < ub and va < vb:
        if depth is not None:
            depth[va:vb, ua:ub] = d
        rgb[va:vb, ua:ub] = color


def render(t, rng):
    depth = np.full((hc.H, hc.W), POSE[2], np.float64)
    rgb = np.empty((hc.H, hc.W, 3), np.uint8)
    rgb[:] = C_ROAD
    u_grass = int(hc.ground_to_pixel(0, -72.0, POSE)[0])
    rgb[:, :max(0, u_grass)] = C_GRASS
    for (x, y, lx, ly, h) in BUILDINGS:
        raster(depth, rgb, x, y, lx, ly, h, C_BUILD)
    for (x, y) in PARKED:
        raster(depth, rgb, x, y, CAR_L, CAR_W, CAR_H, C_PARKED)
    st = car_state(t)
    for (x, y, lx, ly) in st:
        raster(None, rgb, x + 3.0, y + 1.0, lx, ly, 0.0, C_SHADOW)
    for (x, y, lx, ly) in st:
        raster(depth, rgb, x, y, lx, ly, CAR_H, C_MOVING)
    depth = depth + rng.normal(0, 0.001, depth.shape)
    rgb = np.clip(rgb.astype(int) + rng.integers(-2, 3, rgb.shape), 0, 255).astype(np.uint8)
    return rgb, depth.astype(np.float32), np.array([(s[0], s[1]) for s in st])


def pixel_classes(rgb):
    r, g, b = rgb[..., 0].astype(int), rgb[..., 1].astype(int), rgb[..., 2].astype(int)
    veh = ((r > 180) & (g < 100)) | ((b > 170) & (r < 80))
    bld = (r > 180) & (g > 160) & (b > 130)
    grs = (g > 120) & (r < 100) & (b < 100)
    return veh, bld, grs


def patch_map(rgb, fh, fw, v_veh, v_bld, v_grs, v_road, field=None):
    veh, bld, grs = pixel_classes(rgb)
    base = np.full((hc.H, hc.W), v_road)
    base[grs], base[bld] = v_grs, v_bld
    if field is not None:
        base = base + field
    sh, sw = hc.H // fh, hc.W // fw
    b = base.reshape(fh, sh, fw, sw).mean(axis=(1, 3))
    vv = veh.reshape(fh, sh, fw, sw).any(axis=(1, 3))
    return np.where(vv, v_veh, b)


class MockEncoder:
    """Relevancy from pixel colour at patch resolution, for three prompts."""

    def __init__(self):
        self.field = np.random.default_rng(42).uniform(-0.15, 0.15, (hc.H, hc.W))

    def relevancy_many(self, rgb, prompt_sets):
        out = {}
        for k in prompt_sets:
            if k == 'ours':
                out[k] = patch_map(rgb, 30, 40, 0.85, 0.35, 0.10, 0.15)
            elif k == 'halo_default':
                out[k] = patch_map(rgb, 30, 40, 0.30, 0.85, 0.15, 0.15)
            else:
                out[k] = patch_map(rgb, 30, 40, 0.40, 0.30, 0.30, 0.30, self.field)
        return out

    def relevancy_tiled(self, rgb, prompts=None):
        return patch_map(rgb, 60, 80, 0.85, 0.35, 0.10, 0.15)


def build_capture(seconds=200.0, every=5.0, gt_hz=20.0):
    """Frames, ground truth and an EMA grid built like HALO's."""
    rng = np.random.default_rng(0)
    geom = hc.GridGeom(-30.0, -270.0, 1.0, 260, 300)
    grid = np.full((geom.nx, geom.ny), np.nan)
    uu, vv = np.meshgrid(np.arange(hc.W, dtype=float), np.arange(hc.H, dtype=float))
    grid_t, grids = [], []
    enc = MockEncoder()
    for k in range(int(seconds * GRID_HZ)):
        t = k / GRID_HZ
        rgb, depth, _ = render(t, rng)
        val = hc.upsample_nearest(enc.relevancy_many(rgb, {'ours': None})['ours'])
        gx, gy = hc.pixel_to_ground(uu, vv, depth, POSE)
        ix = np.floor((gx - geom.ox) / geom.res).astype(int).ravel()
        iy = np.floor((gy - geom.oy) / geom.res).astype(int).ravel()
        ok = (ix >= 0) & (ix < geom.nx) & (iy >= 0) & (iy < geom.ny)
        flat = ix[ok] * geom.ny + iy[ok]
        s = np.bincount(flat, weights=val.ravel()[ok], minlength=geom.nx * geom.ny)
        n = np.bincount(flat, minlength=geom.nx * geom.ny)
        obs = n > 0
        mean = np.zeros_like(s)
        mean[obs] = s[obs] / n[obs]
        g = grid.ravel()
        new = obs & np.isnan(g)
        old = obs & ~np.isnan(g)
        g[new] = mean[new]
        g[old] = ALPHA * mean[old] + (1 - ALPHA) * g[old]
        grid = g.reshape(geom.nx, geom.ny)
        grid_t.append(t)
        grids.append(grid.copy())
    valid = np.isfinite(grids[-1])
    xs, ys = np.nonzero(valid)
    x0, x1 = max(0, xs.min() - 5), min(geom.nx, xs.max() + 6)
    y0, y1 = max(0, ys.min() - 5), min(geom.ny, ys.max() + 6)
    crop = np.array([g[x0:x1, y0:y1] for g in grids], np.float16)
    gt_t = np.arange(0, seconds, 1 / gt_hz)
    gt_xy = np.array([[(s[0], s[1]) for s in car_state(t)] for t in gt_t], np.float32)
    frame_t = np.arange(every / 2, seconds, every)
    rgbs, deps = [], []
    for t in frame_t:
        r, d, _ = render(t, rng)
        rgbs.append(r)
        deps.append(d)
    return dict(rgb=np.array(rgbs), depth=np.array(deps), frame_t=frame_t, pose=POSE,
                K=np.array([[hc.FX, 0, hc.CX], [0, hc.FY, hc.CY], [0, 0, 1]]),
                gt_t=gt_t, gt_xy=gt_xy, grid_t=np.array(grid_t), grids=crop,
                grid_geom=np.array([geom.ox + x0 * geom.res, geom.oy + y0 * geom.res,
                                    geom.res, x1 - x0, y1 - y0]))


def main():
    print(f'analyze {hc.VERSION}  合成数据测试 (理论 tau = {TAU_THEORY:.2f} s)')
    print('构造合成 capture ...')
    cap = build_capture()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'capture.npz')
        np.savez_compressed(path, version=np.array(hc.VERSION), **cap)
        loaded = an.load(path)
        check('capture 文件能存能读, 网格几何还原', loaded['geom'].nx == int(cap['grid_geom'][3]))
        lines = []
        R = an.run_analysis(loaded, MockEncoder(), tmp,
                            {'ours': ['x'], 'halo_default': ['y'], 'plain': ['z']},
                            log=lines.append)
        print('\n'.join(lines))
        print('\n--- 检查 ---')
        check(f'停放车辆 = {len(PARKED)}', R['parked_count'] == len(PARKED), f'{R["parked_count"]}')
        found = np.array(R['parked_xy']).reshape(-1, 2)
        truth = np.array(PARKED)
        dist = (np.sqrt(((found[:, None] - truth[None]) ** 2).sum(-1)).min(1)
                if len(found) else np.array([np.inf]))
        check('找到的每一辆都对应一辆真停放车 (< 2 m), 楼房没混进来',
              len(found) == len(PARKED) and dist.max() < 2.0, f'最大偏差 {dist.max():.2f} m')
        BLD = np.array([(b[0], b[1]) for b in BUILDINGS])
        dmin_b = np.sqrt(((found[:, None] - BLD[None]) ** 2).sum(-1)).min()
        check('没有一辆落在楼房上', dmin_b > 5.0, f'离楼房最近 {dmin_b:.1f} m')
        check('认出网格用的是 "ours" 提示词', R['prompt_best'] == 'ours',
              str({k: round(v, 3) for k, v in R['prompt_corr'].items()}))
        om = R['obj_mean']
        rp = om['gd_parked'] / om['pf_parked']
        rm = om['gd_moving'] / om['pf_moving']
        check('网格保留停放车辆信号 > 90%', rp > 0.9, f'{100 * rp:.0f}%')
        check('网格对行驶车辆的信号 < 50%', rm < 0.5, f'{100 * rm:.0f}%')
        hs = R['hot_share']
        pf_bad = hs['pf']['road'] + hs['pf']['flat_other'] + hs['pf']['building']
        check('单帧的红色全落在车上或车边 (路/平地/楼 = 0)', pf_bad < 1e-9, f'{100 * pf_bad:.2f}%')
        check('网格的红色几乎不在行驶车辆上', hs['gd']['moving'] < 0.05,
              f'{100 * hs["gd"]["moving"]:.1f}%')
        a = R['auc']
        check('单帧: 行驶车辆 vs 空路 AUC > 0.95', a['pfo_moving_vs_road'] > 0.95,
              f'{a["pfo_moving_vs_road"]:.3f}')
        check('单帧: 停放车辆 vs 空路 AUC > 0.95', a['pfo_parked_vs_road'] > 0.95,
              f'{a["pfo_parked_vs_road"]:.3f}')
        check('网格: 行驶车辆可分性低于单帧', a['gd_moving_vs_road'] < a['pf_moving_vs_road'],
              f'{a["gd_moving_vs_road"]:.3f} < {a["pf_moving_vs_road"]:.3f}')
        tau = R['decay']['tau'].get('tau', np.nan)
        check(f'遗忘时间常数接近理论值 {TAU_THEORY:.2f} s (+-35%)',
              np.isfinite(tau) and abs(tau - TAU_THEORY) / TAU_THEORY < 0.35,
              f'测得 {tau:.2f} s')
        for f in ('parked_check.png', 'compare.png', 'results.json'):
            check(f'输出 {f}', os.path.exists(os.path.join(tmp, f)))
        check('没给 --cars 时, 报告明确说停放车辆未经确认',
              any('未经人工确认' in x for x in lines))
        check('车的信号存在时, 给出 EMA 结论', any('累积网格保留了' in x for x in lines))

        print('\n--- 人工确认停放车辆 (--cars) ---')
        check('编号解析 "1,3,5-7"', an.parse_ids('1,3,5-7') == [1, 3, 5, 6, 7])
        st = an.find_parked(loaded, tmp, keep=[1, 2, 3])
        check('只保留确认的 3 个, 候选仍是全部', len(st['acc']) == 3 and
              len(st['cand']) == len(PARKED) and st['confirmed'])
        try:
            an.find_parked(loaded, tmp, keep=[99])
            check('不存在的编号被拒绝', False)
        except SystemExit as ex:
            check('不存在的编号被拒绝', True, str(ex))
        real = dict(pf_moving=0.353, pf_road=0.702)       # Yi's run, prompt halo_default
        check('用 "car accident" 提示词时 (车 < 路), 不给 EMA 结论',
              not an.ema_answerable(real))
        check('车 > 路时给结论', an.ema_answerable(dict(pf_moving=0.85, pf_road=0.15)))
    print()
    print('全部通过' if not FAILS else f'失败 {len(FAILS)} 项: ' + ', '.join(FAILS))
    sys.exit(len(FAILS))


if __name__ == '__main__':
    main()
