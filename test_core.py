#!/usr/bin/env python3
"""
Tests for halo_core on synthetic scenes with known answers.

Runs anywhere numpy and scipy exist -- no ROS, no GPU, no simulator.
Every check prints PASS or FAIL; the exit code is the number of failures.

The synthetic scene mirrors the real one: a drone at 120 m over flat ground,
buildings, parked cars, cars driving at constant velocity, and shadows.  Two
of the driving cars are put on a collision course with a known meeting time
and place, and two drive in parallel and never come close, so every stage --
detection, tracking, speed, conflict prediction, scoring -- has an exact
answer to be compared against.

Usage:  python3 test_core.py
"""
import ast
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc  # noqa: E402

FAILS = []


def check(name, ok, detail=''):
    tag = 'PASS' if ok else 'FAIL'
    print(f'  [{tag}] {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        FAILS.append(name)


# ======================================================================
# a synthetic scene with known answers
# ======================================================================
POSE = (60.0, -150.0, 120.0)
RATE = 8.7
CAR_L, CAR_W, CAR_H = 4.5, 1.8, 1.5

# driving cars: (x0, y0, vx, vy).  A and B meet at (40, -128) at t = 12 s.
MOVING = [
    (40.0, -200.0, 0.0, 6.0),       # A: northbound in +y
    (100.0, -128.0, -5.0, 0.0),     # B: westbound in -x;  A and B collide at t=12
    (10.0, -100.0, 6.0, 0.0),       # C: parallel to D, 20 m apart, never close
    (10.0, -80.0, 6.0, 0.0),        # D
    (125.0, -60.0, 0.0, -7.0),      # E: alone, comes within 50 m of nobody
]
COLLIDE_T, COLLIDE_XY = 12.0, (40.0, -128.0)
PARKED = [(20.0, -230.0), (95.0, -75.0), (70.0, -235.0), (5.0, -70.0)]
# buildings stay clear of every car's path, as on a real street grid
BUILDINGS = [(75.0, -170.0, 14.0, 14.0, 20.0), (15.0, -200.0, 12.0, 18.0, 25.0)]
WALL = (120.0, -160.0, 0.6, 25.0, 1.0)      # long, thin, 1 m high: not a vehicle
# a moving dark patch that is NOT a vehicle (a cloud or tree shadow): flat, so
# depth never sees it, but appearance differencing does.  Far from every car.
CLUTTER = (100.0, -240.0, 0.0, 4.0, 6.0, 6.0)   # x0, y0, vx, vy, size x, size y
SHADOW = (3.0, 1.0)     # shadow offset (x, y) in m: a low sun, ~27 deg elevation


def car_dims(vx, vy):
    """Footprint (along x, along y) for a car driving along an axis."""
    return (CAR_L, CAR_W) if abs(vx) >= abs(vy) else (CAR_W, CAR_L)


def raster(depth, rgb, x, y, lx, ly, h, color, depth_val=None):
    """Paint an axis-aligned box whose top sits h above the ground."""
    d = POSE[2] - h
    u0, v0 = hc.ground_to_pixel(x + lx / 2, y + ly / 2, POSE, d=d)
    u1, v1 = hc.ground_to_pixel(x - lx / 2, y - ly / 2, POSE, d=d)
    ua, ub = int(round(min(u0, u1))), int(round(max(u0, u1)))
    va, vb = int(round(min(v0, v1))), int(round(max(v0, v1)))
    ua, ub = max(0, ua), min(hc.W, ub)
    va, vb = max(0, va), min(hc.H, vb)
    if ua >= ub or va >= vb:
        return
    if depth is not None:
        depth[va:vb, ua:ub] = d if depth_val is None else depth_val
    if rgb is not None:
        rgb[va:vb, ua:ub] = color


def render(t, rng, with_noise=True):
    depth = np.full((hc.H, hc.W), POSE[2], np.float64)
    rgb = np.full((hc.H, hc.W, 3), 100, np.uint8)
    rgb[:, :60] = (70, 140, 60)                         # a strip of grass
    for (x, y, lx, ly, h) in BUILDINGS:
        raster(depth, rgb, x, y, lx, ly, h, (200, 180, 150))
    raster(depth, rgb, *WALL, (150, 150, 150))
    for (x, y) in PARKED:
        raster(depth, rgb, x, y, CAR_L, CAR_W, CAR_H, (40, 90, 200))
    cx0, cy0, cvx, cvy, clx, cly = CLUTTER
    raster(None, rgb, cx0 + cvx * t, cy0 + cvy * t, clx, cly, 0.0, (50, 50, 50))
    pos = []
    for k, (x0, y0, vx, vy) in enumerate(MOVING):
        x, y = x0 + vx * t, y0 + vy * t
        pos.append((x, y))
        lx, ly = car_dims(vx, vy)
        # shadow: cast from the car's base away from a low sun, so it is the
        # footprint swept 3 m in x and 1 m in y -- attached to the car, as a
        # real shadow is -- darker than road, no height
        raster(None, rgb, x + SHADOW[0] / 2, y + SHADOW[1] / 2,
               lx + SHADOW[0], ly + SHADOW[1], 0.0, (55, 55, 55))
        raster(depth, rgb, x, y, lx, ly, CAR_H, (220, 60, 50))
    if with_noise:
        depth = depth + rng.normal(0, 0.001, depth.shape)
        rgb = np.clip(rgb.astype(int) + rng.integers(-2, 3, rgb.shape), 0, 255).astype(np.uint8)
    return rgb, depth, np.array(pos)


def make_relevancy(t, fh=30, fw=40):
    """A mock of per-frame relevancy at HALO's 30 x 40 patch resolution:
    patches containing any vehicle pixel (moving or parked) are high,
    everything else is road-like.  Shadows get no special treatment, so a
    shadow sharing a patch with its car scores high -- as in reality."""
    # paint each vehicle's TRUE footprint (orientation matters: a car driving
    # along x is tall in the image, one driving along y is wide)
    paint = np.zeros((hc.H, hc.W, 3), np.uint8)
    for (x0, y0, vx, vy) in MOVING:
        lx, ly = car_dims(vx, vy)
        raster(None, paint, x0 + vx * t, y0 + vy * t, lx, ly, CAR_H, (255, 255, 255))
    for (x, y) in PARKED:
        raster(None, paint, x, y, CAR_L, CAR_W, CAR_H, (255, 255, 255))
    mask = paint[..., 0] > 0
    R = np.full((fh, fw), 0.15)
    sh, sw = hc.H // fh, hc.W // fw
    for r in range(fh):
        for c in range(fw):
            if mask[r * sh:(r + 1) * sh, c * sw:(c + 1) * sw].any():
                R[r, c] = 0.85
    return R


# ======================================================================
# tests
# ======================================================================
def test_syntax_py310():
    print('\n[语法] 所有脚本都能被 Python 3.10 解析 (你容器里的版本)')
    here = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(os.listdir(here)):
        if f.endswith('.py'):
            src = open(os.path.join(here, f), encoding='utf-8').read()
            try:
                ast.parse(src, feature_version=(3, 10))
                check(f'{f} 可被 3.10 解析', True)
            except SyntaxError as e:
                check(f'{f} 可被 3.10 解析', False, f'line {e.lineno}: {e.msg}')


def test_geometry():
    print('\n[几何] 像素 <-> 地面 往返')
    rng = np.random.default_rng(1)
    worst = 0.0
    for conv in hc.ALL_CONVS:
        u = rng.uniform(0, hc.W, 200)
        v = rng.uniform(0, hc.H, 200)
        d = rng.uniform(100, 120, 200)
        x, y = hc.pixel_to_ground(u, v, d, POSE, conv)
        u2, v2 = hc.ground_to_pixel(x, y, POSE, conv, d=d)
        worst = max(worst, float(np.max(np.hypot(u - u2, v - v2))))
    check('8 种约定往返误差 < 1e-9 像素', worst < 1e-9, f'最大 {worst:.2e}')
    u, v = hc.ground_to_pixel(POSE[0], POSE[1], POSE)
    check('无人机正下方投到图像中心', abs(u - hc.CX) < 1e-9 and abs(v - hc.CY) < 1e-9)
    gpp = POSE[2] / hc.FX
    check('120 m 处地面分辨率 0.2887 m/px', abs(gpp - 0.2887) < 1e-4, f'{gpp:.4f}')
    # footprint half-extents: 92.36 m along y (u), 69.27 m along x (v)
    xa, ya = hc.pixel_to_ground(0, 0, POSE[2], POSE)
    xb, yb = hc.pixel_to_ground(hc.W, hc.H, POSE[2], POSE)
    span_y, span_x = abs(yb - ya), abs(xb - xa)
    check('视野 184.7 x 138.6 m', abs(span_y - 184.73) < 0.1 and abs(span_x - 138.55) < 0.1,
          f'{span_y:.1f} x {span_x:.1f}')


def test_calibration():
    print('\n[标定] 8 种约定中能找回正确的那一个')
    rng = np.random.default_rng(2)
    blob_sets, gt_sets = [], []
    for t in np.arange(0, 3, 1 / RATE):
        _, depth, pos = render(t, rng)
        blobs = []
        for (x, y) in pos:
            if hc.in_view(x, y, POSE):
                u, v = hc.ground_to_pixel(x, y, POSE, d=POSE[2] - CAR_H)
                blobs.append((float(u), float(v), POSE[2] - CAR_H))
        blob_sets.append(blobs)
        gt_sets.append(pos)
    best, res = hc.calibrate_conv(blob_sets, gt_sets, POSE)
    check('选中的约定 == CONV (1,-1,-1)', best == hc.CONV, f'选中 {best}')
    check('正确约定残差 < 0.01 m', res[hc.CONV] < 0.01, f'{res[hc.CONV]:.4f} m')
    second = sorted(res.values())[1]
    check('第二好的约定明显更差 (> 5 m)', second > 5.0, f'{second:.1f} m')


def test_closest_approach():
    print('\n[碰撞数学] 闭式解在已知情形下')
    t, d = hc.closest_approach((0, 0), (1, 0), (10, 0), (-1, 0))
    check('迎面: t*=5, d=0', abs(t - 5) < 1e-9 and d < 1e-9, f't={t}, d={d}')
    t, d = hc.closest_approach((0, 0), (1, 0), (0, 5), (1, 0))
    check('同速平行: t=0, d=5', t == 0 and abs(d - 5) < 1e-9, f't={t}, d={d}')
    t, d = hc.closest_approach((0, 0), (1, 0), (10, -10), (0, 1))
    check('直角交汇: t*=10, d=0', abs(t - 10) < 1e-9 and d < 1e-9, f't={t}, d={d}')
    t, d = hc.closest_approach((0, 0), (-1, 0), (10, 0), (1, 0))
    check('背离: t=0, d=10', t == 0 and abs(d - 10) < 1e-9, f't={t}, d={d}')
    t, d = hc.closest_approach((0, 0), (1, 0), (10, 3), (-1, 0))
    check('错开 3 m 迎面: t*=5, d=3', abs(t - 5) < 1e-9 and abs(d - 3) < 1e-9, f't={t}, d={d}')


def test_kalman():
    print('\n[卡尔曼] 匀速运动 + 0.5 m 噪声 -> 速度收敛')
    rng = np.random.default_rng(3)
    p = hc.Params()
    vx, vy = 7.0, 3.0
    tr = hc.Track(0.0, 0.0, 0.0, p)
    for k in range(1, int(5 * RATE)):
        t = k / RATE
        tr.predict(t)
        tr.update(vx * t + rng.normal(0, 0.5), vy * t + rng.normal(0, 0.5))
    err = float(np.hypot(tr.vel[0] - vx, tr.vel[1] - vy))
    check('5 秒后速度误差 < 0.5 m/s', err < 0.5, f'估计 ({tr.vel[0]:.2f}, {tr.vel[1]:.2f}), 误差 {err:.2f}')
    perr = float(np.hypot(tr.pos[0] - vx * tr.t, tr.pos[1] - vy * tr.t))
    check('位置误差 < 0.5 m', perr < 0.5, f'{perr:.2f} m')


def test_merge():
    print('\n[合并] 近点合并、得分加权平均、远点保留')
    out = hc.merge_detections([(0, 0), (1, 1), (50, 50)], [10, 10, 5], 5.0, [0.8, 0.6, None])
    near = [o for o in out if abs(o[0] - 0.5) < 1e-9]
    far = [o for o in out if o[0] == 50.0]
    check('三点合成两组', len(out) == 2)
    check('合并点得分 = 0.70', bool(near) and abs(near[0][2] - 0.7) < 1e-9)
    check('无得分的点保持 None', bool(far) and far[0][2] is None)
    check('空输入返回空', hc.merge_detections([], [], 5.0) == [])


def test_depth_detector():
    print('\n[深度前端] 找到行驶的车, 不碰影子、停放车辆、楼房、矮墙')
    rng = np.random.default_rng(4)
    det = hc.DepthDetector()
    errs, missed, extra = [], 0, 0
    for k in range(int(6 * RATE)):
        t = k / RATE
        rgb, depth, pos = render(t, rng)
        blobs = det(rgb, depth)
        if blobs is None:
            continue
        pts = [hc.pixel_to_ground(b.u, b.v, b.d, POSE) for b in blobs]
        vis = [p_ for p_ in pos if hc.in_view(p_[0], p_[1], POSE, margin=10)]
        for g in vis:
            dmin = min((float(np.hypot(g[0] - q[0], g[1] - q[1])) for q in pts), default=99)
            if dmin < 2.0:
                errs.append(dmin)
            else:
                missed += 1
        for q in pts:
            if min(float(np.hypot(q[0] - g[0], q[1] - g[1])) for g in pos) > 3.0:
                extra += 1
    check('热身后每辆在视野内的车都被找到', missed == 0, f'漏检 {missed}')
    check('定位误差中位 < 0.3 m', bool(errs) and np.median(errs) < 0.3,
          f'{np.median(errs):.3f} m' if errs else '无')
    check('没有误检 (影子/停车/楼/墙都不出现)', extra == 0, f'误检 {extra}')


def touching(pos, i, within=10.0):
    """True when car i is so close to another car that their blobs merge."""
    d = np.hypot(pos[:, 0] - pos[i, 0], pos[:, 1] - pos[i, 1])
    d[i] = np.inf
    return bool(np.min(d) < within)


def clutter_xy(t):
    cx0, cy0, cvx, cvy = CLUTTER[:4]
    return np.array([cx0 + cvx * t, cy0 + cvy * t])


class MockSemEncoder:
    """SigLIP stand-in on this scene's colours: every patch feature carries a
    big shared context plus a small class direction, text embeddings likewise,
    so raw cosine is squeezed the way the real encoder squeezes it.  Lets the
    AutoBG + relevancy path run with no GPU."""
    D = 48
    CLS = {'ctx': 0, 'car': 1, 'road': 2, 'grass': 3, 'building': 4,
           'dark': 5, 'gen': 6}
    W_CAR = {'car', 'vehicle', 'truck', 'bus'}
    W_ROAD = {'asphalt', 'road', 'pavement', 'intersection', 'crosswalk',
              'lane', 'markings', 'sidewalk', 'path', 'ground', 'bare', 'dirt'}
    W_GRASS = {'grass', 'tree', 'bushes', 'field', 'garden', 'playground',
               'sports'}
    W_BLD = {'building', 'rooftop', 'stadium', 'wall', 'fence', 'container',
             'chimney', 'solar', 'panel', 'conditioning', 'air'}
    W_DARK = {'shadow'}

    def __init__(self, seed=5):
        self.rng = np.random.default_rng(seed)

    def selftest(self, log=print):
        pass

    def _cls_of_word(self, p):
        w = set(p.lower().split())
        for name, bag in (('car', self.W_CAR), ('road', self.W_ROAD),
                          ('grass', self.W_GRASS), ('building', self.W_BLD),
                          ('dark', self.W_DARK)):
            if w & bag:
                return name
        return 'gen'

    def text(self, prompts):
        out = []
        for p in prompts:
            r = np.random.default_rng(abs(hash(p)) % 2 ** 31)
            v = np.zeros(self.D)
            v[self.CLS['ctx']] = 3.0
            v[self.CLS[self._cls_of_word(p)]] += 1.0
            out.append(v + 0.05 * r.standard_normal(self.D))
        return np.array(out, np.float32)

    def features(self, rgb):
        r = rgb[..., 0].astype(int)
        g = rgb[..., 1].astype(int)
        b = rgb[..., 2].astype(int)
        car = ((r > 180) & (g < 100) & (b < 100)) | ((b > 170) & (r < 80))
        bld = ((r > 180) & (g > 160) & (b > 120)) |               ((abs(r - 150) < 12) & (abs(g - 150) < 12) & (abs(b - 150) < 12))
        grs = (g > 120) & (r < 110) & (b < 100)
        drk = (r < 70) & (g < 70) & (b < 70)
        h, w = hc.H // 16, hc.W // 16
        out = np.empty((self.D, h, w), np.float32)
        ctx = 3.0 + 0.5 * self.rng.standard_normal((h, w))
        for i in range(h):
            for j in range(w):
                sl = (slice(16 * i, 16 * i + 16), slice(16 * j, 16 * j + 16))
                if car[sl].any():
                    cls = 'car'
                elif bld[sl].mean() > 0.3:
                    cls = 'building'
                elif grs[sl].mean() > 0.3:
                    cls = 'grass'
                elif drk[sl].mean() > 0.3:
                    cls = 'dark'
                else:
                    cls = 'road'
                v = np.zeros(self.D)
                v[self.CLS['ctx']] = ctx[i, j]
                v[self.CLS[cls]] += 1.0
                if cls == 'dark':
                    # dark stuff lies on the road: its features mix with road,
                    # as the real encoder's do.  Without this the mock makes
                    # dark patches exactly equidistant to every word -- a
                    # degenerate knife-edge that real features never have.
                    v[self.CLS['road']] += 1.0
                out[:, i, j] = v + 0.06 * self.rng.standard_normal(self.D)
        return out

    def features_tiled(self, rgb, n=2):
        """Like HaloEncoder.features_tiled: each tile blown up to the full
        input, encoded, stitched -> n x finer patches."""
        Hh, Ww = rgb.shape[:2]
        rows = []
        for i in range(n):
            cols = []
            for j in range(n):
                tile = rgb[i * Hh // n:(i + 1) * Hh // n, j * Ww // n:(j + 1) * Ww // n]
                cols.append(self.features(np.repeat(np.repeat(tile, n, 0), n, 1)))
            rows.append(np.concatenate(cols, axis=2))
        return np.concatenate(rows, axis=1)


def test_autobg():
    print('\n[AutoBG] 地图自选背景词 + 单词查询的接地')
    enc = MockSemEncoder()
    rng = np.random.default_rng(3)
    feats = [enc.features(render(t, rng)[0]) for t in (0.0, 1.0, 2.0)]
    P = np.concatenate([f.reshape(f.shape[0], -1).T for f in feats])
    vv = enc.text(hc.VOCAB_BANK)
    ab = hc.AutoBG(vv).fit(P)
    check('大簇原型 >= 3 个', ab.C is not None and len(ab.C) >= 3,
          f'{len(ab.C)} 个, 份额 {np.round(np.sort(ab.proto_shares)[::-1], 2)}')
    qv = enc.text(['car'])[0]
    words = [hc.VOCAB_BANK[j] for j in ab.words_for(qv)]
    fam = {w: enc._cls_of_word(w) for w in words}
    check('选出的词覆盖了场景里的东西 (路和草/楼)', 'road' in fam.values() and
          ({'grass', 'building'} & set(fam.values())), str(words))
    check('没有车类词被选为背景', 'car' not in fam.values())
    tmat = ab.text_matrix(qv)
    rgb, _, pos = render(0.0, rng)
    R = hc.relevancy_from_features(enc.features(rgb), tmat, 1)
    u, v = hc.ground_to_pixel(pos[0][0], pos[0][1], POSE)
    iv, ju = int(v // 16), int(u // 16)
    car_sc = float(R[max(0, iv - 1):iv + 2, max(0, ju - 1):ju + 2].max())
    check('行驶车辆处 relevancy > 0.8', car_sc > 0.8, f'{car_sc:.2f}')
    check('空马路 < 0.3', float(R[2, 20]) < 0.3, f'{R[2, 20]:.2f}')
    cx, cy = clutter_xy(0.0)
    uc, vc = hc.ground_to_pixel(cx, cy, POSE)
    cl_sc = float(R[int(vc // 16), int(uc // 16)])
    check('移动暗斑不是车 (< 0.5)', cl_sc < 0.5, f'{cl_sc:.2f}')
    vv2 = np.vstack([vv, enc.text(['bus'])])
    ab2 = hc.AutoBG(vv2).fit(P)
    ab2.sel = sorted(set(ab2.sel) | {len(vv2) - 1})
    keep = ab2.words_for(qv)
    check('守卫: 车类词 (bus) 即使被选中也会被踢出负词',
          (len(vv2) - 1) not in keep, f'保留 {len(keep)} 个')


def test_predicates():
    print('\n[谓词层] collide / near / follow')
    def feed(p, paths, steps=10, dt=0.2):
        core = hc.TrackerCore(p)
        warns = []
        for k in range(steps):
            t = k * dt
            dets = [(x0 + vx * t, y0 + vy * t, None) for x0, y0, vx, vy in paths]
            _, w, _ = core.step(t, dets)
            warns += w
        return warns
    par = [(0.0, 0.0, 3.0, 0.0), (0.0, 8.0, 3.0, 0.0)]      # parallel, 8 m apart
    w = feed(hc.Params(predicate='near'), par)
    check('near: 相距 8 m 的两辆车触发 (ttc=0, dmin~8)',
          bool(w) and all(x[3] == 0.0 and abs(x[4] - 8) < 0.5 for x in w),
          f'{len(w)} 条')
    check('collide: 平行行驶不触发', not feed(hc.Params(), par))
    check('near: 距离超过 near_dist 不触发',
          not feed(hc.Params(predicate='near'),
                   [(0.0, 0.0, 3.0, 0.0), (0.0, 15.0, 3.0, 0.0)]))
    fol = [(12.0, 0.0, 4.0, 0.0), (0.0, 0.0, 4.0, 0.0)]     # same lane, 12 m gap
    w = feed(hc.Params(predicate='follow'), fol)
    check('follow: 同向同道 12 m 触发, 前车在元组第 2 位',
          bool(w) and all(x[4] > 10 for x in w), f'{len(w)} 条')
    opp = [(0.0, 0.0, 4.0, 0.0), (14.0, 3.0, -4.0, 0.0)]
    check('follow: 对向不触发', not feed(hc.Params(predicate='follow'), opp))
    try:
        feed(hc.Params(predicate='nope'), par)
        check('未知谓词报错', False)
    except ValueError:
        check('未知谓词报错', True)


def test_motion_detector():
    print('\n[帧差前端] 找到行驶的车; 影子和移动暗斑也会被检出 (对照组的已知缺陷)')
    rng = np.random.default_rng(5)
    det = hc.MotionDetector()
    missed = merged = frames = clutter_seen = 0
    for k in range(int(12 * RATE)):
        t = k / RATE
        rgb, depth, pos = render(t, rng)
        blobs = det(rgb, depth)
        if blobs is None:
            continue
        frames += 1
        pts = [hc.pixel_to_ground(b.u, b.v, b.d, POSE) for b in blobs]
        for i, g in enumerate(pos):
            if not hc.in_view(g[0], g[1], POSE, margin=10):
                continue
            if min((float(np.hypot(g[0] - q[0], g[1] - q[1])) for q in pts), default=99) > 3.0:
                if touching(pos, i):
                    merged += 1
                else:
                    missed += 1
        c = clutter_xy(t)
        if any(np.hypot(*(np.array(q) - c)) < 3.0 for q in pts):
            clutter_seen += 1
    check(f'背景初始化 {det.warmup_frames} 帧后开始工作', frames > 0)
    check('两车不相贴时, 每辆在视野内的车都被找到', missed == 0, f'漏检 {missed}')
    print(f'         (两车相距 < 10 m 时团块会粘连, 这种情况 {merged} 次, 单独报告不算漏检)')
    check('移动暗斑被当成运动物体检出 (证明对照组有缺陷)', clutter_seen > 0.9 * frames,
          f'{clutter_seen}/{frames} 帧')


def test_hybrid():
    print('\n[混合前端] relevancy 剔除非车运动物体, 且一辆真车都不丢')
    rng = np.random.default_rng(6)
    det = hc.MotionDetector()
    missed = merged = frames = 0
    clutter_raw = clutter_kept = 0
    for k in range(int(12 * RATE)):
        t = k / RATE
        rgb, depth, pos = render(t, rng)
        blobs = det(rgb, depth)
        if blobs is None:
            continue
        frames += 1
        R = make_relevancy(t)
        kept = hc.classify_candidates(blobs, R, 0.5)
        pts_raw = [hc.pixel_to_ground(b.u, b.v, b.d, POSE) for b in blobs]
        pts = [hc.pixel_to_ground(b.u, b.v, b.d, POSE) for b, _ in kept]
        for i, g in enumerate(pos):
            if hc.in_view(g[0], g[1], POSE, margin=10):
                if min((float(np.hypot(g[0] - q[0], g[1] - q[1])) for q in pts), default=99) > 3.0:
                    if touching(pos, i):
                        merged += 1
                    else:
                        missed += 1
        c = clutter_xy(t)
        clutter_raw += any(np.hypot(*(np.array(q) - c)) < 3.0 for q in pts_raw)
        clutter_kept += any(np.hypot(*(np.array(q) - c)) < 3.0 for q in pts)
    check('筛选后两车不相贴时一辆真车都不丢', missed == 0, f'漏检 {missed}')
    print(f'         (团块粘连 {merged} 次, 单独报告)')
    check('移动暗斑被剔除', clutter_raw > 0 and clutter_kept == 0,
          f'筛选前出现 {clutter_raw} 帧, 筛选后 {clutter_kept} 帧')


def test_static_vehicles():
    print('\n[静止车辆] 从多帧深度里找出停放的车, 排除楼房/矮墙/行驶的车')
    rng = np.random.default_rng(7)
    stack, last_depth = [], None
    for k in range(40):
        _, depth, _ = render(k * 0.5, rng)
        m, road, _ = hc.raised_mask(depth)
        stack.append(m)
        last_depth = depth
    check('路面深度 = 无人机高度', abs(road - POSE[2]) < 0.01, f'{road:.3f}')
    acc, rej, _ = hc.static_vehicle_blobs(np.array(stack), last_depth)
    found = 0
    for (x, y) in PARKED:
        if any(np.hypot(*(np.array(hc.pixel_to_ground(b.u, b.v, b.d, POSE)) - (x, y))) < 2
               for b in acc):
            found += 1
    check(f'找到全部 {len(PARKED)} 辆停放的车', found == len(PARKED), f'{found}/{len(PARKED)}')
    check('没有多认 (接受数 == 停放车辆数)', len(acc) == len(PARKED), f'接受 {len(acc)}')
    wall_rejected = any(max(b.bh, b.bw) > 60 for b in rej)
    check('矮墙被形状判据排除', wall_rejected, f'拒绝 {len(rej)} 个')


def test_relevancy_formula():
    print('\n[relevancy 公式] 与逐元素手算一致')
    rng = np.random.default_rng(8)
    C, h, w, N = 16, 3, 4, 4
    F = rng.normal(size=(C, h, w))
    T = rng.normal(size=(N, C))
    R = hc.relevancy_from_features(F, T, npos=1)
    ok, worst = True, 0.0
    for r in range(h):
        for c in range(w):
            f = F[:, r, c] / np.linalg.norm(F[:, r, c])
            s = np.array([f @ (t / np.linalg.norm(t)) for t in T]) * 100
            e = np.exp(s - s.max())
            worst = max(worst, abs(e[0] / e.sum() - R[r, c]))
    check('与手算一致 (误差 < 1e-5)', worst < 1e-5, f'{worst:.1e}')
    check('数值在 [0,1]', float(R.min()) >= 0 and float(R.max()) <= 1)
    F2 = np.zeros((C, 1, 1))
    F2[:, 0, 0] = T[0]
    check('特征与正类文本相同时 relevancy ~ 1', hc.relevancy_from_features(F2, T)[0, 0] > 0.99)
    R2 = hc.relevancy_from_features(F, T, npos=2)
    check('npos=2 取前两类最大值, 不小于 npos=1', bool(np.all(R2 >= R - 1e-9)))


def test_grid():
    print('\n[HALO 网格] -1 哨兵 -> NaN; 索引约定; 回投到像素')
    g = hc.GridGeom(ox=-30.0, oy=-270.0, res=1.0, nx=260, ny=300)
    data = np.full(g.nx * g.ny, -1.0, np.float32)
    x, y = 40.3, -128.6
    ix, iy = int((x - g.ox) / g.res), int((y - g.oy) / g.res)
    data[ix * g.ny + iy] = 0.9
    G = hc.grid_from_msg(g.nx, g.ny, data)
    check('-1 变成 NaN', int(np.isnan(G).sum()) == g.nx * g.ny - 1)
    check('值落在 [ix, iy]', abs(G[ix, iy] - 0.9) < 1e-6)
    depth = np.full((hc.H, hc.W), POSE[2])
    Gp = hc.grid_at_pixels(G, g, POSE, depth)
    u, v = hc.ground_to_pixel(x, y, POSE)
    check('回投后在对应像素读到 0.9', abs(Gp[int(v), int(u)] - 0.9) < 1e-6,
          f'像素 ({int(u)}, {int(v)})')
    check('一个 1 m 格子覆盖约 12 个像素', 8 <= int(np.sum(Gp == np.float32(0.9))) <= 16,
          f'{int(np.sum(Gp == np.float32(0.9)))} 个')


def test_auc():
    print('\n[AUC] 已知数值')
    check('完全分开 = 1', hc.auc([3, 4, 5], [1, 2]) == 1.0)
    check('完全反向 = 0', hc.auc([1, 2], [3, 4]) == 0.0)
    check('完全相同 = 0.5', hc.auc([1, 1], [1, 1]) == 0.5)
    check('手算 0.75', abs(hc.auc([0.9, 0.4], [0.5, 0.1]) - 0.75) < 1e-12)
    check('忽略 NaN', abs(hc.auc([0.9, np.nan, 0.4], [0.5, 0.1]) - 0.75) < 1e-12)


def run_scene(seconds=20.0, front='depth'):
    """The whole pipeline on the synthetic scene. Returns everything scored."""
    rng = np.random.default_rng(9)
    det = hc.DepthDetector() if front == 'depth' else hc.MotionDetector()
    core = hc.TrackerCore()
    hist_t, hist_p, warns, recs, perr, verr = [], [], [], [], [], []
    for k in range(int(seconds * RATE)):
        t = k / RATE
        rgb, depth, pos = render(t, rng)
        hist_t.append(t)
        hist_p.append(pos)
        blobs = det(rgb, depth)
        if blobs is None:
            continue
        pts = [hc.pixel_to_ground(b.u, b.v, b.d, POSE) for b in blobs]
        dets = hc.merge_detections(pts, [b.area for b in blobs], 3.0)
        live, w, _ = core.step(t, dets)
        warns += w
        r = hc.detection_recall(live, pos, POSE)
        if r is not None:
            recs.append(r)
        for tr in live:
            i = int(np.argmin(np.hypot(pos[:, 0] - tr.pos[0], pos[:, 1] - tr.pos[1])))
            perr.append(float(np.hypot(*(pos[i] - tr.pos))))
            v = np.array(MOVING[i][2:])
            verr.append(float(np.hypot(*(v - tr.vel))))
    gt = hc.GTHistory(hist_t, hist_p)
    return dict(gt=gt, warns=warns, recs=recs, perr=perr, verr=verr, core=core)


def test_pipeline():
    print('\n[全流程] 检测 -> 跟踪 -> 速度 -> 碰撞预测 -> 评分')
    s = run_scene()
    gt, warns = s['gt'], s['warns']
    check('检测召回 > 95%', np.mean(s['recs']) > 0.95, f'{100 * np.mean(s["recs"]):.1f}%')
    check('跟踪位置误差中位 < 0.3 m', np.median(s['perr']) < 0.3, f'{np.median(s["perr"]):.3f} m')
    check('速度误差中位 < 0.5 m/s', np.median(s['verr']) < 0.5, f'{np.median(s["verr"]):.3f} m/s')

    ab = [w for w in warns if w[0] < COLLIDE_T]
    check('A/B 相撞之前发出了预警', len(ab) > 0, f'{len(ab)} 条')
    if ab:
        first = min(w[0] for w in ab)
        check('第一次预警提前 > 2 秒', COLLIDE_T - first > 2.0, f'提前 {COLLIDE_T - first:.2f} s')
        errs = [abs(w[0] + w[3] - COLLIDE_T) for w in ab]
        check('预测的相撞时刻误差中位 < 0.3 s', np.median(errs) < 0.3, f'{np.median(errs):.3f} s')

    def near_cd(w):
        pts = [(w[5], w[6]), (w[7], w[8])]
        C = np.array(MOVING[2][:2]) + np.array(MOVING[2][2:]) * w[0]
        D = np.array(MOVING[3][:2]) + np.array(MOVING[3][2:]) * w[0]
        return all(min(np.hypot(*(np.array(q) - C)), np.hypot(*(np.array(q) - D))) < 3 for q in pts)
    cd = [w for w in warns if near_cd(w)]
    check('平行行驶的 C/D 没有任何预警', len(cd) == 0, f'{len(cd)} 条')

    sc = hc.score_warnings(warns, gt, POSE, dthr=5.0)
    check('评分: 恰好 1 个真实冲突事件', sc['n_events'] == 1, f'{sc["n_events"]}')
    check('评分: 精确率 = 100%', sc['precision'] == 1.0, f'{100 * sc["precision"]:.1f}%')
    check('评分: 召回率 = 100%', sc['recall'] == 1.0, f'{100 * sc["recall"]:.1f}%')
    check('评分: 提前量 > 2 s', sc['lead_med'] > 2.0, f'{sc["lead_med"]:.2f} s')

    orc = hc.oracle_warnings(gt, POSE)
    so = hc.score_warnings(orc, gt, POSE, dthr=5.0)
    check('真值上界也只对 A/B 报警, 精确率 100%', so['precision'] == 1.0 and so['recall'] == 1.0,
          f'{100 * so["precision"]:.0f}% / {100 * so["recall"]:.0f}%')


def test_scoring_edges():
    print('\n[评分边界] 误报、未匹配、按共同可见时长分箱')
    s = run_scene(seconds=16.0)
    gt = s['gt']
    t0 = 3.0
    C = np.array(MOVING[2][:2]) + np.array(MOVING[2][2:]) * t0
    D = np.array(MOVING[3][:2]) + np.array(MOVING[3][2:]) * t0
    fake_fp = (t0, -1, -2, 2.0, 1.0, C[0], C[1], D[0], D[1])
    fake_un = (t0, -1, -2, 2.0, 1.0, 900.0, 900.0, 901.0, 901.0)
    sc = hc.score_warnings([fake_fp, fake_un], gt, POSE, dthr=5.0)
    check('C/D 上的假预警记为误报', sc['fp'] == 1 and sc['tp'] == 0, f'tp {sc["tp"]} fp {sc["fp"]}')
    check('离所有车都很远的预警记为未匹配', sc['unmapped'] == 1)
    ev = hc.find_events(gt, 5.0, POSE)
    check('事件时刻 = 12 s', len(ev) == 1 and abs(ev[0]['t'] - COLLIDE_T) < 0.2,
          f'{ev[0]["t"]:.2f}' if ev else '无')
    check('共同可见时长 ~12 s (两车从一开始就在视野内)', bool(ev) and ev[0]['lead'] > 11.0,
          f'{ev[0]["lead"]:.2f}' if ev else '无')


def test_defaults():
    print('\n[参数] 默认值 = 产出已报告结果时的那组')
    p = hc.Params()
    want = dict(gate_m=10.0, confirm=5, max_miss=8, sig_acc=1.5, sig_meas=0.7,
                min_speed_live=1.5, coll_hits=5, coll_speed=2.0, coll_sep_min=10.0,
                coll_dist=8.0, horizon=8.0, cooldown=3.0)
    bad = {k: (getattr(p, k), v) for k, v in want.items() if getattr(p, k) != v}
    check('全部一致', not bad, str(bad) if bad else '')


def test_viz():
    print('\n[可视化] 俯视图与标注图能画出来, 尺寸正确')
    here = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(here, 'halo_viz.py')):
        check('halo_viz.py 存在', False)
        return
    import halo_viz as hv
    s = run_scene(seconds=8.0)
    live = [t for t in s['core'].tracks if t.hits >= 5]
    rng = np.random.default_rng(10)
    rgb, _, pos = render(8.0, rng)
    im = hv.topdown(POSE, live, [], pos)
    check('俯视图 900 x 680', im.size == (900, 680), f'{im.size}')
    arr = hv.annotate(rgb, live, [], pos, POSE)
    check('标注图 = 相机尺寸, uint8', arr.shape == (hc.H, hc.W, 3) and arr.dtype == np.uint8,
          f'{arr.shape} {arr.dtype}')
    check('标注图与原图不同 (确实画了东西)', int(np.abs(arr.astype(int) - rgb.astype(int)).sum()) > 0)


def test_tracking_v212():
    print('\n[跟踪升级 v2.12/13] IMM 转弯模型 + 长滑行 + 复活 (防换 id) + 持续性闸门')
    rng = np.random.default_rng(3)

    def arc(t, C, R, th0, w):
        return C[0] + R * np.cos(th0 + w * t), C[1] + R * np.sin(th0 + w * t)

    # -- a car on a 40 m-radius curve: how far off is the 2.5 s-ahead forecast?
    def turn_pred(model):
        C, R, v = (0.0, 40.0), 40.0, 8.0
        w = -v / R
        core = hc.TrackerCore(hc.Params(motion_model=model))
        errs, om = [], []
        for k in range(int(14 * RATE)):
            t = k / RATE
            x, y = arc(t, C, R, -np.pi / 2, w)
            live, _, _ = core.step(t, [(x + rng.normal(0, .5), y + rng.normal(0, .5), None)])
            if t > 3 and live:
                z = live[0]
                px, py = ((z.pos + z.vel * 2.5) if model == 'cv'
                          else z.path(2.5, 0.25)[-1])
                gx, gy = arc(t + 2.5, C, R, -np.pi / 2, w)
                errs.append(np.hypot(px - gx, py - gy))
                om.append(z.omega_hat)
        return float(np.median(errs)), float(np.median(om))
    e_cv, _ = turn_pred('cv')
    e_imm, om = turn_pred('imm')
    check('弯道上 2.5 s 预测误差: IMM 不到 CV 的一半', e_imm < 0.5 * e_cv and e_imm < 4.0,
          f'cv {e_cv:.1f} m -> imm {e_imm:.1f} m')
    check('IMM 的转弯率估计收敛到真值 -0.2 rad/s 附近', abs(om - (-0.2)) < 0.08,
          f'{om:+.3f}')

    # -- straight road: the extra models must not cost accuracy
    def straight(model, noise=0.5):
        core = hc.TrackerCore(hc.Params(motion_model=model))
        errs, oms = [], []
        for k in range(int(10 * RATE)):
            t = k / RATE
            gx, gy = 5 + 8 * t, 3.0
            live, _, _ = core.step(t, [(gx + rng.normal(0, noise),
                                        gy + rng.normal(0, noise), None)])
            if t > 2 and live:
                errs.append(np.hypot(live[0].pos[0] - gx, live[0].pos[1] - gy))
                oms.append(live[0].omega_hat)
        return float(np.median(errs)), oms
    (s_cv, _), (s_imm, om_s) = straight('cv'), straight('imm')
    check('直线上 IMM 精度不掉 (≤ 1.4x CV)', s_imm < 1.4 * s_cv,
          f'cv {s_cv:.2f} m, imm {s_imm:.2f} m')
    # real-world jitter level; the residual (Kalman heading wandering slowly
    # enough to look significant) is what the warn_persist gate is for
    _, om_noisy = straight('imm', noise=1.5)
    frac = float(np.mean([o == 0.0 for o in om_noisy[8:]]))
    check('直行车在真实级噪声 (1.5 m) 下转弯率大多被压成 0 (≥ 75% 帧, 余下由 3 帧持续性闸门兜底)',
          frac >= 0.75, f'{100 * frac:.0f}% 帧为 0')

    # -- a 4 s detection dropout: same car must keep its id
    def gap_ids(**kw):
        core = hc.TrackerCore(hc.Params(**kw))
        a = b = None
        for k in range(int(14 * RATE)):
            t = k / RATE
            dets = ([] if 5.0 < t < 9.0 else
                    [(8 * t + rng.normal(0, .3), rng.normal(0, .3), None)])
            live, _, _ = core.step(t, dets)
            if live and t < 5.0:
                a = live[0].id
            if live and t > 9.5 and b is None:
                b = live[0].id
        return a, b
    a, b = gap_ids()
    check('断观测 4 秒后仍是同一个 id (滑行 3 s + 复活 4 s)', a is not None and a == b,
          f'{a} -> {b}')
    a2, b2 = gap_ids(motion_model='cv', miss_conf=8, reid_s=0.0)
    check('旧配置下确实换 id (对照)', a2 is not None and b2 is not None and a2 != b2,
          f'{a2} -> {b2}')

    # -- false-alarm scene: A turns away on an arc, CV's straight-line
    #    extrapolation keeps predicting a collision that never happens
    def curve_alarm(model):
        rg = np.random.default_rng(7)     # own seed: the comparison must be
        Rr, w = 35.0, -0.2                # on identical noise for both models
        C, th0 = (0.0, -35.0), np.pi / 2
        B0, vB = np.array([40.0, 4.0 * 5.7]), np.array([0.0, -4.0])
        core = hc.TrackerCore(hc.Params(motion_model=model))
        warns, dmin = 0, 1e9
        for k in range(int(10 * RATE)):
            t = k / RATE
            ax, ay = arc(t, C, Rr, th0, w)
            bx, by = B0 + vB * t
            dmin = min(dmin, float(np.hypot(ax - bx, ay - by)))
            _, wn, _ = core.step(t, [(ax + rg.normal(0, .4), ay + rg.normal(0, .4), None),
                                     (bx + rg.normal(0, .4), by + rg.normal(0, .4), None)])
            warns += len(wn)
        return warns, dmin
    # -- persistence gate vs detection dropouts: a real collision pair with
    #    one car's detection missing every 3rd frame must still warn almost
    #    as freely (a dropped frame is missing evidence, not counter-evidence)
    def collide_warns(drop):
        rg = np.random.default_rng(11)
        A, B = (40.0, -200.0, 0.0, 6.0), (100.0, -128.0, -5.0, 0.0)   # meet t=12
        core = hc.TrackerCore(hc.Params())
        warns, first = 0, None
        for k in range(int(11.5 * RATE)):
            t = k / RATE
            dets = []
            for n, (x0, y0, vx, vy) in enumerate((A, B)):
                if drop and n == 0 and k % 3 == 2:
                    continue
                dets.append((x0 + vx * t + rg.normal(0, .4),
                             y0 + vy * t + rg.normal(0, .4), None))
            _, wn, _ = core.step(t, dets)
            warns += len(wn)
            if wn and first is None:
                first = t
        return warns, first
    w_full, t_full = collide_warns(False)
    w_drop, t_drop = collide_warns(True)
    check('掉帧 1/3 的真碰撞: 警报流量保住 ≥ 60%', w_full > 20 and w_drop >= 0.6 * w_full,
          f'{w_full} -> {w_drop} 条')
    # (掉帧的车攒满 coll_hits 本来就慢 ~1 s, 那是确认机制不是闸门)
    check('掉帧不推迟首报超过 1.5 s', t_drop is not None and t_drop - t_full <= 1.5,
          f'{t_full:.1f} s -> {t_drop:.1f} s')

    w_cv, dmin = curve_alarm('cv')
    w_imm, _ = curve_alarm('imm')
    check('两车实际从未接近 (场景本身安全)', dmin > hc.Params().coll_dist, f'{dmin:.1f} m')
    check('CV 直线外推在这里狂报假警报 (对照)', w_cv >= 8, f'{w_cv} 条')
    check('IMM 看出转弯, 假警报至少砍四成', w_imm < 0.6 * w_cv,
          f'{w_cv} -> {w_imm} 条')


def test_static_layer():
    print('\n[静态层] 停着的东西留下, 在动的不进; 背景分好几种也不乱')
    rng = np.random.default_rng(4)
    h, w = 30, 40
    base = np.zeros((h, w))
    base[:, :20] = 0.25                  # "road" half
    base[:, 20:] = 0.02                  # "grass" half: a multi-modal background
    parked = [(5, 5), (20, 30), (12, 18)]
    pose = np.array(POSE, float)

    def run(scale=1.0, car_ref=0.6, mask_mover=True):
        st = hc.StaticLayer()
        for k in range(60):
            R = base + rng.normal(0, 0.01, (h, w))
            for r, c in parked:
                R[r, c] = 0.6
            mr, mc = 25, 10 + k // 20      # a SLOW mover (1 m/s: ~20 frames per patch); fast traffic never piles up enough to matter
            R[mr, mc] = 0.6
            mov = np.zeros((h, w), bool)
            if mask_mover:
                mov[mr - 1:mr + 2, max(mc - 1, 0):mc + 2] = True
            st.update(R * scale, mov)
        return st.instances(pose, floor=0.01 * scale,
                            car_ref=None if car_ref is None else car_ref * scale)

    def cells(found):
        return sorted((int(d['v'] * h / hc.H), int(d['u'] * w / hc.W)) for d in found)

    got = run()
    check('三辆停放车都找到, 没有别的', cells(got) == sorted(parked), str(cells(got)))
    check('整片马路 (0.25) 不算: 背景分两种时不会被当成车',
          all(d['patches'] <= 2 for d in got))
    check('分数整体缩 10 倍 (换个说法), 结果不变', cells(run(scale=0.1)) == sorted(parked))
    bad = run(mask_mover=False)
    check('不屏蔽时, 慢速移动的东西会混进静态层 (对照; 快车流本来就凑不够分)',
          any(r == 25 for r, _ in cells(bad)), str(cells(bad)))
    fb = run(car_ref=None)
    check('还没见过在动的车时 (无参照), 退回统计阈值也能找到停放车',
          set(parked) <= set(cells(fb)), str(cells(fb)))
    nt, nf = hc.match_points([(0, 0), (10, 0), (50, 50)], [(1, 0), (10, 1), (30, 30)], 5.0)
    check('一对一匹配: 3 个报出, 2 个对上', (nt, nf) == (2, 2), f'{nt}, {nf}')


def test_drop_bg():
    print('\n[诊断开关 drop_bg] 指定的背景词不参与 autobg (只用于对照实验)')
    import frontends as fe

    def words(drop):
        rng = np.random.default_rng(9)
        p = fe.Pipeline('hybrid', enc=MockSemEncoder(), params=hc.Params(predicate='none'),
                        drop_bg=drop)
        for k in range(80):
            rgb, _, _ = render(k / RATE, rng)
            p.process(k / RATE, rgb, None, np.array(POSE, float))
            if p.bg_words is not None:
                return p.bg_words
    base = words(())
    w = base[0]
    dropped = words((w,))
    check('默认不去掉任何词', bool(base), str(base))
    check(f'drop_bg=("{w}") 后它不在背景词里, 其余不变',
          w not in dropped and set(dropped) == set(base) - {w}, str(dropped))


def main():
    print(f'halo_core {hc.VERSION}')
    test_syntax_py310()
    test_geometry()
    test_calibration()
    test_closest_approach()
    test_kalman()
    test_merge()
    test_depth_detector()
    test_motion_detector()
    test_autobg()
    test_predicates()
    test_tracking_v212()
    test_static_layer()
    test_drop_bg()
    test_hybrid()
    test_static_vehicles()
    test_relevancy_formula()
    test_grid()
    test_auc()
    test_defaults()
    test_pipeline()
    test_scoring_edges()
    test_viz()
    print()
    if FAILS:
        print(f'失败 {len(FAILS)} 项:')
        for f in FAILS:
            print('   -', f)
    else:
        print('全部通过')
    sys.exit(len(FAILS))


if __name__ == '__main__':
    main()
