#!/usr/bin/env python3
"""
Tests for frontends.Pipeline: all four front-ends, end to end, on the
synthetic scene from test_core (two cars on a collision course at t = 12 s,
two driving in parallel, one alone, parked cars, buildings, shadows, and a
moving dark patch that is not a vehicle).

The camera-only front-ends are given depth=None, so the test also proves they
never read the depth image.

Usage:  python3 test_frontends.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc       # noqa: E402
import frontends as fe       # noqa: E402
import test_core as tc       # noqa: E402

FAILS = []


def check(name, ok, detail=''):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        FAILS.append(name)


def run(kind, seconds=20.0):
    rng = np.random.default_rng(9)
    enc = tc.MockSemEncoder()
    pipe = fe.Pipeline(kind, enc=enc if kind in ('hybrid', 'relevancy') else None)
    hist_t, hist_p, warns, recs, perr, verr, perr_sh = [], [], [], [], [], [], []
    sh = np.array(tc.SHADOW) / 2     # a car + its attached shadow: centroid moves by this
    clutter_live = 0
    first_t = None
    for k in range(int(seconds * tc.RATE)):
        t = k / tc.RATE
        rgb, depth, pos = tc.render(t, rng)
        hist_t.append(t)
        hist_p.append(pos)
        out = pipe.process(t, rgb, depth if pipe.use_depth else None, tc.POSE)
        if out is None:
            continue
        if first_t is None:
            first_t = t
        warns += out['warnings']
        live = out['live']
        # recall counts vehicles away from the image border (40 px), after the
        # 5-frame confirmation of the first frames: the relevancy front-end
        # masks a 24 px border on purpose and has no warm-up to hide behind
        if t >= first_t + 1.0:
            r = hc.detection_recall(live, pos, tc.POSE, margin=40)
            if r is not None:
                recs.append(r)
        cxy = np.array(tc.CLUTTER[:2]) + np.array(tc.CLUTTER[2:4]) * t
        for tr in live:
            dc = float(np.hypot(*(tr.pos - cxy)))
            dv = np.hypot(pos[:, 0] - tr.pos[0], pos[:, 1] - tr.pos[1])
            if dc < 5.0 and dv.min() > 10.0:
                clutter_live += 1
                continue
            i = int(np.argmin(dv))
            perr.append(float(dv[i]))
            perr_sh.append(float(np.hypot(*(tr.pos - pos[i] - sh))))
            verr.append(float(np.hypot(*(np.array(tc.MOVING[i][2:]) - tr.vel))))
    gt = hc.GTHistory(hist_t, hist_p)
    return dict(pipe=pipe, gt=gt, warns=warns, recs=recs, perr=perr, verr=verr, perr_sh=perr_sh,
                clutter=clutter_live)


def shadow_checks(name, s, pe):
    """Camera-only blobs are car + attached shadow, so the track sits on the
    centroid of both: shifted by half the shadow offset, (1.5, 0.5) m here.
    The check is that this explains the whole error -- nothing else is wrong.
    The shift is the same for every car, so distances BETWEEN cars, and so
    the collision prediction, are unaffected (checked by collision_checks)."""
    pr = float(np.hypot(*tc.SHADOW) / 2)
    ps = float(np.median(s['perr_sh']))
    check(f'{name}: 位置误差 = 影子造成的偏移 {pr:.2f} m, 扣掉后 < 0.5 m', ps < 0.5,
          f'误差 {pe:.2f} m, 扣掉影子偏移后 {ps:.2f} m')


def collision_checks(name, s, prec_req=1.0):
    ab = [w for w in s['warns'] if w[0] < tc.COLLIDE_T]
    check(f'{name}: A/B 相撞前有预警, 提前 > 2 s',
          bool(ab) and tc.COLLIDE_T - min(w[0] for w in ab) > 2.0,
          f'提前 {tc.COLLIDE_T - min(w[0] for w in ab):.2f} s' if ab else '无预警')
    sc = hc.score_warnings(s['warns'], s['gt'], tc.POSE, dthr=5.0)
    check(f'{name}: 碰撞预警精确率 >= {100 * prec_req:.0f}%, 召回 100%',
          sc['precision'] >= prec_req and sc['recall'] == 1.0,
          f'{100 * sc["precision"]:.0f}% / {100 * sc["recall"]:.0f}%  '
          f'(预警 {sc["n_warn"]}, 误报 {sc["fp"]}, 未匹配 {sc["unmapped"]})')
    return sc


def test_real_features():
    print('\n[真实特征回归] 打包的真实录制样本上, 自校准阈值必须工作')
    Z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'real_feats.npz'))
    names = [str(x) for x in Z['text_names']]
    T = {n: Z['text_vecs'][i].astype(np.float32) for i, n in enumerate(names)}
    vv = np.stack([T[w] for w in hc.VOCAB_BANK])
    ab = hc.AutoBG(np.asarray(vv, np.float64)).fit(Z['fit'].astype(np.float32))
    qv = np.asarray(T['car'], np.float64)
    words = ab.words_for(qv)
    check('真实地图选出了背景词', 3 <= len(words) <= 12,
          str([hc.VOCAB_BANK[j] for j in words]))
    pos = np.stack([T[w] for w in fe.query_ensemble('car')])
    tmat = np.vstack([np.asarray(pos, np.float64), ab.vv[words]])

    def prob(V, tm, npos):
        feat = V.reshape(-1, V.shape[-1]).T[:, :, None]
        return np.asarray(hc.relevancy_from_features(feat, tm, npos)).ravel()
    pf = prob(Z['fit'].astype(np.float32), tmat, len(pos))
    med = float(np.median(pf))
    mad = float(np.median(np.abs(pf - med)))
    thr = float(np.clip(med + fe.THRESH_MAD * 1.4826 * mad,
                        fe.THRESH_FLOOR, fe.THRESH_CAP))
    pm = prob(Z['mov3'].astype(np.float32), tmat, len(pos)).reshape(-1, 9).max(1)
    pr = prob(Z['road'].astype(np.float32), tmat, len(pos))
    check('自校准阈值落在合理区间', 0.01 <= thr <= 0.3, f'{thr:.4f}')
    check('真实车辆通过率 >= 93%', (pm >= thr).mean() >= 0.93,
          f'TPR {100 * (pm >= thr).mean():.1f}%')
    check('真实路面误过率 <= 8%', (pr >= thr).mean() <= 0.08,
          f'FPR {100 * (pr >= thr).mean():.1f}%')
    bare = np.vstack([np.asarray(T['car'], np.float64)[None], ab.vv[words]])
    pm_b = prob(Z['mov3'].astype(np.float32), bare, 1).reshape(-1, 9).max(1)
    check('写死 0.5 在裸词查询下会把车几乎全拒 (v2.6 现场事故的回归测试)',
          (pm_b >= 0.5).mean() < 0.05, f'{100 * (pm_b >= 0.5).mean():.1f}% 通过 0.5')


def main():
    print(f'frontends {hc.VERSION}')
    test_real_features()
    print('\n[参数检查]')
    for bad in (lambda: fe.Pipeline('nope'), lambda: fe.Pipeline('hybrid'),
                lambda: fe.Pipeline('depth', use_depth=False)):
        try:
            bad()
            check('非法参数被拒绝', False)
        except ValueError as ex:
            check('非法参数被拒绝', True, str(ex))
    check('相机前端默认不用深度', not fe.Pipeline('color').use_depth)

    R = {}
    for kind in fe.KINDS:
        print(f'\n[{kind}]')
        s = run(kind)
        R[kind] = s
        rec = np.mean(s['recs']) if s['recs'] else 0.0
        pe = np.median(s['perr']) if s['perr'] else np.inf
        ve = np.median(s['verr']) if s['verr'] else np.inf
        print(f'         召回 {100 * rec:.1f}%   位置误差 {pe:.2f} m   速度误差 {ve:.2f} m/s'
              f'   暗斑被当成车 {s["clutter"]} 帧   候选 {s["pipe"].n_cand} -> 保留 {s["pipe"].n_kept}')
        if kind == 'depth':
            check('depth: 召回 > 95%', rec > 0.95, f'{100 * rec:.1f}%')
            check('depth: 位置误差 < 0.3 m', pe < 0.3, f'{pe:.2f} m')
            check('depth: 暗斑没有被当成车', s['clutter'] == 0)
            collision_checks('depth', s)
        elif kind == 'color':
            check('color: 召回 > 90% (只用相机)', rec > 0.90, f'{100 * rec:.1f}%')
            shadow_checks('color', s, pe)
            check('color: 暗斑被当成了一个移动物体 (它的已知弱点)', s['clutter'] > 0,
                  f'{s["clutter"]} 帧')
        elif kind == 'hybrid':
            check('hybrid: 召回 > 90% (只用相机)', rec > 0.90, f'{100 * rec:.1f}%')
            shadow_checks('hybrid', s, pe)
            check('hybrid: 速度误差 < 0.5 m/s', ve < 0.5, f'{ve:.2f} m/s')
            check('hybrid: 暗斑被 relevancy 剔除', s['clutter'] == 0, f'{s["clutter"]} 帧')
            check('hybrid: 每条 track 带"是车"的得分', all(
                tr.cls_score is not None and tr.cls_score >= s['pipe'].cls_thresh
                for tr in s['pipe'].core.tracks if tr.hits >= 5))
            check('hybrid: 阈值来自预热自校准', s['pipe'].auto_thresh is not None and
                  s['pipe'].cls_thresh == s['pipe'].auto_thresh,
                  f'{s["pipe"].auto_thresh:.3f}')
            collision_checks('hybrid', s)
        else:
            check('relevancy: 召回 > 80%', rec > 0.80, f'{100 * rec:.1f}%')
            check('relevancy: 位置误差 < 3 m (4.62 m 一格)', pe < 3.0, f'{pe:.2f} m')
            check('relevancy: 停放车辆不会变成 track (速度门限)', all(
                min(np.hypot(tr.pos[0] - x, tr.pos[1] - y) for x, y in tc.PARKED) > 5
                for tr in s['pipe'].core.tracks
                if tr.hits >= 5 and tr.speed >= s['pipe'].core.p.min_speed_live))
    print()
    print('全部通过' if not FAILS else f'失败 {len(FAILS)} 项: ' + ', '.join(FAILS))
    sys.exit(len(FAILS))


if __name__ == '__main__':
    main()
