#!/usr/bin/env python3
"""
Tests for prompt_free.py on a feature space whose geometry is known.

The mock encoder builds SigLIP-like features by hand: every patch carries a
big shared "aerial context" component plus a small class component (car /
road / grass / building) plus noise, and text embeddings carry the same
context.  The context squeezes raw cosine together -- which is exactly the
reason HALO's code needs background words -- so the test can check that:

  * the handcrafted-background softmax separates well (the reference),
  * our map-residual scoring separates at least as well WITHOUT any
    background words, by projecting out the context it learned from the
    scene itself,
  * thresholds fitted on the first half of the recording still work on the
    second half for the calibrated variants,
  * --cars-like matching reuses parked labels from a previous run.

Usage:  python3 test_prompt_free.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc       # noqa: E402
import analyze as an         # noqa: E402
import prompt_free as pf     # noqa: E402
import test_analyze as ta    # noqa: E402

FAILS = []
D = 48
U0, UCAR, UROAD, UGRASS, UBLD, UGEN = (np.eye(D)[i] for i in range(6))
ROAD_W = {'road', 'asphalt', 'pavement', 'lane', 'crosswalk', 'intersection',
          'sidewalk', 'path', 'markings'}
GRASS_W = {'grass', 'field', 'garden', 'playground', 'bushes', 'tree', 'dirt'}
BLD_W = {'building', 'rooftop', 'roof', 'chimney', 'wall', 'stadium', 'fence',
         'container', 'conditioning', 'solar', 'panel'}
CAR_W = {'car', 'vehicle', 'truck'}


def check(name, ok, detail=''):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        FAILS.append(name)


class MockEncoder:
    """Patch class comes from pixel colours; features share a strong context
    direction whose magnitude varies patch to patch (that variation is what
    the map statistics can learn and remove)."""

    def __init__(self):
        self.rng = np.random.default_rng(7)

    def _f(self, ctx, cls_dir, extra=0.0, extra_dir=None, noise=0.15):
        v = ctx * U0 + cls_dir + noise * self.rng.standard_normal(D)
        if extra_dir is not None:
            v = v + extra * extra_dir
        return v

    def features(self, rgb):
        veh, bld, grs = ta.pixel_classes(rgb)
        h, w = hc.H // 16, hc.W // 16
        out = np.empty((D, h, w), np.float32)
        ctx = 3.0 + 0.8 * self.rng.standard_normal((h, w))
        for i in range(h):
            for j in range(w):
                sl = (slice(16 * i, 16 * i + 16), slice(16 * j, 16 * j + 16))
                if veh[sl].any():
                    v = self._f(ctx[i, j], UCAR, 0.8, UROAD)
                elif bld[sl].mean() > 0.3:
                    v = self._f(ctx[i, j], UBLD)
                elif grs[sl].mean() > 0.3:
                    v = self._f(ctx[i, j], UGRASS)
                else:
                    v = self._f(ctx[i, j], UROAD)
                out[:, i, j] = v
        return out

    def text(self, prompts):
        T = []
        for p in prompts:
            words = set(p.lower().replace(',', ' ').split())
            if words & CAR_W:
                d, extra = UCAR, 0.5 * UROAD      # text knows cars sit on roads
            elif words & ROAD_W:
                d, extra = UROAD, 0.0 * UROAD
            elif words & GRASS_W:
                d, extra = UGRASS, 0.0 * UROAD
            elif words & BLD_W:
                d, extra = UBLD, 0.0 * UROAD
            else:
                d, extra = UGEN, 0.0 * UROAD
            r = np.random.default_rng(abs(hash(p)) % 2 ** 31)
            T.append(3.0 * U0 + d + extra + 0.05 * r.standard_normal(D))
        return np.array(T, np.float32)


def main():
    print(f'test_prompt_free {hc.VERSION}')
    print('构造合成 capture (120 s) ...')
    cap = ta.build_capture(seconds=120.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'c.npz')
        np.savez_compressed(path, version=np.array(hc.VERSION), **cap)
        loaded = an.load(path)

        print('\n[--cars-like 坐标匹配]')
        likefile = os.path.join(tmp, 'prev.json')
        with open(likefile, 'w') as f:
            json.dump({'parked_xy': [[x + 0.3, y - 0.2] for x, y in ta.PARKED]}, f)
        st = an.find_parked(loaded, tmp, like=an.load_like(likefile))
        check('全部停放车辆按坐标对上', st['confirmed'] and
              st['like_info'] == (len(ta.PARKED), len(ta.PARKED), 0),
              f'{st["like_info"]}')
        only3 = an.find_parked(loaded, tmp, like=[list(ta.PARKED[0]), [999.0, 999.0]])
        check('没找到的旧车会被报告', only3['like_info'][2] == 1, f'{only3["like_info"]}')
        try:
            an.load_like(os.path.join(tmp, 'nothing.json'))
            check('缺文件时报错', False)
        except (SystemExit, OSError):
            check('缺文件时报错', True)

        print('\n[打分对比]  (核对已知几何: 残差法应当不用背景词也分得开)')
        lines = []
        R = pf.run(loaded, MockEncoder(), tmp, like=an.load_like(likefile),
                   log=lines.append)
        print('\n'.join('      ' + x for x in lines))
        t = R['table']
        check('八种打分都有结果', set(t) == set(pf.VARIANTS) and
              all(np.isfinite(t[k]['auc_moving']) for k in t))
        check('参照 (手写背景词) 行驶车辆 AUC > 0.9', t['handbg']['auc_moving'] > 0.9,
              f'{t["handbg"]["auc_moving"]:.3f}')
        check('白化法不用背景词, AUC 不低于参照 - 0.02',
              t['white']['auc_moving'] >= t['handbg']['auc_moving'] - 0.02,
              f'{t["white"]["auc_moving"]:.3f} vs {t["handbg"]["auc_moving"]:.3f}')
        check('白化法优于裸余弦', t['white']['auc_moving'] >= t['raw']['auc_moving'],
              f'{t["white"]["auc_moving"]:.3f} vs {t["raw"]["auc_moving"]:.3f}')
        check('白化法: 停放车辆也分得开 (AUC > 0.9)', t['white']['auc_parked'] > 0.9,
              f'{t["white"]["auc_parked"]:.3f}')
        check('白化法: 前半段的阈值在后半段仍可用 (TPR > 0.8, FPR < 0.2)',
              t['white']['tpr2'] > 0.8 and t['white']['fpr2'] < 0.2,
              f'TPR {t["white"]["tpr2"]:.2f} FPR {t["white"]["fpr2"]:.2f}')
        check('软压制(白化)不逊于硬投影', t['white']['auc_moving'] >= t['mapres']['auc_moving'],
              f'{t["white"]["auc_moving"]:.3f} vs 硬投影 {t["mapres"]["auc_moving"]:.3f}')
        check('大簇原型法 AUC > 0.85', t['proto']['auc_moving'] > 0.85,
              f'{t["proto"]["auc_moving"]:.3f}')
        check('autobg (地图自选背景词) 不逊于参照 - 0.02',
              t['autobg']['auc_moving'] >= t['handbg']['auc_moving'] - 0.02,
              f'{t["autobg"]["auc_moving"]:.3f} vs {t["handbg"]["auc_moving"]:.3f}')
        check('autobg: 停放车辆 AUC > 0.9', t['autobg']['auc_parked'] > 0.9,
              f'{t["autobg"]["auc_parked"]:.3f}')
        check('autobg 选出的词被打印', any('autobg' in x and '背景词' in x for x in lines))
        check('通用词表没有被误删光 (同义词过滤用中心化相似度)',
              t['vocab']['auc_moving'] > 0.9, f'{t["vocab"]["auc_moving"]:.3f}')
        check('换措辞的 F1 损失有计算且有限',
              all(np.isfinite(t[k]['wording_f1_gap']) for k in t))
        for fn in ('variants.png', 'prompt_free.json'):
            check(f'输出 {fn}', os.path.exists(os.path.join(tmp, fn)))

        print('\n[特征导出 --dump]')
        dp = os.path.join(tmp, 'dump.npz')
        pf.run(loaded, MockEncoder(), tmp, like=an.load_like(likefile), dump=dp,
               log=lambda *a: None)
        z = np.load(dp, allow_pickle=False)
        check('导出文件包含全部字段', all(k in z for k in
              ('mov3', 'par3', 'rd1', 'fit', 'text_names', 'text_vecs')))
        check('车样本是 3x3 邻域, fp16', z['mov3'].shape[1:] == (9, D) and
              z['mov3'].dtype == np.float16, str(z['mov3'].shape))
        check('路面样本只有中心格', z['rd1'].ndim == 2 and z['rd1'].shape[1] == D)
        check('查询词在词表里', pf.QUERY in list(z['text_names']) and
              len(z['text_names']) == len(z['text_vecs']))
        check('背景抽样来自前半段', len(z['fit']) <= 5000)

        print('\n[拒绝脏标注]')
        try:
            pf.run(loaded, MockEncoder(), tmp, log=lambda *a: None)
            check('没有标注时拒绝评测', False)
        except SystemExit as ex:
            check('没有标注时拒绝评测', True, str(ex)[:40])
    print()
    print('全部通过' if not FAILS else f'失败 {len(FAILS)} 项: ' + ', '.join(FAILS))
    sys.exit(len(FAILS))


if __name__ == '__main__':
    main()
