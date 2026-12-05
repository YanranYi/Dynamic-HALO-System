#!/usr/bin/env python3
"""
Tests for halo_encoder's plumbing, without a GPU or the real model.

A numpy-backed stand-in for the few torch calls halo_encoder makes, and a
stand-in SemGridMap whose "features" are each patch's mean colour (so a red
patch matches the "car" text feature).  This checks what can go wrong in the
glue: the HALO calls and their arguments, channel order, the resize, image
orientation (a car top-left must light up top-left), the 2 x 2 tiling, and the
text features coming from set_text_prompt() / _cached_prompt_embedding.

On the real machine, HaloEncoder.selftest() runs the real model once every
time track_live.py or analyze.py loads it.

Usage:  python3 test_encoder.py
"""
import contextlib
import os
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc   # noqa: E402

FAILS = []
PATCH = 16


def check(name, ok, detail=''):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------ stand-in torch
class T:
    def __init__(self, a):
        self.a = np.asarray(a)

    shape = property(lambda s: s.a.shape)
    ndim = property(lambda s: s.a.ndim)

    def float(self):
        return T(self.a.astype(np.float32))

    def permute(self, *d):
        return T(self.a.transpose(d))

    def unsqueeze(self, d):
        return T(np.expand_dims(self.a, d))

    def squeeze(self, d):
        return T(np.squeeze(self.a, d))

    def to(self, dev):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __truediv__(self, x):
        return T(self.a / x)


def interpolate(x, size, mode='nearest', align_corners=None):
    a = x.a
    n, c, h, w = a.shape
    H, W = size
    if mode == 'nearest':
        r = (np.arange(H) * h // H)
        q = (np.arange(W) * w // W)
        return T(a[:, :, r][:, :, :, q])
    from scipy import ndimage
    return T(ndimage.zoom(a, (1, 1, H / h, W / w), order=1))


def install_fake_torch():
    torch = types.ModuleType('torch')
    torch.from_numpy = lambda a: T(a)
    torch.no_grad = contextlib.nullcontext
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: None)
    torch.nn = types.SimpleNamespace(functional=types.SimpleNamespace(interpolate=interpolate))
    sys.modules['torch'] = torch


# ------------------------------------------------------- stand-in SemGridMap
TEXT = {'a car seen from above': (1.0, 0.1, 0.1), 'building rooftop': (0.8, 0.75, 0.6),
        'asphalt road': (0.4, 0.4, 0.4), 'green grass': (0.25, 0.55, 0.25)}
CALLS = []


class FakeEncoder:
    input_resolution = None

    def get_nearest_size(self, h, w):
        CALLS.append(('get_nearest_size', h, w))
        return (h // PATCH * PATCH, w // PATCH * PATCH)

    def encode_image_to_feat_map(self, x):
        a = x.a
        assert a.shape[:2] == (1, 3), a.shape
        assert tuple(a.shape[2:]) == tuple(self.input_resolution), (a.shape, self.input_resolution)
        assert a.max() <= 1.0 + 1e-6, 'image not scaled to [0, 1]'
        h, w = a.shape[2] // PATCH, a.shape[3] // PATCH
        f = a[0, :, :h * PATCH, :w * PATCH].reshape(3, h, PATCH, w, PATCH).mean(axis=(2, 4))
        f = f - 0.45                   # centre colours so cosine similarity separates them
        return T(f[None])

    def align_spatial_features_with_language(self, f):
        return f


class FakeSemGridMap:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = 'cpu'
        self.encoder = FakeEncoder()
        self._cached_prompt_embedding = None

    def set_text_prompt(self, prompts):
        CALLS.append(('set_text_prompt', tuple(prompts)))
        emb = [np.array(TEXT.get(p, (0.5, 0.5, 0.5))) - 0.45 for p in prompts]
        self._cached_prompt_embedding = np.array(emb, np.float32)


def install_fake_halo():
    for name in ('air_sem_gridmap', 'air_sem_gridmap.sem_gridmap'):
        sys.modules[name] = types.ModuleType(name)
    sys.modules['air_sem_gridmap.sem_gridmap'].SemGridMap = FakeSemGridMap


def scene():
    rgb = np.full((hc.H, hc.W, 3), 100, np.uint8)
    rgb[:, :80] = (70, 140, 60)
    rgb[32:64, 96:128] = (230, 40, 40)          # a "car" top-left
    rgb[400:448, 520:600] = (200, 180, 150)      # a "roof" bottom-right
    return rgb


def main():
    print(f'test_encoder {hc.VERSION}')
    install_fake_torch()
    install_fake_halo()
    cache_dir = tempfile.mkdtemp()
    os.environ['HALO_TEXT_CACHE'] = os.path.join(cache_dir, 'tc.npz')
    import halo_encoder as he
    with tempfile.TemporaryDirectory() as tmp:
        cfgp = os.path.join(tmp, 'config.yaml')
        with open(cfgp, 'w') as f:
            f.write('sem_gridmap:\n  num_positive_classes: 1\n  ema_alpha: 0.1\n')
        enc = he.HaloEncoder(cfgp)
    check('读 config (外层 sem_gridmap: 被剥掉)', enc.npos == 1 and enc.cfg.get('ema_alpha') == 0.1)
    lines = []
    shp = enc.selftest(log=lines.append)
    print('      ' + lines[0])
    check('自检通过, 特征图 30 x 40', tuple(shp[1:]) == (30, 40), str(shp))
    check('文本特征走 set_text_prompt()', ('set_text_prompt', tuple(he.PROMPT)) in CALLS)
    check('输入尺寸按 HALO 的 get_nearest_size', ('get_nearest_size', hc.H, hc.W) in CALLS)
    rgb = scene()
    R = enc.relevancy(rgb)
    rc, cc = np.unravel_index(np.argmax(R), R.shape)
    check('方向正确: 左上角的红车 -> 左上角那一格最高', (rc, cc) == (2, 6), f'最高在 ({rc}, {cc})')
    check('红车格 > 0.5, 马路 < 0.5', R[2, 6] > 0.5 and R[15, 20] < 0.5,
          f'车 {R[2, 6]:.2f}  路 {R[15, 20]:.2f}')
    check('楼顶不算车', R[26, 34] < 0.5, f'{R[26, 34]:.2f}')
    M = enc.relevancy_many(rgb, he.CANDIDATE_PROMPTS)
    check('relevancy_many: 每组提示词一张图', set(M) == set(he.CANDIDATE_PROMPTS) and
          all(m.shape == R.shape for m in M.values()))
    check('relevancy_many 的 "ours" = relevancy()', np.allclose(M['ours'], R))
    n_set = sum(1 for c in CALLS if c[0] == 'set_text_prompt')
    enc.relevancy_many(rgb, he.CANDIDATE_PROMPTS)
    check('文本特征有缓存, 不重复计算',
          sum(1 for c in CALLS if c[0] == 'set_text_prompt') == n_set)
    Rt = enc.relevancy_tiled(rgb)
    check('切块 2x2: 60 x 80, 每格只盖 1/4 地面', Rt.shape == (60, 80), str(Rt.shape))
    rt, ct = np.unravel_index(np.argmax(Rt), Rt.shape)
    check('切块后方向也正确 (左上角)', rt < 15 and ct < 20, f'最高在 ({rt}, {ct})')
    check('计时有记录', len(enc.ms) >= 3)
    n_before = sum(1 for c in CALLS if c[0] == 'set_text_prompt')
    enc2 = he.HaloEncoder.__new__(he.HaloEncoder)
    enc2.cfg, enc2._text = enc.cfg, {}
    enc2.torch, enc2.g = enc.torch, enc.g
    t2 = enc2.text(he.PROMPT)
    check('文本缓存落盘: 新实例直接读盘, 不再编码',
          sum(1 for c in CALLS if c[0] == 'set_text_prompt') == n_before and
          np.allclose(t2, enc.text(he.PROMPT)))
    import numpy as _np
    bad = {p: _np.zeros(7, _np.float32) for p in he.PROMPT}
    _np.savez_compressed(os.environ['HALO_TEXT_CACHE'], **bad)
    enc3 = he.HaloEncoder.__new__(he.HaloEncoder)
    enc3.cfg = dict(enc.cfg, feature_dim=3)
    enc3._text, enc3.torch, enc3.g = {}, enc.torch, enc.g
    t3 = enc3.text(he.PROMPT)
    check('维度不符的外来缓存被拒绝并重新编码', t3.shape[1] == 3)
    print()
    print('全部通过' if not FAILS else f'失败 {len(FAILS)} 项: ' + ', '.join(FAILS))
    sys.exit(len(FAILS))


if __name__ == '__main__':
    main()
