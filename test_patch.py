#!/usr/bin/env python3
"""
Tests for apply_mask_patch.py, on a fixture tree whose aggregate_to_grid is
the REAL upstream HALO implementation (KumarRobotics/HALO, verbatim maths:
unique -> index_add mean -> EMA where prev_counts > 0, direct assign where
prev_counts == 0).  So besides checking the text surgery (anchors, syntax,
idempotence, byte-identical revert), this file EXECUTES the patched code
with real torch and checks the behaviour the patch promises:

  - points in masked cells never reach the EMA;
  - departure carving: when the circle moves off a cell, its count resets
    and the same frame's road feature rewrites it exactly (no tau ~ 6 s
    dilution);
  - an empty mask message still carves (circle vanished = mover gone);
  - unmasked (parked) objects accumulate exactly as before;
  - with the mask never fed, patched output is bit-identical to unpatched.

Usage:  python3 test_patch.py
"""
import ast
import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import halo_core as hc   # noqa: E402

FAILS = []


def check(name, ok, detail=''):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        FAILS.append(name)


GRID_SRC = '''import torch


class SemGridMap:
    def __init__(self, config):
        self.feature_dim = config.get('feature_dim', 4)
        self.grid_resolution = config.get('resolution', 1.0)
        self.device = 'cpu'
        H = W = int(config.get('n', 40))
        self.grid_origin = torch.tensor([0.0, 0.0])
        self.grid_features = torch.zeros((H, W, self.feature_dim), dtype=torch.float32)
        self.grid_counts = torch.zeros((H, W), dtype=torch.long)
        self.x_coords = self.grid_origin[0] + (torch.arange(H) + 0.5) * self.grid_resolution
        self.y_coords = self.grid_origin[1] + (torch.arange(W) + 0.5) * self.grid_resolution

    def set_text_prompt(self, text_prompt: 'list[str]'):
        self._cached_prompt_embedding = None

    def pos_to_index(self, pos):
        return torch.floor((pos - self.grid_origin) / self.grid_resolution).long()

    def is_in_map(self, index):
        H, W = self.grid_counts.shape
        return ((index[:, 0] >= 0) & (index[:, 0] < H) &
                (index[:, 1] >= 0) & (index[:, 1] < W))

    def aggregate_to_grid(self, pts_world, feat_map, ema_alpha=0.1):
        """Aggregate point features into grid cells using mean and EMA."""
        xy = pts_world[:, :2]

        # Reshape feature map to match point cloud
        C, H, W = feat_map.shape
        feats = feat_map.permute(1, 2, 0).reshape(H * W, C)  # [H*W, C]

        indices = self.pos_to_index(xy)

        in_bounds_mask = self.is_in_map(indices)
        valid_indices = indices[in_bounds_mask]
        valid_feats = feats[in_bounds_mask]

        if valid_indices.size(0) == 0:
            return

        keys, inverse, counts = torch.unique(valid_indices, dim=0,
                                             return_inverse=True, return_counts=True)

        feat_sums = torch.zeros((keys.shape[0], self.feature_dim), device=valid_feats.device)
        feat_sums = feat_sums.index_add(0, inverse, valid_feats)
        feat_means = feat_sums / counts.unsqueeze(1)
        i, j = keys[:, 0], keys[:, 1]

        prev_counts = self.grid_counts[i, j]
        ema_mask = prev_counts > 0

        if ema_mask.any():
            self.grid_features[i[ema_mask], j[ema_mask]] = (
                ema_alpha * feat_means[ema_mask] + (1 - ema_alpha) * self.grid_features[i[ema_mask], j[ema_mask]]
            )
        if (~ema_mask).any():
            self.grid_features[i[~ema_mask], j[~ema_mask]] = feat_means[~ema_mask]

        self.grid_counts[i, j] += counts
        return keys
'''

NODE_SRC = '''import os
from std_msgs.msg import Header, Bool


class SemGridMapNode:
    def __init__(self, config):
        self.gridmap = SemGridMap(config)
        self.cv_bridge = None
'''

CFG_SRC = 'feature_dim: 1152\nema_alpha: 0.1\n'


def build_tree(root):
    src = os.path.join(root, 'src/HALO/air_sem_gridmap')
    inst = os.path.join(root, 'install/air_sem_gridmap/lib/python3.10/site-packages')
    for base in (os.path.join(src, 'air_sem_gridmap'),
                 os.path.join(inst, 'air_sem_gridmap')):
        os.makedirs(os.path.join(base, 'node'), exist_ok=True)
        open(os.path.join(base, 'sem_gridmap.py'), 'w').write(GRID_SRC)
        open(os.path.join(base, 'node', 'sem_gridmap_node.py'), 'w').write(NODE_SRC)
    os.makedirs(os.path.join(src, 'config'), exist_ok=True)
    open(os.path.join(src, 'config', 'config.yaml'), 'w').write(CFG_SRC)
    share = os.path.join(root, 'install/air_sem_gridmap/share/air_sem_gridmap')
    os.makedirs(share, exist_ok=True)
    open(os.path.join(share, 'config.yaml'), 'w').write(CFG_SRC)
    return src, inst, share


def run_patch(root, *args):
    return subprocess.run([sys.executable, '-I', os.path.join(HERE, 'apply_mask_patch.py'),
                           '--root', root] + list(args),
                          capture_output=True, text=True)


def load_grid_class(path, name):
    loader = importlib.machinery.SourceFileLoader(name, path)   # works for .bak too
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod.SemGridMap


# ------------------------------------------------- behaviour, with real torch
ROAD = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
CAR = np.array([0.0, 1.0, 0.0, 0.0], np.float32)


def frame(cells):
    """cells: list of ((ix, iy), feat).  One point per cell, at its centre."""
    import torch
    pts = torch.tensor([[ix + 0.5, iy + 0.5, 0.0] for (ix, iy), _ in cells])
    fm = torch.tensor(np.stack([f for _, f in cells]).T[:, None, :])   # C,1,N
    return pts, fm


def rows(*circles, t=1000.0):
    """circles: (x, y, r) -> mask rows [x, y, vx, vy, r, t_wall] at t=now."""
    import time
    out = np.array([[x, y, 0.0, 0.0, r, time.time()] for x, y, r in circles],
                   np.float32).reshape(-1, 6)
    return out


def behaviour_checks(Patched, Plain):
    import torch
    alpha = 0.1

    # with the mask never fed, patched output is bit-identical to unpatched
    torch.manual_seed(0)
    scen = [frame([((5, 5), ROAD), ((5, 6), ROAD), ((9, 9), CAR)]) for _ in range(4)]
    g1, g2 = Patched({}), Plain({})
    for pts, fm in scen:
        g1.aggregate_to_grid(pts, fm, alpha)
        g2.aggregate_to_grid(pts, fm, alpha)
    check('不喂 mask 时行为与原版逐位一致',
          torch.equal(g1.grid_features, g2.grid_features) and
          torch.equal(g1.grid_counts, g2.grid_counts))

    g = Patched({})
    # t0: the whole street is road, seen 3 times (counts > 0 everywhere)
    street = [((x, 10), ROAD) for x in range(4, 16)] + [((20, 20), ROAD)]
    for _ in range(3):
        g.aggregate_to_grid(*frame(street), alpha)
    base = g.grid_features.clone()

    # a car sits at (8, 10), masked by a circle; a parked car at (20, 20)
    g.set_moving_mask(rows((8.5, 10.5, 1.4)))
    obs = [((x, 10), ROAD) for x in (4, 5, 6, 12, 13)] + \
          [((8, 10), CAR), ((20, 20), CAR)]
    g.aggregate_to_grid(*frame(obs), alpha)
    check('屏蔽圈内的格子一笔都不被写入',
          torch.equal(g.grid_features[8, 10], base[8, 10]) and
          int(g.grid_counts[8, 10]) == 3)
    check('圈外的格子照常 EMA', torch.allclose(
        g.grid_features[4, 10],
        alpha * torch.tensor(ROAD) + (1 - alpha) * base[4, 10]))
    check('没被屏蔽的 (停放) 车照常累积 (本补丁不动它)',
          float(g.grid_features[20, 20, 1]) > 0.05)

    # the car moves on: circle now at (12, 10); old cell (8, 10) is freed.
    # DEFAULT (enable_carving absent/false): the freed cell goes through the
    # ordinary EMA -- counts accumulate, no reset.
    g.set_moving_mask(rows((12.5, 10.5, 1.4)))
    obs = [((8, 10), ROAD), ((4, 10), ROAD), ((12, 10), CAR)]
    g.aggregate_to_grid(*frame(obs), alpha)
    check('默认不雕刻: 离场格走正常 EMA, 计数累加',
          int(g.grid_counts[8, 10]) == 4 and
          torch.allclose(g.grid_features[8, 10], torch.tensor(ROAD)))
    check('新位置被圈住, 仍然不进地图',
          torch.equal(g.grid_features[12, 10], base[12, 10]))

    # same story with the carving switch ON (config enable_carving: true):
    # the freed cell's count resets, so the SAME call's road observation is
    # assigned EXACTLY (new-cell path), not blended at alpha = 0.1
    g2 = Patched({})
    for _ in range(3):
        g2.aggregate_to_grid(*frame(street), alpha)
    g2._mm_carve = True
    g2.set_moving_mask(rows((8.5, 10.5, 1.4)))
    g2.aggregate_to_grid(*frame([((4, 10), ROAD), ((8, 10), CAR)]), alpha)
    g2.set_moving_mask(rows((12.5, 10.5, 1.4)))
    g2.aggregate_to_grid(*frame(obs), alpha)
    check('开雕刻时: 车走后格子被当帧观测直接重写 (计数清零重来)',
          torch.equal(g2.grid_features[8, 10], torch.tensor(ROAD)) and
          int(g2.grid_counts[8, 10]) == 1)

    # the mover disappears entirely (empty mask message): its last cell is
    # carved too, then relearned fresh on the next observation
    g2.set_moving_mask(np.zeros((0, 6), np.float32))
    g2.aggregate_to_grid(*frame([((12, 10), ROAD)]), alpha)
    check('空 mask 消息也触发雕刻 (圆消失 = 目标离场)',
          torch.equal(g2.grid_features[12, 10], torch.tensor(ROAD)) and
          int(g2.grid_counts[12, 10]) == 1)

    # numpy mirror stays in lockstep with the torch rasterizer
    xr = np.arange(30) + 0.5
    rr = rows((8.5, 10.5, 1.4), (20.0, 20.0, 3.0))
    mir = hc.mask_cells(xr, xr, rr, now=rr[0, 5])
    gg = Patched(dict(n=30))
    gg.set_moving_mask(rr)
    gg.aggregate_to_grid(*frame([((0, 0), ROAD)]), alpha)
    check('halo_core.mask_cells 与补丁里的 torch 栅格化一致',
          np.array_equal(mir, gg._mm_prev.numpy()))
    prev = np.zeros((4, 4), bool)
    prev[1, 1] = prev[2, 2] = True
    cur = np.zeros((4, 4), bool)
    cur[2, 2] = True
    cnt = np.full((4, 4), 7)
    freed = hc.carve_freed(prev, cur, cnt)
    check('carve_freed 镜像: 只清离场格', cnt[1, 1] == 0 and cnt[2, 2] == 7 and
          freed.sum() == 1)


def main():
    print(f'test_patch {hc.VERSION}')
    with tempfile.TemporaryDirectory() as root:
        src, inst, share = build_tree(root)
        files = [os.path.join(src, 'air_sem_gridmap/sem_gridmap.py'),
                 os.path.join(src, 'air_sem_gridmap/node/sem_gridmap_node.py'),
                 os.path.join(inst, 'air_sem_gridmap/sem_gridmap.py'),
                 os.path.join(inst, 'air_sem_gridmap/node/sem_gridmap_node.py'),
                 os.path.join(src, 'config/config.yaml'),
                 os.path.join(share, 'config.yaml')]
        before = {p: open(p).read() for p in files}

        r = run_patch(root)
        check('补丁脚本运行成功', r.returncode == 0, r.stderr.strip()[:60])
        check('6 个文件全部修改', '6 个文件已修改' in r.stdout, r.stdout.splitlines()[-4:])
        ok_syntax = ok_mark = True
        for p in files[:4]:
            s = open(p).read()
            try:
                ast.parse(s)
            except SyntaxError:
                ok_syntax = False
            ok_mark &= 'halo_v2 moving-object mask' in s
        check('补丁后的 Python 全部可解析', ok_syntax)
        check('src 和 install 两份拷贝都带上了补丁', ok_mark)
        check('两份 config 都加了开关 (屏蔽开, 雕刻默认关)', all(
            'enable_moving_mask: true' in open(p).read() and
            'enable_carving: false' in open(p).read() for p in files[4:]))
        g = open(files[0]).read()
        check('聚合过滤插在 valid_feats 之后、unique 之前',
              g.find('valid_feats = feats[in_bounds_mask]') < g.find('_cur')
              < g.find('torch.unique'))
        check('屏蔽在格子层做, 不再复制每个点的特征 (省 ~1.2 GB 显存)',
              'valid_feats[~' not in g and
              g.find('i, j = keys[:, 0], keys[:, 1]') < g.find('_ok = ~_mc[i, j]')
              < g.find('prev_counts = self.grid_counts[i, j]'))
        check('set_moving_mask 方法已加入', 'def set_moving_mask' in g and
              g.find('def set_moving_mask') < g.find('def set_text_prompt'))
        check('.bak 备份齐全', all(os.path.exists(p + '.bak') for p in files))

        r2 = run_patch(root)
        after_once = {p: open(p).read() for p in files}
        check('重复执行是幂等的 (0 个文件修改)', r2.returncode == 0 and
              '0 个文件已修改' in r2.stdout and
              all(open(p).read() == after_once[p] for p in files))

        print('\n[行为] 真 torch 执行打过补丁的聚合代码')
        Patched = load_grid_class(files[0], 'patched_grid')
        Plain = load_grid_class(files[0] + '.bak', 'plain_grid')
        behaviour_checks(Patched, Plain)

        r3 = run_patch(root, '--revert')
        check('--revert 逐字节还原', r3.returncode == 0 and
              all(open(p).read() == before[p] for p in files))

        # anchors moved -> refuse loudly, change nothing
        bad = files[0]
        open(bad, 'w').write(before[bad].replace('valid_feats = feats[in_bounds_mask]',
                                                 'valid_feats = feats[mask]'))
        r4 = run_patch(root)
        check('锚点对不上时拒绝下刀并报错', r4.returncode != 0 and '锚点' in (r4.stdout + r4.stderr))

        # a tree still carrying the v2.9 patch -> tell the user to revert first
        open(bad, 'w').write(before[bad])
        r5 = run_patch(root)
        s = open(bad).read().replace('_mm_cur', '_mm_old')
        open(bad, 'w').write(s)
        r6 = run_patch(root)
        check('检测到旧版补丁时要求先 --revert', r5.returncode == 0 and
              r6.returncode != 0 and '--revert' in (r6.stdout + r6.stderr))

    print()
    print('全部通过' if not FAILS else f'失败 {len(FAILS)} 项: ' + ', '.join(FAILS))
    sys.exit(len(FAILS))


if __name__ == '__main__':
    main()
