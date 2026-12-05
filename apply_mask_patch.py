#!/usr/bin/env python3
"""
apply_mask_patch -- teach HALO's mapper to skip cells occupied by movers.

What it changes (both the src tree AND the installed copies, with .bak
backups next to every file it touches):

  sem_gridmap.py        + set_moving_mask() method
                        + in aggregate_to_grid():
                          (a) drop points in cells inside any mask circle, so
                              the EMA simply never sees a moving object;
                          (b) departure carving (config enable_carving,
                              DEFAULT OFF): when a circle moves off a cell,
                              reset its observation count so the next frame
                              rewrites it fresh.  Measured on the real sim:
                              the first fresh frame behind a car carries the
                              car's feature halo ("ring"), and full-weight
                              reassignment imprints it -- the EMA's slowness
                              was quietly filtering that spill.  Kept as an
                              experiment switch; leave it off.
  sem_gridmap_node.py   + subscribe /moving_mask (only when the config says
                          enable_moving_mask: true)
  config.yaml (x2)      + enable_moving_mask: true

With enable_moving_mask: false (or the mask node not running) behaviour is
bit-for-bit identical to unpatched HALO.  mask_node.py (ours) must be running
for the mask to flow.

Usage:
  python3 apply_mask_patch.py            # patch
  python3 apply_mask_patch.py --revert   # restore every .bak
  python3 apply_mask_patch.py --root X   # operate on another tree (tests)

After patching, restart the mapper so the new code loads:
  pkill -f sem_gridmap_node ; ros2 launch air_sem_gridmap sem_gridmap.launch.py
"""
import argparse
import glob
import os
import shutil
import sys

SRC = 'src/HALO/air_sem_gridmap'
GRID_REL = 'air_sem_gridmap/sem_gridmap.py'
NODE_REL = 'air_sem_gridmap/node/sem_gridmap_node.py'
MARK = 'halo_v2 moving-object mask'

METHOD_ANCHOR = 'def set_text_prompt(self, text_prompt'
METHOD_BLOCK = '''\
    def set_moving_mask(self, rows):
        """{mark}: rows (N, 6) float32 [x, y, vx, vy, r, t_wall] from
        mask_node.py.  Cells inside a circle are skipped by the EMA."""
        self.moving_mask = rows

'''.format(mark=MARK)

AGG_ANCHOR = 'valid_feats = feats[in_bounds_mask]'
AGG_V2 = 'departure carving'
AGG_BLOCK = '''\
# --- {mark} (v2, {v2}): movers must not enter the static map ---
_mm = getattr(self, 'moving_mask', None)
if _mm is not None:
    import time as _time
    import numpy as _np
    if len(_mm):
        _dt = _np.clip(_time.time() - _mm[:, 5], 0.0, 3.0)
        _c = _np.stack([_mm[:, 0] + _mm[:, 2] * _dt,
                        _mm[:, 1] + _mm[:, 3] * _dt,
                        _mm[:, 4]], 1).astype(_np.float32)
        _ct = torch.as_tensor(_c, device=self.grid_counts.device)
        _d2 = ((self.x_coords[:, None, None] - _ct[None, None, :, 0]) ** 2 +
               (self.y_coords[None, :, None] - _ct[None, None, :, 1]) ** 2)
        _cur = (_d2 <= _ct[None, None, :, 2] ** 2).any(-1)
    else:
        _cur = torch.zeros_like(self.grid_counts, dtype=torch.bool)
    if getattr(self, '_mm_carve', False):       # measured to hurt: default OFF
        _prev = getattr(self, '_mm_prev', None)
        if _prev is not None:
            _freed = _prev & ~_cur
            if _freed.any():
                # a mover left these cells: forget them, so the next frame
                # rewrites them fresh through HALO's own new-cell path
                self.grid_counts[_freed] = 0
    self._mm_prev = _cur
    # the masked cells are dropped AFTER HALO's per-cell averaging (CELL_BLOCK):
    # same result, but no copy of the per-point features (~1.2 GB on GPU)
    self._mm_cur = _cur if bool(_cur.any()) else None
# --- end {mark} ---
'''.format(mark=MARK, v2=AGG_V2)

CELL_ANCHOR = 'i, j = keys[:, 0], keys[:, 1]'
CELL_V = '_mm_cur'
CELL_BLOCK = '''\
# --- {mark} (cells): drop masked cells after averaging ---
_mc = getattr(self, '_mm_cur', None)
if _mc is not None:
    _ok = ~_mc[i, j]
    keys, feat_means, counts = keys[_ok], feat_means[_ok], counts[_ok]
    i, j = keys[:, 0], keys[:, 1]
    self._mm_cur = None
# --- end {mark} (cells) ---
'''.format(mark=MARK)

NODE_ANCHOR = 'self.gridmap = SemGridMap(config)'
NODE_BLOCK = '''\
# --- {mark} ---
if config.get('enable_moving_mask', False):
    from std_msgs.msg import Float32MultiArray as _F32MA
    import numpy as _np_mm

    def _mm_cb(msg, _g=self.gridmap):
        _g.set_moving_mask(_np_mm.asarray(msg.data, _np_mm.float32).reshape(-1, 6))
    self.create_subscription(_F32MA, '/moving_mask', _mm_cb, 1)
    self.gridmap._mm_carve = bool(config.get('enable_carving', False))
    self.get_logger().info('moving-object mask: ON (listening on /moving_mask), '
                           'carving: ' + ('ON' if self.gridmap._mm_carve else 'OFF'))
# --- end {mark} ---
'''.format(mark=MARK)


def find_line(lines, anchor):
    hits = [i for i, l in enumerate(lines) if l.strip().startswith(anchor)]
    if len(hits) != 1:
        raise SystemExit(f'锚点 "{anchor}" 出现 {len(hits)} 次 (应为 1 次) -- '
                         f'HALO 代码和补丁不匹配, 什么都没改. 把文件发给 Claude.')
    return hits[0]


def insert(path, anchor, block, where, extra_indent=0):
    with open(path) as f:
        text = f.read()
    if MARK in text and block.splitlines()[0].strip().rstrip(':') in text:
        return False
    lines = text.split('\n')
    i = find_line(lines, anchor)
    indent = ' ' * (len(lines[i]) - len(lines[i].lstrip()) + extra_indent)
    blk = [indent + l if l.strip() else l for l in block.split('\n')]
    if where == 'after':
        lines[i + 1:i + 1] = blk
    else:
        lines[i:i] = blk
    if not os.path.exists(path + '.bak'):     # keep the ORIGINAL only
        shutil.copy(path, path + '.bak')
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    return True


def patch_grid(path):
    with open(path) as f:
        text = f.read()
    if MARK in text and CELL_V not in text:
        raise SystemExit(f'{path} 带的是旧版 (v2.18 及以前) 补丁 -- 先还原再重新打:\n'
                         f'  python3 apply_mask_patch.py --revert\n'
                         f'  python3 apply_mask_patch.py')
    a = insert(path, METHOD_ANCHOR, METHOD_BLOCK, 'before', extra_indent=-4)
    b = insert(path, AGG_ANCHOR, AGG_BLOCK, 'after')
    c = insert(path, CELL_ANCHOR, CELL_BLOCK, 'after')
    return a or b or c


def patch_node(path):
    return insert(path, NODE_ANCHOR, NODE_BLOCK, 'after')


def patch_config(path):
    with open(path) as f:
        text = f.read()
    add = []
    if 'enable_moving_mask' not in text:
        add.append(f'enable_moving_mask: true  # {MARK}')
    if 'enable_carving' not in text:
        add.append(f'enable_carving: false  # {MARK}: 实验开关, 实测关掉更好')
    if not add:
        return False
    if not os.path.exists(path + '.bak'):
        shutil.copy(path, path + '.bak')
    with open(path, 'a') as f:
        f.write('\n' + '\n'.join(add) + '\n')
    return True


def targets(root):
    out = {'grid': [], 'node': [], 'config': []}
    src = os.path.join(root, SRC)
    if os.path.isdir(src):
        out['grid'].append(os.path.join(src, GRID_REL))
        out['node'].append(os.path.join(src, NODE_REL))
        out['config'].append(os.path.join(src, 'config', 'config.yaml'))
    for inst in glob.glob(os.path.join(
            root, 'install/air_sem_gridmap/lib/python*/site-packages')):
        out['grid'].append(os.path.join(inst, GRID_REL))
        out['node'].append(os.path.join(inst, NODE_REL))
    out['config'] += glob.glob(os.path.join(
        root, 'install/air_sem_gridmap/share/air_sem_gridmap/config.yaml'))
    return {k: [p for p in v if os.path.exists(p)] for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/root/ros2_ws')
    ap.add_argument('--revert', action='store_true')
    a = ap.parse_args()
    tg = targets(a.root)
    n_files = sum(len(v) for v in tg.values())
    if n_files == 0:
        raise SystemExit(f'{a.root} 下没找到 HALO 的文件')
    if a.revert:
        n = 0
        for v in tg.values():
            for p in v:
                if os.path.exists(p + '.bak'):
                    shutil.move(p + '.bak', p)
                    n += 1
                    print(f'还原 {p}')
        print(f'共还原 {n} 个文件' if n else '没有 .bak 可还原 (本来就没打过补丁?)')
        return
    import ast
    changed = 0
    for kind, fn in (('grid', patch_grid), ('node', patch_node), ('config', patch_config)):
        for p in tg[kind]:
            did = fn(p)
            if p.endswith('.py'):
                ast.parse(open(p).read())        # refuse to leave broken code
            print(('打补丁 ' if did else '已是补丁版, 跳过 ') + p)
            changed += did
    print(f'\n{changed} 个文件已修改 (每个都有 .bak 备份; --revert 一键还原)')
    if changed:
        print('下一步: 重启建图节点让新代码生效:')
        print('  pkill -f sem_gridmap_node')
        print('  ros2 launch air_sem_gridmap sem_gridmap.launch.py')


if __name__ == '__main__':
    main()
