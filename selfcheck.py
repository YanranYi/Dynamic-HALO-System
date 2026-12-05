#!/usr/bin/env python3
"""
selfcheck -- is everything this code assumes actually true right now?

Run it with Unity playing and the drone hovering, before anything else.
Each line is PASS / FAIL / WARN / INFO; the exit code is the number of FAILs.

Checks
  environment   python packages, HALO's config (values printed), GPU memory
  camera        colour arrives, 640 x 480, frame rate
  depth         32FC1 metres (16UC1 wraps at 65.5 m and is wrong at 120 m),
                ground distance = drone altitude
  intrinsics    /quadrotor/color/info matches the numbers in halo_core
  pose          arrives, and the drone is not drifting
  ground truth  arrives, how many driving vehicles
  clock         whether header stamps can be used
  HALO grid     /relevancy_map, only if sem_gridmap_node is running
  geometry      pixel -> ground convention re-derived from scratch against
                ground truth (all 8 axis/sign choices scored); must pick the
                one halo_core uses, with < 2 m residual

Usage:  python3 selfcheck.py [--secs 30]
"""
import argparse
import importlib
import importlib.util
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc   # noqa: E402
import rosio             # noqa: E402

import rclpy                                                       # noqa: E402
from rclpy.node import Node                                        # noqa: E402
from sensor_msgs.msg import Image, CameraInfo                      # noqa: E402
from geometry_msgs.msg import PoseArray, PoseStamped               # noqa: E402
import message_filters                                             # noqa: E402

CONFIG = '/root/ros2_ws/src/HALO/air_sem_gridmap/config/config.yaml'


def env_checks(config=CONFIG):
    R = [('INFO', 'Python', sys.version.split()[0])]
    for mod in ('numpy', 'scipy', 'PIL', 'yaml'):
        try:
            m = importlib.import_module(mod)
            R.append(('PASS', f'模块 {mod}', getattr(m, '__version__', '')))
        except Exception as ex:
            R.append(('FAIL', f'模块 {mod}', str(ex)))
    if importlib.util.find_spec('air_sem_gridmap') is None:
        R.append(('WARN', 'HALO 的 air_sem_gridmap 包', '找不到 (source 过 ros2_ws 吗?) '
                  'hybrid / relevancy / analyze 需要它'))
    else:
        R.append(('PASS', 'HALO 的 air_sem_gridmap 包', '能找到'))
    if os.path.exists(config):
        try:
            import yaml
            with open(config) as f:
                cfg = yaml.safe_load(f)
            if isinstance(cfg, dict) and len(cfg) == 1 and 'sem_gridmap' in cfg:
                cfg = cfg['sem_gridmap']
            keys = [k for k in cfg if any(w in str(k).lower() for w in
                                          ('alpha', 'prompt', 'positive', 'thresh', 'text'))]
            for k in keys:
                R.append(('INFO', f'config {k}', str(cfg[k])[:100]))
        except Exception as ex:
            R.append(('WARN', 'config.yaml', f'读不了: {ex}'))
    else:
        R.append(('WARN', 'config.yaml', f'不在 {config}'))
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free,memory.total',
                              '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10).stdout.split(',')
        free, total = float(out[0]), float(out[1])
        R.append(('INFO', 'GPU 显存', f'空闲 {free:.0f} / {total:.0f} MiB' +
                  ('   (hybrid / relevancy / analyze 前要 pkill -f sem_gridmap_node)'
                   if free < 4000 else '')))
    except Exception:
        R.append(('WARN', 'GPU 显存', 'nvidia-smi 不可用'))
    return R


class Probe(Node):
    def __init__(self, max_calib=40):
        super().__init__('halo_selfcheck')
        c = message_filters.Subscriber(self, Image, rosio.COLOR_TOPIC, qos_profile=2)
        d = message_filters.Subscriber(self, Image, rosio.DEPTH_TOPIC, qos_profile=2)
        message_filters.ApproximateTimeSynchronizer([c, d], 10, 0.05).registerCallback(self.cb)
        self.create_subscription(CameraInfo, rosio.INFO_TOPIC, self.cb_info, 10)
        self.create_subscription(PoseStamped, rosio.POSE_TOPIC, self.cb_pose, 10)
        self.create_subscription(PoseArray, rosio.GT_TOPIC, self.cb_gt, 50)
        try:
            from air_sem_gridmap_interfaces.msg import RelevancyMap
            self.create_subscription(RelevancyMap, rosio.GRID_TOPIC, self.cb_grid, 10)
            self.grid_ok = True
        except Exception:
            self.grid_ok = False
        self.t0 = time.time()
        self.frames = []           # (wall, color encoding, depth encoding, shape, depth median)
        self.info = None
        self.poses, self.gt = [], []
        self.grids = []
        self.tb = rosio.TimeBase()
        self.det = hc.DepthDetector()
        self.calib, self.max_calib = [], max_calib
        self.errors = []

    def cb_info(self, m):
        self.info = m

    def cb_pose(self, m):
        self.poses.append(rosio.pose_xyz(m))

    def cb_gt(self, m):
        w = time.time()
        self.tb.observe('gt', rosio.stamp_s(m), w)
        self.gt.append((w, rosio.gt_xy(m)))

    def cb_grid(self, m):
        got = rosio.grid_msg(m)
        if got is None:
            self.grids.append((time.time(), None, None))
            return
        geom, g = got
        v = g[np.isfinite(g)]
        self.grids.append((time.time(), geom, (v.size / g.size, float(v.min()) if v.size else
                                               np.nan, float(v.max()) if v.size else np.nan)))

    def cb(self, cmsg, dmsg):
        w = time.time()
        self.tb.observe('frame', rosio.stamp_s(cmsg), w)
        try:
            rgb, _ = rosio.image_to_numpy(cmsg)
            dep, note = rosio.image_to_numpy(dmsg)
        except Exception as ex:
            self.errors.append(str(ex))
            return
        ok = hc.valid_depth(dep)
        self.frames.append((w, cmsg.encoding, dmsg.encoding, rgb.shape, dep.shape,
                            float(np.median(dep[ok])) if ok.any() else np.nan, note))
        if self.poses and self.gt and len(self.calib) < self.max_calib \
                and dep.shape == (hc.H, hc.W) and not note:
            blobs = self.det(rgb, dep)
            if blobs:
                self.calib.append(([(b.u, b.v, b.d) for b in blobs], self.gt[-1][1]))


def live_checks(p, secs):
    R = []
    F = p.frames
    if p.errors:
        R.append(('FAIL', '图像解码', p.errors[0]))
    if not F:
        R.append(('FAIL', '相机 + 深度', f'{secs:.0f} s 内一帧都没收到 ({rosio.COLOR_TOPIC}, '
                  f'{rosio.DEPTH_TOPIC}); Unity 在 Play 吗?'))
    else:
        hz = (len(F) - 1) / max(F[-1][0] - F[0][0], 1e-9) if len(F) > 1 else 0.0
        R.append(('PASS' if hz >= 5 else 'WARN', '相机帧率', f'{hz:.1f} Hz (之前测得 ~8.7)'))
        enc_c, enc_d, shp_c, shp_d = F[-1][1], F[-1][2], F[-1][3], F[-1][4]
        R.append(('PASS' if shp_c[:2] == (hc.H, hc.W) else 'FAIL', '彩色图尺寸',
                  f'{shp_c[1]}x{shp_c[0]} {enc_c}'))
        if enc_d.upper() == '32FC1':
            R.append(('PASS', '深度编码', '32FC1 (米)'))
        else:
            R.append(('FAIL', '深度编码', f'{enc_d}: {F[-1][6] or "非 32FC1"}; '
                      '120 m 高度下值是错的, 先修深度话题'))
        if p.poses:
            pz = float(np.median(np.array(p.poses)[:, 2]))
            dm = float(np.nanmedian([f[5] for f in F]))
            R.append(('PASS' if abs(dm - pz) < 3.0 else 'FAIL', '深度 = 飞行高度',
                      f'画面深度中位 {dm:.2f} m, 位姿高度 {pz:.2f} m'))
    if p.info is None:
        R.append(('WARN', '相机内参', f'{rosio.INFO_TOPIC} 没收到, 用 halo_core 里的值'))
    else:
        k = np.array(p.info.k, float).reshape(3, 3)
        ok = (abs(k[0, 0] - hc.FX) < 0.5 and abs(k[1, 1] - hc.FY) < 0.5 and
              abs(k[0, 2] - hc.CX) < 1 and abs(k[1, 2] - hc.CY) < 1 and
              (p.info.width, p.info.height) == (hc.W, hc.H))
        R.append(('PASS' if ok else 'FAIL', '相机内参与代码一致',
                  f'fx {k[0, 0]:.3f} fy {k[1, 1]:.3f} cx {k[0, 2]:.1f} cy {k[1, 2]:.1f} '
                  f'{p.info.width}x{p.info.height}'))
    if not p.poses:
        R.append(('FAIL', '位姿', f'{rosio.POSE_TOPIC} 没收到'))
    else:
        P = np.array(p.poses)
        med = np.median(P, axis=0)
        drift = float(np.max(np.hypot(P[:, 0] - med[0], P[:, 1] - med[1])))
        R.append(('PASS' if drift < 1.0 else 'WARN', '无人机悬停',
                  f'({med[0]:.1f}, {med[1]:.1f}, {med[2]:.1f})  漂移 {drift:.2f} m'))
    if not p.gt:
        R.append(('FAIL', '真值', f'{rosio.GT_TOPIC} 没收到'))
    else:
        hz = (len(p.gt) - 1) / max(p.gt[-1][0] - p.gt[0][0], 1e-9) if len(p.gt) > 1 else 0
        n = len(p.gt[-1][1])
        R.append(('PASS' if n > 0 else 'FAIL', '真值 (行驶车辆)', f'{n} 辆, {hz:.0f} Hz'))
        if p.poses:
            G = p.gt[-1][1]
            nv = int(hc.in_view(G[:, 0], G[:, 1], np.median(np.array(p.poses), axis=0)).sum())
            R.append(('INFO', '此刻画面里的行驶车辆', f'{nv} 辆'))
    R.append(('INFO', '时钟', {'stamp': '帧和真值都有一致的时间戳, 用时间戳',
                               'wall': '时间戳不可用或不一致, 用墙钟'}.get(p.tb.mode, '没判定出来')))
    if not p.grid_ok:
        R.append(('INFO', 'HALO 网格', '消息类型 RelevancyMap 导入失败 (source 过 ros2_ws 吗?)'))
    elif not p.grids:
        R.append(('INFO', 'HALO 网格', f'{rosio.GRID_TOPIC} 没有消息 (sem_gridmap_node 没跑; '
                  'capture.py 才需要它)'))
    else:
        good = [g for g in p.grids if g[1] is not None]
        hz = (len(p.grids) - 1) / max(p.grids[-1][0] - p.grids[0][0], 1e-9) if len(p.grids) > 1 else 0
        if not good:
            R.append(('FAIL', 'HALO 网格', 'data 长度 != voxel_num_x * voxel_num_y'))
        else:
            geom, (obs, lo, hi) = good[-1][1], good[-1][2]
            R.append(('PASS' if (np.isnan(lo) or (lo >= 0 and hi <= 1)) else 'FAIL', 'HALO 网格',
                      f'{hz:.1f} Hz  {geom.nx}x{geom.ny} @ {geom.res} m  已观测 {100 * obs:.0f}%  '
                      f'值域 [{lo:.3f}, {hi:.3f}]'))
    if len(p.calib) < 5:
        R.append(('FAIL' if F else 'INFO', '投影约定', f'只有 {len(p.calib)} 帧可用于标定 '
                  '(需要 >= 5; 深度模型要先预热 25 帧, 画面里要有行驶的车)'))
    else:
        pose = np.median(np.array(p.poses), axis=0)
        best, res = hc.calibrate_conv([c[0] for c in p.calib], [c[1] for c in p.calib], pose)
        ranked = sorted(res.items(), key=lambda kv: kv[1])
        R.append(('PASS' if best == hc.CONV and res[best] < 2.0 else 'FAIL', '投影约定',
                  f'8 种里最好的是 {best} 残差 {res[best]:.2f} m; 代码用 {hc.CONV}; '
                  f'第二名 {ranked[1][0]} {ranked[1][1]:.1f} m'))
    return R


def report(R, log=print):
    n_fail = sum(1 for s, _, _ in R if s == 'FAIL')
    for s, name, det in R:
        log(f'  [{s:4s}] {name}' + (f'   {det}' if det else ''))
    log(f'\n{"全部通过" if not n_fail else f"{n_fail} 项 FAIL -- 先解决再往下跑"}'
        f'   (WARN 不挡路, 但要知道)')
    return n_fail


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--secs', type=float, default=30.0)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    print(f'selfcheck {hc.VERSION}\n\n[环境]')
    n = report(env_checks())
    print(f'\n[话题]  听 {a.secs:.0f} 秒 ...')
    rclpy.init()
    p = Probe()
    t_end = time.time() + a.secs
    try:
        while rclpy.ok() and time.time() < t_end:
            rclpy.spin_once(p, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    n += report(live_checks(p, a.secs))
    p.destroy_node()
    try:
        rclpy.shutdown()
    except Exception:
        pass
    return n


if __name__ == '__main__':
    sys.exit(main())
