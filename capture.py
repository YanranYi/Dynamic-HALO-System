#!/usr/bin/env python3
"""
capture -- record what analyze.py needs, while HALO's own mapping node runs.

Records for --secs seconds (default 240):
  * a colour + depth frame every --every seconds (default 5)
  * every ground-truth message (driving vehicles)
  * every /relevancy_map grid HALO publishes, cut to the camera footprint
    plus 20 m, unobserved cells (-1) as NaN, float16
  * the drone pose (warns if it drifts: stage 1 assumes hovering)

HALO's sem_gridmap_node MUST be running (that is what makes the grid); this
script does not touch the GPU.  Afterwards stop that node and run analyze.py.

Usage:  python3 capture.py --secs 240 --out /root/halo/v2_results/capture.npz
"""
import argparse
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc   # noqa: E402
import rosio             # noqa: E402

import rclpy                                                       # noqa: E402
from rclpy.node import Node                                        # noqa: E402
from sensor_msgs.msg import Image                                  # noqa: E402
from geometry_msgs.msg import PoseArray, PoseStamped               # noqa: E402
import message_filters                                             # noqa: E402
from air_sem_gridmap_interfaces.msg import RelevancyMap            # noqa: E402


class Capture(Node):
    def __init__(self, every):
        super().__init__('halo_capture')
        self.every = every
        c = message_filters.Subscriber(self, Image, rosio.COLOR_TOPIC, qos_profile=2)
        d = message_filters.Subscriber(self, Image, rosio.DEPTH_TOPIC, qos_profile=2)
        message_filters.ApproximateTimeSynchronizer([c, d], 10, 0.05).registerCallback(self.cb)
        self.create_subscription(PoseStamped, rosio.POSE_TOPIC, self.cb_pose, 10)
        self.create_subscription(PoseArray, rosio.GT_TOPIC, self.cb_gt, 50)
        self.create_subscription(RelevancyMap, rosio.GRID_TOPIC, self.cb_grid, 10)
        self.t0 = time.time()
        self.pose, self.poses = None, []
        self.frames, self.last_frame = [], -1e9
        self.gt = []
        self.grids, self.geom, self.grid_bad = [], None, 0
        self.depth_note = ''

    def now(self):
        return time.time() - self.t0

    def cb_pose(self, m):
        self.pose = rosio.pose_xyz(m)
        self.poses.append(self.pose)

    def cb_gt(self, m):
        self.gt.append((self.now(), rosio.gt_xy(m)))

    def cb(self, cmsg, dmsg):
        t = self.now()
        if t - self.last_frame < self.every:
            return
        rgb, _ = rosio.image_to_numpy(cmsg)
        dep, note = rosio.image_to_numpy(dmsg)
        if note and not self.depth_note:
            self.depth_note = note
            print(f'⚠ 深度是 {dmsg.encoding}: {note}')
        if rgb.shape[:2] != (hc.H, hc.W) or dep.shape != (hc.H, hc.W):
            print(f'⚠ 图像尺寸 {rgb.shape} / {dep.shape} 不是 {hc.H}x{hc.W}, 跳过')
            return
        self.last_frame = t
        self.frames.append((t, rgb, dep.astype(np.float32)))

    def cb_grid(self, m):
        t = self.now()
        got = rosio.grid_msg(m)
        if got is None or self.pose is None:
            self.grid_bad += 1
            return
        geom, grid = got
        if self.geom is None:
            self.geom = rosio.footprint_geom(self.pose, geom.res)
        try:
            self.grids.append((t, rosio.resample_grid(geom, grid, self.geom).astype(np.float16)))
        except ValueError as ex:
            self.grid_bad += 1
            if self.grid_bad == 1:
                print(f'⚠ {ex}')

    def status(self):
        return (f't={self.now():6.1f}  帧 {len(self.frames):3d}  真值 {len(self.gt):5d}  '
                f'网格 {len(self.grids):4d}' + (f'  坏网格 {self.grid_bad}' if self.grid_bad else ''))


def pack(node):
    """Everything as arrays, in the schema analyze.load() reads."""
    if not node.frames:
        raise SystemExit('一帧都没录到: 相机/深度话题在发吗?')
    if not node.gt:
        raise SystemExit(f'没有真值: {rosio.GT_TOPIC} 在发吗?')
    if not node.grids:
        raise SystemExit(f'没有网格: HALO 的 sem_gridmap_node 在跑吗? ({rosio.GRID_TOPIC})')
    P = np.array(node.poses)
    pose = np.median(P, axis=0)
    n = Counter(len(xy) for _, xy in node.gt).most_common(1)[0][0]
    gt = [(t, xy) for t, xy in node.gt if len(xy) == n]
    g = node.geom
    return dict(
        version=np.array(hc.VERSION),
        rgb=np.stack([f[1] for f in node.frames]).astype(np.uint8),
        depth=np.stack([f[2] for f in node.frames]).astype(np.float32),
        frame_t=np.array([f[0] for f in node.frames]),
        pose=pose,
        pose_drift=np.array(float(np.max(np.hypot(P[:, 0] - pose[0], P[:, 1] - pose[1])))),
        K=np.array([[hc.FX, 0, hc.CX], [0, hc.FY, hc.CY], [0, 0, 1]]),
        gt_t=np.array([t for t, _ in gt]),
        gt_xy=np.stack([xy for _, xy in gt]).astype(np.float32),
        grid_t=np.array([t for t, _ in node.grids]),
        grids=np.stack([x for _, x in node.grids]),
        grid_geom=np.array([g.ox, g.oy, g.res, g.nx, g.ny], float))


def main(argv=None):
    ap = argparse.ArgumentParser(description='record frames, ground truth and HALO grids')
    ap.add_argument('--secs', type=float, default=240.0)
    ap.add_argument('--every', type=float, default=5.0, help='每隔几秒存一帧')
    ap.add_argument('--out', default='/root/halo/v2_results/capture.npz')
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    print(f'capture {hc.VERSION}   录 {a.secs:.0f} s -> {a.out}')
    rclpy.init()
    node = Capture(a.every)
    t_end, t_print, warned = time.time() + a.secs, 0.0, False
    try:
        while rclpy.ok() and time.time() < t_end:
            rclpy.spin_once(node, timeout_sec=0.5)
            if node.now() - t_print >= 15.0:
                t_print = node.now()
                print(node.status())
                if node.now() > 20 and not node.grids and not warned:
                    warned = True
                    print(f'⚠ 20 秒了还没有网格: 先启动 HALO 的 sem_gridmap_node')
    except KeyboardInterrupt:
        print('\n收到 Ctrl+C, 保存已录内容')
    data = pack(node)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **data)
    print(node.status())
    print(f'无人机位置 {np.round(data["pose"], 1).tolist()}   最大漂移 {float(data["pose_drift"]):.2f} m'
          + ('   ⚠ 超过 1 m' if float(data['pose_drift']) > 1.0 else ''))
    print(f'保存 {a.out}  ({os.path.getsize(a.out) / 1e6:.1f} MB)')
    print('下一步: pkill -f sem_gridmap_node   然后 python3 analyze.py ' + a.out)
    node.destroy_node()
    try:
        rclpy.shutdown()
    except Exception:
        pass
    return data


if __name__ == '__main__':
    main()
