#!/usr/bin/env python3
"""
mask_node -- broadcast WHERE things are moving, so the mapper can ignore them.

Why: the EMA semantic map treats a moving car like scenery, so every car
drags a ghost trail (measured half-life ~4 s) across the map.  The fix is to
skip map updates for cells a mover occupies.  This node provides the "where":
frame differencing + Kalman tracks (the camera-only 'color' front-end), no
GPU, ~15 ms per frame, so it runs happily NEXT TO sem_gridmap_node.

It deliberately masks every mover, not just cars: anything in motion does
not belong in a static map, whatever it is.  Parked objects are never masked
(they produce no frame difference), so they keep accumulating as before.

--memory keeps recently-moving targets masked after the track is lost (a
car at a red light is stationary, not static).  While a track is fresh
(seen within --coast s) its circle follows the Kalman state; after that it
freezes at the last extrapolated position with zero velocity.  DEFAULT is a
short 2 s: measured on the real sim, frame-diff tracking churns ids, and a
long memory leaves "tombstone" circles that freeze the road (and any ghost
under them) wherever a track was lost.  Raise it (~20) only for scenes
where cars genuinely stop and go.

v2.18 INSTANT MASK (--instant, default on).  A track needs ~5 frames (~1 s)
to be confirmed, so every car's first second used to leak into the map.  Now
every raw foreground blob of the background subtraction is masked at once,
no confirmation: a circle the blob's ground size + --margin.  The two errors
cost very different amounts -- masking a bit of shadow only delays that
road cell, missing a car leaves a ghost -- so the mask errs on the side of
covering.  Parked cars are part of the background and never produce blobs.
HALO aggregates a frame that is ~0.3-0.5 s older than our newest one, so
the blob circles of the last --trail seconds are all sent: they cover the
stretch of road the car drove over meanwhile.  Same message format, so the
HALO-side patch is unchanged.

Publishes
  /moving_mask      std_msgs/Float32MultiArray, rows of 6:
                    [x, y, vx, vy, r, t_wall]  (ground metres, metres/second)
                    A consumer should extrapolate x + vx * (t_now - t_wall).
                    Tracks coast for --coast seconds after they are lost, so
                    the EMA has absorbed the last real observation.
  /moving_mask_viz  MarkerArray (translucent cylinders) to eyeball in RViz.

Usage:  python3 mask_node.py [--secs 1e9] [--radius 6] [--coast 2] [--memory 2]
                             [--no-instant] [--trail 0.8] [--margin 2]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc   # noqa: E402
import frontends as fe   # noqa: E402
import rosio             # noqa: E402

import rclpy                                                       # noqa: E402
from rclpy.node import Node                                        # noqa: E402
from sensor_msgs.msg import Image                                  # noqa: E402
from geometry_msgs.msg import PoseStamped                          # noqa: E402
from std_msgs.msg import Float32MultiArray                         # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray             # noqa: E402
import message_filters                                             # noqa: E402

MASK_TOPIC = '/moving_mask'
VIZ_TOPIC = '/moving_mask_viz'
MOVE_SPEED = 1.0       # m/s; faster than this counts as "has moved"


def circles_of(last, now, radius, coast, memory):
    """The masking policy, pure so tests can hit it directly.
    last: {tid: [t_seen, x, y, vx, vy, t_moved]} -- mutated (expired tracks
    are dropped).  Returns rows (x, y, vx, vy, r, t_wall).
    A circle lives while the track is fresh (now - t_seen <= coast) OR has
    moved recently (now - t_moved <= memory).  Fresh circles follow the
    Kalman state and carry velocity; stale ones freeze with v = 0."""
    out = []
    for tid, (ts, x, y, vx, vy, tm) in list(last.items()):
        if now - ts > coast and now - tm > memory:
            del last[tid]
            continue
        spd = float(np.hypot(vx, vy))
        age = min(now - ts, coast)           # never extrapolate a stale track
        cx, cy = x + vx * age, y + vy * age
        if now - ts > coast:
            vx = vy = 0.0
        out.append((cx, cy, vx, vy, radius + 0.3 * spd, now))
    return out


def instant_rows(trail, cand, now, margin, keep):
    """The instant mask, pure so tests can hit it directly.
    trail: list of (t, x, y, r) -- mutated: this frame's blobs are appended,
    entries older than `keep` seconds dropped.  cand: [(x, y, half_diag_m)]
    from Pipeline.process.  Returns rows (x, y, 0, 0, r, t_wall): no velocity,
    so the consumer never moves them; fresh ones replace them every frame."""
    for x, y, h in cand:
        trail.append((now, float(x), float(y), float(h) + margin))
    trail[:] = [e for e in trail if now - e[0] <= keep]
    return [(x, y, 0.0, 0.0, r, now) for _, x, y, r in trail]


class MaskNode(Node):
    def __init__(self, a):
        super().__init__('moving_mask')
        self.a = a
        c = message_filters.Subscriber(self, Image, rosio.COLOR_TOPIC, qos_profile=2)
        d = message_filters.Subscriber(self, Image, rosio.DEPTH_TOPIC, qos_profile=2)
        message_filters.ApproximateTimeSynchronizer([c, d], 10, 0.05).registerCallback(self.cb)
        self.create_subscription(PoseStamped, rosio.POSE_TOPIC, self.cb_pose, 10)
        self.pub = self.create_publisher(Float32MultiArray, MASK_TOPIC, 1)
        self.viz = self.create_publisher(MarkerArray, VIZ_TOPIC, 1)
        self.pipe = fe.Pipeline('color')
        self.pose = None
        self.t0 = time.time()
        self.last = {}           # track id -> [t_seen, x, y, vx, vy, t_moved]
        self.trail = []          # instant mask: (t, x, y, r) of recent raw blobs
        self.nframe = 0
        self.n_circles = []
        self.n_instant = []

    def cb_pose(self, m):
        self.pose = rosio.pose_xyz(m)

    def cb(self, cmsg, dmsg):
        now = time.time()
        if self.pose is None:
            return
        rgb, _ = rosio.image_to_numpy(cmsg)
        out = self.pipe.process(now - self.t0, rgb, None, self.pose)
        if out is None:
            return
        self.nframe += 1
        for tr in out['live']:
            spd = float(np.hypot(tr.vel[0], tr.vel[1]))
            prev = self.last.get(tr.id)
            tm = now if spd >= MOVE_SPEED or prev is None else prev[5]
            self.last[tr.id] = [now, float(tr.pos[0]), float(tr.pos[1]),
                                float(tr.vel[0]), float(tr.vel[1]), tm]
        cs = circles_of(self.last, now, self.a.radius, self.a.coast, self.a.memory)
        ins = (instant_rows(self.trail, out.get('cand', []), now, self.a.margin, self.a.trail)
               if self.a.instant else [])
        self.n_circles.append(len(cs))
        self.n_instant.append(len(ins))
        m = Float32MultiArray()
        m.data = [float(v) for c in cs + ins for v in c]
        self.pub.publish(m)
        self.viz.publish(self.markers(cs, ins, cmsg.header.stamp))
        if self.nframe % 90 == 1:
            print(f't={now - self.t0:6.1f}  跟踪中的移动物体 {len(out["live"]):2d}  '
                  f'跟踪圆 {len(cs):2d}  即时圆 {len(ins):3d}  '
                  f'每帧 {np.median(self.pipe.ms_all[-50:]):.0f} ms')

    def markers(self, cs, ins, stamp):
        """Track circles blue, instant (raw-blob) circles orange."""
        ma = MarkerArray()
        k = 0
        for rows, ns, rgba in ((cs, 'mask', (0.15, 0.55, 1.0, 0.5)),
                               (ins, 'instant', (1.0, 0.55, 0.15, 0.3))):
            for x, y, vx, vy, r, _ in rows:
                mk = Marker()
                mk.header.frame_id = rosio.FRAME_ID
                mk.header.stamp = stamp
                mk.ns, mk.id, mk.type, mk.action = ns, k, Marker.CYLINDER, Marker.ADD
                k += 1
                mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = \
                    float(x), float(y), 6.0          # above the heatmap voxels
                mk.pose.orientation.w = 1.0
                mk.scale.x = mk.scale.y = 2.0 * float(r)
                mk.scale.z = 1.0
                mk.color.r, mk.color.g, mk.color.b, mk.color.a = rgba
                mk.lifetime.sec = 0
                mk.lifetime.nanosec = 600000000
                ma.markers.append(mk)
        return ma


def main(argv=None):
    ap = argparse.ArgumentParser(description='publish moving-object mask circles')
    ap.add_argument('--secs', type=float, default=1e9)
    ap.add_argument('--radius', type=float, default=6.0,
                    help='基础半径 (米); 车 4.6 m + 影子 + 余量')
    ap.add_argument('--coast', type=float, default=2.0,
                    help='跟踪丢失后圆圈还跟着外推几秒')
    ap.add_argument('--memory', type=float, default=2.0,
                    help='最近动过的目标持续屏蔽几秒; 默认 2 (实测最优), '
                         '车会停红灯的场景可试 20')
    ap.add_argument('--no-instant', dest='instant', action='store_false',
                    help='关掉即时屏蔽 (只用确认过的跟踪画圈, 即 v2.17 及以前的行为, 作对照)')
    ap.add_argument('--trail', type=float, default=0.8,
                    help='即时屏蔽: 最近几秒的前景团块圆一起发 (盖住 HALO 画面的延迟)')
    ap.add_argument('--margin', type=float, default=2.0,
                    help='即时屏蔽: 团块圆在团块大小外再加几米')
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    print(f'mask_node {hc.VERSION}   纯 CPU, 可与 sem_gridmap_node 并行')
    print(f'动过就持续屏蔽 {a.memory:.0f} s (临停的车不算静态), 丢失后外推 {a.coast:.0f} s')
    print('即时屏蔽: ' + (f'开 (前景团块不等确认直接挡, 尾迹 {a.trail:g} s, 余量 {a.margin:g} m)'
                          if a.instant else '关 (只挡确认过的跟踪, 对照组)'))
    print(f'发布 {MASK_TOPIC} (数据) 和 {VIZ_TOPIC} (RViz 半透明圆柱)')
    rclpy.init()
    node = MaskNode(a)
    t_end = time.time() + a.secs
    try:
        while rclpy.ok() and time.time() < t_end:
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    print(f'处理 {node.nframe} 帧   平均跟踪圆 '
          f'{np.mean(node.n_circles) if node.n_circles else 0:.1f} 个   平均即时圆 '
          f'{np.mean(node.n_instant) if node.n_instant else 0:.1f} 个')
    node.destroy_node()
    try:
        rclpy.shutdown()
    except Exception:
        pass
    return node


if __name__ == '__main__':
    main()
