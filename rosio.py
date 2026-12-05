"""
rosio -- the only place that knows ROS message layouts.

Pure functions: message -> numpy, numpy -> message, markers.  Message classes
are passed in, so this file imports nothing from ROS and test_ros.py can
exercise it with stand-in messages.
"""
import array

import numpy as np

import halo_core as hc

COLOR_TOPIC = '/quadrotor/color/image'
DEPTH_TOPIC = '/quadrotor/depth/image'
INFO_TOPIC = '/quadrotor/color/info'
POSE_TOPIC = '/quadrotor/pose'
GT_TOPIC = '/sim/dynamic_objects_poses'
GRID_TOPIC = '/relevancy_map'
MARKER_TOPIC = '/car_tracks'
IMAGE_TOPIC = '/car_tracks/image'
FRAME_ID = 'map'


def stamp_s(msg):
    """header.stamp in seconds, or None when the message has no usable stamp."""
    h = getattr(msg, 'header', None)
    if h is None:
        return None
    s = h.stamp.sec + 1e-9 * h.stamp.nanosec
    return s if s > 0 else None


def image_to_numpy(msg):
    """sensor_msgs/Image -> (array, note).

    Colour comes back as H x W x 3 uint8 RGB, depth as H x W float32 metres.
    16UC1 depth is millimetres and wraps at 65.535 m: it is converted, but the
    note says so, because at 120 m every value is wrong.
    """
    enc = msg.encoding.lower()
    kinds = {'rgb8': (np.uint8, 3), 'bgr8': (np.uint8, 3), 'rgba8': (np.uint8, 4),
             'bgra8': (np.uint8, 4), 'mono8': (np.uint8, 1), '32fc1': (np.float32, 1),
             '16uc1': (np.uint16, 1), 'mono16': (np.uint16, 1)}
    if enc not in kinds:
        raise ValueError(f'unsupported image encoding {msg.encoding!r}')
    dt, ch = kinds[enc]
    dt = np.dtype(dt).newbyteorder('>' if msg.is_bigendian else '<')
    try:
        buf = np.frombuffer(msg.data, dtype=dt)        # bytes / array.array: no copy
    except TypeError:
        buf = np.frombuffer(bytes(msg.data), dtype=dt)  # a plain list
    per_row = msg.step // dt.itemsize
    if buf.size < per_row * msg.height or per_row < msg.width * ch:
        raise ValueError(f'image data too short: {buf.size} values for '
                         f'{msg.height} x {msg.width} x {ch}, step {msg.step}')
    a = buf[:per_row * msg.height].reshape(msg.height, per_row)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch) if ch > 1 else a.reshape(msg.height, msg.width)
    note = ''
    if enc in ('bgr8', 'bgra8'):
        a = a[..., 2::-1]
    elif enc == 'rgba8':
        a = a[..., :3]
    elif enc == 'mono8':
        a = np.repeat(a[..., None], 3, axis=2)
    elif enc in ('16uc1', 'mono16'):
        a = a.astype(np.float32) / 1000.0
        note = '16UC1 depth: millimetres, wraps at 65.535 m'
    elif enc == '32fc1':
        a = a.astype(np.float32)
    # always a fresh, writable, contiguous array: ROS buffers are read-only
    return np.array(a, copy=True, order='C'), note


def numpy_to_image(arr, Image, stamp=None, frame_id='camera'):
    """H x W x 3 uint8 RGB -> sensor_msgs/Image.

    The data is handed over as array('B'): assigning bytes or a list makes
    rclpy validate it element by element, ~30 ms per frame instead of ~1 ms.
    """
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    m = Image()
    if stamp is not None:
        m.header.stamp = stamp
    m.header.frame_id = frame_id
    m.height, m.width = int(arr.shape[0]), int(arr.shape[1])
    m.encoding = 'rgb8'
    m.is_bigendian = 0
    m.step = int(arr.shape[1]) * 3
    m.data = array.array('B', arr.tobytes())
    return m


def pose_xyz(msg):
    p = msg.pose.position
    return np.array([p.x, p.y, p.z], float)


def gt_xy(msg):
    return np.array([(p.position.x, p.position.y) for p in msg.poses], float).reshape(-1, 2)


def grid_msg(msg):
    """air_sem_gridmap_interfaces/RelevancyMap -> (GridGeom, grid[nx, ny]) with
    unobserved cells (HALO writes -1) as NaN; None if the sizes disagree."""
    nx, ny = int(msg.voxel_num_x), int(msg.voxel_num_y)
    data = np.asarray(msg.data, np.float32)
    if data.size != nx * ny:
        return None
    geom = hc.GridGeom(float(msg.origin_x), float(msg.origin_y), float(msg.resolution), nx, ny)
    return geom, hc.grid_from_msg(nx, ny, data)


def resample_grid(src_geom, src, dst_geom):
    """Copy src into a fixed output window (same resolution), NaN outside."""
    if abs(src_geom.res - dst_geom.res) > 1e-6:
        raise ValueError(f'grid resolution changed: {src_geom.res} vs {dst_geom.res}')
    out = np.full((dst_geom.nx, dst_geom.ny), np.nan, np.float32)
    dx = int(round((dst_geom.ox - src_geom.ox) / src_geom.res))
    dy = int(round((dst_geom.oy - src_geom.oy) / src_geom.res))
    x0, x1 = max(0, -dx), min(dst_geom.nx, src_geom.nx - dx)
    y0, y1 = max(0, -dy), min(dst_geom.ny, src_geom.ny - dy)
    if x1 > x0 and y1 > y0:
        out[x0:x1, y0:y1] = src[x0 + dx:x1 + dx, y0 + dy:y1 + dy]
    return out


def footprint_geom(pose, res, margin=20.0):
    """A grid window covering the camera footprint plus a margin."""
    hx = (hc.H / 2) * pose[2] / hc.FY + margin
    hy = (hc.W / 2) * pose[2] / hc.FX + margin
    ox = np.floor((pose[0] - hx) / res) * res
    oy = np.floor((pose[1] - hy) / res) * res
    return hc.GridGeom(float(ox), float(oy), float(res),
                       int(np.ceil(2 * hx / res)) + 1, int(np.ceil(2 * hy / res)) + 1)


class TimeBase:
    """One clock for frames and ground truth.

    Header stamps are used when frames and ground truth both carry them and
    they keep the same offset to the wall clock (then a frame that waited in a
    queue still gets the time it was taken, and stale frames can be dropped).
    Otherwise the wall-clock time of handling is used, as before.
    """

    def __init__(self, n=10, tol=0.3, mode='auto'):
        self.n, self.tol = n, tol
        self.mode = None if mode == 'auto' else mode
        self.off = {'frame': [], 'gt': []}
        self.offset = 0.0
        self.t0 = None

    def observe(self, kind, stamp, wall):
        if self.t0 is None:
            self.t0 = wall
        if self.mode is not None:
            return
        if stamp is None:
            self.mode = 'wall'
            return
        self.off[kind].append(wall - stamp)
        f, g = self.off['frame'], self.off['gt']
        if len(f) >= self.n and len(g) >= self.n:
            of, og = float(np.median(f)), float(np.median(g))
            self.mode = 'stamp' if abs(of - og) < self.tol else 'wall'
            self.offset = of

    @property
    def ready(self):
        return self.mode is not None

    def t(self, stamp, wall):
        if self.mode == 'stamp' and stamp is not None:
            return stamp + self.offset - self.t0
        return wall - self.t0

    def lag(self, stamp, wall):
        """How long ago the frame was taken (stamp mode only, else 0)."""
        if self.mode == 'stamp' and stamp is not None:
            return wall - (stamp + self.offset)
        return 0.0


def build_markers(live, warn, pose, M, MarkerArray, Point, stamp=None, frame_id=FRAME_ID,
                  lifetime_s=0.6, label='car', static=()):
    """Tracks as RViz markers: box (green / red when in a predicted conflict),
    velocity arrow, label, conflict lines and the camera footprint.  Every
    marker expires after lifetime_s, so no DELETEALL is needed (no flicker)."""
    ma = MarkerArray()
    hot = {w[1] for w in warn} | {w[2] for w in warn}

    def mk(ns, i, typ):
        m = M()
        m.header.frame_id = frame_id
        if stamp is not None:
            m.header.stamp = stamp
        m.ns, m.id, m.type, m.action = ns, i, typ, M.ADD
        m.pose.orientation.w = 1.0
        m.lifetime.sec = int(lifetime_s)
        m.lifetime.nanosec = int(round((lifetime_s % 1) * 1e9))
        ma.markers.append(m)
        return m

    def pt(x, y, z):
        q = Point()
        q.x, q.y, q.z = float(x), float(y), float(z)
        return q

    for k, tr in enumerate(live):
        danger = tr.id in hot
        b = mk('car', k, M.CUBE)
        b.pose.position.x, b.pose.position.y, b.pose.position.z = \
            float(tr.pos[0]), float(tr.pos[1]), 1.0
        b.scale.x = b.scale.y = 8.0
        b.scale.z = 3.0
        b.color.r, b.color.g, b.color.b, b.color.a = \
            (1.0, 0.1, 0.1, 0.9) if danger else (0.1, 0.9, 0.1, 0.9)
        a = mk('vel', k, M.ARROW)
        a.scale.x, a.scale.y, a.scale.z = 1.5, 3.5, 0.0
        a.color.r = a.color.g = a.color.b = a.color.a = 1.0
        a.points = [pt(tr.pos[0], tr.pos[1], 2.0),
                    pt(tr.pos[0] + 2.0 * tr.vel[0], tr.pos[1] + 2.0 * tr.vel[1], 2.0)]
        tx = mk('txt', k, M.TEXT_VIEW_FACING)
        tx.pose.position.x, tx.pose.position.y, tx.pose.position.z = \
            float(tr.pos[0]), float(tr.pos[1]), 6.0
        tx.scale.z = 6.0
        tx.color.r = tx.color.g = tx.color.b = tx.color.a = 1.0
        sc = tr.cls_score
        tx.text = (f'#{tr.id} {tr.speed:.1f}m/s' if sc is None
                   else f'#{tr.id} {label} {100 * sc:.0f}% {tr.speed:.1f}m/s')
    for k, w in enumerate(warn):
        ln = mk('warn', k, M.LINE_LIST)
        ln.scale.x = 1.0
        ln.color.r, ln.color.g, ln.color.b, ln.color.a = 1.0, 0.2, 0.0, 0.9
        ln.points = [pt(w[5], w[6], 3.0), pt(w[7], w[8], 3.0)]
    px, py, pz = float(pose[0]), float(pose[1]), float(pose[2])
    hx, hy = (hc.H / 2) * pz / hc.FY, (hc.W / 2) * pz / hc.FX
    fp = mk('footprint', 0, M.LINE_STRIP)
    fp.scale.x = 2.0
    fp.color.r, fp.color.g, fp.color.b, fp.color.a = 1.0, 1.0, 0.0, 0.8
    fp.points = [pt(px + dx, py + dy, 0.5) for dx, dy in
                 ((-hx, -hy), (-hx, hy), (hx, hy), (hx, -hy), (-hx, -hy))]
    c = mk('footprint', 1, M.TEXT_VIEW_FACING)
    c.pose.position.x, c.pose.position.y, c.pose.position.z = px, py, 12.0
    c.scale.z = 10.0
    c.color.r, c.color.g, c.color.b, c.color.a = 1.0, 1.0, 0.0, 1.0
    c.text = f'camera footprint  {len(live)} tracks'
    for k, d in enumerate(static or ()):      # static layer: cyan, flat, labelled
        b = mk('static', k, M.CUBE)
        b.pose.position.x, b.pose.position.y, b.pose.position.z = d['x'], d['y'], 0.5
        b.scale.x = b.scale.y = 6.0
        b.scale.z = 1.0
        b.color.r, b.color.g, b.color.b, b.color.a = 0.1, 0.85, 0.95, 0.8
        tx = mk('static_txt', k, M.TEXT_VIEW_FACING)
        tx.pose.position.x, tx.pose.position.y, tx.pose.position.z = d['x'], d['y'], 6.0
        tx.scale.z = 3.0
        tx.color.r, tx.color.g, tx.color.b, tx.color.a = 0.1, 0.85, 0.95, 1.0
        tx.text = f'parked {label} {d["score"]:.2f}'
    return ma
