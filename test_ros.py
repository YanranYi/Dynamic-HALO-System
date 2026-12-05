#!/usr/bin/env python3
"""
Runs the three ROS scripts (selfcheck, capture, track_live) end to end
without ROS: stand-in rclpy / message modules deliver the synthetic scene
from test_core as real-shaped messages, through each script's own main().

The stand-in messages enforce field types the way rclpy does (a float field
rejects an int, an int field rejects a float or numpy integer), so a message
that would crash under real ROS crashes here too.

Usage:  python3 test_ros.py
"""
import array
import importlib
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import halo_core as hc   # noqa: E402
import test_core as tc   # noqa: E402

FAILS = []


def check(name, ok, detail=''):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        FAILS.append(name)


# ====================================================== typed stand-in messages
class Msg:
    _fields = {}

    def __init__(self):
        for k, (kind, default) in self._fields.items():
            object.__setattr__(self, k, default() if callable(default) else default)

    def __setattr__(self, k, v):
        if k not in self._fields:
            raise AttributeError(f'{type(self).__name__} has no field {k!r}')
        kind = self._fields[k][0]
        if kind == 'float' and not isinstance(v, float):
            raise AssertionError(f"The '{k}' field must be of type 'float' (got {type(v).__name__})")
        if kind == 'int' and (not isinstance(v, int) or isinstance(v, bool)):
            raise AssertionError(f"The '{k}' field must be of type 'int' (got {type(v).__name__})")
        if kind == 'str' and not isinstance(v, str):
            raise AssertionError(f"The '{k}' field must be of type 'str'")
        if kind == 'bytes' and not isinstance(v, (bytes, bytearray, array.array, list)):
            raise AssertionError(f"The '{k}' field must be bytes / array('B')")
        if kind == 'list' and not isinstance(v, list):
            raise AssertionError(f"The '{k}' field must be a list")
        if isinstance(kind, type) and not isinstance(v, kind):
            raise AssertionError(f"The '{k}' field must be {kind.__name__}")
        object.__setattr__(self, k, v)


def msg(name, **fields):
    return type(name, (Msg,), {'_fields': fields})


Time = msg('Time', sec=('int', 0), nanosec=('int', 0))
Header = msg('Header', stamp=(Time, Time), frame_id=('str', ''))
Image = msg('Image', header=(Header, Header), height=('int', 0), width=('int', 0),
            encoding=('str', ''), is_bigendian=('int', 0), step=('int', 0),
            data=('bytes', bytes))
CameraInfo = msg('CameraInfo', header=(Header, Header), height=('int', 0), width=('int', 0),
                 k=('list', lambda: [0.0] * 9))
Point = msg('Point', x=('float', 0.0), y=('float', 0.0), z=('float', 0.0))
Quaternion = msg('Quaternion', x=('float', 0.0), y=('float', 0.0), z=('float', 0.0),
                 w=('float', 1.0))
Pose = msg('Pose', position=(Point, Point), orientation=(Quaternion, Quaternion))
PoseStamped = msg('PoseStamped', header=(Header, Header), pose=(Pose, Pose))
PoseArray = msg('PoseArray', header=(Header, Header), poses=('list', list))
Vector3 = msg('Vector3', x=('float', 0.0), y=('float', 0.0), z=('float', 0.0))
ColorRGBA = msg('ColorRGBA', r=('float', 0.0), g=('float', 0.0), b=('float', 0.0),
                a=('float', 0.0))
Duration = msg('Duration', sec=('int', 0), nanosec=('int', 0))
Marker = msg('Marker', header=(Header, Header), ns=('str', ''), id=('int', 0),
             type=('int', 0), action=('int', 0), pose=(Pose, Pose), scale=(Vector3, Vector3),
             color=(ColorRGBA, ColorRGBA), lifetime=(Duration, Duration),
             points=('list', list), text=('str', ''))
for _k, _v in dict(ARROW=0, CUBE=1, CYLINDER=3, LINE_STRIP=4, LINE_LIST=5,
                   TEXT_VIEW_FACING=9, ADD=0, DELETEALL=3).items():
    setattr(Marker, _k, _v)
MarkerArray = msg('MarkerArray', markers=('list', list))
Float32MultiArray = msg('Float32MultiArray', data=('list', list))
RelevancyMap = msg('RelevancyMap', voxel_num_x=('int', 0), voxel_num_y=('int', 0),
                   origin_x=('float', 0.0), origin_y=('float', 0.0),
                   resolution=('float', 0.0), data=('list', list))


# ====================================================== stand-in rclpy
class Bus:
    """Topic -> callbacks; publishers record what they publish."""

    def __init__(self):
        self.subs, self.sync, self.pubs, self.sent = {}, [], {}, {}
        self.script = None
        self.clock = 0.0

    def deliver(self, topic, m):
        self.sent[topic] = self.sent.get(topic, 0) + 1
        for cb in self.subs.get(topic, []):
            cb(m)


BUS = Bus()


class Publisher:
    def __init__(self, topic):
        self.topic, self.msgs = topic, []

    def publish(self, m):
        self.msgs.append(m)
        self.times = getattr(self, 'times', []) + [BUS.clock]


class Node:
    def __init__(self, name):
        self.name = name

    def create_subscription(self, typ, topic, cb, qos):
        BUS.subs.setdefault(topic, []).append(cb)

    def create_publisher(self, typ, topic, qos):
        p = Publisher(topic)
        BUS.pubs[topic] = p
        return p

    def destroy_node(self):
        pass


class MFSubscriber:
    def __init__(self, node, typ, topic, qos_profile=10):
        self.topic = topic


class Sync:
    def __init__(self, subs, queue, slop):
        self.topics = [s.topic for s in subs]

    def registerCallback(self, cb):
        BUS.sync.append((self.topics, cb))


def spin_once(node, timeout_sec=None):
    try:
        step = next(BUS.script)
    except StopIteration:
        BUS.clock += 1.0
        return
    BUS.clock = step['wall']
    for topic, m in step['msgs']:
        BUS.deliver(topic, m)
    if 'pair' in step:
        c, d = step['pair']
        for topics, cb in BUS.sync:
            cb(c, d)


def install_fake_ros():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m
    mod('rclpy', init=lambda *a, **k: None, ok=lambda: True, spin_once=spin_once,
        shutdown=lambda: None)
    mod('rclpy.node', Node=Node)
    sys.modules['rclpy'].node = sys.modules['rclpy.node']
    mod('sensor_msgs')
    mod('sensor_msgs.msg', Image=Image, CameraInfo=CameraInfo)
    mod('geometry_msgs')
    mod('geometry_msgs.msg', PoseArray=PoseArray, PoseStamped=PoseStamped, Point=Point)
    mod('visualization_msgs')
    mod('visualization_msgs.msg', Marker=Marker, MarkerArray=MarkerArray)
    mod('message_filters', Subscriber=MFSubscriber, ApproximateTimeSynchronizer=Sync)
    mod('std_msgs')
    mod('std_msgs.msg', Float32MultiArray=Float32MultiArray)
    mod('air_sem_gridmap_interfaces')
    mod('air_sem_gridmap_interfaces.msg', RelevancyMap=RelevancyMap)


class FakeTime:
    """time.time() follows the scripted scene clock."""
    @staticmethod
    def time():
        return BUS.clock


# ====================================================== the scene as messages
STAMP0 = 1700000000.0


def stamp(t):
    s = Time()
    s.sec = int(STAMP0 + t)
    s.nanosec = int(round(((STAMP0 + t) % 1) * 1e9)) % 1000000000
    return s


def image(arr, enc, t):
    m = Image()
    m.header.stamp = stamp(t)
    m.height, m.width = int(arr.shape[0]), int(arr.shape[1])
    m.encoding = enc
    m.step = int(arr.shape[1] * (3 if arr.ndim == 3 else arr.itemsize))
    m.data = array.array('B', np.ascontiguousarray(arr).tobytes())
    return m


def pose_msg(t):
    m = PoseStamped()
    m.header.stamp = stamp(t)
    m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, tc.POSE)
    return m


def gt_msg(pos, t):
    m = PoseArray()
    m.header.stamp = stamp(t)
    for x, y in pos:
        p = Pose()
        p.position.x, p.position.y, p.position.z = float(x), float(y), 30.0
        m.poses.append(p)
    return m


def info_msg():
    m = CameraInfo()
    m.width, m.height = hc.W, hc.H
    m.k = [hc.FX, 0.0, hc.CX, 0.0, hc.FY, hc.CY, 0.0, 0.0, 1.0]
    return m


GRID = hc.GridGeom(-30.0, -270.0, 1.0, 260, 300)


def grid_msg_at(t):
    """A HALO-like grid: -1 unobserved, a value per observed cell that encodes
    its own world position, so the capture's crop can be checked exactly."""
    g = np.full((GRID.nx, GRID.ny), -1.0, np.float32)
    g[60:200, 40:260] = 0.2
    g[100, 120] = 0.9            # world (70.5, -149.5)
    m = RelevancyMap()
    m.voxel_num_x, m.voxel_num_y = GRID.nx, GRID.ny
    m.origin_x, m.origin_y, m.resolution = GRID.ox, GRID.oy, GRID.res
    m.data = g.ravel().tolist()
    return m


def scene_script(seconds, depth_enc='32FC1', grids=False, seed=9):
    rng = np.random.default_rng(seed)
    yield dict(wall=0.0, msgs=[(r.INFO_TOPIC, info_msg())])
    next_grid = 0.0
    for k in range(int(seconds * tc.RATE)):
        t = k / tc.RATE
        rgb, depth, pos = tc.render(t, rng)
        msgs = [(r.POSE_TOPIC, pose_msg(t)), (r.GT_TOPIC, gt_msg(pos, t))]
        if grids and t >= next_grid:
            next_grid = t + 1 / 1.5
            msgs.append((r.GRID_TOPIC, grid_msg_at(t)))
        if depth_enc == '32FC1':
            dm = image(depth.astype(np.float32), '32FC1', t)
        else:
            dm = image((np.round(depth * 1000) % 65536).astype(np.uint16), '16UC1', t)
        step = dict(wall=1.0 + t + 0.02, msgs=msgs, pair=(image(rgb, 'rgb8', t), dm))
        yield step


def fresh(script):
    BUS.subs, BUS.sync, BUS.pubs, BUS.sent = {}, [], {}, {}
    BUS.script = script
    BUS.clock = 0.0


def load_script(name):
    mod = importlib.import_module(name)
    mod.time = FakeTime
    return mod


MockEncoder = tc.MockSemEncoder


# ====================================================== tests
def test_rosio():
    print('\n[rosio] 编解码与网格裁剪')
    rgb = np.random.default_rng(0).integers(0, 255, (hc.H, hc.W, 3)).astype(np.uint8)
    a, note = r.image_to_numpy(image(rgb, 'rgb8', 0))
    check('rgb8 解码一致, 可写', np.array_equal(a, rgb) and a.flags.writeable)
    a, _ = r.image_to_numpy(image(rgb[..., ::-1].copy(), 'bgr8', 0))
    check('bgr8 转成 RGB', np.array_equal(a, rgb))
    pad = np.zeros((hc.H, hc.W * 3 + 8), np.uint8)
    pad[:, :hc.W * 3] = rgb.reshape(hc.H, -1)
    m = image(pad, 'rgb8', 0)
    m.width, m.step = hc.W, hc.W * 3 + 8
    check('行尾有填充 (step > width*3) 也对', np.array_equal(r.image_to_numpy(m)[0], rgb))
    d = np.full((hc.H, hc.W), 119.92, np.float32)
    a, note = r.image_to_numpy(image(d, '32FC1', 0))
    check('32FC1 原样是米', np.allclose(a, 119.92) and note == '')
    a, note = r.image_to_numpy(image((np.round(d * 1000) % 65536).astype(np.uint16), '16UC1', 0))
    check('16UC1 被标出来 (120 m 时绕回)', note != '' and abs(float(a[0, 0]) - 54.384) < 0.01,
          f'{a[0, 0]:.3f} m, {note}')
    img = r.numpy_to_image(rgb, Image, stamp(1.0))
    check('发布图像: data 是 array("B"), rgb8, 尺寸对',
          isinstance(img.data, array.array) and img.data.typecode == 'B' and
          img.encoding == 'rgb8' and (img.width, img.height, img.step) == (hc.W, hc.H, hc.W * 3))
    geom, G = r.grid_msg(grid_msg_at(0))
    check('网格: -1 变 NaN, 尺寸对', G.shape == (GRID.nx, GRID.ny) and np.isnan(G[0, 0]))
    dst = r.footprint_geom(np.array(tc.POSE), 1.0)
    C = r.resample_grid(geom, G, dst)
    ix = int(round((70.0 - dst.ox) / dst.res))
    iy = int(round((-150.0 - dst.oy) / dst.res))
    check('裁剪后世界坐标 (70.5, -149.5) 处仍是 0.9', abs(C[ix, iy] - 0.9) < 1e-6,
          f'窗口 {dst.nx}x{dst.ny} 原点 ({dst.ox}, {dst.oy})')
    hx = (hc.H / 2) * tc.POSE[2] / hc.FY
    check('裁剪窗口盖住整个画面', dst.ox <= tc.POSE[0] - hx and dst.ox + dst.nx * dst.res >= tc.POSE[0] + hx)
    tb = r.TimeBase(n=3)
    for i in range(3):
        tb.observe('frame', 100.0 + i, 5.0 + i + 0.01)
        tb.observe('gt', 100.0 + i, 5.0 + i + 0.02)
    check('时钟: 帧和真值偏移一致 -> 用时间戳', tb.mode == 'stamp')
    check('时钟: 时间从第一次收到算起', abs(tb.t(101.0, 99.0) - 1.0) < 0.05, f'{tb.t(101.0, 99.0):.3f}')
    tb2 = r.TimeBase(n=3)
    for i in range(3):
        tb2.observe('frame', 100.0 + i, 5.0 + i)
        tb2.observe('gt', 50.0 + i, 5.0 + i)
    check('时钟: 偏移不一致 -> 用墙钟', tb2.mode == 'wall')
    tb3 = r.TimeBase()
    tb3.observe('gt', None, 1.0)
    check('时钟: 没有时间戳 -> 用墙钟', tb3.mode == 'wall')


def test_selfcheck():
    print('\n[selfcheck] 正常场景应全部通过; 16UC1 深度必须 FAIL')
    sc = load_script('selfcheck')
    fresh(scene_script(30.0, grids=True))
    lines = []
    sc.report = (lambda f: (lambda R, log=print: f(R, log=lines.append)))(sc.report)
    n = sc.main(['--secs', '30'])
    print('\n'.join('      ' + x for x in lines))
    live = [x for x in lines if 'FAIL' in x and '模块' not in x and 'config' not in x]
    check('话题检查全部通过 (正常场景)', not live, '; '.join(live))
    check('投影约定 PASS', any('PASS' in x and '投影约定' in x for x in lines))
    check('内参 PASS', any('PASS' in x and '内参' in x for x in lines))
    check('网格 PASS', any('PASS' in x and 'HALO 网格' in x for x in lines))
    lines.clear()
    fresh(scene_script(30.0, depth_enc='16UC1'))
    sc.main(['--secs', '30'])
    check('16UC1 深度: 深度编码 FAIL', any('FAIL' in x and '深度编码' in x for x in lines))
    check('16UC1 深度: 深度 = 高度 FAIL', any('FAIL' in x and '深度 = 飞行高度' in x for x in lines))


def test_capture_and_analyze(tmp):
    print('\n[capture -> analyze] 录 60 s, 文件格式与 analyze 对得上')
    cp = load_script('capture')
    out = os.path.join(tmp, 'capture.npz')
    fresh(scene_script(60.0, grids=True))
    data = cp.main(['--secs', '60', '--every', '5', '--out', out])
    import analyze as an
    cap = an.load(out)
    check('帧数 = 60 / 5', len(cap['frame_t']) == 12, f'{len(cap["frame_t"])}')
    check('彩色/深度 形状与类型', cap['rgb'].shape == (12, hc.H, hc.W, 3) and
          cap['rgb'].dtype == np.uint8 and cap['depth'].dtype == np.float32)
    check('收到的每条真值都录下, 5 辆车', cap['gt_xy'].shape[1:] == (5, 2) and
          len(cap['gt_t']) == BUS.sent[r.GT_TOPIC], f'{cap["gt_xy"].shape} / 发出 {BUS.sent[r.GT_TOPIC]}')
    check('收到的每张网格都录下', len(cap['grid_t']) == BUS.sent[r.GRID_TOPIC],
          f'{len(cap["grid_t"])} / 发出 {BUS.sent[r.GRID_TOPIC]}')
    g = cap['geom']
    ix, iy = int(round((70.0 - g.ox) / g.res)), int(round((-150.0 - g.oy) / g.res))
    check('网格裁剪保留了世界坐标', abs(float(cap['grids'][0][ix, iy]) - 0.9) < 1e-3)
    check('网格未观测是 NaN', bool(np.isnan(cap['grids'][0]).any()))
    check('位姿 = 场景位姿', np.allclose(cap['pose'], tc.POSE))
    check('版本号写进文件', str(data['version']) == hc.VERSION)

    class Enc:
        def relevancy_many(self, rgb, sets):
            return {k: tc.make_relevancy(0.0) for k in sets}

        def relevancy_tiled(self, rgb, prompts=None):
            return tc.make_relevancy(0.0)
    try:
        R = an.run_analysis(cap, Enc(), os.path.join(tmp, 'an'),
                            {'ours': ['a'], 'plain': ['b']}, log=lambda *a: None)
        check('analyze 能把 capture 的文件跑完', 'parked_count' in R,
              f'停放车辆 {R["parked_count"]} (场景里 {len(tc.PARKED)})')
    except Exception as ex:
        import traceback
        traceback.print_exc()
        check('analyze 能把 capture 的文件跑完', False, repr(ex))


class Pump:
    """Stands in for the receive thread: every message whose arrival time has
    come is delivered, whatever the main thread is doing."""

    def __init__(self, script):
        self.script, self.pending = script, None

    def __call__(self):
        while True:
            if self.pending is None:
                self.pending = next(self.script, None)
                if self.pending is None:
                    return
            if self.pending['wall'] > BUS.clock:
                return
            step, self.pending = self.pending, None
            now, BUS.clock = BUS.clock, step['wall']   # the receive thread sees it on arrival
            for topic, m in step['msgs']:
                BUS.deliver(topic, m)
            if 'pair' in step:
                for topics, cb in BUS.sync:
                    cb(*step['pair'])
            BUS.clock = now


def idle(dt):
    BUS.clock += dt


def test_mask_node():
    print('\n[mask_node] 屏蔽圆必须盖住行驶车辆, 放过停放车辆')
    mn = load_script('mask_node')
    fresh(scene_script(30.0))
    mn.main(['--secs', '30'])
    msgs = BUS.pubs[mn.MASK_TOPIC].msgs
    check('发布了屏蔽消息', len(msgs) > 100, f'{len(msgs)} 条')
    cover = tot = parked_hits = parked_ok = 0
    for m in msgs[len(msgs) // 2:]:
        arr = np.array(m.data, np.float32).reshape(-1, 6)
        if not len(arr):
            continue
        t_scene = float(arr[0, 5]) - 1.02      # scene_script: wall = 1.0 + t + 0.02
        pos = np.array([(x0 + vx * t_scene, y0 + vy * t_scene)
                        for x0, y0, vx, vy in tc.MOVING])
        for x, y in pos:
            if not hc.in_view(x, y, np.array(tc.POSE, float), margin=40):
                continue
            tot += 1
            d = np.hypot(arr[:, 0] - x, arr[:, 1] - y)
            cover += bool((d <= arr[:, 4] + 1.0).any())
        for px, py in tc.PARKED:
            d = np.hypot(arr[:, 0] - px, arr[:, 1] - py)
            if (d < 2.0).any():
                parked_hits += 1
                # v2.10 keeps a circle --memory s after the car moved on, so
                # a circle near a parked car is fine if any mover passed
                # within 6 m at ANY time in the last memory window
                ts = np.arange(max(0.0, t_scene - 22.0), t_scene + 0.01, 0.25)
                past = np.array([[(x0 + vx * s, y0 + vy * s) for s in ts]
                                 for x0, y0, vx, vy in tc.MOVING])
                if np.hypot(past[..., 0] - px, past[..., 1] - py).min() < 6.0:
                    parked_ok += 1
    check('行驶车辆被圆覆盖 >= 90%', cover / max(tot, 1) >= 0.90,
          f'{100 * cover / max(tot, 1):.1f}% ({cover}/{tot})')
    check('停放车辆处出现的圆全部可归因于路过的车', parked_hits == parked_ok,
          f'{parked_hits} 次, 可解释 {parked_ok} 次')
    viz = BUS.pubs[mn.VIZ_TOPIC].msgs
    check('RViz 圆柱同步发布', len(viz) == len(msgs) and
          all(k.type == Marker.CYLINDER for k in viz[-1].markers))


def test_mask_instant():
    print('\n[mask_node 即时屏蔽] 前景团块不等确认就挡: 车进画面的头一秒不再漏')
    mn = load_script('mask_node')
    trail = []
    rows = mn.instant_rows(trail, [(10.0, 20.0, 3.0)], 100.0, 2.0, 0.8)
    check('团块圆: 位置照搬, 半径 = 半对角线 + 余量, 速度 0',
          rows == [(10.0, 20.0, 0.0, 0.0, 5.0, 100.0)], str(rows))
    rows = mn.instant_rows(trail, [(12.0, 20.0, 3.0)], 100.5, 2.0, 0.8)
    check('尾迹: 0.8 s 内的旧圆一起发', len(rows) == 2)
    rows = mn.instant_rows(trail, [], 101.0, 2.0, 0.8)
    check('尾迹: 超过 0.8 s 的圆丢掉', len(rows) == 1 and rows[0][0] == 12.0, str(rows))

    def run(extra):
        fresh(scene_script(12.0))
        mn.main(['--secs', '12'] + extra)
        pub = BUS.pubs[mn.MASK_TOPIC]
        return list(zip(pub.times, pub.msgs))

    def coverage(sent, t_from, t_to):
        cov = tot = 0
        for wall, m in sent:
            t = wall - 1.02                       # scene_script: wall = 1.0 + t + 0.02
            if not (t_from <= t < t_to):
                continue
            arr = np.array(m.data, np.float32).reshape(-1, 6)
            for x0, y0, vx, vy in tc.MOVING:
                x, y = x0 + vx * t, y0 + vy * t
                if not hc.in_view(x, y, np.array(tc.POSE, float), margin=40):
                    continue
                tot += 1
                cov += bool(len(arr)) and bool(
                    (np.hypot(arr[:, 0] - x, arr[:, 1] - y) <= arr[:, 4] + 1.0).any())
        return cov / max(tot, 1)

    on, off = run([]), run(['--no-instant'])
    t0 = on[0][0] - 1.02                          # first frame after background warm-up
    c_on, c_off = coverage(on, t0, t0 + 1.0), coverage(off, t0, t0 + 1.0)
    check('头一秒: 即时屏蔽盖住 >= 90% 的行驶车辆', c_on >= 0.9, f'{100 * c_on:.0f}%')
    check('头一秒: 只靠确认跟踪时明显漏 (对照)', c_off < c_on - 0.3,
          f'关 {100 * c_off:.0f}% -> 开 {100 * c_on:.0f}%')
    check('之后也全程盖住 (>= 95%)', coverage(on, t0 + 1.0, 99) >= 0.95,
          f'{100 * coverage(on, t0 + 1.0, 99):.0f}%')
    near_parked = 0
    for wall, m in on:
        t = wall - 1.02
        arr = np.array(m.data, np.float32).reshape(-1, 6)
        ins = arr[(arr[:, 2] == 0) & (arr[:, 3] == 0)] if len(arr) else arr
        for px, py in tc.PARKED:
            if len(ins) and (np.hypot(ins[:, 0] - px, ins[:, 1] - py) < 2.0).any():
                ts = np.arange(max(0.0, t - 1.5), t + 0.01, 0.1)
                past = np.array([[(x0 + vx * s, y0 + vy * s) for s in ts]
                                 for x0, y0, vx, vy in tc.MOVING])
                if np.hypot(past[..., 0] - px, past[..., 1] - py).min() >= 8.0:
                    near_parked += 1
    check('停放车辆从不被即时屏蔽误挡 (它们在背景里)', near_parked == 0, f'{near_parked} 次')


def test_mask_memory():
    print('\n[mask_node 记忆] 动过的目标持续屏蔽, 临停不算静态 (纯逻辑)')
    mn = load_script('mask_node')
    last = {1: [100.0, 10.0, 0.0, 5.0, 0.0, 100.0]}      # seen+moving at t=100
    cs = mn.circles_of(last, 100.5, 6.0, 2.0, 20.0)
    check('新鲜跟踪: 圆心随 Kalman 外推、带速度',
          len(cs) == 1 and abs(cs[0][0] - 12.5) < 1e-9 and cs[0][2] == 5.0 and
          abs(cs[0][4] - 7.5) < 1e-9, str(cs))
    cs = mn.circles_of(last, 105.0, 6.0, 2.0, 20.0)      # lost for 5 s
    check('丢失后冻结在最后外推点、速度清零 (消费端不再外推)',
          len(cs) == 1 and abs(cs[0][0] - 20.0) < 1e-9 and
          cs[0][2] == 0.0 and cs[0][3] == 0.0, str(cs))
    check('记忆期内一直在', len(mn.circles_of(last, 119.9, 6.0, 2.0, 20.0)) == 1)
    check('最后一次动过 20 s 后才放行',
          len(mn.circles_of(last, 120.1, 6.0, 2.0, 20.0)) == 0 and not last)
    last = {2: [200.0, 30.0, -40.0, 0.0, 0.0, 190.0]}    # tracked, stopped 10 s ago
    cs = mn.circles_of(last, 200.0, 6.0, 2.0, 20.0)
    check('临停目标 (最近动过) 原地圈住', len(cs) == 1 and cs[0][0] == 30.0 and
          cs[0][4] == 6.0, str(cs))
    check('停稳超过记忆期即视为静态, 放行进地图',
          len(mn.circles_of(last, 210.5, 6.0, 2.0, 20.0)) == 0)


def test_find(tmp):
    print('\n[find 任务] 一条 "find a car": 停着的从静态层报, 开着的从动态层报')
    import json
    tl = load_script('track_live')
    tl.free_vram_mib = lambda: None
    sys.modules['halo_encoder'] = types.SimpleNamespace(HaloEncoder=MockEncoder)
    lab = os.path.join(tmp, 'parked.json')
    with open(lab, 'w') as f:
        json.dump({'parked_xy': [list(p) for p in tc.PARKED]}, f)

    def run(text, name, extra=()):
        fresh(scene_script(20.0))
        pump = Pump(BUS.script)
        BUS.script = iter(())
        lines = []
        real = tl.summarize
        tl.summarize = lambda node, secs, log=print: real(node, secs, log=lines.append)
        try:
            S = tl.main(['--instruct', text, '--secs', '21', '--parked', lab,
                         '--out', os.path.join(tmp, name), '--image-hz', '0'] + list(extra),
                        _pump=pump, _idle=idle)
        finally:
            tl.summarize = real
        print('\n'.join('      ' + x for x in lines if x.strip() and
                        ('查找' in x or '层' in x or '对照' in x)))
        return S, BUS.pubs[r.MARKER_TOPIC].msgs

    S, mk = run('find a car', 'find_any')
    st = S.get('static', {})
    check('动态层: 开着的车照常跟上 (召回 > 90%)', S.get('recall', 0) > 0.9,
          f'{100 * S.get("recall", 0):.1f}%')
    check('静态层 (2.3 m 细网格, 默认): 4 辆停放车至少找到 3 辆 (±5 m)', st.get('recall_5m', 0) >= 0.75,
          f'{100 * st.get("recall_5m", 0):.0f}%')
    # Precision is REPORTED here, not asserted.  In this synthetic scene
    # buildings cover < 5 % of the image, so AutoBG rarely picks a building
    # word and roofs get a mid-range "car vs road" probability that sits on
    # the half-way line; which side it lands on depends on which warm-up
    # frames the earlier tests left behind (measured: 31-100 % by test order).
    # A mock artefact -- the real scene picks 'building' / 'rooftop' -- so it
    # is not tuned away.  Precision under a controlled multi-modal background
    # is asserted in test_core.test_static_layer; on real data, check_static.py.
    print(f'      (仅供参考, 不判定) 静态层精度 {100 * st.get("precision_5m", 0):.0f}%, '
          f'共 {st.get("count")} 处 -- 模拟场景楼太少, 精度随测试顺序波动')
    paths = np.array([[(x0 + vx * s, y0 + vy * s) for s in np.arange(0, 20, 0.5)]
                      for x0, y0, vx, vy in tc.MOVING]).reshape(-1, 2)
    # a ghost = a find on a mover's path, away from parked cars AND from the
    # static structures (roofs / wall), which are the mock's known ambiguous
    # finds (see the precision note above) and can sit next to a lane
    struct = list(tc.BUILDINGS) + [tc.WALL]

    def near_struct(x, y, pad=8.0):
        return any(abs(x - b[0]) <= b[2] / 2 + pad and abs(y - b[1]) <= b[3] / 2 + pad
                   for b in struct)
    ghost = [d for d in st.get('items', [])
             if np.hypot(paths[:, 0] - d['x'], paths[:, 1] - d['y']).min() < 4.0 and
             np.hypot(*(np.array(tc.PARKED) - [d['x'], d['y']]).T).min() > 6.0 and
             not near_struct(d['x'], d['y'])]
    check('静态层里没有开过的车留下的影子 (屏蔽生效)', not ghost,
          f'{len(ghost)} 处 ' + ' '.join(f'({d["x"]:.0f},{d["y"]:.0f}) s={d["score"]:.2f}'
                                        for d in ghost))
    last = mk[-1].markers
    check('RViz: 同一帧里既有跟踪框又有停放车标记',
          any(m.ns == 'car' for m in last) and any(m.ns == 'static' for m in last))
    check('不判关系: find 任务不出碰撞预警', not S.get('collision') and
          os.path.exists(os.path.join(tmp, 'find_any', 'static.csv')))

    S2, mk2 = run('find parked cars', 'find_static')
    last = mk2[-1].markers
    check('"find parked cars": 只报静态层', any(m.ns == 'static' for m in last) and
          not any(m.ns == 'car' for m in last))
    S3, mk3 = run('find a moving car', 'find_moving')
    last = mk3[-1].markers
    check('"find a moving car": 只报动态层', any(m.ns == 'car' for m in last) and
          not any(m.ns == 'static' for m in last) and 'static' not in S3)


def test_track_live(tmp, kind, proc_s, use_instruct=False):
    """proc_s = simulated processing time per frame.  0.135 s is what the
    hybrid front-end took on the real GPU, slower than the 8.7 Hz camera:
    the case where the old version let ground truth fall seconds behind."""
    print(f'\n[track_live --det {kind}] 20 s 场景, 走完整 main(), 每帧处理 {1000 * proc_s:.0f} ms')
    tl = load_script('track_live')
    tl.free_vram_mib = lambda: None          # offline test: ignore the real GPU
    if kind in ('hybrid', 'relevancy'):
        sys.modules['halo_encoder'] = types.SimpleNamespace(HaloEncoder=MockEncoder)
    fresh(scene_script(20.0))
    pump = Pump(BUS.script)
    BUS.script = iter(())
    real_process = tl.fe.Pipeline.process

    def slow_process(self, *a):          # processing takes proc_s of (scene) time
        BUS.clock += proc_s
        pump()                           # messages keep arriving while the model runs
        return real_process(self, *a)
    tl.fe.Pipeline.process = slow_process
    out = os.path.join(tmp, f'{kind}_{int(1000 * proc_s)}')
    gif = os.path.join(tmp, f'{kind}.gif')
    lines = []
    real = tl.summarize
    tl.summarize = lambda node, secs, log=print: real(node, secs, log=lines.append)
    args = (['--instruct', 'find where 2 cars may collide'] if use_instruct
            else ['--det', kind])
    try:
        S = tl.main(args + ['--secs', '21', '--out', out, '--gif', gif],
                    _pump=pump, _idle=idle)
    finally:
        tl.summarize = real
        tl.fe.Pipeline.process = real_process
    print('\n'.join('      ' + x for x in lines if x.strip()))
    check('时钟用了时间戳', S['clock'] == 'stamp')
    sent = BUS.sent[r.GT_TOPIC]
    check('真值一条不少地收到 (接收不被处理卡住)', S['gt_msgs'] == sent, f'{S["gt_msgs"]} / {sent}')
    exp = min(tc.RATE, 1 / proc_s) if proc_s else tc.RATE
    check(f'处理频率 ~{exp:.1f} Hz', abs(S['rate_hz'] - exp) < 1.0, f'{S["rate_hz"]:.1f} Hz')
    check('帧从到达到处理完 < 0.3 s (只处理最新帧, 不排队)',
          S['age_ms_p95'] < 300 and S['age_ms_med'] >= 1000 * proc_s - 1,
          f'95% {S["age_ms_p95"]:.0f} ms')
    if proc_s > 1 / tc.RATE:
        check('处理不过来的帧被更新的帧取代, 而不是排队', S['replaced'] > 0,
              f'收到 {S["received"]}, 被取代 {S["replaced"]}')
    check('检测召回 > 90%', S.get('recall', 0) > 0.9, f'{100 * S.get("recall", 0):.1f}%')
    check('没有远离车辆的假 track (< 5%)', S.get('false_track_share', 1) < 0.05,
          f'{100 * S.get("false_track_share", 1):.1f}%')
    lim = 0.5 if kind == 'depth' else 2.0    # camera blobs carry the attached shadow
    check(f'位置误差按"帧到达时刻"的真值评, 处理再慢也不虚高 (< {lim} m)',
          S.get('pos_err_med', 9) < lim, f'{S.get("pos_err_med", 9):.2f} m')
    check('输出文件', all(os.path.exists(os.path.join(out, f))
                         for f in ('tracks.csv', 'alerts.csv', 'summary.json')) and os.path.exists(gif))
    mk = BUS.pubs[r.MARKER_TOPIC].msgs
    check('发布了 MarkerArray, frame = map',
          len(mk) > 50 and all(m.header.frame_id == 'map' for m in mk[-1].markers))
    im = BUS.pubs[r.IMAGE_TOPIC].msgs
    hz = len(im) / S['span_s']
    check('标注画面频率在 2.5-5 Hz (相机 8.7 Hz 时每隔一帧发一张)', 2.5 <= hz <= 5.0,
          f'{len(im)} 张 / {S["span_s"]:.1f} s = {hz:.1f} Hz, 处理 {S["rate_hz"]:.1f} Hz')
    c5 = S['collision']['本系统_5m']
    check('碰撞预测: 抓到 A/B, 无误报', c5['recall'] == 1.0 and c5['precision'] == 1.0,
          f'精确率 {100 * c5["precision"]:.0f}%, 召回 {100 * c5["recall"]:.0f}%, '
          f'提前 {c5["lead_med"]:.1f} s')
    if kind == 'hybrid':
        check('track 带"是车"得分', any(m.text.startswith('#') and ' car ' in m.text
                                        for ma in mk[-20:] for m in ma.markers if m.ns == 'txt'))


def test_gt_alignment():
    print('\n[track_live.gt_near] 评分必须用"帧到达时刻"的真值, 不是处理完时最新的')
    tl = load_script('track_live')
    node = object.__new__(tl.Live)           # only gt_near is exercised
    node.gt_raw = [(None, 10.0 + 0.1 * i, np.array([[float(i), 0.0]])) for i in range(50)]
    check('取与到达时刻最近的一条', float(node.gt_near(12.31)[0, 0]) == 23.0,
          f'{float(node.gt_near(12.31)[0, 0]):g}')
    check('处理期间又到了 2 秒的新真值, 仍取到达时刻的那条',
          float(node.gt_near(11.0)[0, 0]) == 10.0, f'{float(node.gt_near(11.0)[0, 0]):g}')
    check('到达时刻早于一切真值时取最早的', float(node.gt_near(0.0)[0, 0]) == 0.0)
    check('到达时刻晚于一切真值时取最新的', float(node.gt_near(99.0)[0, 0]) == 49.0)


def main():
    global r
    print(f'test_ros {hc.VERSION}')
    install_fake_ros()
    import rosio
    r = rosio
    test_rosio()
    test_gt_alignment()
    test_mask_node()
    test_mask_instant()
    test_mask_memory()
    test_selfcheck()
    with tempfile.TemporaryDirectory() as tmp:
        test_capture_and_analyze(tmp)
        test_track_live(tmp, 'depth', 0.0)
        test_track_live(tmp, 'hybrid', 0.0, use_instruct=True)   # 整句指令进, 预警出
        test_track_live(tmp, 'hybrid', 0.135)
        test_find(tmp)
    print()
    print('全部通过' if not FAILS else f'失败 {len(FAILS)} 项: ' + ', '.join(FAILS))
    sys.exit(len(FAILS))


r = None
if __name__ == '__main__':
    main()
