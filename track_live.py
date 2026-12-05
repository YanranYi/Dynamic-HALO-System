#!/usr/bin/env python3
"""
track_live -- find moving vehicles, track them, warn when two may collide.

Live in RViz:
  /car_tracks         MarkerArray (frame 'map'): green box = tracked vehicle,
                      red = in a predicted conflict, white arrow = 2 s of motion,
                      orange line = the pair, yellow = camera footprint
  /car_tracks/image   the drone's camera image with the same drawn on it
                      (RViz: Add -> By topic -> /car_tracks/image -> Image)

Front-ends (--det), see frontends.py:
  hybrid     camera only: motion finds it, HALO relevancy says it is a car  <- the method
  color      camera only: motion alone (finds shadows/clutter too)
  relevancy  camera only: HALO relevancy alone
  depth      simulator depth (an upper bound; not available on a real drone)

hybrid / relevancy load HALO's encoder and need ~4 GB of GPU memory: stop
HALO's own mapping node first (pkill -f sem_gridmap_node).

Timing: messages are received on their own thread, which the (slow) per-frame
processing never blocks.  Every message is timestamped the moment it arrives,
and the processing always takes the NEWEST frame (older unprocessed frames are
replaced, counted, not queued).  So a frame and the ground truth it is scored
against are never seconds apart, however slow the encoder is.

At the end it scores itself against the simulator's ground truth and writes
<out>/tracks.csv, alerts.csv, summary.json (and the GIF if --gif).

A single instruction does everything (the parser picks object + predicate,
AutoBG grounds the object with no background words):
  python3 track_live.py --instruct "find where 2 cars may collide" --secs 240
  python3 track_live.py --instruct "watch for cars near each other" --secs 240

Usage:
  python3 track_live.py --det hybrid --secs 240
  python3 track_live.py --det depth --secs 240 --gif /root/halo/v2_results/depth.gif
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc   # noqa: E402
import frontends as fe   # noqa: E402
import instruct          # noqa: E402
import llm_instruct      # noqa: E402

PARKED_DEFAULT = '/root/halo/v2_results/analysis/results.json'
import halo_viz          # noqa: E402
import rosio             # noqa: E402

import rclpy                                                       # noqa: E402
from rclpy.node import Node                                        # noqa: E402
from sensor_msgs.msg import Image                                  # noqa: E402
from geometry_msgs.msg import PoseArray, PoseStamped, Point        # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray             # noqa: E402
import message_filters                                             # noqa: E402

D_TRUE = (3.0, 5.0, 8.0)       # "the two cars really came this close" thresholds (m)


def free_vram_mib():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free',
                              '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0])
    except Exception:
        return None


class Live(Node):
    def __init__(self, pipe, a):
        super().__init__('track_live')
        self.pipe, self.a = pipe, a
        c = message_filters.Subscriber(self, Image, rosio.COLOR_TOPIC, qos_profile=2)
        d = message_filters.Subscriber(self, Image, rosio.DEPTH_TOPIC, qos_profile=2)
        message_filters.ApproximateTimeSynchronizer([c, d], 10, 0.05).registerCallback(self.cb)
        self.create_subscription(PoseStamped, rosio.POSE_TOPIC, self.cb_pose, 10)
        self.create_subscription(PoseArray, rosio.GT_TOPIC, self.cb_gt, 50)
        self.pub = self.create_publisher(MarkerArray, rosio.MARKER_TOPIC, 1)
        self.impub = self.create_publisher(Image, rosio.IMAGE_TOPIC, 1)
        self.tb = rosio.TimeBase(mode=a.clock)
        self.pose, self.poses = None, []
        self.gt_raw, self.gt_last = [], None
        self.warn_all, self.alerts, self.rows = [], [], []
        self.static_last, self.static_n = [], []
        self.recs, self.trk_err, self.speeds = [], [], []
        self.nframe = self.n_stale = self.n_wait = 0
        self.gif, self.gif_last = [], -1e9
        self.im_last, self.print_last = -1e9, -1e9
        self.checked = False
        self.t_first = self.t_last = None
        self.lock = threading.Lock()
        self.latest = None                 # newest unprocessed (wall, stamp, color, depth)
        self.n_recv = self.n_replaced = 0
        self.age_ms = []                   # arrival -> processing finished
        self.t_start = time.time()

    # ---------------------------------------------------------------- inputs
    def cb_pose(self, m):
        self.pose = rosio.pose_xyz(m)
        self.poses.append(self.pose)

    def cb_gt(self, m):
        wall = time.time()
        s = rosio.stamp_s(m)
        self.tb.observe('gt', s, wall)
        xy = rosio.gt_xy(m)
        self.gt_raw.append((s, wall, xy))
        self.gt_last = xy

    def gt_near(self, wall):
        """Ground truth from the moment the frame ARRIVED.  self.gt_last may
        already be ~0.2 s newer (the receive thread kept appending while the
        model ran), which at 7.5 m/s would smear every comparison by ~1.5 m."""
        g = self.gt_raw
        best_d, best_xy = None, None
        for i in range(len(g) - 1, -1, -1):
            d = abs(g[i][1] - wall)
            if best_d is None or d < best_d:
                best_d, best_xy = d, g[i][2]
            elif d > best_d + 1.0:       # walked past the minimum; stop
                break
        return best_xy

    def first_frame_checks(self, cmsg, dmsg):
        rgb, _ = rosio.image_to_numpy(cmsg)
        if rgb.shape[:2] != (hc.H, hc.W):
            raise SystemExit(f'相机分辨率是 {rgb.shape[1]}x{rgb.shape[0]}, 本程序的内参按 '
                             f'{hc.W}x{hc.H} 写死, 不能继续')
        if self.pipe.use_depth:
            dep, note = rosio.image_to_numpy(dmsg)
            if note:
                raise SystemExit(f'深度是 {dmsg.encoding} ({note}); 120 m 高度下全错, '
                                 '先把深度改成 32FC1 (selfcheck.py 会查)')
        print(f'时钟: {"消息时间戳" if self.tb.mode == "stamp" else "处理时的墙钟"}'
              f'   (帧与真值用同一个时钟)')
        self.checked = True

    # ------------------------------------------------------------- per frame
    def cb(self, cmsg, dmsg):
        """Receive thread: only note the arrival time and keep the newest pair."""
        wall = time.time()
        s = rosio.stamp_s(cmsg)
        self.tb.observe('frame', s, wall)
        with self.lock:
            if self.latest is not None:
                self.n_replaced += 1
            self.latest = (wall, s, cmsg, dmsg)
            self.n_recv += 1

    def step(self):
        """Main thread: process the newest frame if there is one."""
        with self.lock:
            item, self.latest = self.latest, None
        if item is None:
            return False
        self.process(*item)
        return True

    def process(self, wall, s, cmsg, dmsg):
        if not self.tb.ready or self.pose is None or self.gt_last is None:
            self.n_wait += 1
            return
        if not self.checked:
            self.first_frame_checks(cmsg, dmsg)
        if time.time() - wall > self.a.max_lag:      # waited too long (should not happen)
            self.n_stale += 1
            return
        t = self.tb.t(s, wall)
        rgb, _ = rosio.image_to_numpy(cmsg)
        depth = rosio.image_to_numpy(dmsg)[0] if self.pipe.use_depth else None
        pose = self.pose.copy()
        out = self.pipe.process(t, rgb, depth, pose)
        if out is None:
            if t - self.print_last >= 2.0:
                self.print_last = t
                print(f't={t:6.1f}  建背景模型 ...')
            return
        self.nframe += 1
        if self.t_first is None:
            self.t_first = t
        self.t_last = t
        live, warn = out['live'], out['warnings']
        self.warn_all += warn
        if out.get('static') is not None:
            self.static_last = out['static']
            self.static_n.append(len(out['static']))
        show_live = [] if self.a.find == 'static' else live
        show_static = [] if self.a.find in (None, 'moving') else self.static_last
        for w in out['alerts']:
            self.alerts.append([round(w[0], 2), w[1], w[2], round(w[3], 2), round(w[4], 2)])
        G = self.gt_near(wall)
        r = hc.detection_recall(live, G, pose)
        if r is not None:
            self.recs.append(r)
        for tr in live:
            if len(G):
                self.trk_err.append(float(np.min(np.hypot(G[:, 0] - tr.pos[0],
                                                          G[:, 1] - tr.pos[1]))))
            self.speeds.append(tr.speed)
            self.rows.append([round(t, 2), tr.id, round(float(tr.pos[0]), 2),
                              round(float(tr.pos[1]), 2), round(float(tr.vel[0]), 2),
                              round(float(tr.vel[1]), 2), round(tr.speed, 2), tr.hits,
                              '' if tr.cls_score is None else round(tr.cls_score, 3)])
        if self.nframe == 1 and getattr(self.pipe, 'bg_words', None):
            print(f'autobg: 查询 "{self.pipe.query}" + 地图选出的背景词 '
                  f'{self.pipe.bg_words}   自校准阈值 {self.pipe.cls_thresh:.3f}'
                  + ('' if self.pipe.auto_thresh == self.pipe.cls_thresh
                     else ' (手动指定)'))
        self.pub.publish(rosio.build_markers(show_live, warn, pose, Marker, MarkerArray,
                                             Point, label=self.a.query, static=show_static))
        self.age_ms.append(1000 * (time.time() - wall))
        if self.a.image_hz > 0 and t - self.im_last >= 1.0 / self.a.image_hz:
            self.im_last = t
            img = halo_viz.annotate(rgb, live, warn, G, pose)
            self.impub.publish(rosio.numpy_to_image(img, Image, cmsg.header.stamp))
        if self.a.gif and len(self.gif) < self.a.gif_max and t - self.gif_last >= self.a.gif_every:
            self.gif_last = t
            self.gif.append(halo_viz.topdown(pose, show_live, warn, G, static=show_static))
        if t - self.print_last >= 10.0:
            self.print_last = t
            rr = 100 * np.mean(self.recs[-80:]) if self.recs else 0.0
            ms = np.median(self.pipe.ms_all[-50:]) if self.pipe.ms_all else 0.0
            ag = np.median(self.age_ms[-50:]) if self.age_ms else 0.0
            line = (f't={t:6.1f}  候选 {out["n_cand"]:2d}  跟踪 {len(live):2d}  '
                    f'视野内真值 {int(hc.in_view(G[:, 0], G[:, 1], pose).sum()):2d}  '
                    f'召回 {rr:5.1f}%  每帧 {ms:5.1f} ms  延迟 {ag:4.0f} ms')
            if warn:
                line += '  ⚠ ' + ', '.join(f'#{w[1]}~#{w[2]} {w[3]:.1f}s@{w[4]:.1f}m'
                                          for w in warn[:2])
            if self.a.find:
                q = self.a.query
                parts = []
                if self.a.find != 'static':
                    parts.append(f'在动的 {q} {len(live)} 个')
                if self.a.find != 'moving':
                    parts.append(f'停着的 {q} {len(self.static_last)} 处')
                line += '  | ' + '  '.join(parts)
            print(line)

    # ---------------------------------------------------------------- scoring
    def gt_history(self):
        """Ground truth on the same clock as the frames; one vehicle count."""
        if not self.gt_raw:
            return None, 0
        n = Counter(len(xy) for _, _, xy in self.gt_raw).most_common(1)[0][0]
        keep = [(self.tb.t(s, w), xy) for s, w, xy in self.gt_raw if len(xy) == n]
        keep.sort(key=lambda z: z[0])
        dropped = len(self.gt_raw) - len(keep)
        return hc.GTHistory([k[0] for k in keep], [k[1] for k in keep]), dropped


def find_report(node, S, pose, log=print):
    """A find task: what each layer holds at the end, scored where we can."""
    a, q = node.a, node.a.query
    log(f'\n=== 查找 "{q}" ({ {"any": "动态层 + 静态层", "moving": "只看动态层", "static": "只看静态层"}[a.find] }) ===')
    if a.find != 'static':
        log(f'动态层 (在动的 {q}): 检测召回 {100 * S.get("recall", 0):.1f}%, '
            f'位置误差中位 {S.get("pos_err_med", float("nan")):.2f} m (见上)')
    if a.find == 'moving':
        return S
    st = node.static_last
    S['static'] = dict(count=len(st), items=st)
    if node.pipe.ms_static:
        nt = node.pipe.static_tiles
        log(f'(静态层每 {hc.STATIC_EVERY:g} s 更新一次, '
            + (f'{nt}x{nt} 切块编码 ({4.6 / nt:.1f} m 一格)' if nt > 1 else '不切块 (4.6 m 一格)')
            + f', 每次 {np.median(node.pipe.ms_static):.0f} ms)')
    log(f'静态层 (停着的 {q}): {len(st)} 处')
    for d in st[:12]:
        log(f'   ({d["x"]:7.1f}, {d["y"]:7.1f})   分数 {d["score"]:.2f}   {d["patches"]} 格')
    if len(st) > 12:
        log(f'   ... 共 {len(st)} 处, 全部在 static.csv')
    lab = None
    if a.parked and os.path.exists(a.parked):
        import json
        with open(a.parked) as f:
            lab = json.load(f).get('parked_xy')
    if not lab:
        log('(没有人工确认的停放车标注, 静态层不评分)')
        return S
    n_all = len(lab)
    lab = [xy for xy in lab if hc.in_view(xy[0], xy[1], pose, margin=hc.STATIC_EDGE_PX)]
    if len(lab) < n_all:
        log(f'(画面最外 {hc.STATIC_EDGE_PX} 像素一圈不报也不评: 标注 {n_all} 辆里有 '
            f'{n_all - len(lab)} 辆在边缘, 只算里面的 {len(lab)} 辆)')
    for rad in (5.0, 8.0):
        nt, nf = hc.match_points([(d['x'], d['y']) for d in st], lab, rad)
        S['static'][f'recall_{rad:g}m'] = nt / max(len(lab), 1)
        S['static'][f'precision_{rad:g}m'] = nf / max(len(st), 1)
        log(f'对照人工确认的 {len(lab)} 辆停放车 (±{rad:g} m): 找到 {nt} 辆 '
            f'({100 * nt / max(len(lab), 1):.0f}%),  报出的 {len(st)} 处里 {nf} 处是这些车 '
            f'({100 * nf / max(len(st), 1):.0f}%)')
    log('(标注只含形状确认过的车; 没标注到的真车被报出来, 会被算成"不是", 所以第二个数偏保守)')
    return S


def summarize(node, secs, log=print):
    """Score the run; returns a dict (also printed)."""
    p = node.pipe
    span = (node.t_last - node.t_first) if node.nframe > 1 else 0.0
    S = dict(version=hc.VERSION, det=p.kind, use_depth=p.use_depth, frames=node.nframe,
             rate_hz=(node.nframe - 1) / span if span > 0 else 0.0, span_s=span,
             stale_dropped=node.n_stale, clock=node.tb.mode)
    log(f'\n=== 前端 {p.kind}  ({"用仿真深度" if p.use_depth else "只用相机"})   {hc.VERSION} ===')
    log(f'收到 {node.n_recv} 帧, 处理 {node.nframe} 帧 ({S["rate_hz"]:.1f} Hz), '
        f'没来得及处理就被更新帧取代 {node.n_replaced}   时钟 {node.tb.mode}')
    S['received'], S['replaced'] = node.n_recv, node.n_replaced
    el = max(time.time() - node.t_start, 1e-9)
    S['gt_msgs'] = len(node.gt_raw)
    S['gt_hz'] = len(node.gt_raw) / el
    log(f'真值收到 {len(node.gt_raw)} 条 ({S["gt_hz"]:.1f} Hz; 应和 selfcheck 测得的真值频率相当, '
        f'明显偏少说明接收被卡住了)')
    if node.age_ms:
        S['age_ms_med'] = float(np.median(node.age_ms))
        S['age_ms_p95'] = float(np.percentile(node.age_ms, 95))
        log(f'帧从到达到处理完: 中位 {S["age_ms_med"]:.0f} ms, 95% 在 {S["age_ms_p95"]:.0f} ms 内'
            + ('   ⚠ 超过 0.5 s, 位置会被拖后' if S['age_ms_p95'] > 500 else ''))
    if p.ms_all:
        S['ms_frame'] = float(np.median(p.ms_all))
        log(f'每帧耗时中位 {S["ms_frame"]:.1f} ms' +
            (f'   其中编码器 {np.median(p.ms_enc):.1f} ms' if p.ms_enc else ''))
    if p.kind == 'hybrid' and p.n_cand:
        log(f'运动候选 {p.n_cand} -> relevancy 判定为车 {p.n_kept} '
            f'({100 * p.n_kept / p.n_cand:.0f}%)')
    if node.poses:
        P = np.array(node.poses)
        pose = np.median(P, axis=0)
        drift = float(np.max(np.hypot(P[:, 0] - pose[0], P[:, 1] - pose[1])))
        S['pose'] = pose.tolist()
        S['pose_drift_m'] = drift
        log(f'无人机位置 ({pose[0]:.1f}, {pose[1]:.1f}, {pose[2]:.1f})   最大漂移 {drift:.2f} m'
            + ('   ⚠ 漂移超过 1 m, 第一阶段假设悬停' if drift > 1.0 else ''))
    else:
        log('没收到位姿, 无法评分')
        return S
    if node.recs:
        S['recall'] = float(np.mean(node.recs))
        log(f'检测召回 {100 * S["recall"]:.1f}%   (视野内的行驶车辆有多少被跟上)')
    if node.trk_err:
        e = np.array(node.trk_err)
        S['pos_err_med'] = float(np.median(e[e < 6.0])) if (e < 6.0).any() else float('nan')
        S['false_track_share'] = float((e >= 6.0).mean())
        log(f'跟踪位置误差中位 {S["pos_err_med"]:.2f} m   离任何行驶车辆都 > 6 m 的 track '
            f'{100 * S["false_track_share"]:.1f}%')
    if node.speeds:
        S['speed_med'] = float(np.median(node.speeds))
        log(f'估计车速中位 {S["speed_med"]:.2f} m/s')
    gt, dropped = node.gt_history()
    if gt is None or len(gt.T) < 10:
        log('真值太少, 跳过谓词评测')
        return S
    pred = p.core.p.predicate
    if pred == 'none':
        return find_report(node, S, pose, log)
    if pred != 'collide':
        thr = (p.core.p.near_dist if pred == 'near' else p.core.p.follow_dist) * 1.25
        ok = 0
        for w in node.alerts:
            G = gt.at(w[0])
            dd = [np.hypot(*(G[i] - G[j])) for i in range(len(G))
                  for j in range(i + 1, len(G))]
            ok += bool(dd) and min(dd) < thr
        ts = np.linspace(gt.T[0], gt.T[-1], 200)
        base = np.mean([min([np.hypot(*(gt.at(t)[i] - gt.at(t)[j]))
                             for i in range(gt.N) for j in range(i + 1, gt.N)],
                            default=1e9) < thr for t in ts])
        S['predicate'] = dict(name=pred, alerts=len(node.alerts), verified=ok,
                              base_rate=float(base))
        log(f'\n=== 谓词 "{pred}" (去重预警 {len(node.alerts)} 条) ===')
        log(f'预警时刻确有某对真值车辆相距 < {thr:.0f} m 的比例: '
            f'{100 * ok / max(len(node.alerts), 1):.0f}%   '
            f'(作对照, 任意时刻这个条件成立的比例: {100 * base:.0f}%)')
        log('(近邻/跟随谓词没有"事件召回"概念, 碰撞评测表只在 collide 下输出)')
        return S
    if dropped:
        log(f'(真值车辆数中途变化, 丢弃 {dropped} 条不一致的真值消息)')
    log(f'\n=== 碰撞预测 (真值 {len(gt.T)} 条, {gt.N} 辆行驶车辆; 预警 {len(node.warn_all)} 条, '
        f'去重 {len(node.alerts)}) ===')
    log(f'{"":10s}{"真相撞距离":>10s}{"预警":>7s}{"精确率":>9s}{"事件":>6s}{"抓到":>6s}'
        f'{"召回率":>8s}{"提前量":>8s}{"TTC误差":>9s}')
    orc = hc.oracle_warnings(gt, pose)
    S['collision'] = {}
    for d in D_TRUE:
        for name, W in (('本系统', node.warn_all), ('真值上界', orc)):
            sc = hc.score_warnings(W, gt, pose, d)
            S['collision'][f'{name}_{d:g}m'] = {k: v for k, v in sc.items() if k != 'bins'}
            log(f'{name:8s}{d:>9.0f} m{sc["n_warn"]:>7d}{100 * sc["precision"]:>8.1f}%'
                f'{sc["n_events"]:>6d}{sc["caught"]:>6d}{100 * sc["recall"]:>7.1f}%'
                f'{sc["lead_med"]:>7.2f}s{sc["ttc_err_med"]:>8.2f}s')
            if name == '本系统' and d == 5.0:
                bins = sc['bins']
    log('\n按"两车同时在画面里多久"分组的召回 (5 m): 同框时间太短的事件本来就来不及预测')
    for lo, hi, n, got in bins:
        rng = f'{lo:g}-{hi:g} s' if hi < 1e8 else f'>{lo:g} s'
        log(f'   {rng:>8s}   事件 {n:3d}   抓到 {got:3d}' + (f'   {100 * got / n:.0f}%' if n else ''))
    S['bins_5m'] = [list(b) for b in bins]

    # 精确率-提前量曲线: 只保留"预计 TTC <= h 秒"的预警再评一遍 (5 m 口径).
    # 窗口收紧 -> 精确率升、提前量/召回降; 定义画在哪, 系统就落在曲线哪个点.
    log('\n精确率-提前量曲线 (5 m): 分级警报的依据 -- "注意"级用长窗口, "警报"级用短窗口')
    log(f'{"仅保留 TTC<=":>14s}{"预警":>7s}{"精确率":>9s}{"上界精确率":>11s}'
        f'{"事件召回":>9s}{"提前量":>8s}')
    S['ttc_sweep_5m'] = {}
    for h in (2.0, 3.0, 4.0, 6.0, 8.0):
        Wl = [w for w in node.warn_all if w[3] <= h]
        Ol = [w for w in orc if w[3] <= h]
        sc = hc.score_warnings(Wl, gt, pose, 5.0)
        so = hc.score_warnings(Ol, gt, pose, 5.0)
        S['ttc_sweep_5m'][f'{h:g}s'] = dict(
            n=sc['n_warn'], precision=sc['precision'], oracle_precision=so['precision'],
            recall=sc['recall'], lead=sc['lead_med'])
        log(f'{h:>12.0f} s{sc["n_warn"]:>7d}{100 * sc["precision"]:>8.1f}%'
            f'{100 * so["precision"]:>10.1f}%{100 * sc["recall"]:>8.1f}%'
            f'{sc["lead_med"]:>7.2f}s')
    return S


def write_outputs(node, S, out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'tracks.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'track_id', 'x', 'y', 'vx', 'vy', 'speed', 'hits', 'car_score'])
        w.writerows(node.rows)
    if node.static_last:
        with open(os.path.join(out, 'static.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['x', 'y', 'score', 'patches'])
            w.writerows([[round(d['x'], 2), round(d['y'], 2), round(d['score'], 3), d['patches']]
                         for d in node.static_last])
    with open(os.path.join(out, 'alerts.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'id_a', 'id_b', 'ttc_s', 'dmin_m'])
        w.writerows(node.alerts)
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(S, f, indent=1, default=float)
    if node.gif and node.a.gif:
        os.makedirs(os.path.dirname(os.path.abspath(node.a.gif)), exist_ok=True)
        node.gif[0].save(node.a.gif, save_all=True, append_images=node.gif[1:],
                         duration=int(1000 * node.a.gif_every), loop=0)
        print(f'动图 {node.a.gif}  {len(node.gif)} 帧')
    print(f'结果写在 {out}/  (tracks.csv, alerts.csv, summary.json)')


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--det', choices=fe.KINDS, default=None,
                    help='前端; 用 --instruct 时默认 hybrid')
    ap.add_argument('--instruct', default=None,
                    help='一句指令, 例如 "find where 2 cars may collide"')
    ap.add_argument('--llm', action='store_true',
                    help='用 Qwen/DeepSeek 解析 --instruct (见 llm_instruct.py); 失败自动退回规则解析')
    ap.add_argument('--query', default=None,
                    help='要找的对象词 (默认 car; --instruct 会自动填)')
    ap.add_argument('--secs', type=float, default=240.0)
    ap.add_argument('--out', default=None, help='默认 /root/halo/v2_results/<det>')
    ap.add_argument('--gif', default=None, help='写俯视动图, 例如 /root/halo/v2_results/hybrid.gif')
    ap.add_argument('--gif-every', type=float, default=0.5, dest='gif_every')
    ap.add_argument('--gif-max', type=int, default=400, dest='gif_max')
    ap.add_argument('--image-hz', type=float, default=5.0, dest='image_hz',
                    help='/car_tracks/image 发布频率, 0 = 关')
    ap.add_argument('--clock', choices=('auto', 'stamp', 'wall'), default='auto')
    ap.add_argument('--max-lag', type=float, default=0.5, dest='max_lag',
                    help='到达后等了比这更久的帧直接丢掉 (秒)')
    ap.add_argument('--cls-thresh', type=float, default=None, dest='cls_thresh',
                    help='固定分类阈值; 不给则用预热期自校准')
    ap.add_argument('--rel-thresh', type=float, default=None, dest='rel_thresh')
    ap.add_argument('--motion', choices=('imm', 'cv', 'cv0'), default='imm',
                    help='运动模型: imm = 转弯感知 (默认); cv = 匀速直线预测 + 防换id; '
                         'cv0 = 纯旧版 (连防换id也关, 只作消融对照)')
    ap.add_argument('--drop-bg', default='', dest='drop_bg',
                    help='诊断开关, 不是默认流程: 逗号分隔的背景词, 不参与 autobg '
                         '(例如 "parking lot", 用来验证词竞争)')
    ap.add_argument('--static-tiles', type=int, default=hc.STATIC_TILES, dest='static_tiles',
                    choices=(1, 2), help='静态层切块: 2 = 2x2 细网格 2.3 m (默认), 1 = 4.6 m 粗网格 (v2.20)')
    ap.add_argument('--parked', default=PARKED_DEFAULT,
                    help='find 任务的静态层评分用: 人工确认过停放车的 results.json '
                         f'(默认 {PARKED_DEFAULT}, 不存在就不评分)')
    a = ap.parse_args(argv)
    a.predicate = 'collide'
    a.find = None                 # find task: 'any' | 'moving' | 'static'
    if a.instruct:
        p = llm_instruct.parse_llm(a.instruct) if a.llm else instruct.parse(a.instruct)
        print(f'指令解析: {p["note"]}')
        if not p['objects']:
            raise SystemExit('没认出要找什么. 换个说法, 例如 "find a car", 或用 --query 指定')
        a.det = a.det or 'hybrid'
        a.query = a.query or p['objects'][0]
        if p['mode'] == 'find':
            if a.det != 'hybrid':
                raise SystemExit('find 任务需要 hybrid 前端 (静态层用每帧的 relevancy)')
            a.predicate, a.find = 'none', p['motion']
        else:
            a.predicate = p['predicate']
        if len(p['objects']) > 1:
            print(f'(暂只跟踪第一个对象 "{a.query}"; 跨类谓词是下一步)')
    if a.det is None:
        ap.error('要么给 --det, 要么给 --instruct')
    a.query = a.query or 'car'
    a.out = a.out or f'/root/halo/v2_results/{a.det}'
    return a


def run(node, t_end, pump, idle):
    """Process the newest frame whenever there is one.  pump() delivers
    pending messages (tests only; with ROS the receive thread does it)."""
    while rclpy.ok() and time.time() < t_end:
        if pump is not None:
            pump()
        if not node.step():
            idle(0.005)


def main(argv=None, _pump=None, _idle=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    task = (f'查找 ({ {"any": "动态层 + 静态层", "moving": "只看动态层", "static": "只看静态层"}[a.find] })'
            if a.find else f'谓词 {a.predicate}')
    print(f'track_live {hc.VERSION}   前端 {a.det}   查询 "{a.query}"   {task}   {a.secs:.0f} s')
    enc = None
    if a.det in ('hybrid', 'relevancy'):
        free = free_vram_mib()
        if free is not None and free < 4000:
            raise SystemExit(f'GPU 只剩 {free:.0f} MiB, 编码器需要约 4 GB.\n'
                             f'先停掉 HALO 的建图节点:  pkill -f sem_gridmap_node   再重跑')
        import halo_encoder
        print('加载 HALO 编码器 ...')
        enc = halo_encoder.HaloEncoder()
        enc.selftest()
    par = hc.Params(predicate=a.predicate,
                    motion_model='imm' if a.motion == 'imm' else 'cv')
    if a.motion == 'cv0':        # full old behaviour for the ablation run
        par.miss_conf, par.reid_s = par.max_miss, 0.0
    pipe = fe.Pipeline(a.det, enc=enc, params=par,
                       cls_thresh=a.cls_thresh, rel_thresh=a.rel_thresh, query=a.query,
                       static=a.find in ('any', 'static'),
                       drop_bg=tuple(w.strip() for w in a.drop_bg.split(',') if w.strip()),
                       static_tiles=a.static_tiles)
    if pipe.drop_bg:
        print(f'⚠ 诊断开关: 背景词 {list(pipe.drop_bg)} 不参与 autobg (对照实验, 不是正式流程)')
    rclpy.init()
    node = Live(pipe, a)
    if a.image_hz > 0:
        print(f'标注画面 -> {rosio.IMAGE_TOPIC}   (RViz: Add -> By topic -> 选它 -> Image)')
    print(f'跟踪框 -> {rosio.MARKER_TOPIC}   (RViz Fixed Frame = map)')
    t_end = time.time() + a.secs
    if _pump is None:                      # real ROS: receive on a thread of its own
        from rclpy.executors import SingleThreadedExecutor
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        rx = threading.Thread(target=ex.spin, daemon=True)
        rx.start()
    try:
        run(node, t_end, _pump, _idle or time.sleep)
    except KeyboardInterrupt:
        print('\n收到 Ctrl+C, 用已有数据评分')
    if _pump is None:
        try:
            ex.shutdown(timeout_sec=2.0)
        except Exception:
            pass
    if node.n_wait and node.nframe == 0:
        print(f'等到了 {node.n_wait} 帧但没处理: 位姿或真值话题没来? '
              f'(ros2 topic hz {rosio.POSE_TOPIC} / {rosio.GT_TOPIC})')
    S = summarize(node, a.secs)
    write_outputs(node, S, a.out)
    node.destroy_node()
    try:
        rclpy.shutdown()
    except Exception:
        pass
    return S


if __name__ == '__main__':
    main()
