"""
halo_core -- every piece of logic that does not need ROS or a GPU.

Geometry, detection, tracking, collision prediction, scoring and the relevancy
formula all live here so they can be tested on synthetic scenes with known
answers (test_core.py).  The ROS and model scripts are thin shells around it.

Conventions
  * images are H x W (480 x 640); pixel (u, v) = (column, row)
  * ground coordinates are ROS map frame (x, y) in metres
  * the drone looks straight down; pose = (x, y, z, ...) in ROS map frame
  * HALO's relevancy grid marks unobserved cells with -1.0, not NaN
"""
from collections import namedtuple
from dataclasses import dataclass
import numpy as np

VERSION = 'halo-v2.22 2026-11-30'

# --------------------------------------------------------------------- camera
FX = FY = 415.69219771027923      # from /quadrotor/color/info, verified
CX, CY = 320.0, 240.0
W, H = 640, 480
# pixel axes -> ROS ground axes, found by scoring all 8 candidates against
# ground truth (median residual 0.71-0.91 m over several runs):
#   u (column) -> ros_y with sign -1,  v (row) -> ros_x with sign -1
CONV = (1, -1, -1)
ALL_CONVS = [(ax, sx, sy) for ax in (0, 1) for sx in (1, -1) for sy in (1, -1)]


def pixel_to_ground(u, v, d, pose, conv=CONV):
    """Pixel plus its z-depth -> ground (x, y). Works on scalars or arrays."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    d = np.asarray(d, float)
    a = (u - CX) * d / FX
    b = (v - CY) * d / FY
    ax, sx, sy = conv
    px, py = float(pose[0]), float(pose[1])
    if ax == 0:
        return px + sx * a, py + sy * b
    return px + sx * b, py + sy * a


def ground_to_pixel(x, y, pose, conv=CONV, d=None):
    """Ground (x, y) -> pixel (u, v). d defaults to the drone altitude."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    px, py, pz = float(pose[0]), float(pose[1]), float(pose[2])
    d = pz if d is None else d
    ax, sx, sy = conv
    if ax == 0:
        a = (x - px) / sx
        b = (y - py) / sy
    else:
        b = (x - px) / sx
        a = (y - py) / sy
    return CX + a * FX / d, CY + b * FY / d


def in_view(x, y, pose, margin=0):
    u, v = ground_to_pixel(x, y, pose)
    return (u >= margin) & (u < W - margin) & (v >= margin) & (v < H - margin)


def calibrate_conv(blob_sets, gt_sets, pose):
    """Score all 8 axis/sign conventions; return (best, residuals by conv).

    blob_sets: list of lists of (u, v, d); gt_sets: matching list of (N, 2).
    The residual is the median distance from each projected blob to its
    nearest ground-truth vehicle.
    """
    res = {}
    for conv in ALL_CONVS:
        dists = []
        for blobs, gt in zip(blob_sets, gt_sets):
            G = np.asarray(gt, float).reshape(-1, 2)
            if len(G) == 0:
                continue
            for b in blobs:
                gx, gy = pixel_to_ground(b[0], b[1], b[2], pose, conv)
                dists.append(float(np.min(np.hypot(G[:, 0] - gx, G[:, 1] - gy))))
        res[conv] = float(np.median(dists)) if dists else float('inf')
    best = min(res, key=res.get)
    return best, res


# ------------------------------------------------------------------ detection
Blob = namedtuple('Blob', 'u v d area bh bw')


def valid_depth(depth):
    return np.isfinite(depth) & (depth > 1.0) & (depth < 900.0)


def label_blobs(mask, depth, area_min, area_max):
    """Connected components of mask -> Blob list (centroid, median depth, size)."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == i
        area = int(sub.sum())
        if area < area_min or area > area_max:
            continue
        vv, uu = np.nonzero(sub)
        dd = depth[sl][sub]
        dd = dd[valid_depth(dd)]
        if dd.size == 0:
            continue
        out.append(Blob(float(uu.mean() + sl[1].start), float(vv.mean() + sl[0].start),
                        float(np.median(dd)), area,
                        int(sl[0].stop - sl[0].start), int(sl[1].stop - sl[1].start)))
    return out


def clean_mask(mask):
    from scipy import ndimage
    mask = ndimage.binary_opening(mask, np.ones((2, 2)))
    return ndimage.binary_closing(mask, np.ones((3, 3)))


class DepthDetector:
    """Idealised baseline: height above a running-max ground model.

    With the drone hovering, a vehicle can only make a pixel nearer, so the
    per-pixel maximum of depth converges to the bare ground.  Anything standing
    0.4 m above it is a MOVING object; parked vehicles and buildings are
    absorbed into the ground model.  Needs the simulator's exact depth.
    """
    name = 'depth'

    def __init__(self, warmup=25, h_min=0.4, h_max=8.0, area=(20, 4000)):
        self.warmup, self.h_min, self.h_max, self.area = warmup, h_min, h_max, area
        self.ground = None
        self.n = 0

    def ready(self):
        return self.ground is not None and self.n >= self.warmup

    def __call__(self, rgb, depth):
        depth = np.asarray(depth, np.float64)
        ok = valid_depth(depth)
        dz = np.where(ok, depth, 0.0)
        if self.ground is None:
            self.ground = dz.copy()
            self.n = 1
            return None
        np.maximum(self.ground, dz, out=self.ground)
        self.n += 1
        if self.n < self.warmup:
            return None
        h = self.ground - np.where(ok, depth, self.ground)
        mask = clean_mask((h > self.h_min) & (h < self.h_max) & ok)
        return label_blobs(mask, depth, *self.area)


class MotionDetector:
    """Realistic baseline: appearance differencing against a median background.

    The background starts as the per-pixel median of frames sampled over the
    first few seconds, then tracks slow change one step per frame.  Shadows
    are detected too; that is the weakness the hybrid front-end must fix.

    Two details matter, each found by a failing test:
      * the window must be long enough that a vehicle covers any pixel for
        LESS than half of it, or the median keeps the vehicle and a ghost
        trail appears when it leaves.  A 12 m truck at 6 m/s sits on a pixel
        for 2 s, so the window is 6 s (init_frames x init_stride frames).
      * the difference is the LARGEST per-channel change, not the change in
        grey level: a red car (220, 60, 50) is almost as bright as grey
        asphalt (110 vs 100) but differs by 120 in its red channel.
    """
    name = 'color'

    def __init__(self, init_frames=26, init_stride=2, step=0.4, diff_abs=7.0,
                 diff_k=4.0, area=(20, 4000)):
        self.init_frames, self.init_stride, self.step = init_frames, init_stride, step
        self.diff_abs, self.diff_k, self.area = diff_abs, diff_k, area
        self.buf = []
        self.seen = 0
        self.bg = None

    def ready(self):
        return self.bg is not None

    @property
    def warmup_frames(self):
        return self.init_frames * self.init_stride

    def __call__(self, rgb, depth):
        if self.bg is None:
            if self.seen % self.init_stride == 0:
                self.buf.append(np.array(rgb, dtype=np.uint8, copy=True))
            self.seen += 1
            if len(self.buf) >= self.init_frames:
                self.bg = np.median(np.stack(self.buf), axis=0).astype(np.float32)
                self.buf = []
            return None
        img = np.asarray(rgb, np.float32)
        diff = np.abs(img - self.bg).max(axis=2)
        self.bg += np.sign(img - self.bg) * self.step
        mad = np.median(np.abs(diff - np.median(diff)))
        thr = max(self.diff_abs, self.diff_k * 1.4826 * mad)
        mask = clean_mask(diff > thr)
        return label_blobs(mask, np.asarray(depth, np.float64), *self.area)


def raised_mask(depth, h_min=0.4, h_max=5.0):
    """Height above the road surface, for a flat scene.

    The ground here is flat, so the median depth over the frame is the road.
    Unlike the running-max model this does NOT absorb parked vehicles.
    Returns (mask of h_min < h < h_max, road depth, height map).
    """
    depth = np.asarray(depth, np.float64)
    ok = valid_depth(depth)
    road = float(np.median(depth[ok]))
    h = np.where(ok, road - depth, 0.0)
    return (h > h_min) & (h < h_max) & ok, road, h


def static_vehicle_blobs(raised_stack, depth_ref, persist=0.9,
                         area=(40, 1200), max_side=60, min_fill=0.45):
    """Raised objects present in >= persist of frames, shaped like a vehicle.

    raised_stack: (F, H, W) bool from raised_mask over many frames.
    Returns (accepted Blob list, rejected Blob list, persistent mask).
    A building is excluded by height (raised_mask's h_max) and by size; a
    wall or an irregular structure by its fill ratio.
    """
    persistent = np.asarray(raised_stack, float).mean(axis=0) >= persist
    persistent = clean_mask(persistent)
    cands = label_blobs(persistent, depth_ref, 1, 10 ** 9)
    acc, rej = [], []
    for b in cands:
        fill = b.area / max(1, b.bh * b.bw)
        ok = (area[0] <= b.area <= area[1] and max(b.bh, b.bw) <= max_side
              and min(b.bh, b.bw) >= 3 and fill >= min_fill)
        (acc if ok else rej).append(b)
    return acc, rej, persistent


def blob_disk_mask(blobs, radius_px, shape=(H, W)):
    m = np.zeros(shape, bool)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    for b in blobs:
        m |= (xx - b.u) ** 2 + (yy - b.v) ** 2 <= radius_px ** 2
    return m


def points_disk_mask(uv, radius_px, shape=(H, W)):
    m = np.zeros(shape, bool)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    for u, v in uv:
        m |= (xx - u) ** 2 + (yy - v) ** 2 <= radius_px ** 2
    return m


# ------------------------------------------------------------------ relevancy
def relevancy_from_features(feat_chw, text_nc, npos=1, temperature=100.0):
    """HALO's formula (sem_gridmap.compute_relevancy) on any feature map.

    cos-similarity to each prompt, softmax with temperature 100, max over the
    first npos (positive) prompts.  feat_chw: (C, h, w); text_nc: (N, C).
    """
    F = np.asarray(feat_chw, np.float32)
    T = np.asarray(text_nc, np.float32)
    C, h, w = F.shape
    v = F.reshape(C, -1).T
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
    t = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-8)
    s = (v @ t.T) * temperature
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    p = e / e.sum(axis=1, keepdims=True)
    return p[:, :npos].max(axis=1).reshape(h, w)


def upsample_nearest(a, shape=(H, W)):
    a = np.asarray(a)
    ri = (np.arange(shape[0]) * a.shape[0] // shape[0]).clip(0, a.shape[0] - 1)
    ci = (np.arange(shape[1]) * a.shape[1] // shape[1]).clip(0, a.shape[1] - 1)
    return a[ri][:, ci]


def value_at_pixel(a, u, v):
    """Sample a coarse map a (h x w) at image pixel (u, v)."""
    h, w = a.shape
    r = int(np.clip(v * h / H, 0, h - 1))
    c = int(np.clip(u * w / W, 0, w - 1))
    return float(a[r, c])


def max_over_blob(a, b):
    """Largest value of a coarse map a (h x w) over blob b's bounding box."""
    h, w = a.shape
    r0 = int(np.clip(np.floor((b.v - b.bh / 2) * h / H), 0, h - 1))
    r1 = int(np.clip(np.floor((b.v + b.bh / 2) * h / H), 0, h - 1))
    c0 = int(np.clip(np.floor((b.u - b.bw / 2) * w / W), 0, w - 1))
    c1 = int(np.clip(np.floor((b.u + b.bw / 2) * w / W), 0, w - 1))
    return float(np.max(a[r0:r1 + 1, c0:c1 + 1]))


def classify_candidates(blobs, relevancy, thresh):
    """Hybrid step: keep motion candidates that relevancy calls a car.

    Motion finds WHERE something moves but not what it is, and it fires on
    shadows.  Relevancy separates car from road well (AUC ~0.95 on clean
    road) but lights up all over the scene, so it cannot be thresholded
    alone.  Reading it only at motion candidates uses each for what it is good
    at.

    The score is the MAXIMUM over the blob's footprint, not the value at its
    centroid: a blob that includes a shadow has its centroid pulled ~1.5 m
    sideways, which can cross a 4.62 m patch boundary onto plain road.  The
    maximum never drops a blob that touches a car-like patch.  The cost is
    that a shadow touching its own car's patch survives too -- at 4.62 m per
    patch the two cannot be told apart -- and is handled downstream by
    merging and by the 10 m current-separation gate on conflicts.

    Returns [(blob, score)] for blobs scoring >= thresh.
    """
    out = []
    for b in blobs:
        sc = max_over_blob(relevancy, b)
        if sc >= thresh:
            out.append((b, sc))
    return out


def border_mask_coarse(shape, border_px):
    """True away from the image border, on a coarse (h x w) grid."""
    h, w = shape
    by = max(1, int(round(border_px * h / H)))
    bx = max(1, int(round(border_px * w / W)))
    m = np.ones((h, w), bool)
    m[:by, :] = m[-by:, :] = False
    m[:, :bx] = m[:, -bx:] = False
    return m


def relevancy_blobs(relevancy, depth, thresh, border_px=24):
    """Relevancy-only front-end: threshold the coarse map, one blob per component."""
    from scipy import ndimage
    R = np.asarray(relevancy, float)
    mask = (R > thresh) & border_mask_coarse(R.shape, border_px)
    lab, n = ndimage.label(mask)
    h, w = R.shape
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == i
        rr, cc = np.nonzero(sub)
        fr, fc = rr.mean() + sl[0].start, cc.mean() + sl[1].start
        u, v = (fc + 0.5) * W / w, (fr + 0.5) * H / h
        y0, x0 = int(fr * H / h), int(fc * W / w)
        dd = np.asarray(depth)[y0:max(y0 + 1, int((fr + 1) * H / h)),
                               x0:max(x0 + 1, int((fc + 1) * W / w))]
        dd = dd[valid_depth(dd)]
        if dd.size == 0:
            continue
        area = int(sub.sum())
        score = float(R[int(fr), int(fc)])
        out.append((Blob(float(u), float(v), float(np.median(dd)), area,
                         int(sl[0].stop - sl[0].start), int(sl[1].stop - sl[1].start)), score))
    return out


# ----------------------------------------------------------------- HALO grid
@dataclass
class GridGeom:
    ox: float
    oy: float
    res: float
    nx: int
    ny: int


def grid_from_msg(nx, ny, data):
    """RelevancyMap.data -> (nx, ny) float array, NaN where unobserved.

    HALO writes -1.0 for unobserved cells (sem_gridmap.py nan_to_num), so the
    valid range is [0, 1]; anything outside it is treated as unobserved.
    Index convention: data[ix * ny + iy], ix along x.
    """
    g = np.asarray(data, np.float32).reshape(nx, ny).copy()
    g[~((g >= 0.0) & (g <= 1.0))] = np.nan
    return g


def grid_at_pixels(grid, geom, pose, depth):
    """Look up a ground grid at every image pixel (via each pixel's own depth)."""
    uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    gx, gy = pixel_to_ground(uu, vv, depth, pose)
    ix = np.floor((gx - geom.ox) / geom.res).astype(int)
    iy = np.floor((gy - geom.oy) / geom.res).astype(int)
    ok = (ix >= 0) & (ix < grid.shape[0]) & (iy >= 0) & (iy < grid.shape[1])
    out = np.full((H, W), np.nan, np.float32)
    out[ok] = grid[ix[ok], iy[ok]]
    return out


# ------------------------------------------------------------------- tracking
@dataclass
class Params:
    # association and filtering (the values behind the reported results)
    gate_m: float = 10.0
    confirm: int = 5
    max_miss: int = 8
    sig_acc: float = 1.5
    sig_meas: float = 0.7
    min_speed_live: float = 1.5
    # motion model: 'imm' = CV + two coordinated turns (handles curves and
    # braking far better), 'cv' = the old single constant-velocity filter
    # (kept for ablation)
    motion_model: str = 'imm'
    imm_omega: float = 0.3       # rad/s of the two turn models
    imm_ptrans: float = 0.05     # per-cycle model switch probability
    # track continuity: confirmed tracks coast longer, and a confirmed track
    # that dies may be revived by a matching detection within reid_s seconds
    # (same id -> collision prediction does not restart from zero)
    miss_conf: int = 26          # ~3 s at 8.7 Hz (tentative tracks: max_miss)
    reid_s: float = 4.0
    # conflict prediction
    coll_hits: int = 5
    coll_speed: float = 2.0
    coll_sep_min: float = 10.0
    coll_dist: float = 8.0
    horizon: float = 8.0
    cooldown: float = 3.0
    # which situation the instruction asks about (the predicate layer)
    warn_persist: int = 3        # the pair condition must hold this many
    #                              consecutive frames before warnings flow:
    #                              jitter-made conflicts flicker, real ones persist
    predicate: str = 'collide'   # 'collide' | 'near' | 'follow' | 'none' (find task)
    near_dist: float = 10.0      # near: alert while two live objects are this close
    follow_dist: float = 18.0    # follow: gap between leader and follower
    follow_angle: float = 30.0   # follow: max heading difference, degrees


def ct_F(dt, w):
    """Coordinated-turn transition for state [x, y, vx, vy]; w=0 -> CV."""
    if abs(w) < 1e-6:
        return np.array([[1, 0, dt, 0], [0, 1, 0, dt],
                         [0, 0, 1, 0], [0, 0, 0, 1]], float)
    s, c = np.sin(w * dt), np.cos(w * dt)
    return np.array([[1, 0, s / w, -(1 - c) / w],
                     [0, 1, (1 - c) / w, s / w],
                     [0, 0, c, -s],
                     [0, 0, s, c]], float)


def accel_Q(dt, q):
    """White-acceleration process noise for [x, y, vx, vy]."""
    return q * np.array([[dt ** 4 / 4, 0, dt ** 3 / 2, 0],
                         [0, dt ** 4 / 4, 0, dt ** 3 / 2],
                         [dt ** 3 / 2, 0, dt ** 2, 0],
                         [0, dt ** 3 / 2, 0, dt ** 2]])


_H2 = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
OMEGA_MIN = 0.09     # rad/s; smaller "turns" (R > ~80 m) are jitter -> straight
OM_WIN = 1.8         # s of heading history behind the turn-rate regression


class Track:
    """One tracked object.  motion_model 'cv': the original single Kalman
    filter.  'imm': a standard Interacting Multiple Model bank of three
    LINEAR filters -- straight (w=0), left turn (+imm_omega), right turn
    (-imm_omega) -- sharing the state [x, y, vx, vy].  Mixing happens in
    predict(), model probabilities update in update() from each filter's
    innovation likelihood.  The public face (pos/vel/speed/...) is the
    probability-weighted combination, so everything downstream is unchanged."""
    _next = 0

    def __init__(self, x, y, t, p, score=None):
        Track._next += 1
        self.id = Track._next
        self.p = p
        self.omegas = ([0.0, p.imm_omega, -p.imm_omega]
                       if p.motion_model == 'imm' else [0.0])
        m = len(self.omegas)
        x0 = np.array([x, y, 0.0, 0.0])
        P0 = np.diag([p.sig_meas ** 2, p.sig_meas ** 2, 36.0, 36.0])
        self.xs = [x0.copy() for _ in range(m)]
        self.Ps = [P0.copy() for _ in range(m)]
        self.mu = np.array([0.8, 0.1, 0.1][:m], float)
        self.mu /= self.mu.sum()
        self._cbar = self.mu.copy()
        self._combine()
        self.t, self.hits, self.miss = t, 1, 0
        self._om, self._th_un, self._th_hist = 0.0, None, []
        self.cls_sum, self.cls_n = (0.0, 0) if score is None else (float(score), 1)

    def _combine(self):
        self.x = sum(m * xi for m, xi in zip(self.mu, self.xs))
        self.P = sum(m * (Pi + np.outer(xi - self.x, xi - self.x))
                     for m, xi, Pi in zip(self.mu, self.xs, self.Ps))

    def predict(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        m = len(self.omegas)
        q = self.p.sig_acc ** 2
        if m == 1:
            F = ct_F(dt, 0.0)
            self.xs[0] = F @ self.xs[0]
            self.Ps[0] = F @ self.Ps[0] @ F.T + accel_Q(dt, q)
        else:
            pt = self.p.imm_ptrans
            PI = np.full((m, m), pt / (m - 1))
            np.fill_diagonal(PI, 1.0 - pt)
            cbar = PI.T @ self.mu                      # (j,)
            W = PI * self.mu[:, None] / cbar[None, :]  # mu_{i|j}
            x0 = [sum(W[i, j] * self.xs[i] for i in range(m)) for j in range(m)]
            P0 = [sum(W[i, j] * (self.Ps[i] +
                                 np.outer(self.xs[i] - x0[j], self.xs[i] - x0[j]))
                      for i in range(m)) for j in range(m)]
            for j, w in enumerate(self.omegas):
                F = ct_F(dt, w)
                self.xs[j] = F @ x0[j]
                self.Ps[j] = F @ P0[j] @ F.T + accel_Q(dt, q)
            self._cbar = cbar
        self._combine()
        self.t = t

    def update(self, x, y, score=None):
        z = np.array([x, y])
        like = np.zeros(len(self.omegas))
        for j in range(len(self.omegas)):
            nu = z - _H2 @ self.xs[j]
            S = _H2 @ self.Ps[j] @ _H2.T + np.eye(2) * self.p.sig_meas ** 2
            Si = np.linalg.inv(S)
            K = self.Ps[j] @ _H2.T @ Si
            self.xs[j] = self.xs[j] + K @ nu
            self.Ps[j] = (np.eye(4) - K @ _H2) @ self.Ps[j]
            like[j] = max(np.exp(-0.5 * float(nu @ Si @ nu)) /
                          (2 * np.pi * np.sqrt(max(np.linalg.det(S), 1e-12))), 1e-30)
        if len(self.omegas) > 1:
            self.mu = self._cbar * like
            self.mu /= self.mu.sum()
        self._combine()
        # turn rate for extrapolation: linear regression of the unwrapped
        # heading over the last OM_WIN seconds, used only when the slope is
        # statistically significant AND above OMEGA_MIN.  A per-frame
        # heading difference is far too jittery on real detections (shadows
        # drag the centroid ~1.5 m), and jitter bent over an 8 s horizon
        # conjures collisions out of nothing.
        if self.speed >= 2.0:
            th = float(np.arctan2(self.x[3], self.x[2]))
            self._th_un = th if self._th_un is None else (
                self._th_un + ((th - self._th_un + np.pi) % (2 * np.pi) - np.pi))
            self._th_hist.append((self.t, self._th_un))
            self._th_hist = [(a, b) for a, b in self._th_hist if self.t - a <= OM_WIN]
            self._om = 0.0
            if len(self._th_hist) >= 8:
                ts = np.array([a for a, _ in self._th_hist])
                ys = np.array([b for _, b in self._th_hist])
                ts, ys = ts - ts.mean(), ys - ys.mean()
                sxx = float(ts @ ts)
                if sxx > 1e-9:
                    slope = float(ts @ ys) / sxx
                    resid = ys - slope * ts
                    se = np.sqrt(float(resid @ resid) / max(len(ts) - 2, 1) / sxx)
                    if max(2.5 * se, OMEGA_MIN) < abs(slope) <= 1.0:
                        self._om = slope
        self.hits += 1
        self.miss = 0
        if score is not None:
            self.cls_sum += float(score)
            self.cls_n += 1

    @property
    def pos(self):
        return self.x[:2]

    @property
    def vel(self):
        return self.x[2:]

    @property
    def speed(self):
        return float(np.hypot(self.x[2], self.x[3]))

    @property
    def omega_hat(self):
        """Turn-rate estimate for extrapolation (rad/s).  The filtered
        heading rate once it has settled (>= 8 updates), else the
        probability-weighted model mix; always 0 for plain CV.

        The regression's significance test plus the OMEGA_MIN deadband keep
        straight cars straight (measured live, v2.12 without this: 54%
        collision precision vs 64% for plain CV -- jitter bent over 8 s
        conjured collisions out of nothing)."""
        if len(self.omegas) == 1:
            return 0.0
        if len(self._th_hist) >= 8:
            return self._om
        om = float(sum(m * w for m, w in zip(self.mu, self.omegas)))
        return om if abs(om) >= OMEGA_MIN else 0.0

    @property
    def cls_score(self):
        return self.cls_sum / self.cls_n if self.cls_n else None

    def path(self, horizon, step):
        """Future positions [t = step, 2*step, ...] under the current mixed
        model: a circular arc at omega_hat (straight when ~0)."""
        F = ct_F(step, self.omega_hat)
        out, s = [], self.x.copy()
        for _ in range(int(round(horizon / step))):
            s = F @ s
            out.append((s[0], s[1]))
        return np.array(out)


def closest_approach(pa, va, pb, vb):
    """Constant-velocity closest approach: (t*, d_min), t* clipped at 0.

    |dp + t dv|^2 is a parabola in t; its minimum is t* = -dp.dv / |dv|^2.
    """
    dp = np.asarray(pa, float) - np.asarray(pb, float)
    dv = np.asarray(va, float) - np.asarray(vb, float)
    den = float(dv @ dv)
    if den < 1e-9:
        return 0.0, float(np.linalg.norm(dp))
    t = -float(dp @ dv) / den
    if t <= 0:
        return 0.0, float(np.linalg.norm(dp))
    return t, float(np.linalg.norm(dp + t * dv))


def closest_approach_tracks(a, b, horizon, step=0.25):
    """Closest approach honouring each track's own motion model.

    Both tracks straight (|omega_hat| tiny) -> the exact CV formula.
    Otherwise both future paths are arcs; sample them and take the minimum.
    Returns (t*, d_min) with t* in (0, horizon]."""
    if abs(a.omega_hat) < 0.02 and abs(b.omega_hat) < 0.02:
        return closest_approach(a.pos, a.vel, b.pos, b.vel)
    pa, pb = a.path(horizon, step), b.path(horizon, step)
    d = np.hypot(pa[:, 0] - pb[:, 0], pa[:, 1] - pb[:, 1])
    k = int(np.argmin(d))
    return (k + 1) * step, float(d[k])


def merge_detections(pts, areas, thr, scores=None):
    """Single-linkage merge of ground points closer than thr.

    Returns [(x, y, score)], area-weighted; score is the area-weighted mean of
    the merged scores that are not None, else None.
    """
    n = len(pts)
    if n == 0:
        return []
    scores = [None] * n if scores is None else list(scores)
    P = np.asarray(pts, float).reshape(n, 2)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(*(P[i] - P[j])) < thr:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for idx in groups.values():
        w = np.array([areas[i] for i in idx], float)
        xy = (P[idx] * w[:, None]).sum(0) / w.sum()
        sv = [(scores[i], w_) for i, w_ in zip(idx, w) if scores[i] is not None]
        sc = (sum(s * ww for s, ww in sv) / sum(ww for _, ww in sv)) if sv else None
        out.append((float(xy[0]), float(xy[1]), sc))
    return out


class TrackerCore:
    """Association, (IMM) Kalman filtering and pairwise conflict prediction.

    Continuity extras over the plain tracker:
      - the association gate widens with a coasting track's own position
        uncertainty (capped at 2x), so a brief dropout does not orphan it;
      - confirmed tracks coast miss_conf frames (~3 s), tentative ones the
        old max_miss;
      - a confirmed track that still dies goes to a graveyard for reid_s
        seconds; a detection matching its prediction revives it with the
        same id and history, so conflict prediction does not restart."""

    def __init__(self, p=None):
        self.p = p or Params()
        self.tracks = []
        self.dead = []           # (death time, track), confirmed only
        self.lastalert = {}
        self._streak = {}        # pair -> consecutive frames the condition held

    def _gate(self, tr):
        g = self.p.gate_m
        spread = 2.0 * float(np.sqrt(max(tr.P[0, 0] + tr.P[1, 1], 0.0) / 2))
        return min(g + spread, 2.0 * g)

    def step(self, t, dets):
        """dets: [(x, y, score|None)]. Returns (live, warnings, new_alerts).

        warnings: every conflict predicted this frame, as
                  (t, id_a, id_b, ttc, dmin, ax, ay, bx, by)
        new_alerts: the subset not already alerted within the cooldown.
        """
        p = self.p
        for tr in self.tracks:
            tr.predict(t)
        used = set()
        for tr in sorted(self.tracks, key=lambda z: -z.hits):
            best, bd = None, self._gate(tr)
            for i, d in enumerate(dets):
                if i in used:
                    continue
                dd = float(np.hypot(d[0] - tr.pos[0], d[1] - tr.pos[1]))
                if dd < bd:
                    best, bd = i, dd
            if best is None:
                tr.miss += 1
            else:
                d = dets[best]
                tr.update(d[0], d[1], d[2] if len(d) > 2 else None)
                used.add(best)
        # unmatched detections: first try to revive a recently dead track
        self.dead = [(td, z) for td, z in self.dead if t - td <= p.reid_s]
        for i, d in enumerate(dets):
            if i in used:
                continue
            hit = None
            for k, (td, z) in enumerate(self.dead):
                z.predict(t)
                if float(np.hypot(d[0] - z.pos[0], d[1] - z.pos[1])) < self._gate(z):
                    hit = k
                    break
            if hit is not None:
                td, z = self.dead.pop(hit)
                z.update(d[0], d[1], d[2] if len(d) > 2 else None)
                self.tracks.append(z)
            else:
                self.tracks.append(Track(d[0], d[1], t, p, d[2] if len(d) > 2 else None))
            used.add(i)
        keep = []
        for z in self.tracks:
            limit = p.miss_conf if z.hits >= p.confirm else p.max_miss
            if z.miss <= limit:
                keep.append(z)
            elif z.hits >= p.confirm:
                self.dead.append((t, z))
        self.tracks = keep
        live = [z for z in self.tracks
                if z.hits >= p.confirm and z.miss == 0 and z.speed >= p.min_speed_live]

        warnings, alerts = [], []
        if p.predicate == 'none':            # a find task: no relation to evaluate
            return live, warnings, alerts
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                a, b = live[i], live[j]
                if a.hits < p.coll_hits or b.hits < p.coll_hits:
                    continue
                w = None
                d_now = float(np.hypot(*(a.pos - b.pos)))
                if p.predicate == 'collide':
                    if max(a.speed, b.speed) < p.coll_speed or d_now < p.coll_sep_min:
                        self._streak.pop((min(a.id, b.id), max(a.id, b.id)), None)
                        continue
                    tc, dm = closest_approach_tracks(a, b, p.horizon)
                    if dm < p.coll_dist and 0.0 < tc < p.horizon:
                        w = (t, a.id, b.id, tc, dm, float(a.pos[0]), float(a.pos[1]),
                             float(b.pos[0]), float(b.pos[1]))
                elif p.predicate == 'near':
                    if d_now < p.near_dist:
                        w = (t, a.id, b.id, 0.0, d_now, float(a.pos[0]), float(a.pos[1]),
                             float(b.pos[0]), float(b.pos[1]))
                elif p.predicate == 'follow':
                    if (d_now < p.follow_dist and min(a.speed, b.speed) >= p.coll_speed):
                        ang = np.degrees(np.arccos(np.clip(
                            float(a.vel @ b.vel) / max(a.speed * b.speed, 1e-9), -1, 1)))
                        lead = a if float((a.pos - b.pos) @ (a.vel + b.vel)) > 0 else b
                        rear = b if lead is a else a
                        behind = float((lead.pos - rear.pos) @ rear.vel) > 0
                        if ang < p.follow_angle and behind:
                            w = (t, lead.id, rear.id, 0.0, d_now,
                                 float(lead.pos[0]), float(lead.pos[1]),
                                 float(rear.pos[0]), float(rear.pos[1]))
                else:
                    raise ValueError(f'unknown predicate {p.predicate!r}')
                # persistence gate, for ARC pairs only.  A straight-straight
                # pair is exactly the CV prediction, whose live precision
                # needs no gate (measured 91% of the oracle) -- gating it
                # just delays first warnings and drops short events
                # (measured: event recall 70% -> 62% of oracle).  The gate
                # exists to catch flickering conflicts conjured by a jittery
                # turn hypothesis, so it applies when either track is
                # extrapolated along an arc.  Resetting the count is
                # reserved for an EVALUATED pair whose condition came out
                # false -- a frame where one car's detection dropped (the
                # pair never reached this loop) is missing evidence, not
                # counter-evidence, and must not restart the count: at ~92%
                # per-car detection recall a reset-on-missing gate chops
                # real warning streams to bits (live: recall 64% -> 44%).
                key = (min(a.id, b.id), max(a.id, b.id))
                if w is None:
                    self._streak.pop(key, None)
                    continue
                need = (p.warn_persist if abs(a.omega_hat) >= 0.02
                        or abs(b.omega_hat) >= 0.02 else 1)
                n = (self._streak.get(key) or (0, t))[0] + 1
                self._streak[key] = (n, t)
                if n < need:
                    continue
                warnings.append(w)
                if t - self.lastalert.get(key, -1e9) >= p.cooldown:
                    self.lastalert[key] = t
                    alerts.append(w)
        # unevaluated pairs keep their count briefly (a dropout bridge), but
        # anything unseen for over a second starts over
        self._streak = {k: v for k, v in self._streak.items() if t - v[1] <= 1.2}
        return live, warnings, alerts


# -------------------------------------------------------------------- scoring
def auc(pos, neg):
    """P(random positive > random negative), ties counted half."""
    pos = np.asarray(pos, float).ravel()
    neg = np.asarray(neg, float).ravel()
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return float('nan')
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind='mergesort')
    ranks = np.empty(allv.size, float)
    ranks[order] = np.arange(1, allv.size + 1)
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(cnt.size)
    np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2)
                 / (pos.size * neg.size))


class GTHistory:
    """Ground-truth trajectories as arrays: T (n,), P (n, N, 2)."""

    def __init__(self, times, positions):
        n = min(len(p) for p in positions) if positions else 0
        self.T = np.asarray(times, float)
        self.P = (np.stack([np.asarray(p, float)[:n, :2] for p in positions])
                  if positions else np.zeros((0, 0, 2)))
        self.N = n
        self._pair = {}

    def at(self, t):
        k = int(np.clip(np.searchsorted(self.T, t), 0, len(self.T) - 1))
        return self.P[k]

    def pair_dist(self, i, j):
        key = (i, j)
        if key not in self._pair:
            self._pair[key] = np.hypot(self.P[:, i, 0] - self.P[:, j, 0],
                                       self.P[:, i, 1] - self.P[:, j, 1])
        return self._pair[key]

    def min_dist(self, i, j, t0, horizon):
        a = np.searchsorted(self.T, t0, side='left')
        b = np.searchsorted(self.T, t0 + horizon, side='right')
        if b <= a:
            return float('inf')
        return float(self.pair_dist(i, j)[a:b].min())


def find_events(gt, dthr, pose, event_gap=3.0):
    """True conflicts: a pair's real distance below dthr, grouped in time.

    Each event: dict(i, j, t, visible, lead) where t is the moment of minimum
    distance, visible says both were in the frame then, and lead is how long
    both had been continuously in the frame before it.
    """
    T, P, N = gt.T, gt.P, gt.N
    if len(T) < 2:
        return []
    vis = in_view(P[..., 0], P[..., 1], pose)          # (n, N)
    out = []
    for i in range(N):
        for j in range(i + 1, N):
            d = gt.pair_dist(i, j)
            below = np.nonzero(d < dthr)[0]
            if below.size == 0:
                continue
            groups, cur = [], [below[0]]
            for k in below[1:]:
                if T[k] - T[cur[-1]] > event_gap:
                    groups.append(cur)
                    cur = [k]
                else:
                    cur.append(k)
            groups.append(cur)
            for g in groups:
                g = np.array(g)
                k = int(g[np.argmin(d[g])])
                both = vis[:, i] & vis[:, j]
                kk = k
                while kk > 0 and both[kk - 1]:
                    kk -= 1
                lead = float(T[k] - T[kk]) if both[k] else 0.0
                out.append(dict(i=i, j=j, t=float(T[k]), visible=bool(both[k]), lead=lead))
    return out


def score_warnings(warnings, gt, pose, dthr, horizon=8.0, lead_min=1.0,
                   match_m=6.0, event_gap=3.0):
    """Precision, recall, lead time and TTC error against ground truth.

    A warning maps each of its two tracks to the nearest true vehicle at that
    moment (within match_m).  It is correct if that pair really comes within
    dthr during [t0, t0 + horizon].  An event counts as caught if some correct
    warning on its pair came at least lead_min before it.
    """
    events = [e for e in find_events(gt, dthr, pose, event_gap) if e['visible']]
    by_pair = {}
    for e in events:
        by_pair.setdefault((e['i'], e['j']), []).append(e)
    tp = fp = unmapped = 0
    lead, ttc_err = {}, []
    for w in warnings:
        t0, _, _, ttc, _, ax, ay, bx, by = w
        G = gt.at(t0)
        if len(G) < 2:
            continue
        ia = int(np.argmin(np.hypot(G[:, 0] - ax, G[:, 1] - ay)))
        ib = int(np.argmin(np.hypot(G[:, 0] - bx, G[:, 1] - by)))
        if (ia == ib or np.hypot(G[ia, 0] - ax, G[ia, 1] - ay) > match_m
                or np.hypot(G[ib, 0] - bx, G[ib, 1] - by) > match_m):
            unmapped += 1
            continue
        i, j = min(ia, ib), max(ia, ib)
        if gt.min_dist(i, j, t0, horizon) < dthr:
            tp += 1
            for e in by_pair.get((i, j), []):
                if t0 <= e['t'] - lead_min and e['t'] - t0 <= horizon:
                    key = (i, j, round(e['t'], 3))
                    lead[key] = max(lead.get(key, 0.0), e['t'] - t0)
                    ttc_err.append(abs((t0 + ttc) - e['t']))
        else:
            fp += 1
    caught = set(lead)
    bins = []
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 1e9)):
        sel = [e for e in events if lo <= e['lead'] < hi]
        got = sum(1 for e in sel if (e['i'], e['j'], round(e['t'], 3)) in caught)
        bins.append((lo, hi, len(sel), got))
    return dict(n_warn=tp + fp, tp=tp, fp=fp, unmapped=unmapped,
                precision=tp / max(tp + fp, 1), n_events=len(events),
                caught=len(caught), recall=len(caught) / max(len(events), 1),
                lead_med=float(np.median(list(lead.values()))) if lead else float('nan'),
                ttc_err_med=float(np.median(ttc_err)) if ttc_err else float('nan'),
                bins=bins)


def oracle_warnings(gt, pose, p=None, vel_win=0.5, rate_hz=10.0):
    """The same predictor fed true positions and finite-difference velocities."""
    p = p or Params()
    T, P, N = gt.T, gt.P, gt.N
    out, last = [], -1e9
    for k in range(len(T)):
        if T[k] - last < 1.0 / rate_hz:
            continue
        last = T[k]
        k0 = int(np.searchsorted(T, T[k] - vel_win))
        if k0 >= k:
            continue
        V = (P[k] - P[k0]) / (T[k] - T[k0])
        vis = in_view(P[k, :, 0], P[k, :, 1], pose)
        for i in range(N):
            for j in range(i + 1, N):
                if not (vis[i] and vis[j]):
                    continue
                if max(np.hypot(*V[i]), np.hypot(*V[j])) < p.coll_speed:
                    continue
                if float(np.hypot(*(P[k, i] - P[k, j]))) < p.coll_sep_min:
                    continue
                tc, dm = closest_approach(P[k, i], V[i], P[k, j], V[j])
                if dm < p.coll_dist and 0.0 < tc < p.horizon:
                    out.append((float(T[k]), -1, -1, tc, dm, float(P[k, i, 0]),
                                float(P[k, i, 1]), float(P[k, j, 0]), float(P[k, j, 1])))
    return out


def detection_recall(live, gt_xy, pose, match_m=6.0, margin=0):
    """Share of in-view true vehicles that some live track covers.
    margin (px) leaves out vehicles that close to the image border."""
    G = np.asarray(gt_xy, float).reshape(-1, 2)
    if len(G) == 0:
        return None
    vis = in_view(G[:, 0], G[:, 1], pose, margin)
    if not vis.any():
        return None
    hit = 0
    for g in G[vis]:
        if live and min(float(np.hypot(t.pos[0] - g[0], t.pos[1] - g[1])) for t in live) < match_m:
            hit += 1
    return hit / int(vis.sum())


# ----------------------------------------------- instruction-only grounding
# A fixed, scene-independent bank of generic aerial background words.  The
# robot's own map picks from it (AutoBG); no user ever writes background words.
VOCAB_BANK = ['asphalt road', 'grass', 'building', 'rooftop', 'tree',
              'parking lot', 'sidewalk', 'road intersection', 'crosswalk',
              'sports field', 'water', 'shadow on the ground', 'pavement',
              'bare ground', 'bushes', 'stadium', 'playground', 'lane markings',
              'garden', 'dirt path', 'fence', 'wall', 'shipping container',
              'air conditioning unit', 'chimney', 'solar panel']
AUTOBG_PROTOS = 8        # k-means prototypes of the map's patch features
AUTOBG_MIN_SHARE = 0.05  # smaller clusters are not "background" (could BE the query)
AUTOBG_GUARD = 0.25      # selected words this close to the query (centered cos) drop


def norm_rows(a):
    a = np.asarray(a, np.float64)
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


def kmeans(X, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d = (X * X).sum(1)[:, None] - 2.0 * (X @ C.T) + (C * C).sum(1)[None]
        a = d.argmin(1)
        for j in range(k):
            if (a == j).any():
                C[j] = X[a == j].mean(0)
    return C


class AutoBG:
    """The map writes its own background prompts.

    fit() clusters the map's patch features; every big cluster names itself
    with the 2 bank words it matches best ("what is this scene made of").
    words_for(query) drops selected words semantically entangled with the
    query -- 'red car' must never be a negative for 'car' -- by centered text
    similarity, where centering by the bank mean removes the text-modality
    context (text embeddings share ~86 % of their length).  Measured on the
    real recording: AUC 0.983/0.966 vs 0.997/0.983 for hand-written words,
    with the most wording-stable thresholds of all variants tested."""

    def __init__(self, vocab_vecs, bank_mean=None, protos=AUTOBG_PROTOS,
                 min_share=AUTOBG_MIN_SHARE, guard=AUTOBG_GUARD, seed=0):
        self.vv = norm_rows(vocab_vecs)
        self.mu_t = (np.asarray(bank_mean, np.float64) if bank_mean is not None
                     else self.vv.mean(0))
        self.protos, self.min_share, self.guard, self.seed = protos, min_share, guard, seed
        self.C = None
        self.sel = []
        self.proto_shares = None

    def fit(self, patches, sub=6000):
        X = norm_rows(np.asarray(patches, np.float64))
        rng = np.random.default_rng(self.seed)
        S = X[rng.choice(len(X), min(sub, len(X)), replace=False)]
        C = kmeans(S, self.protos, seed=self.seed)
        d = (X * X).sum(1)[:, None] - 2.0 * (X @ C.T) + (C * C).sum(1)[None]
        share = np.bincount(d.argmin(1), minlength=self.protos) / len(X)
        self.C = norm_rows(C[share >= self.min_share])
        self.proto_shares = share
        match = self.C @ self.vv.T
        self.sel = sorted(set(int(j) for row in np.argsort(match, 1)[:, -2:]
                              for j in row))
        return self

    def cen(self, t):
        return norm_rows(norm_rows(np.atleast_2d(t)) - self.mu_t)

    def words_for(self, qvec):
        cq = self.cen(qvec)[0]
        keep = [j for j in self.sel if float(self.cen(self.vv[j])[0] @ cq) < self.guard]
        return keep if keep else list(self.sel)

    def text_matrix(self, qvec):
        """[query; chosen background words], ready for relevancy_from_features."""
        return np.vstack([np.atleast_2d(np.asarray(qvec, np.float64)),
                          self.vv[self.words_for(qvec)]])


# ------------------------------------------------- two-layer world: static half
STATIC_EVERY = 2.0       # s between static-layer updates (parked things do not move;
#                          the 2x2-tiled encoding costs 4 frames' worth, so not every frame)
STATIC_TILES = 2         # static layer reads 2x2-tiled relevancy: 2.3 m patches, measured
#                          parked-car AUC 0.935 vs 0.899 at 4.6 m, adjacent cars separate
STATIC_ALPHA = 0.15      # EMA weight per update (~7 updates = ~13 s of memory)
STATIC_K = 6.0           # fallback threshold: median + K * 1.4826 * MAD of the contrast
STATIC_MIN_OBS = 6       # a patch must be seen unmasked this often to count (~12 s)
STATIC_BG = 7            # local-background window in 4.6 m patches (~32 m), scaled to the grid
STATIC_EDGE_PX = 16      # image band (one 4.6 m patch) where nothing is reported or scored:
#                          cars there are cut off and have no full surroundings to compare
STATIC_MAD_FLOOR = 0.02  # fallback only (no movers seen yet): minimum contrast spread


def coarse_motion_mask(shape, blobs, live, pose, dilate=1):
    """Patches (coarse h x w grid) that something moving covers right now:
    every raw motion blob's box and every live track, grown by `dilate`
    patches (a car's features smear into the next patch).  The static layer
    does not learn there, so moving things never enter it."""
    from scipy import ndimage
    h, w = shape
    m = np.zeros((h, w), bool)
    for b in blobs:
        r0 = int(np.clip(np.floor((b.v - b.bh / 2) * h / H), 0, h - 1))
        r1 = int(np.clip(np.floor((b.v + b.bh / 2) * h / H), 0, h - 1))
        c0 = int(np.clip(np.floor((b.u - b.bw / 2) * w / W), 0, w - 1))
        c1 = int(np.clip(np.floor((b.u + b.bw / 2) * w / W), 0, w - 1))
        m[r0:r1 + 1, c0:c1 + 1] = True
    for tr in live:
        u, v = ground_to_pixel(float(tr.pos[0]), float(tr.pos[1]), pose)
        r, c = int(np.floor(v * h / H)), int(np.floor(u * w / W))
        if 0 <= r < h and 0 <= c < w:
            m[r, c] = True
    if dilate and m.any():
        m = ndimage.binary_dilation(m, iterations=dilate)
    return m


class StaticLayer:
    """The static half of the two-layer world model (stage 1: hovering, so
    image patches ARE fixed ground cells).

    Per patch, an EMA of the query's relevancy -- but only where nothing
    moves (coarse_motion_mask), so it accumulates what STAYS: parked cars,
    not traffic.  The dynamic half is the tracker.  A find query reads both.

    Instances are compact groups of patches that stand out from THEIR OWN
    SURROUNDINGS: subtract a local median (STATIC_BG x STATIC_BG patches) --
    a top-hat -- then keep what exceeds median + K * MAD of that contrast map.
    Not a global threshold: the background is several things at once (road,
    roofs, grass score differently), and on such a multi-modal map a global
    median + MAD lands in one mode and lets the whole road through (found by
    the synthetic test: 120 road patches merged two parked cars into one).
    After the top-hat the background is ~0 everywhere.

    How much must a patch stand out?  The dynamic layer already knows what
    a real query object scores in THIS scene with THIS wording: the class
    score of the tracked movers (car_ref).  A parked car should look about
    as car-like, so a patch counts when it rises at least half-way from its
    surroundings to car_ref.  Only with no movers seen yet does it fall back
    to median + K * MAD of the contrast (MAD floored at STATIC_MAD_FLOOR: a
    perfectly flat background would otherwise let any bump through).  No
    fixed score either way: the probability scale moves with the wording."""

    def __init__(self, alpha=STATIC_ALPHA, k=STATIC_K, min_obs=STATIC_MIN_OBS):
        self.alpha, self.k, self.min_obs = alpha, k, min_obs
        self.ema = self.n = None

    def update(self, R, moving):
        R = np.asarray(R, np.float64)
        if self.ema is None:
            self.ema = np.zeros_like(R)
            self.n = np.zeros(R.shape, np.int64)
        upd = ~np.asarray(moving, bool)
        first = upd & (self.n == 0)
        rest = upd & (self.n > 0)
        self.ema[first] = R[first]
        self.ema[rest] += self.alpha * (R[rest] - self.ema[rest])
        self.n[upd] += 1

    def contrast(self):
        """ema minus its local median: what stands out from its surroundings.
        The window covers the same ground (~32 m) whatever the patch size."""
        from scipy import ndimage
        valid = self.n >= self.min_obs
        E = self.ema.copy()
        E[~valid] = float(np.median(self.ema[valid])) if valid.any() else 0.0
        size = int(round(STATIC_BG * E.shape[0] / (H // 16))) | 1
        return E - ndimage.median_filter(E, size=size, mode='nearest'), valid

    def interior(self):
        """Patches outside the STATIC_EDGE_PX image band."""
        h, w = self.ema.shape
        b = max(1, int(round(STATIC_EDGE_PX * h / H)))
        m = np.zeros((h, w), bool)
        m[b:h - b, b:w - b] = True
        return m

    def threshold(self):
        if self.ema is None:
            return None
        C, valid = self.contrast()
        v = C[valid]
        if v.size < 20:
            return None
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        return med + self.k * 1.4826 * max(mad, STATIC_MAD_FLOOR)

    def instances(self, pose, floor=0.0, car_ref=None):
        """-> [dict(x, y, u, v, score, patches)], strongest first.
        floor: a patch must also be car-like at all (the detection threshold).
        car_ref: typical score of the query's tracked movers (see class doc)."""
        from scipy import ndimage
        if self.ema is None:
            return []
        C, valid = self.contrast()
        if valid.sum() < 20:
            return []
        if car_ref is not None:
            local_bg = self.ema - C
            need = 0.5 * (float(car_ref) - local_bg)
            hot = valid & (C > np.maximum(need, 0.0)) & (C > 0) & (self.ema > floor)
        else:
            hot = valid & (C > self.threshold()) & (self.ema > floor)
        hot &= self.interior()
        h, w = self.ema.shape
        lab, n = ndimage.label(hot)
        out = []
        for i in range(1, n + 1):
            rr, cc = np.nonzero(lab == i)
            wt = self.ema[rr, cc]
            r, c = float((rr * wt).sum() / wt.sum()), float((cc * wt).sum() / wt.sum())
            u, v = (c + 0.5) * W / w, (r + 0.5) * H / h
            x, y = pixel_to_ground(u, v, float(pose[2]), pose)
            out.append(dict(x=float(x), y=float(y), u=u, v=v, score=float(wt.max()),
                            patches=int(len(rr))))
        out.sort(key=lambda d: -d['score'])
        return out


def match_points(found, truth, radius):
    """Greedy one-to-one matching of found (x, y) to truth (x, y) within
    radius -> (n_matched_truth, n_matched_found)."""
    found = np.asarray(found, float).reshape(-1, 2)
    truth = np.asarray(truth, float).reshape(-1, 2)
    if not len(found) or not len(truth):
        return 0, 0
    D = np.hypot(found[:, None, 0] - truth[None, :, 0], found[:, None, 1] - truth[None, :, 1])
    used_f, used_t = set(), set()
    for k in np.argsort(D, axis=None):
        i, j = divmod(int(k), D.shape[1])
        if D[i, j] > radius:
            break
        if i in used_f or j in used_t:
            continue
        used_f.add(i)
        used_t.add(j)
    return len(used_t), len(used_f)


def mask_cells(x_coords, y_coords, rows, now, max_dt=3.0):
    """Numpy mirror of the cell rasterizer apply_mask_patch.py inserts into
    HALO's aggregate_to_grid (kept in lockstep; the patch is torch).
    Returns the (H, W) bool grid of cells inside any extrapolated circle.
    x_coords: (H,) cell-centre x;  y_coords: (W,) cell-centre y;
    rows: (M, 6) [x, y, vx, vy, r, t_wall]."""
    x_coords = np.asarray(x_coords, np.float64)
    y_coords = np.asarray(y_coords, np.float64)
    rows = np.asarray(rows, np.float64).reshape(-1, 6)
    if len(rows) == 0:
        return np.zeros((len(x_coords), len(y_coords)), bool)
    dt = np.clip(now - rows[:, 5], 0.0, max_dt)
    cx = rows[:, 0] + rows[:, 2] * dt
    cy = rows[:, 1] + rows[:, 3] * dt
    d2 = ((x_coords[:, None, None] - cx[None, None]) ** 2 +
          (y_coords[None, :, None] - cy[None, None]) ** 2)
    return (d2 <= rows[None, None, :, 4] ** 2).any(axis=-1)


def carve_freed(prev, cur, counts):
    """Numpy mirror of departure carving: cells that were masked and no
    longer are get their observation count reset, so HALO's own new-cell
    path rewrites them fresh on the next observation.  Mutates counts,
    returns the freed bool grid."""
    freed = prev & ~cur
    counts[freed] = 0
    return freed
