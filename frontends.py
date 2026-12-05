"""
frontends -- one frame in, tracked vehicles and conflict warnings out.

This is everything track_live.py does per frame, without ROS, so it can be
tested on synthetic frames.  track_live.py only decodes messages, calls
Pipeline.process() and publishes what comes back.

Four front-ends, chosen with --det:

  depth      height above a running-max ground model.  Needs the simulator's
             exact depth; an upper bound, not a deployable method.
  color      appearance differencing against a median background.  Camera
             only.  Finds anything that moves, including shadows, and cannot
             say what it is.
  hybrid     color for WHERE something moves + relevancy for WHAT it is: a
             candidate is kept only if it scores as the queried object.
             Camera only.  This is the method meant for real use.
  relevancy  relevancy alone, thresholded per frame.  Camera only.  Lights up
             parked objects of the class too; kept as the comparison.

hybrid and relevancy ground a single bare query word (--query, e.g. 'car')
with AutoBG: during the same warm-up that builds the pixel background model,
patch features are collected and the map picks its own background words from
a fixed bank (halo_core.AutoBG).  Nobody writes foreground phrases or
background word lists any more.

"Camera only" means the depth image is not read at all: the ground distance
of a blob is taken as the drone's altitude from its pose (flat ground), which
a real drone knows from GPS/barometer.  The cost is a scale error of
car_height / altitude = 1.5 / 120 = 1.25 %, i.e. at most ~1 m at the image
corner, and it is the same for every vehicle so velocities are barely touched.
"""
import time

import numpy as np

import halo_core as hc

KINDS = ('depth', 'color', 'hybrid', 'relevancy')
REL_THRESH = None     # None = calibrate from the warm-up map (see _build)
CLS_THRESH = None     # idem; a number forces a fixed threshold
THRESH_MAD = 6.0      # auto threshold: median + THRESH_MAD * 1.4826 * MAD
THRESH_FLOOR, THRESH_CAP = 0.01, 0.45
MERGE_M = {'depth': 3.0, 'color': 3.0, 'hybrid': 3.0, 'relevancy': 6.0}


def query_ensemble(q):
    """The aerial template is the system's knowledge, not the user's: the
    user says 'car', the positives become ['car', 'a car seen from above'].
    On the real recording this lifts the median car probability from 0.05 to
    0.52 (TPR 97.5 %) because the template carries the aerial context."""
    tpl = f'a {q} seen from above'
    return [q] if q.strip().lower() == tpl or ' ' in q.strip() else [q, tpl]


class Pipeline:
    def __init__(self, kind, enc=None, params=None, use_depth=None,
                 rel_thresh=REL_THRESH, cls_thresh=CLS_THRESH, query='car',
                 fit_stride=2, rel_fit_frames=26, static=False, drop_bg=(),
                 static_tiles=None):
        if kind not in KINDS:
            raise ValueError(f'unknown front-end {kind!r}; choose from {KINDS}')
        if kind in ('hybrid', 'relevancy'):
            if enc is None:
                raise ValueError(f'{kind} needs the HALO encoder')
            for need in ('features', 'text'):
                if not hasattr(enc, need):
                    raise ValueError(f'{kind} 的编码器缺少 {need}() (AutoBG 需要)')
        self.kind, self.enc = kind, enc
        self.use_depth = (kind == 'depth') if use_depth is None else bool(use_depth)
        if kind == 'depth' and not self.use_depth:
            raise ValueError('the depth front-end cannot run without depth')
        self.rel_thresh, self.cls_thresh = rel_thresh, cls_thresh
        self.merge_m = MERGE_M[kind]
        self.det = (hc.DepthDetector() if kind == 'depth'
                    else hc.MotionDetector() if kind in ('color', 'hybrid') else None)
        self.core = hc.TrackerCore(params)
        self.query, self.fit_stride = query, fit_stride
        self.rel_fit_frames = rel_fit_frames
        self.npos, self.auto_thresh = 1, None
        self._fit, self._seen = [], 0
        self.autobg, self.tmat, self.bg_words = None, None, None
        self.ms_det, self.ms_enc, self.ms_all = [], [], []
        self.n_cand = self.n_kept = 0
        # the static half of the two-layer world (find tasks): it reuses the
        # relevancy map this frame already computed -- one encoding, two layers
        if static and kind != 'hybrid':
            raise ValueError('the static layer needs the hybrid front-end (relevancy every frame)')
        self.static = hc.StaticLayer() if static else None
        self._R = None
        self._car_scores = []      # what tracked movers score on the static map: its yardstick
        self._st_last, self._st_found = -1e9, []
        self.ms_static = []
        # DIAGNOSTIC ONLY (never a default): background words to leave out, to
        # test whether a word competes with the query where the query lives
        self.drop_bg = tuple(drop_bg)
        self.static_tiles = hc.STATIC_TILES if static_tiles is None else int(static_tiles)

    @property
    def warmup_frames(self):
        if self.det is None:
            return self.rel_fit_frames if self.kind == 'relevancy' else 0
        return getattr(self.det, 'warmup_frames', getattr(self.det, 'warmup', 0))

    def _collect(self, rgb):
        if len(self._fit) * self.fit_stride <= self._seen:
            self._fit.append(np.asarray(self.enc.features(rgb), np.float32))
        self._seen += 1

    def _build(self, rgb):
        """End of warm-up: the map picks the query's background words AND
        calibrates the decision threshold from its own score distribution.

        Why calibrated and not fixed: the softmax probability scale moves
        with the number and kind of negatives (with hand-written 3-word sets
        a car saturates near 1.0; with AutoBG's 7-9 words the bare word 'car'
        put real cars at median 0.053) -- a fixed 0.5 silently rejected
        everything in the first live run.  The warm-up patches are >= 98 %
        background, so median + 6 MAD of their scores is a robust background
        ceiling; measured on the real recording: TPR 97.5 %, road FPR 4.8 %."""
        if not self._fit:
            self._fit.append(np.asarray(self.enc.features(rgb), np.float32))
        P = np.concatenate([f.reshape(f.shape[0], -1).T for f in self._fit])
        ab = hc.AutoBG(np.asarray(self.enc.text(hc.VOCAB_BANK), np.float64)).fit(P)
        qv = np.asarray(self.enc.text([self.query]), np.float64)[0]
        pos = np.asarray(self.enc.text(query_ensemble(self.query)), np.float64)
        self.npos = len(pos)
        words = ab.words_for(qv)
        if self.drop_bg:
            words = [j for j in words if hc.VOCAB_BANK[j] not in self.drop_bg]
        self.tmat = np.vstack([pos, ab.vv[words]])
        self.bg_words = [hc.VOCAB_BANK[j] for j in words]
        scores = np.concatenate([
            np.asarray(hc.relevancy_from_features(f, self.tmat, self.npos)).ravel()
            for f in self._fit])
        med = float(np.median(scores))
        mad = float(np.median(np.abs(scores - med)))
        self.auto_thresh = float(np.clip(med + THRESH_MAD * 1.4826 * mad,
                                         THRESH_FLOOR, THRESH_CAP))
        if self.cls_thresh is None:
            self.cls_thresh = self.auto_thresh
        if self.rel_thresh is None:
            self.rel_thresh = self.auto_thresh
        self.autobg = ab
        self._fit = []

    def _static_update(self, rgb, raw, live, pose):
        """One static-layer step on 2x2-tiled relevancy (2.3 m patches).
        The yardstick (what a real query object scores on THIS map) is read
        off the same map at the tracked movers, so both share one scale."""
        ts = time.time()
        tiled = getattr(self.enc, 'features_tiled', None)
        feat = (tiled(rgb, self.static_tiles) if tiled and self.static_tiles > 1
                else self.enc.features(rgb))
        R = np.asarray(hc.relevancy_from_features(feat, self.tmat, self.npos), np.float64)
        h, w = R.shape
        f = max(1, h // (hc.H // 16))
        mov = hc.coarse_motion_mask(R.shape, raw, self.core.tracks, pose, dilate=f)
        self.static.update(R, mov)
        for tr in live:
            u, v = hc.ground_to_pixel(float(tr.pos[0]), float(tr.pos[1]), pose)
            r, c = int(v * h / hc.H), int(u * w / hc.W)
            if 0 <= r < h and 0 <= c < w:      # car + its shadow: max over a car-sized box
                self._car_scores.append(float(R[max(r - f, 0):r + f + 1,
                                                max(c - f, 0):c + f + 1].max()))
        self._car_scores = self._car_scores[-2000:]
        ref = float(np.median(self._car_scores)) if len(self._car_scores) >= 10 else None
        found = self.static.instances(pose, floor=self.auto_thresh or 0.0, car_ref=ref)
        self.ms_static.append(1000 * (time.time() - ts))
        return found

    def _rel(self, rgb):
        """Relevancy of the query word, AutoBG-grounded, coarse grid."""
        te = time.time()
        feat = self.enc.features(rgb)
        R = hc.relevancy_from_features(feat, self.tmat, self.npos)
        self.ms_enc.append(1000 * (time.time() - te))
        return R

    def _range(self, depth, pose):
        if self.use_depth:
            return np.asarray(depth, np.float64)
        return np.full((hc.H, hc.W), float(pose[2]))

    def process(self, t, rgb, depth, pose):
        """Returns None while warming up, else a dict with
        live, warnings, alerts, dets [(x, y, score)], n_cand, and
        cand [(x, y, half_diag_m)]: EVERY raw motion blob of this frame on the
        ground, before classification or track confirmation (the instant
        mask in mask_node.py uses these)."""
        t0 = time.time()
        rng = self._range(depth, pose)
        scored = None
        raw = []
        if self.kind == 'relevancy':
            if self._seen < self.rel_fit_frames:
                self._collect(rgb)
                return None
            if self.tmat is None:
                self._build(rgb)
            scored = hc.relevancy_blobs(self._rel(rgb), rng, self.rel_thresh)
            n_cand = len(scored)
        else:
            td = time.time()
            blobs = self.det(rgb, rng)
            self.ms_det.append(1000 * (time.time() - td))
            if blobs is None:
                if self.kind == 'hybrid':
                    self._collect(rgb)      # same warm-up feeds AutoBG
                return None
            n_cand = len(blobs)
            raw = blobs
            if self.kind == 'hybrid':
                if self.tmat is None:
                    self._build(rgb)
                self._R = self._rel(rgb)
                scored = hc.classify_candidates(blobs, self._R, self.cls_thresh)
            else:
                scored = [(b, None) for b in blobs]
        self.n_cand += n_cand
        self.n_kept += len(scored)
        pts = [hc.pixel_to_ground(b.u, b.v, b.d, pose) for b, _ in scored]
        dets = hc.merge_detections(pts, [b.area for b, _ in scored], self.merge_m,
                                   [s for _, s in scored])
        live, warnings, alerts = self.core.step(t, dets)
        cand = [hc.pixel_to_ground(b.u, b.v, b.d, pose) +
                (0.5 * float(np.hypot(b.bw, b.bh)) * b.d / hc.FX,) for b in raw]
        static = None
        if self.static is not None and self.tmat is not None:
            if t - self._st_last >= hc.STATIC_EVERY:
                self._st_last = t
                self._st_found = self._static_update(rgb, raw, live, pose)
            static = self._st_found
        self.ms_all.append(1000 * (time.time() - t0))
        return dict(live=live, warnings=warnings, alerts=alerts, dets=dets, n_cand=n_cand,
                    cand=cand, static=static)
