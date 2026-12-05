# HALO v2 — Moving Vehicle Detection / Tracking / Two-Car Collision Prediction (Stage 1: Hovering Drone)

Version `halo-v2 2026-11-09`. This suite replaces all previous scattered scripts (`track_cars*`, `track_both`, `measure_*`, `sweep_*`, etc.). Old files do not need to be deleted, but are no longer used.

## Files

| File | Description | Requirements |
|---|---|---|
| `halo_core.py` | Core logic: projection geometry, three detectors, Kalman tracking, closest-point-of-approach collision prediction, scoring | numpy, scipy |
| `frontends.py` | Per-frame pipeline: detection → (classification) → merging → tracking → warning | Same as above |
| `halo_encoder.py` | Calls HALO's own RADIO encoder to compute relevancy (same path as `sem_gridmap`) | GPU ~4 GB |
| `halo_viz.py` | Visualization: camera frame annotations, top-down GIF | PIL |
| `rosio.py` | ROS messages ↔ numpy, RViz markers | — |
| `selfcheck.py` | **Step 1**: checks topics, depth encoding, intrinsics, hovering, projection conventions | ROS |
| `track_live.py` | **Main program**: live detection & tracking + RViz display + automatic scoring on exit | ROS |
| `capture.py` | Records frames, ground truth, and HALO accumulated grid (for `analyze.py`) | ROS + `sem_gridmap_node` running |
| `analyze.py` | Recomputes all measurements on the relevancy grid (excluding parked vehicles) | GPU |
| `render_find.py` | Single image for the `find` task: aerial basemap overlaid with moving cars (green boxes) and parked cars (cyan diamonds) | PIL |
| `check_static.py` | Plots static-layer detections alongside manually verified parked cars on the same clean aerial map | PIL |
| `test_*.py` | Offline tests on synthetic scenes with known ground truth; `install.sh` runs all of them | — |

## Four Detection Frontends (`--det`)

- `hybrid` **← Recommended method**. Camera only: frame differencing finds "where something is moving", and HALO relevancy determines "whether it is a car". Does not read depth maps or rely on height.
- `color` Camera only: frame differencing only (shadows and moving dark blobs are also treated as targets; for baseline comparison).
- `relevancy` Camera only: HALO relevancy thresholding only (parked cars also light up; for baseline comparison).
- `depth` Uses exact simulator depth (unavailable in reality; for upper-bound reference only).

In camera-only modes, ground distance is taken from the flight altitude in the pose (flat-ground assumption). A 1.5 m car roof introduces a 1.25% scale error, at most ~1 m. When a car casts a shadow, the tracked point lands at the center of "car + shadow", offset by about half a shadow length; since all cars share the same offset direction, inter-vehicle distances and collision predictions are unaffected (verified in tests).

## Run Order

```bash
# 0. Install + offline tests (no Unity needed)
mkdir -p /root/halo/v2
tar -xzf /root/halo/halo_v2.tar.gz -C /root/halo/v2 --strip-components=1
bash /root/halo/v2/install.sh

# 1. Start simulation (tmuxp as usual) → Unity Play → uncheck pose cmd subscriber (drone hovers)
source /root/ros2_ws/install/setup.bash
cd /root/halo/v2
python3 selfcheck.py                      # Must have no FAIL

# 2. Record data (sem_gridmap_node must be running)
python3 capture.py --secs 240

# 3. Stop HALO mapping node (free VRAM), then analyze
pkill -f sem_gridmap_node
python3 analyze.py /root/halo/v2_results/capture.npz

# 4. Live tracking, 240 s for each of the four frontends
python3 track_live.py --det hybrid --secs 240 --gif /root/halo/v2_results/hybrid.gif
python3 track_live.py --det color --secs 240
python3 track_live.py --det relevancy --secs 240
python3 track_live.py --det depth --secs 240
```

RViz: Fixed Frame = `map`; Add → By topic → `/car_tracks` (MarkerArray) and `/car_tracks/image` (Image).

All results are saved in `/root/halo/v2_results/`.

## Motion-Masked Mapping (v2.8+, finalized in v2.11)

The EMA semantic map smears moving cars into ghost trails (measured 52% signal retention, trail $\tau \approx 5.7\text{ s}$). Two-part fix:

- `apply_mask_patch.py`: Patches HALO's `sem_gridmap` (creates `.bak`; `--revert` restores in one step). Core action: cells inside masked circles are not written—moving objects never enter the static map. Measured 52% → 33%, parked cars kept at 103% with zero false suppression.
- `mask_node.py`: CPU-only motion detection node that publishes `/moving_mask` circles, running in parallel with mapping. `/moving_mask_viz` displays cylinders in RViz.

Two **experimental switches that hurt performance in testing, off by default** (ablation data is in the paper materials):
- Departure carving (enabled via config `enable_carving: true`): zeroes out cells after a car leaves and overwrites on the current frame. Downside: feature halos behind the car get written at full weight—the slowness of EMA itself was filtering out those halos.
- Long memory (`mask_node.py --memory 20`): keeps masking temporarily stopped targets. Downside: ID switches leave behind many "tombstone circles" that freeze the road along with ghost trails. Only worth enabling in scenes where cars actually stop at red lights.

Usage: `python3 apply_mask_patch.py` → restart `sem_gridmap` (log shows `moving-object mask: ON, carving: OFF`) → run `python3 mask_node.py --secs 400` alongside mapping. When upgrading from an older version, run `--revert` first before re-patching (the script will remind you).

## Tracking Upgrade (v2.12)

- **IMM motion model** (interacting straight + left-turn + right-turn linear filters; extrapolation uses filtered yaw rate): 2.5 s prediction error on curves drops from 9.3 m → 3.5 m; false collision alarms caused by "the other car was actually turning" are cut by more than half; straight-line accuracy is unaffected. Collision prediction automatically extrapolates along arcs (`closest_approach_tracks`).
- **ID-switch prevention**: confirmed tracks coast for ~3 s after being lost (`miss_conf`), and terminated tracks enter a 4 s resurrection list (`reid_s`). A reappearing matching detection resumes the **original ID**, so collision prediction does not restart from scratch. Verified on synthetic scenes: 4 s occlusion preserves the ID (older version always switched).
- `track_live.py --motion cv` = constant-velocity prediction + ID-switch prevention; `--motion cv0` = pure legacy version (ablation baseline).
- v2.13: Turn rate changed to heading regression + significance + deadband (straight-moving cars are no longer bent by noise), plus `warn_persist` (collision condition must hold for 3 consecutive frames before alarming, filtering out flickering false conflicts). Live tests showed v2.12 had lower precision than CV (54% vs 64%, noisy curves bridged false collisions); v2.13 specifically fixes this.
- v2.15: The persistence gate applies only to "curved pairs" (3 consecutive frames required only if either car is turning); straight-straight pairs alarm immediately (matching CV behavior). Live ablations showed straight pairs do not need the gate (precision already at the 91% ceiling); the gate should only guard against curved-hypothesis jitter.

## Instant Masking (v2.18)

Previously, `mask_node` only drew circles for confirmed tracks (requiring 5 frames $\approx 1\text{ s}$), so the first second of every car entering the view leaked into the static map. Now **every foreground blob** from background subtraction gets a circle on the same frame (blob size + 2 m margin), and circles from the last 0.8 s are published together to cover the 0.3–0.5 s lag of HALO's frames behind ours. Offline test: first-second coverage 56% → 100%, zero false masking of parked cars. Message format is unchanged, so **the HALO patch does not need to be reapplied**. `--no-instant` reverts to the old behavior for comparison. In RViz: blue circles = track circles, orange circles = instant circles.

## VRAM Fix (v2.19)

Patches prior to v2.18 deleted masked points at the per-point level, which copied ~1.2 GB of point features and could trigger CUDA out-of-memory errors under tight VRAM. It now deletes masked cells after HALO averages by grid cell: bit-identical results with no extra copy. **When upgrading from an older version, you must run `--revert` first and re-apply the patch** (the script will remind you), then restart the mapping node.

## Finding Both Moving and Static Objects in One Instruction (v2.20)

No longer an either/or routing by instruction. The system maintains two layers simultaneously: the **dynamic layer** (tracked moving targets) and the **static layer** (parked/stationary objects). `"find X"` queries both layers; `"find a moving X"` queries only the dynamic layer; `"find parked X"` queries only the static layer; relational queries like `"2 cars may collide"` still run on the dynamic layer only.

```bash
python3 track_live.py --instruct "find a car" --secs 240 --gif /root/halo/v2_results/find.gif
```

The static layer shares the same per-frame encoding as the tracker (no extra VRAM): each cell accumulates how much it resembles the query, skipping cells where motion is present (foreground blobs + tracked targets, dilated by one cell). Parked cars = patches whose score rises more than halfway from the surrounding background toward the typical car score; the typical car score is taken directly from the classification scores of moving cars tracked in the dynamic layer, so no hardcoded threshold is needed. In RViz: cyan cubes = static layer (parked), green/red boxes = dynamic layer (moving). In GIFs: cyan diamonds = parked. Scoring automatically compares against the 30 manually verified parked cars in `/root/halo/v2_results/analysis/results.json` (configurable via `--parked`).

## Fine Static Grid + Border Handling (v2.21)

- The static layer defaults to 2×2 tiled encoding (2.3 m per cell, making closely parked cars easier to separate), updated every 2 s; `--static-tiles 1` reverts to the previous 4.6 m coarse grid for comparison.
- Outermost 16-pixel border of the frame: excluded from static-layer reports and scoring (cars are only half-visible and lack a full neighborhood for comparison).
- `--drop-bg "parking lot"`: **diagnostic switch** that excludes the specified background word from `autobg`, used to verify that word competition suppresses car scores in parking lots. For controlled experiments only, not a production rule.
- `check_static.py`: title bar moved outside the image; border region outlined with a dashed box, and annotations inside it are drawn as gray circles and excluded from scoring.