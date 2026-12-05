# Final project progress — SO-100 cube push

**Task:** SO-100 arm pushes a cube to a given goal location on a printed A3 workspace, with ArUco markers for vision. Control/learning planned via **reinforcement learning** (LeRobot as the robot interface).

**Hardware kit:** **one arm only** (follower) — no leader arm.

**Last updated:** 2026-12-05 (repo layout: `scripts/` + `playground/` + `calib/` / `printables/` / `scenes/` / `docs/`)

> **Maintainer note:** Update this file after every meaningful step (hardware, software, experiments).

---

## Goal of the project

- Mount SO-100 at the table edge on an **A3 landscape** mat.
- Camera on a **tripod** in front of the workspace (beyond the goal).
- Detect workspace + cube with **ArUco** (`DICT_4X4_50`).
- Push an **ArUco cube** onto a red **goal** square (not pick-and-place).
- Train / evaluate with **RL** (LeRobot for drivers/calibration; custom env + reward on top).
- With a single arm: no leader teleop — control via **Python / RL actions**.

---

## Layout of `final_project/`

| Path | Role |
|------|------|
| `scripts/` | Robot / sim CLIs (mirror, runtime, calib, scene, teleop, viewer) |
| `playground/` | Shared package: ArUco tracker, joint map, scene/mat generators, `paths.py` |
| `scenes/scene_a3_playground.xml` | Symlink → `vendor/Simulation/SO101/scene_a3_playground.xml` |
| `calib/playground_touch_calibration.json` | Latest twin calibration |
| `printables/` | A3 mat + cube net PDF/PNG + `generate_*.py` CLIs (print at **100%**) |
| `vendor/` | Slimmed vendor tree: `Simulation/SO101/` only |
| `vendor/Simulation/SO101/playground_assets/` | ArUco / paper textures |
| `docs/RUN.md` | Run instructions for every mode |
| `docs/PROGRESS.md` | This document |
| `README.md` | Setup / hardware |
| `requirements.txt` / `pyproject.toml` | Deps + editable `playground` package |
| `camera_snapshots/` | Optional debug captures |
| `.venv/` | Local Python 3.12 environment (gitignored) |

**Regenerate mats / scene:**

```bash
cd final_project
source .venv/bin/activate
python printables/generate_a3_workspace.py
python printables/generate_cube_template.py
python scripts/generate_a3_playground_scene.py
```

---

## A3 workspace mat

### Layout decisions (evolution)

1. Started as portrait; switched to **A3 landscape (420 × 297 mm)**.
2. Base footprint on the **bottom long edge** (table mount), flush to the edge.
3. Replaced ChArUco boards with **4 single ArUco markers**.
4. Markers arranged as an **isosceles trapezoid** (wide near the robot, narrower at the far end) so a forward-facing camera can see all four.
5. **Goal** = red **50 × 50 mm** square at the midpoint of **TL and TR**, with a small ArUco inside.
6. TL/TR/goal pulled toward the arm to leave **~11 cm** clear beyond them for a tripod.
7. Optional reach overlay behind a flag (currently off).

### Current geometry (key constants)

From `generate_a3_workspace.py`:

| Item | Value |
|------|--------|
| Page | A3 landscape 420 × 297 mm |
| Base footprint | From `Base_SO101.stl` bottom outline ≈ **111 × 87 mm**; rear flat ≈ **83 mm** |
| Corner ArUcos | **50 × 50 mm**, IDs **0 / 1 / 2 / 3** (TL / TR / BL / BR) |
| Top row spacing | **190 mm** center-to-center (TL–TR) |
| Bottom row spacing | **310 mm** center-to-center (BL–BR) |
| Tripod clear beyond TL/TR/goal | **110 mm** |
| Goal | **50 × 50 mm** red square, ArUco **ID 4** (22 mm) inside |
| Dictionary | `DICT_4X4_50` |
| Reach overlay | `SHOW_REACHABLE_SPACE = False` (set `True` to draw) |
| Reach model (when enabled) | Sector ≈ **0–320 mm**, **±110°** from base centre |

### Reachability (push task)

- Goal center is roughly **~12 cm** from the base centre → well inside ~32 cm max reach.
- Suitable for **pushing**; pick-and-place not required.
- Space between base and goal is fairly short → short forward pushes work best.

### Sources used

- **Base outline:** measured from [TheRobotStudio/SO-ARM100 `Base_SO101.stl`](https://github.com/TheRobotStudio/vendor/blob/main/STL/SO101/Individual/Base_SO101.stl)
- **Reach radius / pan:** approximate public specs (OpenRAL ~0.32 m workspace; shoulder pan ~±110°) — not a full IK map
- Early “150 mm min reach” hole was **wrong** for this arm (user confirmed close reaches work); overlay now fills from base centre when enabled

### PDF ArUco fix

- Matplotlib `imshow` rasters often **disappeared in PDF** (OK in PNG).
- ArUcos are now drawn as **vector black/white squares** so PDFs print correctly.

---

## ArUco cube (A4)

| Item | Value |
|------|--------|
| Side | **40 mm** |
| Marker on each face | ~32 mm + quiet zone |
| Dictionary | `DICT_4X4_50` |
| Face IDs | front=**5**, right=**6**, back=**7**, left=**8**, top=**9**, bottom=**10** |

IDs **5–10** avoid clash with workspace IDs **0–4**.

**Size vs goal:** 40 mm cube into 50 mm goal → ~5 mm margin per side when centered. Usable for push-to-goal; tighten success criterion in software if needed, or later resize cube/goal.

Change size: edit `CUBE_SIDE_MM` in `generate_cube_template.py`.

---

## ArUco ID map (full system)

| ID | Where |
|----|--------|
| 0 | Workspace TL |
| 1 | Workspace TR |
| 2 | Workspace BL |
| 3 | Workspace BR |
| 4 | Goal (small marker) |
| 5–10 | Cube faces (front…bottom) |

---

## Software environment

- Dedicated venv: `final_project/.venv` (Python 3.12+)
- Dependencies: `final_project/requirements.txt` (`lerobot[feetech,core_scripts]>=0.7.0` + print/RL helpers)
- Setup instructions: `final_project/README.md`
- **Use `final_project/.venv`**, not the repo-root `.venv` (root env lacks lerobot/cv2).

```bash
cd final_project
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
lerobot-info   # expect LeRobot 0.7.0
```

---

## Hardware / LeRobot bring-up

### Power

- Arm connected via **USB-C** (data only) + **DC supply** on Bus Servo Adapter.
- Motors blinked **red** until voltage was corrected.
- At **7.4 V**, blinking stopped → confirmed **7.4 V STS3215** motors.
- **Do not use 12 V** on these motors.
- Current capability should be generous (several amps for 6 servos).
- Jumpers on Waveshare adapter → **B** (USB).

### Serial port

| Item | Value |
|------|--------|
| Port | **`/dev/ttyACM0`** (from `lerobot-find-port`) |
| Error hit | `Permission denied` / `Could not connect` — user not in `dialout` |
| Temporary fix | `sudo chmod 666 /dev/ttyACM0` |
| Permanent fix | `sudo usermod -aG dialout $USER` then **log out / log in** |

### Single-arm configuration

- Robot type: **`so100_follower`** only (no leader).
- Robot id used for calibration save: **`so100_follower`**.

### LeRobot motor calibration — **redone** (2026-11-28 evening)

Must pass robot args (bare `lerobot-calibrate` fails with “Choose either a teleop or a robot”):

```bash
lerobot-calibrate \
  --robot.type=so100_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=so100_follower
```

Saved to:

`~/.cache/huggingface/lerobot/calibration/robots/so_follower/so100_follower.json`

**Important:** playground / twin calibration **depends** on this file. If you re-run `lerobot-calibrate`, redo tip + twist + gripper afterward.

### Why LeRobot (even for RL)

- Handles Feetech bus, calibration, optional datasets.
- RL wraps the same robot API in a Gymnasium-style env (reward from ArUco/camera).
- No leader → skip leader teleop; send joint targets from scripts / RL.

Official docs: [LeRobot SO-100](https://huggingface.co/docs/lerobot/so100)

---

## Xbox / gamepad teleop

- Stock `lerobot-teleoperate --teleop.type=gamepad` **connects** but **does not move the arm**.
- Cause: gamepad emits `delta_x/y/z`; `SOFollower.send_action()` only keeps `*.pos` keys.
- Fix: **`xbox_joint_teleop.py`** (stick → joint increments in degrees).

```bash
cd final_project && source .venv/bin/activate
python xbox_joint_teleop.py --port /dev/ttyACM0 --id so100_follower
```

| Input | Joint |
|-------|--------|
| Left stick X / Y | shoulder_pan / shoulder_lift |
| Right stick Y / X | elbow_flex / wrist_flex |
| LB / RB | wrist_roll |
| LT / RT (or A / B) | gripper |
| Back / Select | quit |
| Start | print joint pose |

- Safety: `max_relative_target=15°` per tick. Clear the workspace before running.
- Needs: `pip install 'lerobot[gamepad]'` + controller connected.

---

## MuJoCo digital twin (A3 playground)

### Model choice

| Choice | Why |
|--------|-----|
| **`so101_new_calib.xml`** | Mid-range joint zeros = LeRobot `use_degrees` → **identity** map `q_mj = radians(q_lr)` |
| Avoid menagerie / old_calib | Different zero convention → wrong joint map |

Vendor tree: `final_project/vendor` kept **slim** — only `Simulation/SO101/` (dropped STL/STEP/Optional/media/nested `.git`). Scene lives next to the robot XML so `meshdir=assets` resolves:

- Written: `vendor/Simulation/SO101/scene_a3_playground.xml`
- Textures: `vendor/Simulation/SO101/playground_assets/`
- Convenience symlink: `final_project/scenes/scene_a3_playground.xml` (recreate with `ln -sfn` or regen if missing)
- Raised robot copy: `so101_new_calib_on_mat.xml` (base `pos z = 0.0034` so feet sit on mat top)
- Cube in scene has **all six** ArUco faces (IDs 5–10, same as A4 net)

### Frame / mat placement

- SO101 reaches **+X** at zero → paper **+Y** (into workspace) → world **+X**; paper **+X** (right) → world **−Y**.
- Mat rear (paper y=0) locked to **on-table yellow base rear** (`SO101_BASE_REAR_X_M = -0.0223647`), not the elevated waveshare/clamp plate (clamp overhangs past the paper, as on the desk).
- Base mesh feet sit at z=−2.4 mm in stock XML; playground raises base by **3.4 mm** so feet rest on mat top (z=1 mm).
- Scene includes **base footprint outline** (same polygon as the printed mat) as world-frame capsule geoms under the robot.

```bash
cd final_project && source .venv/bin/activate
python scripts/generate_a3_playground_scene.py
python scripts/view_so100_mujoco.py                 # sim only
python scripts/mirror_real_to_mujoco.py --passive  # real → sim (hand move)
python scripts/mirror_real_to_mujoco.py --passive --camera --show-camera  # + ArUco cube
python scripts/sim_to_real_mujoco.py               # sim → real (drag in viewer)
python scripts/sim_to_real_mujoco.py --dry-run     # try UI without motors
```

See **[RUN.md](RUN.md)** for the full command matrix.

**Sim → real:** starts at folded **SIM_HOME_RAD** (pan 0.068, lift −1.75, elbow 1.69, wrist_flex −1.66, gripper −0.171). **wrist_roll** kept at current but **hard-clamped** to cable-safe interval (default **±1.8 rad**); Control slider limited the same way — no shortest-path unwrap. Override with `--roll-min` / `--roll-max`. Optional `--from-real`, `--max-delta 30`. Clear the workspace.

**Generic runtime (`so100_runtime.py`):** one process owns the bus + MuJoCo viewer. Same API for calib-touch replay and later inference (`step_action` / `run_policy` / `run_trajectory`). Trajectory JSON: `{type: joint_trajectory, waypoints: [{name, joints_deg, duration_s, hold_s}]}`.

```bash
# Autonomous touch of calib samples (home between points) + viewer
# Default --tip-z-offset 0.05 raises tips 5 cm so they don't dig into the mat
python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json

# Save that as a reusable trajectory (for demos / inference scaffolding)
python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json \
  --save-trajectory touch_traj.json --dry-run --no-viewer

python scripts/so100_runtime.py --trajectory touch_traj.json
```

### Joint map (`playground/joint_map.py`)

- Arm: `q_mujoco[name] = sign * radians(q_lerobot[name]) + offset_rad`
- Gripper: LeRobot % → MuJoCo `gripper` hinge via `closed_pct` / `open_pct` endpoints (from calib)
- `JOINT_MAP_ID = "lerobot_degrees_to_so101_new_calib"`

---

## Twin calibration (`calibrate_playground_touch.py`)

Tip XYZ alone **cannot** observe `wrist_roll` or gripper well (they barely move the tip). Pipeline has three stages:

### 1. Tip points (position)

- Torque off; touch **bottom-left corner** of BL, BR, TL, TR, GOAL (on printed squares).
- Kabsch rigid map + coordinate-descent offsets for **pan / lift / elbow / wrist_flex** only (not `wrist_roll`).

### 2. Twist (`wrist_roll`)

- Hold a **tip-down working pose** with jaws **parallel to the table** (opening along the long table edge).
- **Moving jaw on the RIGHT** when looking from the front of the mat toward the robot (= world **+Y**; LEFT if standing at the base looking out).
- Fits `wrist_roll` offset + sign from **moving_jaw** direction (not site-axis abs, which previously produced a bad **−90°** and stood the jaws vertical in sim).

### 3. Gripper

- Capture fully **closed** then fully **open** LeRobot %.
- Stored as `gripper_closed_pct` / `gripper_open_pct` for the jaw map.

```bash
# Full tip + twist + gripper
python scripts/calibrate_playground_touch.py

# Reuse tip JSON; only redo twist + gripper
python scripts/calibrate_playground_touch.py --twist-gripper-only

# Then check twin
python scripts/mirror_real_to_mujoco.py --passive
```

### Latest calib snapshot (`calib/playground_touch_calibration.json`)

| Field | Value (2026-11-28) |
|-------|---------------------|
| `joint_map` | `lerobot_degrees_to_so101_new_calib` |
| Tip offsets (deg) | lift **−9**, wrist_flex **−4.5**, others **0** |
| `wrist_roll` offset | **0°** (after clearing bad −90°) |
| Gripper endpoints | closed ≈ **0.9%**, open ≈ **96.5%** |
| Tip RMSE | still large after re-Kabsch (~cm); usable for visual twin, improve later if needed for tip-accurate RL |

---

## Camera → cube in MuJoCo (`playground/aruco_cube_tracker.py`)

Live USB camera (Logitech **C270**, `/dev/video5` / by-id `usb-046d_0825_…`) drives the playground `cube` freejoint while mirroring the arm.

### Pipeline

1. Detect mat ArUcos **0–3** → `solvePnP` board pose in MuJoCo world (auto-pick right-handed in-plane marker orientation by lowest RMSE; lock when camera height looks sane).
2. Detect cube faces **5–10** (prefer **top = 9** when visible) → IPPE dual solutions scored by reprojection + continuity.
3. EMA + jump gate; `on_table` clamps cube `z` to half-height (20 mm).
4. `mirror_real_to_mujoco.py --camera` and `so100_runtime.py --camera` write `qpos` of `cube_joint`.
5. **Vision thread** owns the camera (`ArucoCubeTracker.start_background`); control loops only call `latest_pose()` so ArUco never stalls motors.

### Intrinsics (no chessboard) — datasheet-derived `K` only

**Important:** Logitech does **not** publish an OpenCV camera matrix. The link below only lists hardware specs (`Focal Length = 4.0 mm`, `FOV = 60°`). We **build `K` ourselves** from those numbers + a published CMOS pitch; this is **not** a chessboard calibration done by us or by FTC.

[Logitech C270 technical specifications](https://support.logi.com/hc/en-us/articles/360023462093-Logitech-HD-Webcam-C270-Technical-Specifications)

**How we get `K` from the datasheet**

1. From Logitech: focal length \(f = 4.0\,\mathrm{mm}\).
2. Pixel pitch \(p = 2.8\,\mu\mathrm{m} = 0.0028\,\mathrm{mm}\) (common C270 CMOS figure for the 1280×960 sensor; **not** written on that Logitech page).
3. Focal length in pixels at 1280-wide modes:
   \[
   f_x = f_y = \frac{f}{p} = \frac{4.0}{0.0028} \approx 1428.57
   \]
4. Principal point assumed at the image center: \(c_x = W/2\), \(c_y = H/2\).
5. Distortion set to **zero** (datasheet has no coeffs).
6. For other widths, scale: \(f_x \leftarrow 1428.57 \cdot (W / 1280)\).

Example at **1280×720** (what the tracker opens by default):

```text
K = [[1428.57,    0,  640],
     [   0, 1428.57,  360],
     [   0,    0,    1]]
```

Implemented in `aruco_cube_tracker.c270_camera_matrix()` / `C270_FX_AT_1280`. Default `--camera-model c270`. Override with `--camera-fov` if needed.

**Not used (yet):** FTC SDK ships a real empirical C270 calib, but only for **640×480**, inside `builtinwebcamcalibrations.xml` — different from this datasheet construction.

### Known issues / next

- Cube pose can still show a **few cm XY bias** vs a known mat corner (approximate `K`, paper vs sim alignment, print scale). Optional later: XY offset JSON or real chessboard calib.
- Early bugs fixed: left-handed mat axes (board RMSE ~283), IPPE flip + averaging faces (teleporting cube).

```bash
python scripts/mirror_real_to_mujoco.py --passive --camera --show-camera
# log should show: K=c270 fx=1428.6
```

---

## Status checklist

- [x] A3 workspace generator + PDF/PNG
- [x] A4 ArUco cube generator + PDF/PNG
- [x] `requirements.txt` + `.venv` + LeRobot 0.7.0 install
- [x] Power verified at 7.4 V
- [x] USB port identified (`/dev/ttyACM0`)
- [x] Serial permission issue diagnosed (`dialout`)
- [x] LeRobot motor calibration completed (and redone once)
- [x] Connect smoke test (Xbox joint teleop connects + reads pose)
- [x] Motors respond to commands (`xbox_joint_teleop.py`)
- [x] SO-ARM100 slimmed to `Simulation/SO101` + playground scene/textures
- [x] Mat / base flush (on-table rear) + base raised onto mat + footprint in scene
- [x] Cube sim textures on **all six** faces (IDs 5–10)
- [x] Identity joint map + live mirror twin
- [x] Touch tip calibration + twist + gripper endpoints
- [x] Sim → real control (`sim_to_real_mujoco.py`)
- [x] Generic runtime for traj / calib-touch / inference (`so100_runtime.py`)
- [x] `RUN.md` runbook
- [x] Camera pipeline: mat IDs 0–3 + cube IDs 5–10 → MuJoCo cube (`--camera`)
- [x] C270 datasheet intrinsics preset
- [ ] Reduce residual cube XY bias (offset calib or better extrinsics) if needed for RL
- [ ] Define RL observation / action / reward (e.g. cube–goal distance)
- [ ] Safety limits (workspace box, speed, human reset)

---

## Next immediate step

1. Verify cube overlay on known mat corners with C270 `K`; add a tiny XY offset JSON if bias remains.
2. Wire cube pose into `so100_runtime` / RL observation (cube–goal distance).
3. Improve tip RMSE / re-run touch points if tip-accurate control is needed.

---

## Notes / decisions log

- Push task, not pick-and-place.
- **One follower arm only** — no leader.
- Tripod in front of workspace (beyond goal), not marked on the mat.
- Reachable-space drawing optional via `SHOW_REACHABLE_SPACE`.
- Prefer vector ArUcos in PDF generators for reliable printing.
- Twin must use **new_calib**, not old_calib / mismatched menagerie zeros.
- Mat edge = **on-table yellow housing rear**, not clamp plate (clamp overhangs paper).
- Tip calib ≠ twist/gripper calib; do not fit `wrist_roll` from tip XYZ.
- Twist capture: tip-down, jaws ‖ table, moving jaw **right from front**.
- Keep only `vendor/Simulation/SO101` (not full vendor CAD dump).
- Cube tracking: prefer top face; never average disagreeing IPPE/face poses.
- C270: use datasheet `K` (fx≈1429 @ 1280), not ~62° HFOV guess (~1066).
- Camera / robot loops must stay independent (background vision + `latest_pose`); do not `cap.read` in `send_action` / control tick.
- Always update this file after each step.
