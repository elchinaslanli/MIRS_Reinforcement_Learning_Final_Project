# Run instructions

All commands from `final_project/` with the venv active:

```bash
cd final_project
source .venv/bin/activate
# scripts import the local `playground` package (path bootstrap is built-in)
```

Optional (cleaner imports): `pip install -e .`

Default serial port: `/dev/ttyACM0`. Change with `--port` if needed.  
**Only one process may own the bus at a time** (mirror, sim→real, calib, runtime, teleop).

Design notes: [PROGRESS.md](PROGRESS.md). Env setup / LeRobot bring-up: [../README.md](../README.md).

Layout:

| Path | Contents |
|------|----------|
| `scripts/` | Robot / sim CLIs (mirror, runtime, calib, viewer, scene) |
| `playground/` | Shared Python package (vision, joint map, generators) |
| `calib/` | Twin calibration JSON |
| `printables/` | A3 mat + cube net PDF/PNG **and** their generator CLIs |
| `Simulation/` | SO101 meshes + MJCF + `scene_a3_playground.xml` |
| `docs/` | This file + PROGRESS |

---

## 1. Print the physical playground

```bash
python printables/generate_a3_workspace.py    # → printables/so100_a3_workspace.pdf
python printables/generate_cube_template.py   # → printables/cube_template_a4.pdf
```

Print PDFs at **100%** (no fit-to-page).

---

## 2. Generate / refresh the MuJoCo scene

Rewrites textures + `scene_a3_playground.xml` under `Simulation/SO101/` (the path scripts load by default).

```bash
python scripts/generate_a3_playground_scene.py
```

---

## 3. Sim only (no robot)

```bash
python scripts/view_so100_mujoco.py
# optional:
python scripts/view_so100_mujoco.py --model Simulation/SO101/scene_a3_playground.xml --keyframe home
python scripts/view_so100_mujoco.py --keyframe ""   # skip keyframe
```

---

## 4. Real → sim (mirror)

Hand-move or powered; sim twin follows the real arm.

```bash
# Torque OFF — move by hand (usual check after calib)
python scripts/mirror_real_to_mujoco.py --passive

# Torque ON — motors hold; still mirrors pose into MuJoCo
python scripts/mirror_real_to_mujoco.py

# Ignore calib JSON / force gripper invert
python scripts/mirror_real_to_mujoco.py --passive --no-calib
python scripts/mirror_real_to_mujoco.py --passive --invert-gripper
```

Loads `calib/playground_touch_calibration.json` by default (`--calib PATH`).

### ArUco cube from USB camera

Needs ≥2 mat markers (IDs **0–3**) and ≥1 cube face (IDs **5–10**) in view. Default camera = Logitech C270 by-id path.

```bash
# Mirror arm + drive MuJoCo cube from camera
# Default K is datasheet-derived (NOT a published OpenCV calib):
#   fx = 4.0mm / 2.8µm ≈ 1428.6 @ 1280 px; cx,cy = image center; dist = 0
#   (Logitech page lists f=4 mm / 60° FOV only — see PROGRESS.md)
python scripts/mirror_real_to_mujoco.py --passive --camera

# Explicit device (index or path) + OpenCV preview
python scripts/mirror_real_to_mujoco.py --passive --camera 5 --show-camera
python scripts/mirror_real_to_mujoco.py --passive --camera /dev/video5 --show-camera

# Optional: override FOV instead of C270 preset
python scripts/mirror_real_to_mujoco.py --passive --camera --camera-fov 60
```

`--show-camera` needs a GUI OpenCV build (`opencv-python`); headless only skips the window.

Vision is **independent** of the robot loop: a background thread owns the camera; control only reads the latest pose (no `cap.read` on the motor tick).

---

## 5. Sim → real (MuJoCo Control → motors)

Starts at folded **SIM_HOME**. Drag joints in the viewer **Control** panel; motors go to absolute targets. `wrist_roll` clamped to **±1.8 rad** by default.

```bash
python scripts/sim_to_real_mujoco.py
python scripts/sim_to_real_mujoco.py --dry-run          # viewer only, no motors
python scripts/sim_to_real_mujoco.py --from-real        # seed from current robot pose
python scripts/sim_to_real_mujoco.py --roll-min -1.0 --roll-max 1.5
python scripts/sim_to_real_mujoco.py --max-delta 30     # optional LeRobot rate limit (deg)
```

Keep clear of the arm.

---

## 6. Twin calibration (tip + twist + gripper)

Torque off by default. Saves `calib/playground_touch_calibration.json`.

```bash
# Full pipeline: tip corners → wrist_roll → gripper open/close
python scripts/calibrate_playground_touch.py

# Subset of tip points
python scripts/calibrate_playground_touch.py --points BL,BR,TL,TR,GOAL

# Reuse existing tip JSON; only redo twist + gripper
python scripts/calibrate_playground_touch.py --twist-gripper-only

# Skip stages
python scripts/calibrate_playground_touch.py --skip-twist
python scripts/calibrate_playground_touch.py --skip-gripper
```

Then verify:

```bash
python scripts/mirror_real_to_mujoco.py --passive
```

Tip: touch **bottom-left** of each printed square. Twist: jaws parallel to table edge, moving jaw on the **right** when looking from the front of the mat toward the robot.

---

## 7. Autonomous runtime (`scripts/so100_runtime.py`)

One process owns bus + optional MuJoCo viewer. Replay calib touches or a joint trajectory.

```bash
# Replay calib samples (home between points). Default tip raised +5 cm
python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json

# Same + live ArUco cube (vision runs on a background thread; motors stay smooth)
python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json --camera --show-camera

# Dry-run (viewer only)
python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json --dry-run

# Tip flush with mat / custom height
python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json --tip-z-offset 0

# Export trajectory JSON, then replay it
python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json \
  --save-trajectory touch_traj.json --dry-run --no-viewer
python scripts/so100_runtime.py --trajectory touch_traj.json

# Timing / limits
python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json \
  --duration 4 --hold 1 --max-delta 15 --roll-min -1.8 --roll-max 1.8
```

Trajectory JSON shape:

```json
{
  "type": "joint_trajectory",
  "waypoints": [
    {
      "name": "BL",
      "joints_deg": {
        "shoulder_pan": 0,
        "shoulder_lift": 0,
        "elbow_flex": 0,
        "wrist_flex": 0,
        "wrist_roll": 0,
        "gripper": 50
      },
      "duration_s": 4.0,
      "hold_s": 1.0
    }
  ]
}
```

Later: same process can drive `--trajectory` from an inference policy via `step_action` / `run_policy` in code.

---

## 8. Xbox joint teleop (real only)

Joint-space gamepad control (not EE deltas).

```bash
python scripts/xbox_joint_teleop.py
python scripts/xbox_joint_teleop.py --port /dev/ttyACM0 --id so100_follower
```

| Control | Joint |
|---------|--------|
| Left stick X / Y | shoulder_pan / shoulder_lift |
| Right stick Y / X | elbow_flex / wrist_flex |
| LB / RB | wrist_roll |
| LT / RT (or A / B) | gripper |
| Back | quit |
| Start | print joints |

---

## Quick matrix

| Goal | Command |
|------|---------|
| Print A3 + cube net | `printables/generate_a3_workspace.py` / `generate_cube_template.py` |
| Rebuild sim scene | `scripts/generate_a3_playground_scene.py` |
| Look at twin (no robot) | `scripts/view_so100_mujoco.py` |
| Hand-move → check twin | `scripts/mirror_real_to_mujoco.py --passive` |
| Twin + live ArUco cube | `scripts/mirror_real_to_mujoco.py --passive --camera` |
| Drag sim → drive real | `scripts/sim_to_real_mujoco.py` |
| Calibrate twin | `scripts/calibrate_playground_touch.py` |
| Auton. touch / traj | `scripts/so100_runtime.py --from-calib …` |
| Auton. + live ArUco cube | `scripts/so100_runtime.py --from-calib … --camera --show-camera` |
| Gamepad joints | `scripts/xbox_joint_teleop.py` |

---

## Hardware reminders

1. Servo adapter at **7.4 V** (USB-C alone is not enough).
2. Jumpers → **B** (USB).
3. Port access: `lerobot-find-port`, or `sudo chmod 666 /dev/ttyACM0` / dialout group.
4. Scene meshes live in `Simulation/SO101/assets/` (not a top-level `assets/`).

Use **`Simulation/SO101/scene_a3_playground.xml`** only (SO101 new_calib). Do not load old-calib or unrelated SO-100 MJCF.
