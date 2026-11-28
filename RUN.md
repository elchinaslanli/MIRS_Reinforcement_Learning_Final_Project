# Run instructions

All commands from `final_project/` with the venv active:

```bash
cd final_project
source .venv/bin/activate
```

Default serial port: `/dev/ttyACM0`. Change with `--port` if needed.  
**Only one process may own the bus at a time** (mirror, sim→real, calib, runtime, teleop).

Design notes: [PROGRESS.md](PROGRESS.md). Env setup / LeRobot bring-up: [README.md](README.md).

---

## 1. Print the physical playground

```bash
python generate_a3_workspace.py    # → so100_a3_workspace.pdf / .png
python generate_cube_template.py   # → cube_template_a4.pdf / .png
```

Print PDFs at **100%** (no fit-to-page).

---

## 2. Generate / refresh the MuJoCo scene

Rewrites textures + `scene_a3_playground.xml` under `SO-ARM100/Simulation/SO101/`.

```bash
python generate_a3_playground_scene.py
```

Symlink: `final_project/scene_a3_playground.xml` → that scene.

---

## 3. Sim only (no robot)

```bash
python view_so100_mujoco.py
# optional:
python view_so100_mujoco.py --model scene_a3_playground.xml --keyframe home
python view_so100_mujoco.py --keyframe ""   # skip keyframe
```

---

## 4. Real → sim (mirror)

Hand-move or powered; sim twin follows the real arm.

```bash
# Torque OFF — move by hand (usual check after calib)
python mirror_real_to_mujoco.py --passive

# Torque ON — motors hold; still mirrors pose into MuJoCo
python mirror_real_to_mujoco.py

# Ignore calib JSON / force gripper invert
python mirror_real_to_mujoco.py --passive --no-calib
python mirror_real_to_mujoco.py --passive --invert-gripper
```

Loads `playground_touch_calibration.json` by default (`--calib PATH`).

---

## 5. Sim → real (MuJoCo Control → motors)

Starts at folded **SIM_HOME**. Drag joints in the viewer **Control** panel; motors go to absolute targets. `wrist_roll` clamped to **±1.8 rad** by default.

```bash
python sim_to_real_mujoco.py
python sim_to_real_mujoco.py --dry-run          # viewer only, no motors
python sim_to_real_mujoco.py --from-real        # seed from current robot pose
python sim_to_real_mujoco.py --roll-min -1.0 --roll-max 1.5
python sim_to_real_mujoco.py --max-delta 30     # optional LeRobot rate limit (deg)
```

Keep clear of the arm.

---

## 6. Twin calibration (tip + twist + gripper)

Torque off by default. Saves `playground_touch_calibration.json`.

```bash
# Full pipeline: tip corners → wrist_roll → gripper open/close
python calibrate_playground_touch.py

# Subset of tip points
python calibrate_playground_touch.py --points BL,BR,TL,TR,GOAL

# Reuse existing tip JSON; only redo twist + gripper
python calibrate_playground_touch.py --twist-gripper-only

# Skip stages
python calibrate_playground_touch.py --skip-twist
python calibrate_playground_touch.py --skip-gripper
```

Then verify:

```bash
python mirror_real_to_mujoco.py --passive
```

Tip: touch **bottom-left** of each printed square. Twist: jaws parallel to table edge, moving jaw on the **right** when looking from the front of the mat toward the robot.

---

## 7. Autonomous runtime (`so100_runtime.py`)

One process owns bus + optional MuJoCo viewer. Replay calib touches or a joint trajectory.

```bash
# Replay calib samples (home between points). Default tip raised +5 cm
python so100_runtime.py --from-calib playground_touch_calibration.json

# Dry-run (viewer only)
python so100_runtime.py --from-calib playground_touch_calibration.json --dry-run

# Tip flush with mat / custom height
python so100_runtime.py --from-calib playground_touch_calibration.json --tip-z-offset 0

# Export trajectory JSON, then replay it
python so100_runtime.py --from-calib playground_touch_calibration.json \
  --save-trajectory touch_traj.json --dry-run --no-viewer
python so100_runtime.py --trajectory touch_traj.json

# Timing / limits
python so100_runtime.py --from-calib playground_touch_calibration.json \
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
python xbox_joint_teleop.py
python xbox_joint_teleop.py --port /dev/ttyACM0 --id so100_follower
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
| Print A3 + cube net | `generate_a3_workspace.py` / `generate_cube_template.py` |
| Rebuild sim scene | `generate_a3_playground_scene.py` |
| Look at twin (no robot) | `view_so100_mujoco.py` |
| Hand-move → check twin | `mirror_real_to_mujoco.py --passive` |
| Drag sim → drive real | `sim_to_real_mujoco.py` |
| Calibrate twin | `calibrate_playground_touch.py` |
| Auton. touch / traj | `so100_runtime.py --from-calib …` |
| Gamepad joints | `xbox_joint_teleop.py` |

---

## Hardware reminders

1. Servo adapter at **7.4 V** (USB-C alone is not enough).
2. Jumpers → **B** (USB).
3. Port access: `lerobot-find-port`, or `sudo chmod 666 /dev/ttyACM0` / dialout group.
4. Scene meshes live in `SO-ARM100/Simulation/SO101/assets/` (not a top-level `assets/`).

Legacy unused: `so_arm100.xml`, `scene_push.xml` (old Menagerie SO-100). Prefer `scene_a3_playground.xml`.
