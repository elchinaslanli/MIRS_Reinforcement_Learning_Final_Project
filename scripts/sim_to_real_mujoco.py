#!/usr/bin/env python3
"""Drive the real SO-100 from MuJoCo Control targets (sim → real).

Use the viewer **Control** panel: set each actuator to the desired angle
(radians). The sim pose snaps to that target and the real motors go there
(absolute setpoint — not drip-fed in tiny steps).

Starts at ``SIM_HOME_RAD`` (folded home). Use ``--from-real`` to seed from
the current robot pose instead.

``wrist_roll`` is hard-clamped to a cable-safe interval (default ±90°).
No shortest-path unwrap (that still spun cables).

Example
-------
  python sim_to_real_mujoco.py
  python sim_to_real_mujoco.py --roll-min -1.0 --roll-max 1.5
  python sim_to_real_mujoco.py --from-real
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

from playground.joint_map import (
    ARM_KEYS,
    GRIPPER_KEY,
    JAW_JOINT,
    JOINT_MAP_ID,
    JOINT_PAIRS,
    gripper_to_jaw,
    jaw_to_gripper,
    lerobot_deg_to_mujoco_rad,
    mujoco_rad_to_lerobot_deg,
)
from playground.paths import DEFAULT_CALIB, DEFAULT_SCENE

# Folded home (MuJoCo rad). wrist_roll omitted — kept at current (clamped).
SIM_HOME_RAD: dict[str, float] = {
    "shoulder_pan": 0.0683,
    "shoulder_lift": -1.75,
    "elbow_flex": 1.69,
    "wrist_flex": -1.66,
    "gripper": -0.171,
}

ROLL_JOINT = "wrist_roll"
# Cable-safe wrist_roll interval in MuJoCo radians (Control + motor cmds).
DEFAULT_ROLL_MIN_RAD = -1.8
DEFAULT_ROLL_MAX_RAD = 1.8


def load_calib(path: Path, invert_cli: bool) -> tuple[dict, dict, bool, float, float]:
    offsets = {k: 0.0 for k in ARM_KEYS}
    signs = {k: 1.0 for k in ARM_KEYS}
    invert = bool(invert_cli)
    closed_pct, open_pct = 0.0, 100.0
    if path.is_file():
        calib = json.loads(path.read_text())
        if calib.get("joint_map") == JOINT_MAP_ID:
            print(f"Loaded calibration {path}", flush=True)
            offsets.update(
                {k: float(v) for k, v in calib.get("joint_offsets_rad", {}).items()}
            )
            signs.update({k: float(v) for k, v in calib.get("signs", {}).items()})
            invert = invert or bool(calib.get("invert_gripper", False))
            closed_pct = float(calib.get("gripper_closed_pct", 0.0))
            open_pct = float(calib.get("gripper_open_pct", 100.0))
        else:
            print(
                f"Ignoring {path.name} (joint_map mismatch; want {JOINT_MAP_ID}).",
                flush=True,
            )
    return offsets, signs, invert, closed_pct, open_pct


def apply_pose_rad(
    data: mujoco.MjData,
    pose_rad: dict[str, float],
    *,
    joint_qpos_adr: dict[str, int],
    jnt_range: dict[str, tuple[float, float]],
    jaw_adr: int,
    jaw_lo: float,
    jaw_hi: float,
    act_joint: list[str],
) -> None:
    """Set qpos + ctrl from a joint-name → radians map (clamped to limits)."""
    for jname, rad in pose_rad.items():
        if jname == JAW_JOINT or jname == GRIPPER_KEY:
            data.qpos[jaw_adr] = min(jaw_hi, max(jaw_lo, float(rad)))
        elif jname in joint_qpos_adr:
            lo, hi = jnt_range[jname]
            data.qpos[joint_qpos_adr[jname]] = min(hi, max(lo, float(rad)))
    for a, jname in enumerate(act_joint):
        adr = jaw_adr if jname == JAW_JOINT else joint_qpos_adr[jname]
        data.ctrl[a] = data.qpos[adr]


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo Control → real SO-100")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--id", default="so100_follower")
    parser.add_argument("--model", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--no-calib", action="store_true")
    parser.add_argument("--invert-gripper", action="store_true")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--max-delta",
        type=float,
        default=None,
        help="Optional LeRobot max_relative_target (deg). Default: None = full jump to target",
    )
    parser.add_argument(
        "--from-real",
        action="store_true",
        help="Seed Control from current real pose instead of SIM_HOME_RAD",
    )
    parser.add_argument(
        "--roll-min",
        type=float,
        default=DEFAULT_ROLL_MIN_RAD,
        help=f"Cable-safe wrist_roll min (MuJoCo rad), default {DEFAULT_ROLL_MIN_RAD:.4f}",
    )
    parser.add_argument(
        "--roll-max",
        type=float,
        default=DEFAULT_ROLL_MAX_RAD,
        help=f"Cable-safe wrist_roll max (MuJoCo rad), default {DEFAULT_ROLL_MAX_RAD:.4f}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not send motor commands (viewer + mapping only)",
    )
    args = parser.parse_args()
    if args.roll_min >= args.roll_max:
        raise SystemExit("--roll-min must be < --roll-max")

    offsets_rad, signs, invert_gripper, closed_pct, open_pct = (
        ({k: 0.0 for k in ARM_KEYS}, {k: 1.0 for k in ARM_KEYS}, False, 0.0, 100.0)
        if args.no_calib
        else load_calib(args.calib, args.invert_gripper)
    )

    model_path = args.model.resolve()
    if not model_path.is_file():
        raise SystemExit(
            f"Model not found: {model_path}\n"
            "Run: python generate_a3_playground_scene.py"
        )

    print(f"Loading {model_path}", flush=True)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    joint_qpos_adr: dict[str, int] = {}
    jnt_range: dict[str, tuple[float, float]] = {}
    for _, mj_name in JOINT_PAIRS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mj_name)
        if jid < 0:
            raise SystemExit(f"MuJoCo joint missing: {mj_name}")
        joint_qpos_adr[mj_name] = int(model.jnt_qposadr[jid])
        jnt_range[mj_name] = tuple(map(float, model.jnt_range[jid]))

    jaw_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, JAW_JOINT)
    jaw_adr = int(model.jnt_qposadr[jaw_id])
    jaw_lo, jaw_hi = map(float, model.jnt_range[jaw_id])

    # Shrink wrist_roll joint + Control slider to the cable-safe interval.
    roll_lo = float(args.roll_min)
    roll_hi = float(args.roll_max)
    jnt_hardware_lo, jnt_hardware_hi = jnt_range[ROLL_JOINT]
    roll_lo = max(roll_lo, jnt_hardware_lo)
    roll_hi = min(roll_hi, jnt_hardware_hi)
    jnt_range[ROLL_JOINT] = (roll_lo, roll_hi)
    roll_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, ROLL_JOINT)
    model.jnt_range[roll_jid] = (roll_lo, roll_hi)
    roll_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, ROLL_JOINT)
    if roll_aid >= 0:
        model.actuator_ctrlrange[roll_aid] = (roll_lo, roll_hi)

    # Control panel actuators share names with joints (shoulder_pan, …, gripper).
    act_joint: list[str] = []
    for a in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        if not name:
            raise SystemExit(f"Unnamed actuator index {a}")
        if name not in joint_qpos_adr and name != JAW_JOINT:
            raise SystemExit(f"Actuator {name!r} has no matching joint")
        act_joint.append(name)

    robot = None
    if not args.dry_run:
        print("Connecting robot (torque ON)…", flush=True)
        robot = SO100Follower(
            SO100FollowerConfig(
                port=args.port,
                id=args.id,
                use_degrees=True,
                max_relative_target=args.max_delta,
            )
        )
        robot.connect()

    def read_real_mj() -> dict[str, float]:
        assert robot is not None
        obs = robot.get_observation()
        joints = {
            name: float(obs[f"{name}.pos"])
            for name, _ in JOINT_PAIRS
            if f"{name}.pos" in obs
        }
        mj = lerobot_deg_to_mujoco_rad(
            joints, offsets_rad=offsets_rad, signs=signs
        )
        gkey = f"{GRIPPER_KEY}.pos"
        if gkey in obs:
            mj[JAW_JOINT] = gripper_to_jaw(
                float(obs[gkey]),
                jaw_lo,
                jaw_hi,
                invert_gripper,
                closed_pct=closed_pct,
                open_pct=open_pct,
            )
        return mj

    if args.from_real and robot is not None:
        apply_pose_rad(
            data,
            read_real_mj(),
            joint_qpos_adr=joint_qpos_adr,
            jnt_range=jnt_range,
            jaw_adr=jaw_adr,
            jaw_lo=jaw_lo,
            jaw_hi=jaw_hi,
            act_joint=act_joint,
        )
        print("Seeded Control from real pose (--from-real).", flush=True)
    else:
        home = dict(SIM_HOME_RAD)
        # Keep current twist — do not spin wrist_roll to a fixed home angle.
        if robot is not None:
            cur = read_real_mj()
            home[ROLL_JOINT] = min(roll_hi, max(roll_lo, float(cur[ROLL_JOINT])))
            print(
                f"Home keeps wrist_roll={home[ROLL_JOINT]:.3f} rad "
                f"(clamped to [{roll_lo:.3f}, {roll_hi:.3f}]).",
                flush=True,
            )
        else:
            home[ROLL_JOINT] = min(roll_hi, max(roll_lo, 0.0))
        apply_pose_rad(
            data,
            home,
            joint_qpos_adr=joint_qpos_adr,
            jnt_range=jnt_range,
            jaw_adr=jaw_adr,
            jaw_lo=jaw_lo,
            jaw_hi=jaw_hi,
            act_joint=act_joint,
        )
        print("Seeded Control at SIM_HOME_RAD (folded; roll preserved).", flush=True)
        if args.dry_run:
            print("DRY-RUN — motors not connected.", flush=True)

    mujoco.mj_forward(model, data)

    clip_msg = (
        "none (full jump to Control target)"
        if args.max_delta is None
        else f"{args.max_delta:g}° per command"
    )
    print(
        f"""
=== Sim → real (absolute Control targets) ===
  • Starts at folded home; wrist_roll kept (clamped).
  • Right panel → Control: set desired angles (radians).
  • wrist_roll hard limits: [{roll_lo:.3f}, {roll_hi:.3f}] rad
    ({math.degrees(roll_lo):+.0f}° … {math.degrees(roll_hi):+.0f}°) — no wrap.
  • max_relative_target: {clip_msg}
  • Close the window or Ctrl+C to quit.
  • KEEP CLEAR OF THE ARM.
""",
        flush=True,
    )

    dt = 1.0 / max(1.0, args.fps)
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                t0 = time.perf_counter()

                # Control panel owns data.ctrl — clamp only (no angle unwrap).
                joints_rad: dict[str, float] = {}
                for a, jname in enumerate(act_joint):
                    lo, hi = (
                        (jaw_lo, jaw_hi)
                        if jname == JAW_JOINT
                        else jnt_range[jname]
                    )
                    target = min(hi, max(lo, float(data.ctrl[a])))
                    data.ctrl[a] = target
                    adr = jaw_adr if jname == JAW_JOINT else joint_qpos_adr[jname]
                    data.qpos[adr] = target
                    joints_rad[jname] = target

                mujoco.mj_forward(model, data)

                action_deg = mujoco_rad_to_lerobot_deg(
                    joints_rad, offsets_rad=offsets_rad, signs=signs
                )
                action_deg[GRIPPER_KEY] = jaw_to_gripper(
                    joints_rad[JAW_JOINT],
                    jaw_lo,
                    jaw_hi,
                    invert_gripper,
                    closed_pct=closed_pct,
                    open_pct=open_pct,
                )
                action = {f"{k}.pos": float(v) for k, v in action_deg.items()}

                if robot is not None:
                    robot.send_action(action)

                viewer.sync()
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        if robot is not None:
            robot.disconnect()
            print("Robot disconnected.", flush=True)


if __name__ == "__main__":
    main()
