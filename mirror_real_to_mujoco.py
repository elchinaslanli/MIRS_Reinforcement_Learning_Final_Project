#!/usr/bin/env python3
"""Mirror the real SO-100/101 follower into MuJoCo (SO101 new_calib twin).

Joint map is near-identity: MuJoCo angle = radians(LeRobot degrees), same names.
Uses ``scene_a3_playground.xml`` (includes vendor so101_new_calib.xml).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

from so100_joint_map import (
    ARM_KEYS,
    GRIPPER_KEY,
    JAW_JOINT,
    JOINT_MAP_ID,
    JOINT_PAIRS,
    gripper_to_jaw,
    lerobot_deg_to_mujoco_rad,
)

HERE = Path(__file__).resolve().parent
DEFAULT_SCENE = HERE / "scene_a3_playground.xml"
DEFAULT_CALIB = HERE / "playground_touch_calibration.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirror real SO-100 → MuJoCo")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--id", default="so100_follower")
    parser.add_argument("--model", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--invert-gripper", action="store_true")
    parser.add_argument(
        "--passive",
        action="store_true",
        help="Disable motor torque so you can move the arm by hand",
    )
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--no-calib", action="store_true")
    args = parser.parse_args()

    offsets_rad = {name: 0.0 for name in ARM_KEYS}
    signs = {name: 1.0 for name in ARM_KEYS}
    invert_gripper = bool(args.invert_gripper)
    gripper_closed_pct = 0.0
    gripper_open_pct = 100.0
    if not args.no_calib and args.calib.is_file():
        calib = json.loads(args.calib.read_text())
        if calib.get("joint_map") == JOINT_MAP_ID:
            print(f"Loaded calibration {args.calib}", flush=True)
            offsets_rad.update(
                {k: float(v) for k, v in calib.get("joint_offsets_rad", {}).items()}
            )
            signs.update({k: float(v) for k, v in calib.get("signs", {}).items()})
            invert_gripper = invert_gripper or bool(calib.get("invert_gripper", False))
            gripper_closed_pct = float(calib.get("gripper_closed_pct", 0.0))
            gripper_open_pct = float(calib.get("gripper_open_pct", 100.0))
        else:
            print(
                f"Ignoring {args.calib.name} (joint_map mismatch; want {JOINT_MAP_ID}).",
                flush=True,
            )

    model_path = args.model.resolve()
    if not model_path.is_file():
        raise SystemExit(
            f"Model not found: {model_path}\n"
            "Run: python generate_a3_playground_scene.py"
        )

    print(f"Loading {model_path}", flush=True)
    print(f"Joint map: {JOINT_MAP_ID}", flush=True)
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

    print("Connecting robot…", flush=True)
    robot = SO100Follower(
        SO100FollowerConfig(port=args.port, id=args.id, use_degrees=True)
    )
    robot.connect()
    if args.passive:
        robot.bus.disable_torque()
        print("Torque OFF — move the arm by hand; MuJoCo follows.", flush=True)
    else:
        print("Torque ON. Use --passive to backdrive by hand.", flush=True)
    print(
        "Offsets deg:",
        {k: round(math.degrees(v), 2) for k, v in offsets_rad.items()},
        flush=True,
    )
    print("Signs:", signs, flush=True)
    print(
        f"Gripper map: closed={gripper_closed_pct:.1f}% → open={gripper_open_pct:.1f}% "
        f"(invert={invert_gripper})",
        flush=True,
    )
    print("Ctrl+C or close the viewer to quit.", flush=True)

    dt = 1.0 / args.fps
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                t0 = time.perf_counter()
                obs = robot.get_observation()
                joints = {
                    name: float(obs[f"{name}.pos"])
                    for name, _ in JOINT_PAIRS
                    if f"{name}.pos" in obs
                }
                mj = lerobot_deg_to_mujoco_rad(
                    joints, offsets_rad=offsets_rad, signs=signs
                )
                for mj_name, rad in mj.items():
                    lo, hi = jnt_range[mj_name]
                    data.qpos[joint_qpos_adr[mj_name]] = min(hi, max(lo, rad))

                gkey = f"{GRIPPER_KEY}.pos"
                if gkey in obs:
                    data.qpos[jaw_adr] = gripper_to_jaw(
                        float(obs[gkey]),
                        jaw_lo,
                        jaw_hi,
                        invert_gripper,
                        closed_pct=gripper_closed_pct,
                        open_pct=gripper_open_pct,
                    )

                mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        robot.disconnect()
        print("Robot disconnected.", flush=True)


if __name__ == "__main__":
    main()
