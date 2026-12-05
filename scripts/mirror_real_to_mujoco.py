#!/usr/bin/env python3
"""Mirror the real SO-100/101 follower into MuJoCo (SO101 new_calib twin).

Joint map is near-identity: MuJoCo angle = radians(LeRobot degrees), same names.
Uses ``scene_a3_playground.xml`` (includes vendor so101_new_calib.xml).

Optional ``--camera``: locate the ArUco cube via mat markers (0–3) + cube faces
(5–10) and drive the MuJoCo ``cube`` freejoint.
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

from playground.aruco_cube_tracker import ArucoCubeTracker, parse_camera_arg
from playground.joint_map import (
    ARM_KEYS,
    GRIPPER_KEY,
    JAW_JOINT,
    JOINT_MAP_ID,
    JOINT_PAIRS,
    gripper_to_jaw,
    lerobot_deg_to_mujoco_rad,
)
from playground.paths import DEFAULT_CALIB, DEFAULT_SCENE

DEFAULT_CAMERA = "/dev/v4l/by-id/usb-046d_0825_A34459A0-video-index0"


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
    parser.add_argument(
        "--camera",
        nargs="?",
        const=DEFAULT_CAMERA,
        default=None,
        help=(
            "Enable ArUco cube tracking. Optional device index/path "
            f"(default if flag alone: {DEFAULT_CAMERA})"
        ),
    )
    parser.add_argument(
        "--show-camera",
        action="store_true",
        help="OpenCV preview window with detected markers",
    )
    parser.add_argument(
        "--camera-model",
        default="c270",
        help="Intrinsics preset: c270 (default) | fov",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=None,
        help="Override with horizontal FOV (deg); ignores --camera-model",
    )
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

    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    cube_qadr = int(model.jnt_qposadr[cube_jid]) if cube_jid >= 0 else -1
    cube_dadr = int(model.jnt_dofadr[cube_jid]) if cube_jid >= 0 else -1
    if args.camera and cube_qadr < 0:
        raise SystemExit("Scene has no cube_joint; regenerate playground scene.")

    tracker: ArucoCubeTracker | None = None
    if args.camera is not None:
        cam = parse_camera_arg(str(args.camera))
        tracker = ArucoCubeTracker(
            cam,
            model=args.camera_model,
            fov_deg=args.camera_fov,
            show=args.show_camera,
        )
        print(
            "ArUco cube tracking ON (background vision thread) — "
            "need ≥2 mat markers (0–3) + ≥1 cube face (5–10).",
            flush=True,
        )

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
    last_cube_log = 0.0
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

                # Non-blocking: vision thread owns the camera.
                if tracker is not None:
                    pose = tracker.latest_pose()
                    if pose is not None:
                        data.qpos[cube_qadr : cube_qadr + 3] = pose.pos_m
                        data.qpos[cube_qadr + 3 : cube_qadr + 7] = pose.quat_wxyz
                        if cube_dadr >= 0:
                            data.qvel[cube_dadr : cube_dadr + 6] = 0.0
                        now = time.perf_counter()
                        if now - last_cube_log > 1.0:
                            p = pose.pos_m
                            print(
                                f"cube xyz=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) "
                                f"faces={pose.face_ids} mat={pose.n_mat}",
                                flush=True,
                            )
                            last_cube_log = now

                mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        if tracker is not None:
            tracker.close()
        robot.disconnect()
        print("Robot disconnected.", flush=True)


if __name__ == "__main__":
    main()
