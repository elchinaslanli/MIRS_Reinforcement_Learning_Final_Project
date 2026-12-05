#!/usr/bin/env python3
"""Touch-point + twist/gripper calibration for the SO-100 A3 playground.

Workflow
--------
1. Torque OFF — move by hand.
2. **Tip points:** touch bottom-left corners → Kabsch + arm joint offsets
   (pan/lift/elbow/wrist_flex only — tip XYZ cannot observe twist/gripper).
3. **Twist:** hold jaws opening left↔right (∥ table edge) → ``wrist_roll`` offset/sign.
4. **Gripper:** capture fully closed + fully open LeRobot % → jaw map endpoints.
5. Saves JSON for ``mirror_real_to_mujoco.py``.

Example
-------
  python calibrate_playground_touch.py
  python calibrate_playground_touch.py --twist-gripper-only
  python calibrate_playground_touch.py --points BL,BR,TL,TR,GOAL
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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

from playground.generate_a3_playground_scene import layout_mm, page_to_mujoco
from playground.generate_a3_workspace import ARUCO_SIZE_MM, GOAL_SIZE_MM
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

DEFAULT_OUT = DEFAULT_CALIB

# Prefer site gripperframe on so101_new_calib; fallback body+offset
DEFAULT_TIP_SITE = "gripperframe"
DEFAULT_TIP_BODY = "gripper"
DEFAULT_TIP_OFFSET = (0.0, 0.0, 0.0)

# Tip XYZ is almost invariant to wrist_roll / gripper — do not fit those here.
TIP_OFFSET_JOINTS = [k for k in ARM_KEYS if k != "wrist_roll"]


@dataclass
class TouchSample:
    name: str
    target_xyz: np.ndarray  # known playground / scene frame
    joints_deg: dict[str, float]
    fk_xyz: np.ndarray  # tip from MuJoCo FK (before rigid calib)


def parse_vec3(s: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in s.split(",")]
    if len(parts) != 3:
        raise SystemExit("--tip-offset must be x,y,z")
    return parts[0], parts[1], parts[2]


def known_targets_m(z_mm: float = 0.0) -> dict[str, np.ndarray]:
    """Named touch targets in the same MuJoCo world frame as scene_a3_playground.

    Each ArUco / goal target is the **bottom-left corner** of that square on the
    printed page (smaller page-X = left, smaller page-Y = toward table edge).
    """
    lay = layout_mm()
    page_cad = lay["page_cad"]
    z = z_mm / 1000.0
    half_aruco = ARUCO_SIZE_MM / 2.0
    half_goal = GOAL_SIZE_MM / 2.0
    out: dict[str, np.ndarray] = {}
    for name, (cx, cy, _mid) in lay["markers"].items():
        # Bottom-left corner of the 50×50 mm ArUco
        px, py = cx - half_aruco, cy - half_aruco
        out[name] = np.array(page_to_mujoco(px, py, page_cad, z), dtype=float)
    gx, gy = lay["goal"]
    # Bottom-left corner of the 50×50 mm red goal square
    out["GOAL"] = np.array(
        page_to_mujoco(gx - half_goal, gy - half_goal, page_cad, z), dtype=float
    )
    # MID stays geometric mid-trapezoid (no printed corner); optional only
    mid_x = lay["mid_x"]
    mid_y = (lay["bottom_cy"] + lay["top_cy"]) / 2
    out["MID"] = np.array(page_to_mujoco(mid_x, mid_y, page_cad, z), dtype=float)
    return out


def apply_joints(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joints_deg: dict[str, float],
    offsets_rad: dict[str, float],
    jaw_lo: float,
    jaw_hi: float,
    invert_gripper: bool,
    *,
    signs: dict[str, float] | None = None,
    closed_pct: float = 0.0,
    open_pct: float = 100.0,
) -> None:
    mj = lerobot_deg_to_mujoco_rad(
        joints_deg, offsets_rad=offsets_rad, signs=signs
    )
    for mj_name, rad in mj.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mj_name)
        lo, hi = map(float, model.jnt_range[jid])
        data.qpos[int(model.jnt_qposadr[jid])] = min(hi, max(lo, rad))
    if GRIPPER_KEY in joints_deg:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, JAW_JOINT)
        data.qpos[int(model.jnt_qposadr[jid])] = gripper_to_jaw(
            joints_deg[GRIPPER_KEY],
            jaw_lo,
            jaw_hi,
            invert_gripper,
            closed_pct=closed_pct,
            open_pct=open_pct,
        )
    mujoco.mj_forward(model, data)


def tip_world_pos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    tip_local: np.ndarray,
    tip_site: str | None = None,
) -> np.ndarray:
    if tip_site:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tip_site)
        if sid >= 0:
            return np.asarray(data.site_xpos[sid], dtype=float)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise SystemExit(f"Body not found: {body_name}")
    R = data.xmat[bid].reshape(3, 3)
    return np.asarray(data.xpos[bid], dtype=float) + R @ tip_local


def tip_site_rot(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tip_site: str,
) -> np.ndarray:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tip_site)
    if sid < 0:
        raise SystemExit(f"Site not found: {tip_site}")
    return np.asarray(data.site_xmat[sid], dtype=float).reshape(3, 3)


def kabsch(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Find R, t minimizing ||R @ A_i + t - B_i||. Returns R (3x3), t (3,), RMSE."""
    assert A.shape == B.shape and A.shape[1] == 3
    n = A.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 points for rigid calibration")
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    X = A - ca
    Y = B - cb
    H = X.T @ Y
    U, _S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = cb - R @ ca
    pred = (R @ A.T).T + t
    rmse = float(np.sqrt(np.mean(np.sum((pred - B) ** 2, axis=1))))
    return R, t, rmse


def fit_joint_offsets(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    samples: list[TouchSample],
    R: np.ndarray,
    t: np.ndarray,
    tip_body: str,
    tip_local: np.ndarray,
    jaw_lo: float,
    jaw_hi: float,
    invert_gripper: bool,
    tip_site: str | None = None,
    max_abs_offset_rad: float = math.radians(45),
    joints: list[str] | None = None,
) -> tuple[dict[str, float], float]:
    """Coordinate-descent offsets minimizing tip error after rigid map."""
    fit_keys = list(joints) if joints is not None else list(TIP_OFFSET_JOINTS)
    offsets = {k: 0.0 for k in ARM_KEYS}
    grid = np.linspace(-max_abs_offset_rad, max_abs_offset_rad, 21)

    def rmse(off: dict[str, float]) -> float:
        errs = []
        for s in samples:
            apply_joints(
                model, data, s.joints_deg, off, jaw_lo, jaw_hi, invert_gripper
            )
            p = tip_world_pos(model, data, tip_body, tip_local, tip_site)
            pred = R @ p + t
            errs.append(np.sum((pred - s.target_xyz) ** 2))
        return float(np.sqrt(np.mean(errs)))

    best = rmse(offsets)
    for _pass in range(3):
        for joint in fit_keys:
            local_best = offsets[joint]
            local_rmse = best
            for cand in grid:
                trial = dict(offsets)
                trial[joint] = float(cand)
                e = rmse(trial)
                if e < local_rmse:
                    local_rmse = e
                    local_best = float(cand)
            offsets[joint] = local_best
            best = local_rmse
    return offsets, best


def fit_wrist_roll(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joints_deg: dict[str, float],
    offsets_rad: dict[str, float],
    jaw_lo: float,
    jaw_hi: float,
    invert_gripper: bool,
    tip_site: str,
    *,
    closed_pct: float = 0.0,
    open_pct: float = 100.0,
) -> tuple[float, float, float]:
    """Make the moving-jaw opening axis horizontal along world +Y.

    Prefer MuJoCo home convention: moving jaw on +Y (RIGHT when looking from
    the front of the mat toward the robot; LEFT when standing at the base).

    Returns (offset_rad, sign, score).
    """
    world_y = np.array([0.0, 1.0, 0.0])
    mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    if mid < 0 or gid < 0:
        raise SystemExit("Need bodies gripper + moving_jaw_so101_v1 for twist calib")

    best: tuple[float, float, float] | None = None
    for sign in (1.0, -1.0):
        signs = {k: 1.0 for k in ARM_KEYS}
        signs["wrist_roll"] = sign
        for off_deg in np.linspace(-90.0, 90.0, 181):
            off = float(math.radians(off_deg))
            trial = dict(offsets_rad)
            trial["wrist_roll"] = off
            apply_joints(
                model,
                data,
                joints_deg,
                trial,
                jaw_lo,
                jaw_hi,
                invert_gripper,
                signs=signs,
                closed_pct=closed_pct,
                open_pct=open_pct,
            )
            delta = np.asarray(data.xpos[mid] - data.xpos[gid], dtype=float)
            horiz = delta.copy()
            horiz[2] = 0.0
            hn = float(np.linalg.norm(horiz))
            if hn < 1e-6:
                continue
            # Signed: want moving jaw toward +Y; penalize vertical opening.
            align = float(horiz @ world_y) / hn
            flat = hn / (float(np.linalg.norm(delta)) + 1e-9)
            score = align + 0.25 * flat
            if best is None or score > best[2]:
                best = (off, sign, score)
    assert best is not None
    return best


def read_joints(robot: SO100Follower) -> dict[str, float]:
    obs = robot.get_observation()
    out: dict[str, float] = {}
    for name, _ in JOINT_PAIRS:
        out[name] = float(obs[f"{name}.pos"])
    out[GRIPPER_KEY] = float(obs[f"{GRIPPER_KEY}.pos"])
    return out


def wait_enter(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError as exc:
        raise SystemExit("No stdin; run in an interactive terminal.") from exc


def capture_named_pose(robot: SO100Follower, label: str) -> dict[str, float] | None:
    """Enter to capture, s to skip, q to abort. Returns None if skipped."""
    while True:
        ans = wait_enter(f"{label} — Enter / s / q: ").strip().lower()
        if ans == "q":
            raise SystemExit("Aborted.")
        if ans == "s":
            print("  skipped")
            return None
        time.sleep(0.05)
        joints = read_joints(robot)
        print(
            "  joints_deg={"
            + ", ".join(f"{k}:{joints[k]:.1f}" for k in ARM_KEYS)
            + f", gripper:{joints[GRIPPER_KEY]:.1f}"
            + "}"
        )
        return joints


def main() -> None:
    parser = argparse.ArgumentParser(description="Touch-point playground calibration")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--id", default="so100_follower")
    parser.add_argument("--model", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--points",
        default="BL,BR,TL,TR,GOAL",
        help="Comma-separated targets: BL,BR,TL,TR,GOAL,MID",
    )
    parser.add_argument(
        "--z-mm",
        type=float,
        default=0.0,
        help="Assumed tip height above mat when touching (mm)",
    )
    parser.add_argument("--tip-body", default=DEFAULT_TIP_BODY)
    parser.add_argument("--tip-site", default=DEFAULT_TIP_SITE)
    parser.add_argument(
        "--tip-offset",
        default=",".join(str(x) for x in DEFAULT_TIP_OFFSET),
        help="Tip offset in tip-body frame, meters x,y,z (ignored if tip-site exists)",
    )
    parser.add_argument("--invert-gripper", action="store_true")
    parser.add_argument(
        "--no-passive",
        action="store_true",
        help="Keep torque enabled (default: torque off for hand moves)",
    )
    parser.add_argument(
        "--skip-joint-offsets",
        action="store_true",
        help="Only solve rigid transform, do not fit tip joint offsets",
    )
    parser.add_argument(
        "--twist-gripper-only",
        action="store_true",
        help="Skip tip points; load existing --out JSON and only redo twist+gripper",
    )
    parser.add_argument("--skip-twist", action="store_true")
    parser.add_argument("--skip-gripper", action="store_true")
    args = parser.parse_args()

    tip_local = np.array(parse_vec3(args.tip_offset), dtype=float)
    tip_site = args.tip_site or None
    if not tip_site and not args.skip_twist:
        raise SystemExit("Twist calib needs --tip-site (default gripperframe).")

    targets = known_targets_m(z_mm=args.z_mm)
    point_names = [p.strip().upper() for p in args.points.split(",") if p.strip()]
    for n in point_names:
        if n not in targets:
            raise SystemExit(f"Unknown point {n}; choose from {sorted(targets)}")

    model_path = args.model.resolve()
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    jaw_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, JAW_JOINT)
    jaw_lo, jaw_hi = map(float, model.jnt_range[jaw_id])

    joint_offsets = {k: 0.0 for k in ARM_KEYS}
    signs = {k: 1.0 for k in ARM_KEYS}
    invert_gripper = bool(args.invert_gripper)
    closed_pct, open_pct = 0.0, 100.0
    R = np.eye(3)
    tvec = np.zeros(3)
    rmse = 0.0
    rmse_joints = 0.0
    samples: list[TouchSample] = []
    samples_out: list[dict] = []
    prev: dict = {}

    if args.twist_gripper_only:
        if not args.out.is_file():
            raise SystemExit(f"--twist-gripper-only needs existing {args.out}")
        prev = json.loads(args.out.read_text())
        if prev.get("joint_map") != JOINT_MAP_ID:
            raise SystemExit(f"{args.out} joint_map mismatch (want {JOINT_MAP_ID})")
        joint_offsets.update(
            {k: float(v) for k, v in prev.get("joint_offsets_rad", {}).items()}
        )
        signs.update({k: float(v) for k, v in prev.get("signs", {}).items()})
        invert_gripper = invert_gripper or bool(prev.get("invert_gripper", False))
        closed_pct = float(prev.get("gripper_closed_pct", 0.0))
        open_pct = float(prev.get("gripper_open_pct", 100.0))
        rigid = prev.get("rigid", {})
        if "R" in rigid:
            R = np.asarray(rigid["R"], dtype=float)
            tvec = np.asarray(rigid["t_m"], dtype=float)
            rmse = float(rigid.get("rmse_before_joint_offsets_mm", 0.0)) / 1000.0
            rmse_joints = float(rigid.get("rmse_m", rmse))
        samples_out = list(prev.get("samples", []))
        print(f"Loaded tip calib from {args.out}")

    print("=== SO-100 playground calibration ===")
    print(f"Scene: {model_path}")
    print(f"Joint map: {JOINT_MAP_ID}")
    print(f"Tip: site={tip_site!r} body={args.tip_body} offset={tip_local.tolist()}")

    robot = SO100Follower(
        SO100FollowerConfig(port=args.port, id=args.id, use_degrees=True)
    )
    robot.connect()
    if not args.no_passive:
        robot.bus.disable_torque()
        print("Torque OFF — move by hand.\n")
    else:
        print("Torque ON.\n")

    try:
        if not args.twist_gripper_only:
            print("Targets = bottom-left corner of each square (MuJoCo frame, m):")
            for n in point_names:
                print(f"  {n:5s}  {targets[n]}")
            print(
                "\n--- Tip points ---\n"
                "Touch the BOTTOM-LEFT corner of each printed square.\n"
                "Left = page left, bottom = toward table edge / robot.\n"
                "Enter = capture, s = skip, q = abort.\n"
            )
            offsets0 = {k: 0.0 for k in ARM_KEYS}
            for name in point_names:
                target = targets[name]
                while True:
                    ans = wait_enter(
                        f"[{len(samples)+1}/{len(point_names)}] Touch {name} "
                        f"at {np.round(target, 4)} — Enter / s / q: "
                    ).strip().lower()
                    if ans == "q":
                        raise SystemExit("Aborted.")
                    if ans == "s":
                        print(f"  skipped {name}")
                        break
                    time.sleep(0.05)
                    joints = read_joints(robot)
                    apply_joints(
                        model,
                        data,
                        joints,
                        offsets0,
                        jaw_lo,
                        jaw_hi,
                        invert_gripper,
                    )
                    fk = tip_world_pos(
                        model, data, args.tip_body, tip_local, tip_site
                    )
                    print(
                        "  joints_deg={"
                        + ", ".join(f"{k}:{joints[k]:.1f}" for k in ARM_KEYS)
                        + "}"
                    )
                    print(f"  FK tip (pre-calib)={np.round(fk, 4)}")
                    print(f"  target             ={np.round(target, 4)}")
                    print(
                        f"  raw error          ="
                        f"{np.linalg.norm(fk - target)*1000:.1f} mm"
                    )
                    samples.append(
                        TouchSample(
                            name=name,
                            target_xyz=target.copy(),
                            joints_deg=joints,
                            fk_xyz=fk.copy(),
                        )
                    )
                    break

            if len(samples) < 3:
                raise SystemExit(f"Need ≥3 tip samples, got {len(samples)}")

            A = np.stack([s.fk_xyz for s in samples])
            B = np.stack([s.target_xyz for s in samples])
            R, tvec, rmse = kabsch(A, B)
            print("\n=== Rigid calibration (playground ≈ R @ FK + t) ===")
            print(f"RMSE: {rmse*1000:.2f} mm  ({len(samples)} points)")
            print("R =\n", np.array2string(R, precision=5, suppress_small=True))
            print("t =", np.array2string(tvec, precision=5, suppress_small=True))
            for s in samples:
                pred = R @ s.fk_xyz + tvec
                err = np.linalg.norm(pred - s.target_xyz) * 1000
                print(f"  {s.name:5s}  err={err:6.1f} mm")

            rmse_joints = rmse
            if not args.skip_joint_offsets:
                print(
                    "\nFitting tip joint offsets "
                    f"({', '.join(TIP_OFFSET_JOINTS)}; not wrist_roll)…"
                )
                joint_offsets, rmse_joints = fit_joint_offsets(
                    model,
                    data,
                    samples,
                    R,
                    tvec,
                    args.tip_body,
                    tip_local,
                    jaw_lo,
                    jaw_hi,
                    invert_gripper,
                    tip_site=tip_site,
                )
                print(
                    f"RMSE after joint offsets (fixed R,t): "
                    f"{rmse_joints*1000:.2f} mm"
                )
                for k in TIP_OFFSET_JOINTS:
                    print(
                        f"  {k:14s}  offset="
                        f"{math.degrees(joint_offsets[k]):+7.2f} deg"
                    )

                A2 = []
                for s in samples:
                    apply_joints(
                        model,
                        data,
                        s.joints_deg,
                        joint_offsets,
                        jaw_lo,
                        jaw_hi,
                        invert_gripper,
                    )
                    A2.append(
                        tip_world_pos(
                            model, data, args.tip_body, tip_local, tip_site
                        )
                    )
                R, tvec, rmse_joints = kabsch(np.stack(A2), B)
                print(f"RMSE after re-Kabsch: {rmse_joints*1000:.2f} mm")

            samples_out = []
            for s in samples:
                apply_joints(
                    model,
                    data,
                    s.joints_deg,
                    joint_offsets,
                    jaw_lo,
                    jaw_hi,
                    invert_gripper,
                )
                fk2 = tip_world_pos(
                    model, data, args.tip_body, tip_local, tip_site
                )
                pred = R @ fk2 + tvec
                samples_out.append(
                    {
                        "name": s.name,
                        "target_xyz_m": s.target_xyz.tolist(),
                        "joints_deg": s.joints_deg,
                        "fk_xyz_m": fk2.tolist(),
                        "aligned_xyz_m": pred.tolist(),
                        "error_mm": float(
                            np.linalg.norm(pred - s.target_xyz) * 1000
                        ),
                    }
                )

        # --- Twist (wrist_roll) ---
        if not args.skip_twist:
            print(
                "\n--- Twist (wrist_roll) ---\n"
                "Use a normal tip-down working pose (like touching the mat).\n"
                "Rotate ONLY wrist_roll until jaws are parallel to the table:\n"
                "  opening along the long table edge, NOT up/down.\n"
                "Moving jaw should be on YOUR RIGHT when looking from the front\n"
                "of the mat (toward the robot) — same as MuJoCo home.\n"
            )
            twist_pose = capture_named_pose(
                robot, "[twist] Tip-down, jaws ‖ table, moving jaw on right (from front)"
            )
            if twist_pose is not None:
                assert tip_site is not None
                # Freeze tip offsets; solve only wrist_roll offset + sign.
                base_off = dict(joint_offsets)
                base_off["wrist_roll"] = 0.0
                off, sign, score = fit_wrist_roll(
                    model,
                    data,
                    twist_pose,
                    base_off,
                    jaw_lo,
                    jaw_hi,
                    invert_gripper,
                    tip_site,
                    closed_pct=closed_pct,
                    open_pct=open_pct,
                )
                joint_offsets["wrist_roll"] = off
                signs["wrist_roll"] = sign
                apply_joints(
                    model,
                    data,
                    twist_pose,
                    joint_offsets,
                    jaw_lo,
                    jaw_hi,
                    invert_gripper,
                    signs=signs,
                    closed_pct=closed_pct,
                    open_pct=open_pct,
                )
                mid = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1"
                )
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
                delta = np.asarray(data.xpos[mid] - data.xpos[gid], dtype=float)
                print(
                    f"  wrist_roll offset={math.degrees(off):+.2f} deg  "
                    f"sign={sign:+.0f}  score={score:.3f}"
                )
                print(
                    f"  moving_jaw delta (world)={np.round(delta, 3)}  "
                    f"(want +Y ≈ right from front)"
                )

        # --- Gripper open/close ---
        if not args.skip_gripper:
            print(
                "\n--- Gripper ---\n"
                "Capture fully CLOSED jaws, then fully OPEN.\n"
                "This sets the LeRobot % → MuJoCo jaw map (and detects invert).\n"
            )
            closed_pose = capture_named_pose(robot, "[gripper] Fully CLOSED")
            open_pose = capture_named_pose(robot, "[gripper] Fully OPEN")
            if closed_pose is not None and open_pose is not None:
                closed_pct = float(closed_pose[GRIPPER_KEY])
                open_pct = float(open_pose[GRIPPER_KEY])
                # Endpoints already encode direction; leave invert for CLI only.
                invert_gripper = bool(args.invert_gripper)
                span = open_pct - closed_pct
                print(
                    f"  gripper_closed_pct={closed_pct:.2f}  "
                    f"gripper_open_pct={open_pct:.2f}  "
                    f"span={span:+.2f}  invert={invert_gripper}"
                )
                if abs(span) < 1.0:
                    print("  warning: closed≈open — check that jaws actually moved")
            elif closed_pose is None and open_pose is None:
                print("  gripper calib skipped")
            else:
                print("  need BOTH closed and open — gripper calib skipped")

    finally:
        robot.disconnect()
        print("Robot disconnected.")

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "joint_map": JOINT_MAP_ID,
        "scene": str(model_path),
        "tip_site": tip_site,
        "tip_body": args.tip_body,
        "tip_offset_local_m": tip_local.tolist(),
        "invert_gripper": bool(invert_gripper),
        "gripper_closed_pct": closed_pct,
        "gripper_open_pct": open_pct,
        "signs": signs,
        "joint_offsets_rad": joint_offsets,
        "joint_offsets_deg": {
            k: math.degrees(v) for k, v in joint_offsets.items()
        },
        "rigid": {
            "R": R.tolist(),
            "t_m": tvec.tolist(),
            "rmse_m": rmse_joints,
            "rmse_mm": rmse_joints * 1000,
            "rmse_before_joint_offsets_mm": rmse * 1000,
        },
        "rmse_after_joint_offsets_mm": rmse_joints * 1000,
        "samples": samples_out,
        "note": (
            "Tip Kabsch + offsets for pan/lift/elbow/wrist_flex. "
            "wrist_roll from jaw left↔right orientation. "
            "Gripper from closed/open LeRobot %. "
            f"Mirror loads when joint_map == '{JOINT_MAP_ID}'."
        ),
    }
    if prev:
        payload["previous_created_at"] = prev.get("created_at")
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {args.out}")
    print("Next: python mirror_real_to_mujoco.py --passive")


if __name__ == "__main__":
    main()
