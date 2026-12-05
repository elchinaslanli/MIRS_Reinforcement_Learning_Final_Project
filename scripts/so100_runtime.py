#!/usr/bin/env python3
"""Generic SO-100 runtime: one process owns the bus + optional MuJoCo viewer.

Use for autonomous trajectories, calib-touch replay, and later policy inference.

Examples
--------
  # Replay touch poses from calibration JSON
  python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json

  # Same + live ArUco cube from USB camera (like mirror --camera)
  python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json --camera

  # Run a joint trajectory file (same format inference can emit)
  python scripts/so100_runtime.py --trajectory my_traj.json

  # Dry-run (viewer only)
  python scripts/so100_runtime.py --from-calib calib/playground_touch_calibration.json --dry-run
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import mujoco
import mujoco.viewer
import numpy as np
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

from playground.aruco_cube_tracker import ArucoCubeTracker, parse_camera_arg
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

DEFAULT_CAMERA = "/dev/v4l/by-id/usb-046d_0825_A34459A0-video-index0"

# Folded home (MuJoCo rad); wrist_roll filled from current / clamp at runtime.
SIM_HOME_RAD: dict[str, float] = {
    "shoulder_pan": 0.0683,
    "shoulder_lift": -1.75,
    "elbow_flex": 1.69,
    "wrist_flex": -1.66,
    "gripper": -0.171,
}

ROLL_JOINT = "wrist_roll"
DEFAULT_ROLL_MIN_RAD = -1.8
DEFAULT_ROLL_MAX_RAD = 1.8
JOINT_NAMES = ARM_KEYS + [GRIPPER_KEY]


@dataclass
class Waypoint:
    """One joint-space goal (LeRobot degrees / gripper %)."""

    joints_deg: dict[str, float]
    name: str = ""
    duration_s: float = 3.0
    hold_s: float = 0.5


@dataclass
class Trajectory:
    """Generic joint trajectory — calib touch, demos, or inference output."""

    waypoints: list[Waypoint] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "type": "joint_trajectory",
            "meta": self.meta,
            "waypoints": [
                {
                    "name": w.name,
                    "joints_deg": {k: float(v) for k, v in w.joints_deg.items()},
                    "duration_s": float(w.duration_s),
                    "hold_s": float(w.hold_s),
                }
                for w in self.waypoints
            ],
        }

    @classmethod
    def from_dict(cls, raw: dict) -> Trajectory:
        wps = []
        for item in raw.get("waypoints", []):
            wps.append(
                Waypoint(
                    name=str(item.get("name", "")),
                    joints_deg={k: float(v) for k, v in item["joints_deg"].items()},
                    duration_s=float(item.get("duration_s", 3.0)),
                    hold_s=float(item.get("hold_s", 0.5)),
                )
            )
        return cls(waypoints=wps, meta=dict(raw.get("meta", {})))

    @classmethod
    def load(cls, path: Path) -> Trajectory:
        return cls.from_dict(json.loads(path.read_text()))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))


def load_calib_file(path: Path) -> tuple[dict, dict, bool, float, float]:
    offsets = {k: 0.0 for k in ARM_KEYS}
    signs = {k: 1.0 for k in ARM_KEYS}
    invert = False
    closed_pct, open_pct = 0.0, 100.0
    if not path.is_file():
        return offsets, signs, invert, closed_pct, open_pct
    calib = json.loads(path.read_text())
    if calib.get("joint_map") != JOINT_MAP_ID:
        print(f"Warning: ignoring calib joint_map={calib.get('joint_map')}")
        return offsets, signs, invert, closed_pct, open_pct
    offsets.update({k: float(v) for k, v in calib.get("joint_offsets_rad", {}).items()})
    signs.update({k: float(v) for k, v in calib.get("signs", {}).items()})
    invert = bool(calib.get("invert_gripper", False))
    closed_pct = float(calib.get("gripper_closed_pct", 0.0))
    open_pct = float(calib.get("gripper_open_pct", 100.0))
    return offsets, signs, invert, closed_pct, open_pct


def trajectory_from_calib(
    calib_path: Path,
    *,
    duration_s: float = 4.0,
    hold_s: float = 1.0,
    via_home: bool = True,
    home_joints_deg: dict[str, float] | None = None,
) -> Trajectory:
    """Build a touch trajectory from playground_touch_calibration.json samples."""
    raw = json.loads(calib_path.read_text())
    wps: list[Waypoint] = []
    if via_home and home_joints_deg:
        wps.append(
            Waypoint(
                name="home",
                joints_deg=dict(home_joints_deg),
                duration_s=duration_s,
                hold_s=0.5,
            )
        )
    for s in raw.get("samples", []):
        joints = {k: float(v) for k, v in s["joints_deg"].items()}
        wps.append(
            Waypoint(
                name=str(s.get("name", "")),
                joints_deg=joints,
                duration_s=duration_s,
                hold_s=hold_s,
            )
        )
        if via_home and home_joints_deg:
            wps.append(
                Waypoint(
                    name="home",
                    joints_deg=dict(home_joints_deg),
                    duration_s=duration_s,
                    hold_s=0.3,
                )
            )
    return Trajectory(
        waypoints=wps,
        meta={"source": str(calib_path), "via_home": via_home},
    )


def lerp_joints(
    a: dict[str, float], b: dict[str, float], t: float
) -> dict[str, float]:
    t = max(0.0, min(1.0, t))
    keys = set(a) | set(b)
    return {k: float(a.get(k, b[k])) * (1.0 - t) + float(b.get(k, a[k])) * t for k in keys}


class SO100Runtime:
    """Single-process robot + MuJoCo twin. Safe entry point for traj / inference."""

    def __init__(
        self,
        *,
        model_path: Path = DEFAULT_SCENE,
        calib_path: Path | None = DEFAULT_CALIB,
        port: str = "/dev/ttyACM0",
        robot_id: str = "so100_follower",
        fps: float = 20.0,
        max_delta: float | None = 15.0,
        roll_min: float = DEFAULT_ROLL_MIN_RAD,
        roll_max: float = DEFAULT_ROLL_MAX_RAD,
        dry_run: bool = False,
        show_viewer: bool = True,
        camera: str | int | None = None,
        camera_model: str = "c270",
        camera_fov: float | None = None,
        show_camera: bool = False,
    ) -> None:
        self.fps = float(fps)
        self.dt = 1.0 / max(1.0, self.fps)
        self.dry_run = bool(dry_run)
        self.show_viewer = bool(show_viewer)
        self.port = port
        self.robot_id = robot_id
        self.max_delta = max_delta
        self._camera_arg = camera
        self._camera_model = camera_model
        self._camera_fov = camera_fov
        self._show_camera = bool(show_camera)

        if calib_path and calib_path.is_file():
            (
                self.offsets_rad,
                self.signs,
                self.invert_gripper,
                self.closed_pct,
                self.open_pct,
            ) = load_calib_file(calib_path)
            print(f"Loaded calibration {calib_path}", flush=True)
        else:
            self.offsets_rad = {k: 0.0 for k in ARM_KEYS}
            self.signs = {k: 1.0 for k in ARM_KEYS}
            self.invert_gripper = False
            self.closed_pct, self.open_pct = 0.0, 100.0

        model_path = model_path.resolve()
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)

        self.joint_qpos_adr: dict[str, int] = {}
        self.jnt_range: dict[str, tuple[float, float]] = {}
        for _, mj_name in JOINT_PAIRS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, mj_name)
            self.joint_qpos_adr[mj_name] = int(self.model.jnt_qposadr[jid])
            self.jnt_range[mj_name] = tuple(map(float, self.model.jnt_range[jid]))

        jaw_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, JAW_JOINT)
        self.jaw_adr = int(self.model.jnt_qposadr[jaw_id])
        self.jaw_lo, self.jaw_hi = map(float, self.model.jnt_range[jaw_id])

        hw_lo, hw_hi = self.jnt_range[ROLL_JOINT]
        self.roll_lo = max(float(roll_min), hw_lo)
        self.roll_hi = min(float(roll_max), hw_hi)
        self.jnt_range[ROLL_JOINT] = (self.roll_lo, self.roll_hi)
        roll_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, ROLL_JOINT)
        self.model.jnt_range[roll_jid] = (self.roll_lo, self.roll_hi)
        roll_aid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, ROLL_JOINT
        )
        if roll_aid >= 0:
            self.model.actuator_ctrlrange[roll_aid] = (self.roll_lo, self.roll_hi)

        cube_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
        self.cube_qadr = int(self.model.jnt_qposadr[cube_jid]) if cube_jid >= 0 else -1
        self.cube_dadr = int(self.model.jnt_dofadr[cube_jid]) if cube_jid >= 0 else -1
        if self._camera_arg is not None and self.cube_qadr < 0:
            raise SystemExit("Scene has no cube_joint; regenerate playground scene.")

        self.robot: SO100Follower | None = None
        self._viewer = None
        self._tracker: ArucoCubeTracker | None = None
        self._last_cube_log = 0.0
        self._cmd_joints = {k: 0.0 for k in JOINT_NAMES}

    # ----- lifecycle ---------------------------------------------------------

    def connect(self) -> None:
        if self.dry_run:
            print("DRY-RUN — no motor connection.", flush=True)
            self._cmd_joints = self.home_joints_deg(preserve_roll=0.0)
            self.mirror_joints(self._cmd_joints)
            return
        print("Connecting robot…", flush=True)
        self.robot = SO100Follower(
            SO100FollowerConfig(
                port=self.port,
                id=self.robot_id,
                use_degrees=True,
                max_relative_target=self.max_delta,
            )
        )
        self.robot.connect()
        self._cmd_joints = self.get_joints_deg()
        self.mirror_joints(self._cmd_joints)
        print("Robot connected.", flush=True)

    def disconnect(self) -> None:
        if self.robot is not None:
            self.robot.disconnect()
            self.robot = None
            print("Robot disconnected.", flush=True)

    def __enter__(self) -> SO100Runtime:
        self.connect()
        if self._camera_arg is not None:
            cam = parse_camera_arg(str(self._camera_arg))
            self._tracker = ArucoCubeTracker(
                cam,
                model=self._camera_model,
                fov_deg=self._camera_fov,
                show=self._show_camera,
            )
            print(
                "ArUco cube tracking ON (background vision thread) — "
                "need ≥2 mat markers (0–3) + ≥1 cube face (5–10).",
                flush=True,
            )
        if self.show_viewer:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None
        if self._viewer is not None:
            self._viewer.__exit__(*exc)
            self._viewer = None
        self.disconnect()

    @property
    def viewer_running(self) -> bool:
        if self._viewer is None:
            return True
        return bool(self._viewer.is_running())

    # ----- state -------------------------------------------------------------

    def get_joints_deg(self) -> dict[str, float]:
        if self.robot is None:
            return dict(self._cmd_joints)
        obs = self.robot.get_observation()
        out = {
            name: float(obs[f"{name}.pos"])
            for name, _ in JOINT_PAIRS
            if f"{name}.pos" in obs
        }
        gkey = f"{GRIPPER_KEY}.pos"
        if gkey in obs:
            out[GRIPPER_KEY] = float(obs[gkey])
        return out

    def home_joints_deg(self, preserve_roll: float | None = None) -> dict[str, float]:
        pose = dict(SIM_HOME_RAD)
        if preserve_roll is None and self.robot is not None:
            cur = self.get_joints_deg()
            mj = lerobot_deg_to_mujoco_rad(
                cur, offsets_rad=self.offsets_rad, signs=self.signs
            )
            pose[ROLL_JOINT] = float(mj.get(ROLL_JOINT, 0.0))
        elif preserve_roll is not None:
            pose[ROLL_JOINT] = float(preserve_roll)
        else:
            pose[ROLL_JOINT] = 0.0
        pose[ROLL_JOINT] = min(self.roll_hi, max(self.roll_lo, pose[ROLL_JOINT]))
        deg = mujoco_rad_to_lerobot_deg(
            pose, offsets_rad=self.offsets_rad, signs=self.signs
        )
        deg[GRIPPER_KEY] = jaw_to_gripper(
            pose.get(JAW_JOINT, pose.get(GRIPPER_KEY, self.jaw_lo)),
            self.jaw_lo,
            self.jaw_hi,
            self.invert_gripper,
            closed_pct=self.closed_pct,
            open_pct=self.open_pct,
        )
        return deg

    def clamp_joints_deg(self, joints: dict[str, float]) -> dict[str, float]:
        mj = lerobot_deg_to_mujoco_rad(
            joints, offsets_rad=self.offsets_rad, signs=self.signs
        )
        if ROLL_JOINT in mj:
            mj[ROLL_JOINT] = min(self.roll_hi, max(self.roll_lo, mj[ROLL_JOINT]))
        out = mujoco_rad_to_lerobot_deg(
            mj, offsets_rad=self.offsets_rad, signs=self.signs
        )
        if GRIPPER_KEY in joints:
            g = float(joints[GRIPPER_KEY])
            out[GRIPPER_KEY] = max(
                min(self.closed_pct, self.open_pct),
                min(max(self.closed_pct, self.open_pct), g),
            )
        return out

    def mirror_joints(self, joints_deg: dict[str, float]) -> None:
        """Update MuJoCo qpos from LeRobot joint dict (visual twin)."""
        mj = lerobot_deg_to_mujoco_rad(
            joints_deg, offsets_rad=self.offsets_rad, signs=self.signs
        )
        for mj_name, rad in mj.items():
            lo, hi = self.jnt_range[mj_name]
            self.data.qpos[self.joint_qpos_adr[mj_name]] = min(hi, max(lo, rad))
        if GRIPPER_KEY in joints_deg:
            self.data.qpos[self.jaw_adr] = gripper_to_jaw(
                joints_deg[GRIPPER_KEY],
                self.jaw_lo,
                self.jaw_hi,
                self.invert_gripper,
                closed_pct=self.closed_pct,
                open_pct=self.open_pct,
            )
        mujoco.mj_forward(self.model, self.data)

    def update_cube_from_camera(self) -> None:
        """Apply latest vision-thread pose (non-blocking; never calls ``cap.read``)."""
        if self._tracker is None or self.cube_qadr < 0:
            return
        pose = self._tracker.latest_pose()
        if pose is None:
            return
        self.data.qpos[self.cube_qadr : self.cube_qadr + 3] = pose.pos_m
        self.data.qpos[self.cube_qadr + 3 : self.cube_qadr + 7] = pose.quat_wxyz
        if self.cube_dadr >= 0:
            self.data.qvel[self.cube_dadr : self.cube_dadr + 6] = 0.0
        now = time.perf_counter()
        if now - self._last_cube_log > 1.0:
            p = pose.pos_m
            print(
                f"cube xyz=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) "
                f"faces={pose.face_ids} mat={pose.n_mat}",
                flush=True,
            )
            self._last_cube_log = now

    def tip_xpos(
        self,
        joints_deg: dict[str, float],
        *,
        tip_site: str = "gripperframe",
    ) -> np.ndarray:
        self.mirror_joints(joints_deg)
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, tip_site)
        if sid < 0:
            raise RuntimeError(f"Tip site not found: {tip_site}")
        return np.asarray(self.data.site_xpos[sid], dtype=float).copy()

    def joints_with_tip_offset(
        self,
        joints_deg: dict[str, float],
        delta_xyz_m: tuple[float, float, float] | np.ndarray,
        *,
        tip_site: str = "gripperframe",
        max_iters: int = 80,
        tol_m: float = 0.002,
    ) -> dict[str, float]:
        """IK: keep near ``joints_deg`` but shift tip by ``delta_xyz_m`` (world)."""
        q = self.clamp_joints_deg(dict(joints_deg))
        # Prefer lift/elbow/wrist for vertical clearance; pan/roll secondary.
        keys = [
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "shoulder_pan",
            "wrist_roll",
        ]
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, tip_site)
        if sid < 0:
            raise RuntimeError(f"Tip site not found: {tip_site}")
        self.mirror_joints(q)
        target = np.asarray(self.data.site_xpos[sid], dtype=float) + np.asarray(
            delta_xyz_m, dtype=float
        )
        dof_of = {}
        for k in keys:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, k)
            dof_of[k] = int(self.model.jnt_dofadr[jid])

        for _ in range(max_iters):
            self.mirror_joints(q)
            p = np.asarray(self.data.site_xpos[sid], dtype=float)
            err = target - p
            if float(np.linalg.norm(err)) < tol_m:
                break
            jacp = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacp, None, sid)
            J = np.column_stack([jacp[:, dof_of[k]] for k in keys])  # tip / rad
            damp = 1e-4
            dq_rad = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(3), 0.7 * err)
            for i, k in enumerate(keys):
                q[k] = float(q[k]) + math.degrees(float(dq_rad[i]))
            q = self.clamp_joints_deg(q)

        final_err = float(
            np.linalg.norm(target - self.tip_xpos(q, tip_site=tip_site))
        )
        if final_err > 0.008:
            print(
                f"  warning: tip offset IK residual {final_err*1000:.1f} mm",
                flush=True,
            )
        return q

    def apply_tip_offset_to_trajectory(
        self,
        traj: Trajectory,
        delta_xyz_m: tuple[float, float, float],
        *,
        skip_names: frozenset[str] | set[str] | None = None,
        tip_site: str = "gripperframe",
    ) -> Trajectory:
        """Return a copy of ``traj`` with non-skipped waypoints tip-shifted."""
        skip = set(skip_names or {"home"})
        out: list[Waypoint] = []
        for wp in traj.waypoints:
            if wp.name.lower() in {s.lower() for s in skip}:
                out.append(wp)
                continue
            print(
                f"  IK tip offset {delta_xyz_m} for waypoint {wp.name!r}…",
                flush=True,
            )
            raised = self.joints_with_tip_offset(
                wp.joints_deg, delta_xyz_m, tip_site=tip_site
            )
            out.append(
                Waypoint(
                    name=wp.name,
                    joints_deg=raised,
                    duration_s=wp.duration_s,
                    hold_s=wp.hold_s,
                )
            )
        meta = dict(traj.meta)
        meta["tip_offset_m"] = [float(x) for x in delta_xyz_m]
        return Trajectory(waypoints=out, meta=meta)

    def spin_once(self, *, t0: float | None = None) -> None:
        """One control tick: apply latest cube pose, sync viewer, sleep remaining dt.

        Pass ``t0=time.perf_counter()`` from the start of the tick so vision /
        send_action latency is subtracted from the sleep (steady motor rate).
        """
        if t0 is None:
            t0 = time.perf_counter()
        # Non-blocking: vision thread owns the camera.
        if self._tracker is not None:
            self.update_cube_from_camera()
            mujoco.mj_forward(self.model, self.data)
        if self._viewer is not None:
            self._viewer.sync()
        time.sleep(max(0.0, self.dt - (time.perf_counter() - t0)))

    # ----- commands (inference-friendly) -------------------------------------

    def step_action(self, action: dict[str, float]) -> dict[str, float]:
        """Send one LeRobot-style action ``{name.pos: value}`` or bare joint dict."""
        joints: dict[str, float] = {}
        for k, v in action.items():
            name = k.removesuffix(".pos") if k.endswith(".pos") else k
            joints[name] = float(v)
        joints = self.clamp_joints_deg(joints)
        # Fill missing joints from last command so partial actions work.
        merged = dict(self._cmd_joints)
        merged.update(joints)
        merged = self.clamp_joints_deg(merged)
        self._cmd_joints = merged
        payload = {f"{k}.pos": float(v) for k, v in merged.items()}
        if self.robot is not None:
            self.robot.send_action(payload)
        self.mirror_joints(merged)
        return payload

    def goto_joints(
        self,
        target: dict[str, float],
        *,
        duration_s: float = 3.0,
        hold_s: float = 0.0,
        name: str = "",
    ) -> None:
        """Interpolate from current command to ``target`` over ``duration_s``."""
        target = self.clamp_joints_deg(target)
        start = dict(self._cmd_joints)
        # Ensure all keys present on both ends.
        for k in JOINT_NAMES:
            start.setdefault(k, target.get(k, 0.0))
            target.setdefault(k, start[k])
        label = f" [{name}]" if name else ""
        print(
            f"goto{label} duration={duration_s:.1f}s hold={hold_s:.1f}s",
            flush=True,
        )
        n = max(1, int(duration_s / self.dt))
        for i in range(n + 1):
            if not self.viewer_running:
                return
            t0 = time.perf_counter()
            t = i / n
            self.step_action(lerp_joints(start, target, t))
            self.spin_once(t0=t0)
        if hold_s > 0:
            t_end = time.perf_counter() + hold_s
            while time.perf_counter() < t_end and self.viewer_running:
                t0 = time.perf_counter()
                self.step_action(target)
                self.spin_once(t0=t0)

    def run_trajectory(self, traj: Trajectory) -> None:
        print(f"Running trajectory ({len(traj.waypoints)} waypoints)…", flush=True)
        for wp in traj.waypoints:
            if not self.viewer_running:
                print("Viewer closed — stopping trajectory.", flush=True)
                return
            self.goto_joints(
                wp.joints_deg,
                duration_s=wp.duration_s,
                hold_s=wp.hold_s,
                name=wp.name,
            )
        print("Trajectory done.", flush=True)

    def run_policy(
        self,
        policy_fn: Callable[[dict[str, float]], dict[str, float]],
        *,
        steps: int | None = None,
    ) -> None:
        """Inference loop: ``policy_fn(obs_joints) -> action`` until viewer closes.

        ``obs_joints`` / action use bare names (``shoulder_pan``, …) or ``*.pos``.
        """
        n = 0
        while self.viewer_running:
            if steps is not None and n >= steps:
                break
            t0 = time.perf_counter()
            obs = self.get_joints_deg()
            action = policy_fn(obs)
            self.step_action(action)
            self.spin_once(t0=t0)
            n += 1


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SO-100 runtime (traj / calib / inference)")
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--id", default="so100_follower")
    p.add_argument("--model", type=Path, default=DEFAULT_SCENE)
    p.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    p.add_argument("--trajectory", type=Path, help="joint_trajectory JSON")
    p.add_argument(
        "--from-calib",
        type=Path,
        nargs="?",
        const=DEFAULT_CALIB,
        help="Build trajectory from touch-calib samples",
    )
    p.add_argument("--duration", type=float, default=4.0, help="Seconds per move")
    p.add_argument("--hold", type=float, default=1.0, help="Seconds to hold at each touch")
    p.add_argument("--no-home", action="store_true", help="Do not insert home between touches")
    p.add_argument(
        "--tip-z-offset",
        type=float,
        default=0.05,
        help="Raise calib touch tips by this many metres (default 0.05 = 5 cm)",
    )
    p.add_argument("--save-trajectory", type=Path, help="Write resolved trajectory JSON")
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--max-delta", type=float, default=15.0)
    p.add_argument("--roll-min", type=float, default=DEFAULT_ROLL_MIN_RAD)
    p.add_argument("--roll-max", type=float, default=DEFAULT_ROLL_MAX_RAD)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-viewer", action="store_true")
    p.add_argument(
        "--camera",
        nargs="?",
        const=DEFAULT_CAMERA,
        default=None,
        help=(
            "Enable ArUco cube tracking. Optional device index/path "
            f"(default if flag alone: {DEFAULT_CAMERA})"
        ),
    )
    p.add_argument(
        "--show-camera",
        action="store_true",
        help="OpenCV preview window with detected markers",
    )
    p.add_argument(
        "--camera-model",
        default="c270",
        help="Intrinsics preset: c270 (default) | fov",
    )
    p.add_argument(
        "--camera-fov",
        type=float,
        default=None,
        help="Override with horizontal FOV (deg); ignores --camera-model",
    )
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = build_argparser().parse_args(list(argv) if argv is not None else None)
    if not args.trajectory and not args.from_calib:
        raise SystemExit("Pass --from-calib and/or --trajectory")

    with SO100Runtime(
        model_path=args.model,
        calib_path=args.calib,
        port=args.port,
        robot_id=args.id,
        fps=args.fps,
        max_delta=args.max_delta,
        roll_min=args.roll_min,
        roll_max=args.roll_max,
        dry_run=args.dry_run,
        show_viewer=not args.no_viewer,
        camera=args.camera,
        camera_model=args.camera_model,
        camera_fov=args.camera_fov,
        show_camera=args.show_camera,
    ) as rt:
        home = rt.home_joints_deg()
        traj: Trajectory | None = None
        if args.from_calib:
            traj = trajectory_from_calib(
                args.from_calib,
                duration_s=args.duration,
                hold_s=args.hold,
                via_home=not args.no_home,
                home_joints_deg=home,
            )
            if abs(args.tip_z_offset) > 1e-9:
                print(
                    f"Raising calib touches by tip_z_offset={args.tip_z_offset:.3f} m…",
                    flush=True,
                )
                traj = rt.apply_tip_offset_to_trajectory(
                    traj, (0.0, 0.0, float(args.tip_z_offset))
                )
        if args.trajectory:
            file_traj = Trajectory.load(args.trajectory)
            if traj is None:
                traj = file_traj
            else:
                traj.waypoints.extend(file_traj.waypoints)
        assert traj is not None
        if args.save_trajectory:
            traj.save(args.save_trajectory)
            print(f"Wrote {args.save_trajectory}", flush=True)

        print(
            f"wrist_roll clamp [{rt.roll_lo:.3f}, {rt.roll_hi:.3f}] rad  "
            f"max_delta={args.max_delta}  tip_z_offset={args.tip_z_offset:.3f}m",
            flush=True,
        )
        print("KEEP CLEAR OF THE ARM.", flush=True)
        rt.run_trajectory(traj)
        # Keep viewer open after trajectory until closed.
        while rt.viewer_running and not args.no_viewer:
            t0 = time.perf_counter()
            rt.mirror_joints(rt.get_joints_deg())
            rt.spin_once(t0=t0)


if __name__ == "__main__":
    main()
