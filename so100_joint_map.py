"""Map LeRobot SO-100/101 joint angles → MuJoCo (SO101 **new_calib**).

With ``SO-ARM100/Simulation/SO101/so101_new_calib.xml``, joint zeros are the
middle of each range — the same convention as LeRobot ``use_degrees``.

Nominal map (arm):

  q_mujoco[name] = radians(q_lerobot[name])   # same names, sign +1

Gripper stays special: LeRobot 0–100 → MuJoCo hinge radians on ``gripper``.

Optional per-joint ``offsets_rad`` (from a mid-pose check) are added after.
"""

from __future__ import annotations

import math

# Same names in LeRobot and so101_new_calib.xml
JOINT_PAIRS = [
    ("shoulder_pan", "shoulder_pan"),
    ("shoulder_lift", "shoulder_lift"),
    ("elbow_flex", "elbow_flex"),
    ("wrist_flex", "wrist_flex"),
    ("wrist_roll", "wrist_roll"),
]

ARM_KEYS = [n for n, _ in JOINT_PAIRS]
GRIPPER_KEY = "gripper"
JAW_JOINT = "gripper"  # MuJoCo joint name in new_calib
JOINT_MAP_ID = "lerobot_degrees_to_so101_new_calib"


def lerobot_deg_to_mujoco_rad(
    joints_deg: dict[str, float],
    *,
    offsets_rad: dict[str, float] | None = None,
    signs: dict[str, float] | None = None,
) -> dict[str, float]:
    """Return MuJoCo hinge angles in radians keyed by MuJoCo joint name."""
    offsets_rad = offsets_rad or {}
    signs = signs or {}
    out: dict[str, float] = {}
    for lr_name, mj_name in JOINT_PAIRS:
        if lr_name not in joints_deg:
            continue
        s = float(signs.get(lr_name, 1.0))
        out[mj_name] = (
            s * math.radians(float(joints_deg[lr_name]))
            + float(offsets_rad.get(lr_name, 0.0))
        )
    return out


def gripper_to_jaw(
    g01_100: float,
    jaw_lo: float,
    jaw_hi: float,
    invert: bool = False,
    *,
    closed_pct: float = 0.0,
    open_pct: float = 100.0,
) -> float:
    """LeRobot gripper percent → MuJoCo gripper hinge (lo≈closed, hi≈open).

    Optional ``closed_pct`` / ``open_pct`` come from a two-point gripper calib
    (measured LeRobot readings at fully closed / fully open).
    """
    g = float(g01_100)
    lo_p, hi_p = float(closed_pct), float(open_pct)
    if invert:
        g = lo_p + hi_p - g
    span = hi_p - lo_p
    if abs(span) < 1e-6:
        alpha = 0.0
    else:
        alpha = (g - lo_p) / span
    alpha = max(0.0, min(1.0, alpha))
    return jaw_lo + alpha * (jaw_hi - jaw_lo)


def mujoco_rad_to_lerobot_deg(
    joints_rad: dict[str, float],
    *,
    offsets_rad: dict[str, float] | None = None,
    signs: dict[str, float] | None = None,
) -> dict[str, float]:
    """Inverse of ``lerobot_deg_to_mujoco_rad`` (arm joints only)."""
    offsets_rad = offsets_rad or {}
    signs = signs or {}
    out: dict[str, float] = {}
    for lr_name, mj_name in JOINT_PAIRS:
        if mj_name not in joints_rad and lr_name not in joints_rad:
            continue
        q = float(joints_rad.get(mj_name, joints_rad.get(lr_name, 0.0)))
        s = float(signs.get(lr_name, 1.0))
        if abs(s) < 1e-9:
            s = 1.0
        out[lr_name] = math.degrees(
            (q - float(offsets_rad.get(lr_name, 0.0))) / s
        )
    return out


def jaw_to_gripper(
    jaw_rad: float,
    jaw_lo: float,
    jaw_hi: float,
    invert: bool = False,
    *,
    closed_pct: float = 0.0,
    open_pct: float = 100.0,
) -> float:
    """MuJoCo gripper hinge → LeRobot gripper percent."""
    span = float(jaw_hi) - float(jaw_lo)
    if abs(span) < 1e-9:
        alpha = 0.0
    else:
        alpha = (float(jaw_rad) - float(jaw_lo)) / span
    alpha = max(0.0, min(1.0, alpha))
    lo_p, hi_p = float(closed_pct), float(open_pct)
    g = lo_p + alpha * (hi_p - lo_p)
    if invert:
        g = lo_p + hi_p - g
    return max(min(lo_p, hi_p), min(max(lo_p, hi_p), g))
