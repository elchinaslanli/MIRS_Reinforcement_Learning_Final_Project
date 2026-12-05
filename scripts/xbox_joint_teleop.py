#!/usr/bin/env python3
"""Xbox gamepad teleop in *joint space* for a single SO-100 follower.

Stock `lerobot-teleoperate --teleop.type=gamepad` sends end-effector deltas
(delta_x/y/z). SO100Follower.send_action() only accepts keys ending in `.pos`,
so the arm never moves. This script maps sticks directly to joint increments.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


import argparse
import time

import pygame
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

# Joints we control (match calibration / SO-100 follower)
JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

# deg/s at full stick deflection
SPEED_DEG_S = {
    "shoulder_pan": 45.0,
    "shoulder_lift": 35.0,
    "elbow_flex": 40.0,
    "wrist_flex": 50.0,
    "wrist_roll": 60.0,
    "gripper": 40.0,
}

DEADZONE = 0.18
FPS = 30


def apply_deadzone(v: float, dz: float = DEADZONE) -> float:
    return 0.0 if abs(v) < dz else v


def read_axes(js: pygame.joystick.Joystick) -> dict[str, float]:
    """Return stick/trigger values in [-1, 1]. Axis layout varies by driver."""
    n = js.get_numaxes()
    axes = [js.get_axis(i) if i < n else 0.0 for i in range(6)]
    # Common Linux Xbox mapping via xpad/pygame:
    # 0 LX, 1 LY, 2 LT, 3 RX, 4 RY, 5 RT  OR  0 LX, 1 LY, 2 RX, 3 RY, 4 LT, 5 RT
    lx, ly = axes[0], axes[1]
    if n >= 6 and abs(axes[2]) <= 1.0 and abs(axes[5]) <= 1.0 and abs(axes[3]) < 1.5:
        # Prefer 0,1,3,4 as sticks when 2/5 look like triggers (-1..1 resting at -1 or 0)
        rx, ry = axes[3], axes[4]
        lt, rt = axes[2], axes[5]
    else:
        rx, ry = axes[2], axes[3]
        lt = axes[4] if n > 4 else 0.0
        rt = axes[5] if n > 5 else 0.0
    return {
        "lx": apply_deadzone(lx),
        "ly": apply_deadzone(ly),
        "rx": apply_deadzone(rx),
        "ry": apply_deadzone(ry),
        "lt": lt,
        "rt": rt,
    }


def print_help(name: str) -> None:
    print(f"Gamepad: {name}")
    print(
        """
Controls (joint teleop):
  Left stick X     → shoulder_pan
  Left stick Y     → shoulder_lift
  Right stick Y    → elbow_flex
  Right stick X    → wrist_flex
  LB / RB          → wrist_roll (- / +)
  LT / RT          → gripper (close / open)  [or A open / B close fallback]
  Back/Select      → quit
  Start            → print current joint positions

Keep clear of the arm. Ctrl+C also quits.
"""
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Xbox → SO-100 joint teleop")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--id", default="so100_follower")
    parser.add_argument("--fps", type=int, default=FPS)
    args = parser.parse_args()

    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        raise SystemExit("No gamepad found. Plug in the Xbox controller and retry.")

    js = pygame.joystick.Joystick(0)
    js.init()
    print_help(js.get_name())

    robot = SO100Follower(
        SO100FollowerConfig(
            port=args.port,
            id=args.id,
            max_relative_target=15.0,  # safety clip per command (degrees)
        )
    )
    robot.connect()
    print("Robot connected. Move sticks to jog joints.")

    dt = 1.0 / args.fps
    try:
        while True:
            t0 = time.perf_counter()
            pygame.event.pump()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise KeyboardInterrupt
                # Back / Select / View — quit (indices vary by driver)
                if event.type == pygame.JOYBUTTONDOWN and event.button in (6, 8, 10):
                    print("Exit button — stopping.")
                    raise KeyboardInterrupt
                # Start: dump pose
                if event.type == pygame.JOYBUTTONDOWN and event.button == 7:
                    obs = robot.get_observation()
                    pose = {k: round(float(obs[k]), 1) for k in obs if k.endswith(".pos")}
                    print("pose:", pose)

            axes = read_axes(js)
            obs = robot.get_observation()
            pos = {j: float(obs[f"{j}.pos"]) for j in JOINTS if f"{j}.pos" in obs}

            deltas = {
                "shoulder_pan": axes["lx"] * SPEED_DEG_S["shoulder_pan"] * dt,
                "shoulder_lift": -axes["ly"] * SPEED_DEG_S["shoulder_lift"] * dt,
                "elbow_flex": -axes["ry"] * SPEED_DEG_S["elbow_flex"] * dt,
                "wrist_flex": axes["rx"] * SPEED_DEG_S["wrist_flex"] * dt,
                "wrist_roll": 0.0,
                "gripper": 0.0,
            }

            # LB=4 / RB=5 → wrist_roll
            if js.get_numbuttons() > 4 and js.get_button(4):
                deltas["wrist_roll"] -= SPEED_DEG_S["wrist_roll"] * dt
            if js.get_numbuttons() > 5 and js.get_button(5):
                deltas["wrist_roll"] += SPEED_DEG_S["wrist_roll"] * dt

            def trigger_amount(v: float) -> float:
                # Xbox triggers often rest at -1 and press toward +1
                if v < -0.5:
                    return 0.0
                return max(0.0, min(1.0, (v + 1.0) / 2.0))

            lt = trigger_amount(axes["lt"])
            rt = trigger_amount(axes["rt"])
            if lt > 0.05 or rt > 0.05:
                deltas["gripper"] += (rt - lt) * SPEED_DEG_S["gripper"] * dt
            else:
                # A=0 open, B=1 close fallback if triggers unused
                if js.get_numbuttons() > 0 and js.get_button(0):
                    deltas["gripper"] += SPEED_DEG_S["gripper"] * dt
                if js.get_numbuttons() > 1 and js.get_button(1):
                    deltas["gripper"] -= SPEED_DEG_S["gripper"] * dt

            action = {f"{j}.pos": pos[j] + deltas[j] for j in pos}
            if any(abs(deltas[j]) > 1e-4 for j in pos):
                robot.send_action(action)

            elapsed = time.perf_counter() - t0
            time.sleep(max(0.0, dt - elapsed))
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        robot.disconnect()
        pygame.quit()


if __name__ == "__main__":
    main()
