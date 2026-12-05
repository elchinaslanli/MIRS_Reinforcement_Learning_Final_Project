#!/usr/bin/env python3
"""Open the SO-100 MuJoCo playground in the interactive viewer.

Default: scene_a3_playground.xml (SO101 new_calib + A3 mat).
Meshes resolve via vendor/Simulation/SO101/assets/.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


import argparse
from pathlib import Path

import mujoco
import mujoco.viewer

from playground.paths import DEFAULT_SCENE


def main() -> None:
    parser = argparse.ArgumentParser(description="View SO-100 in MuJoCo")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_SCENE,
        help="MJCF path (default: scene_a3_playground.xml)",
    )
    parser.add_argument(
        "--keyframe",
        default="home",
        help="Keyframe name to load (home | rest | empty to skip)",
    )
    args = parser.parse_args()

    model_path = args.model.resolve()
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")

    print(f"Loading {model_path}", flush=True)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    if args.keyframe:
        kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.keyframe)
        if kid < 0:
            print(f"Warning: keyframe '{args.keyframe}' not found; using defaults.", flush=True)
        else:
            mujoco.mj_resetDataKeyframe(model, data, kid)
            mujoco.mj_forward(model, data)

    print("Opening viewer… close the window or Ctrl+C to quit.", flush=True)
    print("Tips: double-click a body to track; right-drag to rotate camera.", flush=True)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()


if __name__ == "__main__":
    main()
