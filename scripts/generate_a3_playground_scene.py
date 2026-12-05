#!/usr/bin/env python3
"""CLI: rebuild MuJoCo A3 playground scene under Simulation/SO101/."""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from playground.generate_a3_playground_scene import main

if __name__ == "__main__":
    main()
