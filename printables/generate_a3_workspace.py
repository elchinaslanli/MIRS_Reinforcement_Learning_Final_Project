#!/usr/bin/env python3
"""CLI: write printable A3 workspace into printables/."""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from playground.generate_a3_workspace import main

if __name__ == "__main__":
    main()
