"""Canonical paths for the final_project tree.

Scripts live under ``scripts/``; shared code under ``playground/``.
Always resolve assets from ``PROJECT_ROOT``, never from ``__file__`` of a CLI.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SO101_DIR = PROJECT_ROOT / "vendor" / "Simulation" / "SO101"
DEFAULT_SCENE = PROJECT_ROOT / "scenes" / "scene_a3_playground.xml"
DEFAULT_CALIB = PROJECT_ROOT / "calib" / "playground_touch_calibration.json"
PRINTABLES_DIR = PROJECT_ROOT / "printables"
DOCS_DIR = PROJECT_ROOT / "docs"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
CAMERA_SNAPSHOTS_DIR = PROJECT_ROOT / "camera_snapshots"
