#!/usr/bin/env python3
"""Generate a 1:1 MuJoCo scene: A3 playground + SO101 **new_calib** (LeRobot zeros).

Writes under vendor/Simulation/SO101/:
  playground_assets/aruco_*.png, a3_paper.png
  scene_a3_playground.xml (+ so101_new_calib_on_mat.xml)

Robot include: so101_new_calib.xml (same directory).
Frame: SO101 reaches +X at zero → paper +Y (into workspace) maps to world +X;
paper +X (right) maps to world −Y.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from playground.generate_a3_workspace import (
    A3_H_MM,
    A3_W_MM,
    ARUCO_BASE_GAP_MM,
    ARUCO_BOTTOM_CC_X_MM,
    ARUCO_IDS,
    ARUCO_SHIFT_DOWN_MM,
    ARUCO_SIZE_MM,
    ARUCO_TOP_CC_X_MM,
    BASE_OUTLINE_XZ,
    DICT_ID,
    GOAL_ARUCO_ID,
    GOAL_ARUCO_SIZE_MM,
    GOAL_SIZE_MM,
    TRIPOD_CLEAR_MM,
    centered_outline_xz,
)
from playground.generate_cube_template import FACE_IDS
from playground.paths import PROJECT_ROOT, SO101_DIR

CUBE_SIDE_M = 0.040
# Marker half-size on cube faces (~32 mm, matches A4 net quiet zone)
CUBE_MARKER_HALF_M = 0.016
CUBE_MARKER_THICK_M = 0.0005
ROBOT_XML = "so101_new_calib.xml"  # same directory as generated scene
TEX_DIR = SO101_DIR / "playground_assets"
# Textures next to the scene XML (relative to SO101_DIR)
TEX_REL = "playground_assets"

# Rear of the *on-table* yellow base mesh (base_so101_v2), not the elevated
# waveshare/clamp plate. Paper y=0 locks here so the mat edge meets the yellow
# housing in the viewer (clamp plate overhangs past the paper, as on the desk).
SO101_BASE_REAR_X_M = -0.0223647
# base_so101_v2 feet sit at z=-0.0024 in the stock XML (meant to bite a z=0 floor).
# Raise the base so those feet rest on the mat top (mat center 0.0005 + half 0.0005).
SO101_BASE_Z_M = 0.0034
MAT_HALF_Z_M = 0.0005
MAT_CENTER_Z_M = 0.0005


def save_aruco_png(marker_id: int, px: int = 256) -> Path:
    dictionary = cv2.aruco.getPredefinedDictionary(DICT_ID)
    img = cv2.aruco.generateImageMarker(dictionary, int(marker_id), px)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    path = TEX_DIR / f"aruco_{marker_id}.png"
    cv2.imwrite(str(path), rgb)
    return path


def layout_mm() -> dict:
    local = centered_outline_xz()
    base_cx = A3_W_MM / 2
    base_cy_print = -local[:, 1].min()
    # Paper y=0 (table edge) → world X = on-table yellow base rear.
    page_origin_y = -SO101_BASE_REAR_X_M * 1000.0
    page_origin = (base_cx, page_origin_y)

    size = ARUCO_SIZE_MM
    mid_x = A3_W_MM / 2
    # Marker layout stays identical to the printed mat (print uses footprint centre).
    base_front_print = base_cy_print + local[:, 1].max()
    bottom_cy = max(
        base_front_print + ARUCO_BASE_GAP_MM + size / 2 - ARUCO_SHIFT_DOWN_MM,
        size / 2,
    )
    top_cy = max(A3_H_MM - TRIPOD_CLEAR_MM - size / 2, bottom_cy + size + 10.0)

    markers = {
        "TL": (mid_x - ARUCO_TOP_CC_X_MM / 2, top_cy, ARUCO_IDS[0]),
        "TR": (mid_x + ARUCO_TOP_CC_X_MM / 2, top_cy, ARUCO_IDS[1]),
        "BL": (mid_x - ARUCO_BOTTOM_CC_X_MM / 2, bottom_cy, ARUCO_IDS[2]),
        "BR": (mid_x + ARUCO_BOTTOM_CC_X_MM / 2, bottom_cy, ARUCO_IDS[3]),
    }
    return {
        "page_origin": page_origin,
        "page_cad": page_origin,  # alias for older imports
        "mid_x": mid_x,
        "bottom_cy": bottom_cy,
        "top_cy": top_cy,
        "markers": markers,
        "goal": (mid_x, top_cy),
        "cube_cy": (bottom_cy + top_cy) / 2,
        "base_cy_print": base_cy_print,
        "so101_base_rear_x_m": SO101_BASE_REAR_X_M,
    }


def page_to_mujoco(
    px: float, py: float, page_origin: tuple[float, float], z: float = 0.0
) -> tuple[float, float, float]:
    """Page mm → SO101 world m: +Y_paper → +X_world, +X_paper → −Y_world."""
    dx_right = (px - page_origin[0]) / 1000.0
    dy_fwd = (py - page_origin[1]) / 1000.0
    return dy_fwd, -dx_right, z


def footprint_page_mm(lay: dict) -> np.ndarray:
    """Closed base outline in page mm (same placement as the printed A3 mat)."""
    local = centered_outline_xz()
    base_cx = lay["mid_x"]
    base_cy = lay["base_cy_print"]
    poly = np.column_stack([base_cx + local[:, 0], base_cy + local[:, 1]])
    return np.vstack([poly, poly[0]])


def footprint_geom_xml(lay: dict, origin: tuple[float, float], z: float) -> str:
    """Thin capsules along the printed base outline (visible under the robot)."""
    poly = footprint_page_mm(lay)
    pts = [page_to_mujoco(float(px), float(py), origin, z) for px, py in poly]
    lines = [
        "    <!-- base footprint outline (same as printed mat) -->",
        '    <body name="base_footprint" pos="0 0 0">',
    ]
    r = 0.0006
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        lines.append(
            f'      <geom name="base_fp_e{i}" type="capsule" size="{r}" '
            f'fromto="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f} '
            f'{b[0]:.5f} {b[1]:.5f} {b[2]:.5f}" '
            f'material="base_footprint" contype="0" conaffinity="0" group="1"/>'
        )
    lines.append("    </body>")
    return "\n".join(lines)


def main() -> None:
    robot_path = SO101_DIR / ROBOT_XML
    if not robot_path.is_file():
        raise SystemExit(
            f"Missing {robot_path}\n"
            "Clone https://github.com/TheRobotStudio/SO-ARM100 into final_project/vendor"
        )

    TEX_DIR.mkdir(exist_ok=True)
    cube_ids = sorted(FACE_IDS.values())
    for mid in list(ARUCO_IDS) + [GOAL_ARUCO_ID] + cube_ids:
        save_aruco_png(mid)

    lay = layout_mm()
    origin = lay["page_origin"]
    mid_x = lay["mid_x"]

    # Plain paper only — footprint is world-frame capsules (box UV would duplicate it).
    paper = np.full((int(A3_H_MM), int(A3_W_MM), 3), 245, dtype=np.uint8)
    paper[-4:, :] = 130  # dark strip at table edge (page y≈0)
    cv2.imwrite(str(TEX_DIR / "a3_paper.png"), paper)

    mat_top_z = MAT_CENTER_Z_M + MAT_HALF_Z_M
    mat_c = page_to_mujoco(mid_x, A3_H_MM / 2, origin, MAT_CENTER_Z_M)
    fp_xml = footprint_geom_xml(lay, origin, mat_top_z + 0.0003)
    # Markers / goal / cube sit on the mat top (same as before relative to paper).
    goal_p = page_to_mujoco(*lay["goal"], origin, mat_top_z + 0.0002)
    cube_half = CUBE_SIDE_M / 2
    cube_p = page_to_mujoco(mid_x, lay["cube_cy"], origin, cube_half + mat_top_z)

    hz = 0.0008
    aruco_blocks = []
    for name, (px, py, mid) in lay["markers"].items():
        x, y, z = page_to_mujoco(px, py, origin, mat_top_z + hz - 0.0002)
        half = ARUCO_SIZE_MM / 2000.0
        aruco_blocks.append(
            f"""
    <body name="aruco_{name}" pos="{x:.6f} {y:.6f} {z:.6f}">
      <geom name="aruco_{name}_geom" type="box" size="{half:.4f} {half:.4f} {hz:.4f}"
            material="aruco_{mid}" contype="0" conaffinity="0" group="1"/>
      <site name="aruco_{name}_site" pos="0 0 {hz:.4f}" size="0.002" rgba="0 0 0 0"/>
    </body>"""
        )

    goal_half = GOAL_SIZE_MM / 2000.0
    goal_aruco_half = GOAL_ARUCO_SIZE_MM / 2000.0
    # Mat box: extent along world X = paper height, along world Y = paper width
    mat_hx = A3_H_MM / 2000.0
    mat_hy = A3_W_MM / 2000.0

    # Cube faces = A4 net (front=+X, right=−Y, back=−X, left=+Y, top=+Z, bottom=−Z)
    h = cube_half
    t = CUBE_MARKER_THICK_M
    mh = CUBE_MARKER_HALF_M
    face_specs = [
        ("front", FACE_IDS["front"], f"{h + t} 0 0", "0 1.5708 0"),
        ("back", FACE_IDS["back"], f"{-(h + t)} 0 0", "0 -1.5708 0"),
        ("right", FACE_IDS["right"], f"0 {-(h + t)} 0", "-1.5708 0 0"),
        ("left", FACE_IDS["left"], f"0 {h + t} 0", "1.5708 0 0"),
        ("top", FACE_IDS["top"], f"0 0 {h + t}", "0 0 0"),
        ("bottom", FACE_IDS["bottom"], f"0 0 {-(h + t)}", "3.14159 0 0"),
    ]
    cube_face_geoms = "\n".join(
        f'      <geom name="cube_face_{name}" type="box" size="{mh} {mh} {t}" '
        f'pos="{pos}" euler="{euler}" material="aruco_{mid}" '
        f'contype="0" conaffinity="0" group="1"/>'
        for name, mid, pos, euler in face_specs
    )

    # Stock SO101 base bites z=0; write a playground copy with base raised onto the mat.
    robot_src = robot_path.read_text()
    needle = '<body name="base" pos="0 0 0"'
    if needle not in robot_src:
        raise SystemExit(f"Cannot patch base pose in {robot_path}")
    robot_raised = robot_src.replace(
        needle,
        f'<body name="base" pos="0 0 {SO101_BASE_Z_M:.6f}"',
        1,
    )
    raised_name = "so101_new_calib_on_mat.xml"
    raised_path = SO101_DIR / raised_name
    raised_path.write_text(robot_raised)

    xml = f"""<!--
  Real-scale A3 playground + SO101 new_calib (LeRobot mid-range zeros).
  Auto-generated by generate_a3_playground_scene.py.
  Lives next to so101_new_calib.xml so meshdir=assets resolves.
  Base raised by {SO101_BASE_Z_M:.4f} m so feet sit on mat top (z={mat_top_z:.4f}).
-->
<mujoco model="so101 a3 playground">
  <include file="{raised_name}"/>

  <statistic center="0.15 0 0.12" extent="0.4"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="140" elevation="-25"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.4 0.55 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.1"/>

    <texture type="2d" name="a3_paper" file="{TEX_REL}/a3_paper.png"/>
    <material name="a3_paper" texture="a3_paper" texuniform="false" reflectance="0.05"/>

{"".join(
        f'''    <texture type="2d" name="aruco_{mid}" file="{TEX_REL}/aruco_{mid}.png"/>
    <material name="aruco_{mid}" texture="aruco_{mid}" texuniform="false"/>
'''
        for mid in list(ARUCO_IDS) + [GOAL_ARUCO_ID] + cube_ids
    )}
    <material name="goal_red" rgba="0.90 0.22 0.21 0.95"/>
    <material name="table_edge" rgba="0.47 0.56 0.61 1"/>
    <material name="base_footprint" rgba="0.15 0.15 0.18 1"/>
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" friction="0.6 0.005 0.0001"/>

    <!-- A3 landscape: X = into workspace, Y = left/right -->
    <body name="a3_mat" pos="{mat_c[0]:.6f} {mat_c[1]:.6f} {mat_c[2]:.6f}">
      <geom name="a3_mat_geom" type="box" size="{mat_hx:.4f} {mat_hy:.4f} {MAT_HALF_Z_M:.4f}"
            material="a3_paper" friction="0.8 0.01 0.001" group="1"/>
      <!-- table edge flush with mat rear face (paper y=0) -->
      <geom name="table_edge_cue" type="box"
            pos="{-mat_hx:.4f} 0 {MAT_HALF_Z_M + 0.0001:.4f}"
            size="0.001 {mat_hy:.4f} 0.0004"
            material="table_edge" contype="0" conaffinity="0" group="1"/>
    </body>

{fp_xml}

{"".join(aruco_blocks)}

    <body name="goal" pos="{goal_p[0]:.6f} {goal_p[1]:.6f} {goal_p[2]:.6f}">
      <geom name="goal_square" type="box" size="{goal_half:.4f} {goal_half:.4f} 0.0006"
            material="goal_red" contype="0" conaffinity="0" group="1"/>
      <geom name="goal_aruco" type="box" size="{goal_aruco_half:.4f} {goal_aruco_half:.4f} 0.0007"
            pos="0 0 0.0008" material="aruco_4" contype="0" conaffinity="0" group="1"/>
      <site name="goal_site" pos="0 0 0.002" size="0.003" rgba="0.2 0.9 0.2 0.5"/>
    </body>

    <body name="cube" pos="{cube_p[0]:.6f} {cube_p[1]:.6f} {cube_p[2]:.6f}">
      <freejoint name="cube_joint"/>
      <geom name="cube_geom" type="box" size="{cube_half:.3f} {cube_half:.3f} {cube_half:.3f}" mass="0.05"
            rgba="0.95 0.95 0.95 1" friction="0.7 0.01 0.001"/>
{cube_face_geoms}
    </body>
  </worldbody>
</mujoco>
"""

    out = SO101_DIR / "scene_a3_playground.xml"
    out.write_text(xml)
    # Convenience symlink under scenes/ for scripts
    scenes = PROJECT_ROOT / "scenes"
    scenes.mkdir(exist_ok=True)
    link = scenes / "scene_a3_playground.xml"
    if link.is_symlink() or link.is_file():
        link.unlink()
    link.symlink_to(Path(os.path.relpath(out, start=scenes)))
    print(f"Wrote {out}")
    print(f"Symlink scenes/{link.name} → {out.relative_to(PROJECT_ROOT)}")
    print(f"goal_mj={goal_p}  mat_c={mat_c}")


if __name__ == "__main__":
    main()
