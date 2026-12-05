#!/usr/bin/env python3
"""Generate a 1:1 printable A3 workspace mat for the SO-100 cube-push task."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon, Rectangle

from playground.paths import PRINTABLES_DIR

# ---------------------------------------------------------------------------
# Page & layout (millimetres) — A3 landscape
# ---------------------------------------------------------------------------
A3_W_MM = 420.0
A3_H_MM = 297.0
MARGIN_MM = 12.0

# 4 ArUco markers — isosceles trapezoid (wide near robot, narrow at far end)
# so a forward-facing camera can see all four.
ARUCO_SIZE_MM = 50.0
ARUCO_BOTTOM_CC_X_MM = 310.0  # wide row near the base (center-to-center)
ARUCO_TOP_CC_X_MM = 190.0  # narrow far row (center-to-center; +20 mm)
ARUCO_BASE_GAP_MM = 8.0  # clear base front before bottom markers
ARUCO_SHIFT_DOWN_MM = 50.0  # net shift of bottom row toward base
# Leave this much clear paper beyond TL/TR/goal for a tripod footprint
TRIPOD_CLEAR_MM = 110.0  # 11 cm
DICT_ID = cv2.aruco.DICT_4X4_50
ARUCO_IDS = (0, 1, 2, 3)  # TL, TR, BL, BR
GOAL_ARUCO_ID = 4
GOAL_ARUCO_SIZE_MM = 22.0  # small marker inside the goal square

# Goal square (centred on the ArUco trapezoid)
GOAL_SIZE_MM = 50.0

# Approximate table-plane reachable workspace (from shoulder-pan / base centre)
SHOW_REACHABLE_SPACE = False  # set True to draw the reach sector on the mat
REACH_MAX_MM = 320.0  # declared workspace radius ≈ 0.32 m
REACH_HALF_ANGLE_DEG = 110.0  # ≈ SO-100 shoulder_pan limit from forward

# SO-100 base footprint from Base_SO101.stl bottom outline (mm, local x/z)
# +z is the front of the base (arm reaches into +z).
BASE_OUTLINE_XZ = np.array(
    [
        [-55.5, 21.8],
        [-55.3, 20.9],
        [-43.0, -14.6],
        [-42.6, -15.2],
        [-42.4, -15.4],
        [-41.8, -15.8],
        [-41.5, -15.9],
        [41.5, -15.9],
        [41.8, -15.8],
        [42.4, -15.4],
        [42.6, -15.2],
        [43.0, -14.6],
        [55.3, 20.9],
        [55.5, 21.8],
        [55.5, 29.8],
        [55.3, 30.7],
        [55.1, 31.1],
        [48.4, 42.8],
        [32.8, 69.8],
        [32.0, 70.6],
        [31.7, 70.7],
        [-31.7, 70.7],
        [-32.0, 70.6],
        [-32.8, 69.8],
        [-48.4, 42.8],
        [-55.1, 31.1],
        [-55.3, 30.7],
        [-55.5, 29.8],
    ],
    dtype=float,
)

OUT_DIR = PRINTABLES_DIR


def draw_aruco_marker(ax, marker_id: int, x0: float, y0: float, size_mm: float, zorder: int = 4):
    """Draw ArUco as vector squares (PDF-safe; imshow often drops in matplotlib PDF)."""
    # DICT_4X4: 4×4 bits + 1-module border => 6×6 modules
    n = 6
    dictionary = cv2.aruco.getPredefinedDictionary(DICT_ID)
    img = np.zeros((n, n), dtype=np.uint8)
    img = cv2.aruco.drawMarker(dictionary, int(marker_id), n, img, 1)
    cell = size_mm / n
    ax.add_patch(
        Rectangle(
            (x0, y0),
            size_mm,
            size_mm,
            facecolor="white",
            edgecolor="none",
            zorder=zorder,
        )
    )
    for r in range(n):
        for c in range(n):
            if img[r, c] < 128:
                ax.add_patch(
                    Rectangle(
                        (x0 + c * cell, y0 + (n - 1 - r) * cell),
                        cell,
                        cell,
                        facecolor="black",
                        edgecolor="none",
                        linewidth=0,
                        zorder=zorder + 1,
                    )
                )


def centered_outline_xz() -> np.ndarray:
    local = BASE_OUTLINE_XZ.copy()
    local[:, 0] -= local[:, 0].mean()
    local[:, 1] -= local[:, 1].mean()
    return local


def build_figure():
    fig_w = A3_W_MM / 25.4
    fig_h = A3_H_MM / 25.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, A3_W_MM)
    ax.set_ylim(0, A3_H_MM)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.add_patch(
        Rectangle(
            (0.5, 0.5),
            A3_W_MM - 1,
            A3_H_MM - 1,
            fill=False,
            edgecolor="#bbbbbb",
            linewidth=0.6,
            zorder=0,
        )
    )

    ax.text(
        A3_W_MM / 2,
        A3_H_MM - 6,
        "SO-100  ·  Cube Push Workspace  ·  A3 landscape  ·  base on long side  ·  PRINT AT 100%",
        ha="center",
        va="top",
        fontsize=7,
        color="#333333",
        fontfamily="DejaVu Sans",
        zorder=10,
    )

    # ---- SO-100 base on BOTTOM long edge (table-mount side) ----
    # Map: local x (lateral) -> page +X, local z (front) -> page +Y
    # Rear flush to y=0 (no inset) so the footprint sits directly on the table edge.
    local = centered_outline_xz()
    base_cx = A3_W_MM / 2
    # Shift so the rear-most outline point sits exactly on the bottom edge
    base_cy = -local[:, 1].min()
    base_poly = np.column_stack(
        [base_cx + local[:, 0], base_cy + local[:, 1]]
    )

    ax.add_patch(
        Polygon(
            base_poly,
            closed=True,
            facecolor="#eceff1",
            edgecolor="#263238",
            linewidth=1.5,
            zorder=4,
        )
    )
    ax.plot(
        [base_cx - 8, base_cx + 8],
        [base_cy, base_cy],
        color="#455a64",
        linewidth=0.8,
        zorder=5,
    )
    ax.plot(
        [base_cx, base_cx],
        [base_cy - 8, base_cy + 8],
        color="#455a64",
        linewidth=0.8,
        zorder=5,
    )

    # Label to the right of the footprint (rear is flush with the edge)
    ax.text(
        base_poly[:, 0].max() + 6,
        base_cy,
        "SO-100 BASE\ntable mount\n≈ 111 × 87 mm",
        ha="left",
        va="center",
        fontsize=6,
        fontweight="bold",
        color="#263238",
        fontfamily="DejaVu Sans",
        zorder=8,
        linespacing=1.3,
    )

    # Front arrow into the workspace (+Y)
    front_y = base_poly[:, 1].max()
    ax.annotate(
        "",
        xy=(base_cx, front_y + 10),
        xytext=(base_cx, front_y + 1),
        arrowprops=dict(arrowstyle="->", color="#455a64", lw=1.0),
        zorder=8,
    )
    ax.text(
        base_cx + 10,
        front_y + 6,
        "front",
        fontsize=5.5,
        color="#455a64",
        fontfamily="DejaVu Sans",
        zorder=8,
    )

    # Table-edge cue along the bottom long side (flush with footprint rear)
    ax.plot(
        [0, A3_W_MM],
        [0.8, 0.8],
        color="#78909c",
        linewidth=2.2,
        solid_capstyle="butt",
        zorder=1,
    )
    ax.text(
        A3_W_MM - MARGIN_MM - 2,
        5.5,
        "TABLE EDGE (long side)",
        ha="right",
        va="bottom",
        fontsize=5.5,
        color="#546e7a",
        fontfamily="DejaVu Sans",
        zorder=8,
    )

    # Reachable table-plane workspace (optional)
    if SHOW_REACHABLE_SPACE:
        # Forward is +Y; pan sweeps ±REACH_HALF_ANGLE_DEG about that axis.
        theta0 = np.deg2rad(90.0 - REACH_HALF_ANGLE_DEG)
        theta1 = np.deg2rad(90.0 + REACH_HALF_ANGLE_DEG)
        theta = np.linspace(theta0, theta1, 120)
        outer = np.column_stack(
            [
                base_cx + REACH_MAX_MM * np.cos(theta),
                base_cy + REACH_MAX_MM * np.sin(theta),
            ]
        )
        reach_poly = np.vstack([[base_cx, base_cy], outer])
        ax.add_patch(
            Polygon(
                reach_poly,
                closed=True,
                facecolor="#bbdefb",
                edgecolor="#1976d2",
                linewidth=0.9,
                alpha=0.35,
                zorder=1,
                label="reachable",
            )
        )
        ax.plot(
            outer[:, 0],
            outer[:, 1],
            color="#1976d2",
            linewidth=0.9,
            linestyle=(0, (4, 2)),
            zorder=2,
        )
        ax.plot(
            [base_cx, base_cx],
            [base_cy, base_cy + REACH_MAX_MM],
            color="#64b5f6",
            linewidth=0.6,
            linestyle=":",
            zorder=2,
        )
        label_y = min(A3_H_MM - 10, base_cy + REACH_MAX_MM - 8)
        ax.text(
            base_cx,
            label_y,
            f"reachable ≈ 0–{REACH_MAX_MM:.0f} mm  ·  ±{REACH_HALF_ANGLE_DEG:.0f}°",
            ha="center",
            va="top",
            fontsize=5.5,
            color="#1565c0",
            fontfamily="DejaVu Sans",
            zorder=2,
        )

    # ---- ArUco trapezoid (wide near robot) + goal between TL/TR ----
    size = ARUCO_SIZE_MM
    mid_x = A3_W_MM / 2
    bottom_cy = (
        base_poly[:, 1].max() + ARUCO_BASE_GAP_MM + size / 2 - ARUCO_SHIFT_DOWN_MM
    )
    bottom_cy = max(bottom_cy, size / 2)
    # Pull TL/TR/goal toward the arm so there is TRIPOD_CLEAR_MM beyond them
    top_cy = A3_H_MM - TRIPOD_CLEAR_MM - size / 2
    # keep a small gap above the bottom row
    top_cy = max(top_cy, bottom_cy + size + 10.0)

    # Marker centers (isosceles trapezoid, left-right symmetric)
    centers = {
        "TL": (mid_x - ARUCO_TOP_CC_X_MM / 2, top_cy),
        "TR": (mid_x + ARUCO_TOP_CC_X_MM / 2, top_cy),
        "BL": (mid_x - ARUCO_BOTTOM_CC_X_MM / 2, bottom_cy),
        "BR": (mid_x + ARUCO_BOTTOM_CC_X_MM / 2, bottom_cy),
    }
    # Goal at midpoint between TL and TR
    goal_cx = mid_x
    goal_cy = top_cy

    # Red square goal with small ArUco inside
    half = GOAL_SIZE_MM / 2
    ax.add_patch(
        Rectangle(
            (goal_cx - half, goal_cy - half),
            GOAL_SIZE_MM,
            GOAL_SIZE_MM,
            facecolor="#e53935",
            edgecolor="#b71c1c",
            linewidth=1.2,
            alpha=0.92,
            zorder=5,
        )
    )
    gsize = GOAL_ARUCO_SIZE_MM
    gx0, gy0 = goal_cx - gsize / 2, goal_cy - gsize / 2
    pad = 2.0
    ax.add_patch(
        Rectangle(
            (gx0 - pad, gy0 - pad),
            gsize + 2 * pad,
            gsize + 2 * pad,
            facecolor="white",
            edgecolor="none",
            zorder=6,
        )
    )
    draw_aruco_marker(ax, GOAL_ARUCO_ID, gx0, gy0, gsize, zorder=7)
    ax.text(
        goal_cx,
        goal_cy - half - 5,
        "GOAL",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#c62828",
        fontfamily="DejaVu Sans",
        zorder=8,
    )
    ax.text(
        goal_cx,
        goal_cy - half - 11,
        f"{GOAL_SIZE_MM:.0f} × {GOAL_SIZE_MM:.0f} mm  ·  ArUco ID {GOAL_ARUCO_ID}",
        ha="center",
        va="top",
        fontsize=6,
        color="#888888",
        fontfamily="DejaVu Sans",
        zorder=8,
    )

    placements = [
        ("TL", ARUCO_IDS[0], *centers["TL"]),
        ("TR", ARUCO_IDS[1], *centers["TR"]),
        ("BL", ARUCO_IDS[2], *centers["BL"]),
        ("BR", ARUCO_IDS[3], *centers["BR"]),
    ]
    placements = [
        (label, mid, cx - size / 2, cy - size / 2) for label, mid, cx, cy in placements
    ]

    for label, marker_id, x0, y0 in placements:
        draw_aruco_marker(ax, marker_id, x0, y0, size, zorder=3)
        ax.add_patch(
            Rectangle(
                (x0, y0),
                size,
                size,
                fill=False,
                edgecolor="#212121",
                linewidth=0.8,
                zorder=5,
            )
        )
        if label.startswith("T"):
            ax.text(
                x0 + size / 2,
                y0 + size + 2.5,
                f"ArUco {label}  ·  ID {marker_id}",
                ha="center",
                va="bottom",
                fontsize=5.5,
                color="#212121",
                fontfamily="DejaVu Sans",
                zorder=8,
            )
        else:
            # bottom row sits low — label toward page centre to avoid table edge
            side = -1 if label == "BL" else 1
            ax.text(
                x0 + size / 2 + side * 2,
                y0 + size + 2.5,
                f"ArUco {label}  ·  ID {marker_id}",
                ha="center",
                va="bottom",
                fontsize=5.5,
                color="#212121",
                fontfamily="DejaVu Sans",
                zorder=8,
            )

    spec = (
        f"ArUco: 50×50 mm  ·  IDs {', '.join(map(str, ARUCO_IDS))}  ·  "
        f"goal ID {GOAL_ARUCO_ID} ({GOAL_ARUCO_SIZE_MM:.0f} mm)  ·  "
        f"trapezoid {ARUCO_BOTTOM_CC_X_MM:.0f}/{ARUCO_TOP_CC_X_MM:.0f} mm  ·  "
        f"tripod clear {TRIPOD_CLEAR_MM:.0f} mm  ·  DICT_4X4_50"
    )
    ax.text(
        A3_W_MM / 2,
        3.5,
        spec,
        ha="center",
        va="bottom",
        fontsize=5.5,
        color="#546e7a",
        fontfamily="DejaVu Sans",
        zorder=10,
    )

    for x in range(0, int(A3_W_MM) + 1, 50):
        ax.plot([x, x], [0, 3], color="#9e9e9e", linewidth=0.5, zorder=1)
        if 0 < x < A3_W_MM:
            ax.text(x, 4.2, f"{x}", ha="center", va="bottom", fontsize=4, color="#9e9e9e")
    for y in range(0, int(A3_H_MM) + 1, 50):
        ax.plot([0, 3], [y, y], color="#9e9e9e", linewidth=0.5, zorder=1)
        if 0 < y < A3_H_MM:
            ax.text(4.2, y, f"{y}", ha="left", va="center", fontsize=4, color="#9e9e9e")

    ax.text(
        5,
        8,
        "mm",
        ha="left",
        va="bottom",
        fontsize=4.5,
        color="#9e9e9e",
        fontfamily="DejaVu Sans",
    )

    return fig


def main():
    fig = build_figure()

    pdf_path = OUT_DIR / "so100_a3_workspace.pdf"
    png_path = OUT_DIR / "so100_a3_workspace.png"

    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, dpi=300)
        d = pdf.infodict()
        d["Title"] = "SO-100 Cube Push A3 Workspace"
        d["Author"] = "robot_learning_labs / final_project"

    fig.savefig(png_path, dpi=150, facecolor="white")
    plt.close(fig)

    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")
    print(
        f"A3 landscape {A3_W_MM}×{A3_H_MM} mm · "
        f"ArUco {ARUCO_SIZE_MM:.0f} mm IDs {ARUCO_IDS} · "
        f"goal {GOAL_SIZE_MM:.0f}×{GOAL_SIZE_MM:.0f} mm"
    )


if __name__ == "__main__":
    main()
