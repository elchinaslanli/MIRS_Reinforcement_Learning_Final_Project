#!/usr/bin/env python3
"""Generate a 1:1 printable A4 ArUco cube net (cut · fold · glue)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon, Rectangle

from playground.paths import PRINTABLES_DIR

# ---------------------------------------------------------------------------
# Page & cube (millimetres) — A4 portrait
# ---------------------------------------------------------------------------
A4_W_MM = 210.0
A4_H_MM = 297.0

CUBE_SIDE_MM = 40.0
TAB_MM = 8.0
TAB_TAPER = 1.5
# White quiet zone around each marker (ArUco detection needs this)
MARKER_MARGIN_MM = 4.0

# IDs 5–10 so they don't clash with workspace ArUcos 0–4
DICT_ID = cv2.aruco.DICT_4X4_50
FACE_IDS = {
    "front": 5,
    "right": 6,
    "back": 7,
    "left": 8,
    "top": 9,
    "bottom": 10,
}

OUT_DIR = PRINTABLES_DIR


def draw_aruco_marker(ax, marker_id: int, x0: float, y0: float, size_mm: float, zorder: int = 4):
    """Draw ArUco as vector squares (PDF-safe; imshow often drops in matplotlib PDF)."""
    n = 6  # DICT_4X4: 4×4 bits + border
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


def _draw_tab(ax, p0, p1, outward_xy):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    edge = p1 - p0
    length = float(np.linalg.norm(edge))
    if length < 1e-6:
        return
    t = edge / length
    n = np.asarray(outward_xy, dtype=float)
    n = n / np.linalg.norm(n)
    a = p0 + t * TAB_TAPER
    b = p1 - t * TAB_TAPER
    c = b + n * TAB_MM
    d = a + n * TAB_MM
    ax.add_patch(
        Polygon(
            [a, b, c, d],
            closed=True,
            facecolor="#fff8e1",
            edgecolor="#212121",
            linewidth=0.7,
            zorder=3,
        )
    )


def _fold_line(ax, x0, y0, x1, y1):
    ax.plot(
        [x0, x1],
        [y0, y1],
        color="#616161",
        linewidth=0.8,
        linestyle=(0, (3, 2)),
        zorder=5,
    )


def build_figure():
    s = CUBE_SIDE_MM
    m = MARKER_MARGIN_MM
    marker_mm = s - 2 * m
    if marker_mm < 12:
        raise ValueError(
            f"CUBE_SIDE_MM={s} too small for MARKER_MARGIN_MM={m} "
            f"(marker would be {marker_mm:.1f} mm)"
        )

    net_w = 4 * s
    net_h = 3 * s
    origin_x = (A4_W_MM - net_w) / 2
    origin_y = (A4_H_MM - net_h) / 2

    fig_w = A4_W_MM / 25.4
    fig_h = A4_H_MM / 25.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, A4_W_MM)
    ax.set_ylim(0, A4_H_MM)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.add_patch(
        Rectangle(
            (0.5, 0.5),
            A4_W_MM - 1,
            A4_H_MM - 1,
            fill=False,
            edgecolor="#bdbdbd",
            linewidth=0.5,
            zorder=0,
        )
    )

    ax.text(
        A4_W_MM / 2,
        A4_H_MM - 8,
        f"ArUco cube net  ·  {s:.0f} mm side  ·  A4  ·  PRINT AT 100%",
        ha="center",
        va="top",
        fontsize=9,
        color="#212121",
        fontfamily="DejaVu Sans",
        zorder=10,
    )
    ax.text(
        A4_W_MM / 2,
        A4_H_MM - 16,
        "solid = cut   ·   dashed = fold   ·   yellow tabs = glue   ·   DICT_4X4_50",
        ha="center",
        va="top",
        fontsize=7,
        color="#616161",
        fontfamily="DejaVu Sans",
        zorder=10,
    )

    # Cross net face origins (bottom-left)
    faces = {
        "left": (origin_x + 0 * s, origin_y + s),
        "front": (origin_x + 1 * s, origin_y + s),
        "right": (origin_x + 2 * s, origin_y + s),
        "back": (origin_x + 3 * s, origin_y + s),
        "top": (origin_x + 1 * s, origin_y + 2 * s),
        "bottom": (origin_x + 1 * s, origin_y + 0 * s),
    }

    for name, (x, y) in faces.items():
        mid = FACE_IDS[name]
        # White face (quiet zone)
        ax.add_patch(
            Rectangle(
                (x, y),
                s,
                s,
                facecolor="white",
                edgecolor="#212121",
                linewidth=1.1,
                zorder=3,
            )
        )
        draw_aruco_marker(ax, mid, x + m, y + m, marker_mm, zorder=4)
        # ID label outside the marker, in the quiet zone corner
        ax.text(
            x + 1.2,
            y + s - 1.2,
            f"{name.upper()}  ID {mid}",
            ha="left",
            va="top",
            fontsize=4.5,
            color="#424242",
            fontfamily="DejaVu Sans",
            zorder=6,
        )

    # Size arrow on front face bottom quiet strip
    fx, fy = faces["front"]
    ax.annotate(
        "",
        xy=(fx + s, fy + 1.8),
        xytext=(fx, fy + 1.8),
        arrowprops=dict(arrowstyle="<->", color="#757575", lw=0.6),
        zorder=7,
    )
    ax.text(
        fx + s / 2,
        fy + 2.8,
        f"{s:.0f} mm",
        ha="center",
        va="bottom",
        fontsize=5.5,
        color="#757575",
        fontfamily="DejaVu Sans",
        zorder=7,
    )

    # Internal fold lines
    _fold_line(ax, fx, origin_y + s, fx + s, origin_y + s)
    _fold_line(ax, fx, origin_y + 2 * s, fx + s, origin_y + 2 * s)
    mid_y = origin_y + s
    for i in range(1, 4):
        x = origin_x + i * s
        _fold_line(ax, x, mid_y, x, mid_y + s)

    L, R, B = faces["left"], faces["right"], faces["back"]
    T, Bo = faces["top"], faces["bottom"]

    _draw_tab(ax, (L[0], L[1]), (L[0], L[1] + s), (-1, 0))
    _draw_tab(ax, (L[0], L[1] + s), (L[0] + s, L[1] + s), (0, 1))
    _draw_tab(ax, (L[0] + s, L[1]), (L[0], L[1]), (0, -1))
    _draw_tab(ax, (R[0] + s, R[1]), (R[0] + s, R[1] + s), (1, 0))
    _draw_tab(ax, (R[0], R[1] + s), (R[0] + s, R[1] + s), (0, 1))
    _draw_tab(ax, (R[0] + s, R[1]), (R[0], R[1]), (0, -1))
    _draw_tab(ax, (B[0] + s, B[1]), (B[0] + s, B[1] + s), (1, 0))
    _draw_tab(ax, (B[0], B[1] + s), (B[0] + s, B[1] + s), (0, 1))
    _draw_tab(ax, (B[0] + s, B[1]), (B[0], B[1]), (0, -1))
    _draw_tab(ax, (T[0], T[1]), (T[0], T[1] + s), (-1, 0))
    _draw_tab(ax, (T[0] + s, T[1]), (T[0] + s, T[1] + s), (1, 0))
    _draw_tab(ax, (T[0], T[1] + s), (T[0] + s, T[1] + s), (0, 1))
    _draw_tab(ax, (Bo[0], Bo[1]), (Bo[0], Bo[1] + s), (-1, 0))
    _draw_tab(ax, (Bo[0] + s, Bo[1] + s), (Bo[0] + s, Bo[1]), (1, 0))
    _draw_tab(ax, (Bo[0] + s, Bo[1]), (Bo[0], Bo[1]), (0, -1))

    id_list = ", ".join(f"{n}={i}" for n, i in FACE_IDS.items())
    ax.text(
        A4_W_MM / 2,
        14,
        "1) Cut solid outline + tabs   2) Score dashed folds   "
        "3) Fold into cube   4) Glue tabs inside",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#424242",
        fontfamily="DejaVu Sans",
        zorder=10,
    )
    ax.text(
        A4_W_MM / 2,
        7,
        f"IDs: {id_list}  ·  marker {marker_mm:.0f} mm  ·  "
        f"edit CUBE_SIDE_MM to resize",
        ha="center",
        va="bottom",
        fontsize=5.5,
        color="#9e9e9e",
        fontfamily="DejaVu Sans",
        zorder=10,
    )

    return fig


def main():
    fig = build_figure()
    pdf_path = OUT_DIR / "cube_template_a4.pdf"
    png_path = OUT_DIR / "cube_template_a4.png"

    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, dpi=300)
        d = pdf.infodict()
        d["Title"] = f"ArUco cube {CUBE_SIDE_MM:.0f} mm"
        d["Author"] = "robot_learning_labs / final_project"

    fig.savefig(png_path, dpi=150, facecolor="white")
    plt.close(fig)

    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")
    print(
        f"A4 ArUco cube {CUBE_SIDE_MM:.0f} mm · "
        f"IDs {sorted(FACE_IDS.values())} · DICT_4X4_50"
    )


if __name__ == "__main__":
    main()
