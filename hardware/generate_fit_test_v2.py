#!/usr/bin/env python3
"""
ShweGrain-AI Fit-Test Matrix Coupon v2.0 (3x3 Vertical-Wall Retention Test)
---------------------------------------------------------------------------
Fixes BOTH real-world issues found on v1.0 printed coupon:
  1. Double-grain side-by-side in (1,1)/(1,2):
     v1.0 had a 3.9 mm flared bowl -> 2 narrow grains (1.8 mm ea) wedged inside.
     v2.0 uses NEAR-VERTICAL walls (0.10 mm total draft) and tests tight widths:
       Col 1: W = 2.95 mm  |  Col 2: W = 3.15 mm  |  Col 3: W = 3.35 mm
     (Row 3 Shwebo-short tests 3.15 / 3.35 / 3.55 mm.)
  2. Grains popping out when scraped + 2x Shwebo end-to-end in (1,3):
     v1.0 was too shallow (1.60 mm) with a 14 deg ramp wall that ejected grains,
     and 9.6 mm top length allowed 2x Shwebo to wedge diagonally.
     v2.0 uses deeper vertical pockets:
       Row 1 (top)   : L = 8.60 mm, D = 2.10 mm  (Universal depth test A)
       Row 2 (middle): L = 8.60 mm, D = 2.30 mm  (Universal deeper lock test B)
       Row 3 (bottom): L = 6.70 mm, D = 2.30 mm  (Dedicated Shwebo / Short / Manaw Thukha)

Orientation marker:
  A small 3.0 x 1.2 mm recessed notch sits at the TOP-LEFT corner so you always
  know Row 1 Col 1 matches the legend map PNG.

Outputs:
  - hardware/ShweGrain_FitTest_v2_Matrix.stl
  - hardware/ShweGrain_FitTest_v2_Legend.png
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np

from generate_rice_tray_stl import (
    MeshBuilder,
    rect_ccw_ring,
    stadium_point_on_ray,
)

# Matrix ordered visually top-to-bottom (Row 1 = top = high Y in CAD)
# Each entry: (length_mm, width_mm, depth_mm, label)
CELL_MATRIX = [
    # Row 1 (top): L=8.6, D=2.10 mm
    [(8.60, 2.95, 2.10, "1,1\nLong"), (8.60, 3.15, 2.10, "1,2\nUniv-T"), (8.60, 3.35, 2.10, "1,3\nUniv-L")],
    # Row 2 (mid): L=8.6, D=2.30 mm (deeper lock-in against scraper)
    [(8.60, 2.95, 2.30, "2,1\nLong+"), (8.60, 3.15, 2.30, "2,2\nUniv-T+"), (8.60, 3.35, 2.30, "2,3\nUniv-L+")],
    # Row 3 (bot): L=6.7, D=2.30 mm (dedicated Shwebo / Manaw Thukha / Short)
    [(6.70, 3.15, 2.30, "3,1\nShort-T"), (6.70, 3.35, 2.30, "3,2\nShort-M"), (6.70, 3.55, 2.30, "3,3\nShort-W")],
]

PITCH_X = 14.4
PITCH_Y = 11.4
PAD_X = 6.0
PAD_Y = 6.0
BASE_FLOOR = 2.0      # mm solid floor beneath the deepest 2.30 mm pocket
Z_TOP = BASE_FLOOR + 2.30  # 4.30 mm total height
EDGE_SUBDIV = 12
DRAFT_PER_SIDE = 0.05  # tiny 0.05 mm print draft (~88.7 deg vertical — zero ramp!)


def add_custom_pocket_cell(
    mesh: MeshBuilder,
    x0: float, x1: float, y0: float, y1: float,
    z_top: float, length_mm: float, width_mm: float, depth_mm: float,
    n: int,
) -> None:
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    z_bot = z_top - depth_mm
    l_top = length_mm + 2.0 * DRAFT_PER_SIDE
    w_top = width_mm + 2.0 * DRAFT_PER_SIDE
    l_bot = length_mm
    w_bot = width_mm

    outer = rect_ccw_ring(x0, x1, y0, y1, n)
    top_ring = []
    bot_ring = []
    for px, py in outer:
        dx, dy = px - cx, py - cy
        tx, ty = stadium_point_on_ray(dx, dy, l_top, w_top)
        bx, by = stadium_point_on_ray(dx, dy, l_bot, w_bot)
        top_ring.append((cx + tx, cy + ty, z_top))
        bot_ring.append((cx + bx, cy + by, z_bot))

    m = len(outer)
    center_bot = (cx, cy, z_bot)
    for k in range(m):
        kn = (k + 1) % m
        o0 = (outer[k][0], outer[k][1], z_top)
        o1 = (outer[kn][0], outer[kn][1], z_top)
        t0, t1 = top_ring[k], top_ring[kn]
        b0, b1 = bot_ring[k], bot_ring[kn]
        mesh.add_quad(o0, o1, t1, t0)
        mesh.add_quad(t0, t1, b1, b0)
        mesh.add_tri(center_bot, b0, b1)


def build_matrix_coupon() -> MeshBuilder:
    mesh = MeshBuilder()
    cols = 3
    rows = 3

    x_bands = [("flat", 0.0, PAD_X, 1)]
    cx = PAD_X
    for _ in range(cols):
        x_bands.append(("cell", cx, cx + PITCH_X, EDGE_SUBDIV))
        cx += PITCH_X
    x_bands.append(("flat", cx, cx + PAD_X, 1))
    total_w = cx + PAD_X

    y_bands = [("flat", 0.0, PAD_Y, 1)]
    cy = PAD_Y
    for _ in range(rows):
        y_bands.append(("cell", cy, cy + PITCH_Y, EDGE_SUBDIV))
        cy += PITCH_Y
    y_bands.append(("flat", cy, cy + PAD_Y, 1))
    total_h = cy + PAD_Y

    def bcoords(b):
        _, a, b_end, divs = b
        return [a + (b_end - a) * k / divs for k in range(divs + 1)]

    all_xs: List[float] = []
    for idx, xb in enumerate(x_bands):
        cs = bcoords(xb)
        all_xs.extend(cs if idx == 0 else cs[1:])
    all_ys: List[float] = []
    for idx, yb in enumerate(y_bands):
        cs = bcoords(yb)
        all_ys.extend(cs if idx == 0 else cs[1:])

    # Top deck
    for xi, (xt, x0, x1, nx) in enumerate(x_bands):
        xs = bcoords((xt, x0, x1, nx))
        for yi, (yt, y0, y1, ny) in enumerate(y_bands):
            ys = bcoords((yt, y0, y1, ny))
            if xt == "cell" and yt == "cell":
                # CAD y_idx 1=bottom(Row 3), 2=mid(Row 2), 3=top(Row 1)
                mat_r = rows - yi
                mat_c = xi - 1
                L, W, D, _ = CELL_MATRIX[mat_r][mat_c]
                add_custom_pocket_cell(mesh, x0, x1, y0, y1, Z_TOP, L, W, D, EDGE_SUBDIV)
            elif xi == 0 and yi == len(y_bands) - 1:
                # Top-left corner orientation recess (3.0 x 3.0 x 0.8 mm dot)
                mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                hs = 1.4
                z_d = Z_TOP - 0.8
                ix0, ix1, iy0, iy1 = mx - hs, mx + hs, my - hs, my + hs
                outer = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                inner = [(ix0, iy0), (ix1, iy0), (ix1, iy1), (ix0, iy1)]
                for k in range(4):
                    kn = (k + 1) % 4
                    o0, o1 = (*outer[k], Z_TOP), (*outer[kn], Z_TOP)
                    i0, i1 = (*inner[k], Z_TOP), (*inner[kn], Z_TOP)
                    b0, b1 = (*inner[k], z_d), (*inner[kn], z_d)
                    mesh.add_quad(o0, o1, i1, i0)
                    mesh.add_quad(i0, i1, b1, b0)
                    mesh.add_tri((mx, my, z_d), b0, b1)
            else:
                mesh.add_grid_strip_z(xs, ys, Z_TOP, up=True)

    # Bottom deck
    mesh.add_grid_strip_z(all_xs, all_ys, 0.0, up=False)

    # Outer walls (exact vertex match)
    for i in range(len(all_xs) - 1):
        mesh.add_wall_segment((all_xs[i], 0.0), (all_xs[i + 1], 0.0), 0.0, Z_TOP)
    for j in range(len(all_ys) - 1):
        mesh.add_wall_segment((total_w, all_ys[j]), (total_w, all_ys[j + 1]), 0.0, Z_TOP)
    for i in range(len(all_xs) - 1, 0, -1):
        mesh.add_wall_segment((all_xs[i], total_h), (all_xs[i - 1], total_h), 0.0, Z_TOP)
    for j in range(len(all_ys) - 1, 0, -1):
        mesh.add_wall_segment((0.0, all_ys[j]), (0.0, all_ys[j - 1]), 0.0, Z_TOP)

    return mesh


def make_legend_png(out_png: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    fig = plt.figure(figsize=(12.2, 6.2), dpi=180, facecolor="#FFFFFF")
    fig.suptitle(
        "ShweGrain-AI Fit-Test Matrix Coupon v2.0 — Vertical-Wall Retention Test",
        fontsize=14.0, fontweight="bold", color="#1B4332", y=0.965,
    )
    fig.text(
        0.5, 0.915,
        "Fixes v1.0 issues: eliminates 14° ejection ramp & 3.9 mm double-grain lip  |  Square dot marks TOP-LEFT corner (1,1)",
        ha="center", fontsize=9.2, color="#475569",
    )

    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], left=0.045, right=0.965, top=0.84, bottom=0.09, wspace=0.18)

    # Panel A: Top-down matrix map
    ax = fig.add_subplot(gs[0])
    total_w = 2 * PAD_X + 3 * PITCH_X
    total_h = 2 * PAD_Y + 3 * PITCH_Y
    ax.add_patch(Rectangle((0, 0), total_w, total_h, facecolor="#1F2937", edgecolor="#0F172A", lw=2.0))

    # Orientation dot top-left
    mx, my = PAD_X / 2, total_h - PAD_Y / 2
    ax.add_patch(Rectangle((mx - 1.4, my - 1.4), 2.8, 2.8, facecolor="#F59E0B", edgecolor="#FFFFFF", lw=1.0))
    ax.text(mx + 3.2, my, "TOP-LEFT DOT", ha="left", va="center", fontsize=6.5, fontweight="bold", color="#FCD34D")

    def draw_cap(cx, cy, L, W, fc, ec):
        r = W / 2.0
        st = L - W
        th = np.linspace(-math.pi / 2, math.pi / 2, 20)
        xs = np.concatenate([cx + st / 2 + r * np.cos(th), cx - st / 2 - r * np.cos(th)])
        ys = np.concatenate([cy + r * np.sin(th), cy - r * np.sin(th)])
        ax.add_patch(Polygon(np.column_stack([xs, ys]), closed=True, facecolor=fc, edgecolor=ec, lw=1.2))

    row_colors = ["#38BDF8", "#34D399", "#FBBF24"]
    for mr in range(3):
        for mc in range(3):
            L, W, D, lbl = CELL_MATRIX[mr][mc]
            cx = PAD_X + (mc + 0.5) * PITCH_X
            cy = PAD_Y + (2 - mr + 0.5) * PITCH_Y
            draw_cap(cx, cy, L, W, "#111827", row_colors[mr])
            ax.text(cx, cy + W / 2 + 1.1, f"({mr+1},{mc+1})  {L:.2f}×{W:.2f}×{D:.2f}",
                    ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=row_colors[mr])

    ax.text(total_w / 2, -2.5, f"Total Size: {total_w:.1f} × {total_h:.1f} × {Z_TOP:.1f} mm  (~9 g PLA, ~15 min print)",
            ha="center", va="top", fontsize=8.5, fontweight="bold", color="#1B4332")
    ax.set_xlim(-2, total_w + 2)
    ax.set_ylim(-5, total_h + 2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A. Pocket Map (All Walls Vertical ~88.7° — No Ramp!)", fontsize=10.3, fontweight="bold", color="#1B4332", pad=8)

    # Panel B: v1.0 vs v2.0 Cross-Section Comparison
    ax_cs = fig.add_subplot(gs[1])
    ax_cs.set_facecolor("#F8FAFC")

    # v1.0 outline (dashed red)
    v1_x = np.array([-3.8, -1.95, -1.55, 1.55, 1.95, 3.8])
    v1_z = np.array([4.0, 4.0, 2.4, 2.4, 4.0, 4.0])
    ax_cs.plot(v1_x, v1_z, color="#DC2626", lw=2.0, ls="--", label="v1.0 (1.6 mm deep, 3.9 mm flared lip)")

    # v2.0 cell (2,2) solid profile: 3.15 bot -> 3.25 top, D = 2.30 mm, Z_TOP = 4.30 mm
    v2_x = np.array([-3.8, -1.625, -1.575, 1.575, 1.625, 3.8, 3.8, -3.8])
    v2_z = np.array([4.3, 4.3, 2.0, 2.0, 4.3, 4.3, 0.0, 0.0])
    ax_cs.add_patch(Polygon(np.column_stack([v2_x, v2_z]), closed=True, facecolor="#334155", edgecolor="#0F172A", lw=1.5,
                            label="v2.0 (2,2): 2.3 mm deep, vertical walls"))

    # Seated Shwebo grain (2.77 wide x 1.95 thick) resting at z=2.0 -> top at z=3.95 (BELOW scraper plane 4.30!)
    from matplotlib.patches import Ellipse
    ax_cs.add_patch(Ellipse((0, 2.0 + 0.975), width=2.77, height=1.95, facecolor="#FAF8F1", edgecolor="#B45309", lw=1.6, zorder=4))
    ax_cs.text(0, 2.97, "Shwebo\n(sits below\nscraper!)", ha="center", va="center", fontsize=6.4, color="#78350F", fontweight="bold", zorder=5)

    # Scraper line
    ax_cs.axhline(4.3, color="#059669", lw=1.3, ls="-", zorder=3)
    ax_cs.text(3.65, 4.43, "Scraper glides cleanly over top (z = 4.30)", ha="right", va="bottom", fontsize=6.9, color="#059669", fontweight="bold")
    ax_cs.text(0, 1.10, "Blocks 2× Jasmine (3.24+ mm)\n& prevents pop-out when scraped", ha="center", va="center", fontsize=7.3, color="#FDE68A", fontweight="bold")

    ax_cs.set_xlim(-3.8, 3.8)
    ax_cs.set_ylim(-0.2, 5.25)
    ax_cs.set_xlabel("Transverse Cross-Section (mm)", fontsize=8.5, color="#334155")
    ax_cs.set_ylabel("Height Z (mm)", fontsize=8.5, color="#334155")
    ax_cs.set_title("B. Why v2.0 Keeps 1 Grain Locked In", fontsize=10.3, fontweight="bold", color="#1B4332", pad=8)
    ax_cs.legend(loc="lower center", fontsize=6.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax_cs.grid(True, alpha=0.25, color="#94A3B8")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    out_dir = Path("hardware")
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh = build_matrix_coupon()
    st = mesh.verify_manifold()
    stl_path = out_dir / "ShweGrain_FitTest_v2_Matrix.stl"
    mesh.write_binary_stl(stl_path, "ShweGrain-AI Fit-Test Matrix v2.0 (vertical walls)")
    png_path = out_dir / "ShweGrain_FitTest_v2_Legend.png"
    make_legend_png(png_path)

    print("=== FIT-TEST MATRIX v2.0 ===")
    print(f"  File     : {stl_path} ({stl_path.stat().st_size / 1024:.1f} KB)")
    print(f"  Size     : {st['size_x']:.2f} x {st['size_y']:.2f} x {st['size_z']:.2f} mm")
    print(f"  Tris     : {st['triangles']:,}")
    print(f"  Volume   : {st['volume_cm3']:.2f} cm^3 (~{st['volume_cm3']*1.24*0.75:.1f} g PLA)")
    print(f"  Manifold : open/bad={st['open_or_nonmanifold_edges']}, dup={st['duplicate_directed_edges']}")
    print(f"  Legend   : {png_path}")


if __name__ == "__main__":
    main()
