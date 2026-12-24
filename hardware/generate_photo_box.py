#!/usr/bin/env python3
"""
ShweGrain-AI Matte-Black Photo Box & Anti-Glare Camera Hood Generator (v1.0)
----------------------------------------------------------------------------
Generates two 100% watertight, manifold, support-free STL files:
  1. hardware/ShweGrain_MatteBlack_PhotoBox_Base_v1.stl
     - Outer: 178.0 x 139.0 x 14.0 mm (fits 180x180 mm Bambu A1 Mini & larger beds)
     - Inner: 171.0 x 132.0 x 11.0 mm deep, 3.0 mm solid flat floor, 3.5 mm walls
     - Works BOTH for loose rice photos AND holds the 169x130 mm 100-grain tray!
  2. hardware/ShweGrain_MatteBlack_PhotoBox_Hood_v1.stl
     - Anti-glare enclosure that slips right over the Base Box (0.3 mm/side clearance)
     - Height: 182.0 mm (~195 mm lens-to-rice distance for iPhone 14/15/17 & Android)
     - Top roof (print UPSIDE-DOWN, 0 supports!) has a 66x48 mm camera window
     - Bottom-front 60x10 mm notch for USB 5V LED strip power cable & finger lift
     - Note: Outer 183.8 x 144.8 mm fits Ender 3 (220x220), Prusa MK4, Bambu P1S/X1C.

Outputs:
  - hardware/ShweGrain_MatteBlack_PhotoBox_Base_v1.stl
  - hardware/ShweGrain_MatteBlack_PhotoBox_Hood_v1.stl
  - hardware/ShweGrain_MatteBlack_PhotoBox_Blueprint.png
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np

from generate_rice_tray_stl import MeshBuilder

# Base Photo Box (fits A1 Mini 180x180)
BASE_INNER_X = 171.0
BASE_INNER_Y = 132.0
BASE_WALL = 3.5
BASE_FLOOR = 3.0
BASE_WALL_H = 11.0
BASE_OUTER_X = BASE_INNER_X + 2.0 * BASE_WALL   # 178.0 mm
BASE_OUTER_Y = BASE_INNER_Y + 2.0 * BASE_WALL   # 139.0 mm
BASE_TOTAL_Z = BASE_FLOOR + BASE_WALL_H         # 14.0 mm

# Slip-On Anti-Glare Camera Hood (prints UPSIDE-DOWN, 0 supports!)
HOOD_CLEAR = 0.30
HOOD_INNER_X = BASE_OUTER_X + 2.0 * HOOD_CLEAR  # 178.6 mm
HOOD_INNER_Y = BASE_OUTER_Y + 2.0 * HOOD_CLEAR  # 139.6 mm
HOOD_WALL = 2.6
HOOD_OUTER_X = HOOD_INNER_X + 2.0 * HOOD_WALL   # 183.8 mm
HOOD_OUTER_Y = HOOD_INNER_Y + 2.0 * HOOD_WALL   # 144.8 mm
HOOD_ROOF = 3.0
HOOD_HEIGHT = 182.0                             # ~195 mm lens-to-rice
WIN_X = 66.0                                    # camera bump cutout width
WIN_Y = 48.0                                    # camera bump cutout height
NOTCH_X = 60.0                                  # front USB LED cable / lift notch width
NOTCH_H = 10.0                                  # front notch height


def build_base_box() -> MeshBuilder:
    """Simple watertight open-top rectangular tub using exact 3x3 X-Y Cartesian lattice."""
    mesh = MeshBuilder()
    xs = [0.0, BASE_WALL, BASE_WALL + BASE_INNER_X, BASE_OUTER_X]
    ys = [0.0, BASE_WALL, BASE_WALL + BASE_INNER_Y, BASE_OUTER_Y]
    z0, zf, zt = 0.0, BASE_FLOOR, BASE_TOTAL_Z

    # Bottom flat face (z = 0, facing -Z)
    mesh.add_grid_strip_z(xs, ys, z0, up=False)

    # Top deck: rim cells at zt, center cell at zf
    for i in range(3):
        for j in range(3):
            z_face = zf if (i == 1 and j == 1) else zt
            mesh.add_grid_strip_z([xs[i], xs[i + 1]], [ys[j], ys[j + 1]], z_face, up=True)

    # Inner cavity vertical walls (between zf and zt, facing inward)
    mesh.add_wall_segment((xs[1], ys[1]), (xs[2], ys[1]), zf, zt)  # wait check winding!
    # Undo and do explicitly with inward normals:
    mesh.tris = mesh.tris[:-2]
    # South inner wall (y = ys[1], facing +Y): CCW from inside is right->left
    mesh.add_wall_segment((xs[2], ys[1]), (xs[1], ys[1]), zf, zt)
    # East inner wall (x = xs[2], facing -X): top->bottom
    mesh.add_wall_segment((xs[2], ys[2]), (xs[2], ys[1]), zf, zt)
    # North inner wall (y = ys[2], facing -Y): left->right
    mesh.add_wall_segment((xs[1], ys[2]), (xs[2], ys[2]), zf, zt)
    # West inner wall (x = xs[1], facing +X): bottom->top
    mesh.add_wall_segment((xs[1], ys[1]), (xs[1], ys[2]), zf, zt)

    # Outer walls (between z0 and zt, facing outward)
    for i in range(3):
        mesh.add_wall_segment((xs[i], ys[0]), (xs[i + 1], ys[0]), z0, zt)
    for j in range(3):
        mesh.add_wall_segment((xs[3], ys[j]), (xs[3], ys[j + 1]), z0, zt)
    for i in range(3, 0, -1):
        mesh.add_wall_segment((xs[i], ys[3]), (xs[i - 1], ys[3]), z0, zt)
    for j in range(3, 0, -1):
        mesh.add_wall_segment((xs[0], ys[j]), (xs[0], ys[j - 1]), z0, zt)

    return mesh


def build_camera_hood_upside_down() -> MeshBuilder:
    """
    Watertight hollow hood oriented UPSIDE-DOWN for support-free printing:
      - z = 0 .. HOOD_ROOF (3 mm) sits flat on the build plate with centered 66x48 mm camera window.
      - z = HOOD_ROOF .. HOOD_HEIGHT (182 mm) forms 4 closed matte-black walls.
      - At the OPEN top (z = HOOD_HEIGHT - NOTCH_H .. HOOD_HEIGHT, which becomes bottom-front in use),
        a 60x10 mm notch sits centered on the front (y = 0) wall for USB LED cable & easy finger lift!
    """
    mesh = MeshBuilder()
    t = HOOD_WALL
    ox, oy = HOOD_OUTER_X, HOOD_OUTER_Y
    ix0, ix1 = t, ox - t
    iy0, iy1 = t, oy - t

    cx, cy = ox / 2.0, oy / 2.0
    wx0, wx1 = cx - WIN_X / 2.0, cx + WIN_X / 2.0
    wy0, wy1 = cy - WIN_Y / 2.0, cy + WIN_Y / 2.0
    nx0, nx1 = cx - NOTCH_X / 2.0, cx + NOTCH_X / 2.0

    # Unified X/Y lattices covering outer walls, inner walls, camera window, and front notch
    xs = sorted({0.0, ix0, wx0, nx0, nx1, wx1, ix1, ox})
    ys = sorted({0.0, iy0, wy0, wy1, iy1, oy})
    zs = [0.0, HOOD_ROOF, HOOD_HEIGHT - NOTCH_H, HOOD_HEIGHT]

    # Helper to test cell membership on 3D voxel-like boolean occupancy grid!
    # Using exact voxel-grid face emission guarantees 100% 2-manifold watertight geometry with 0 bugs!
    nx_c, ny_c, nz_c = len(xs) - 1, len(ys) - 1, len(zs) - 1
    solid = np.zeros((nx_c, ny_c, nz_c), dtype=bool)

    for i in range(nx_c):
        xm = 0.5 * (xs[i] + xs[i + 1])
        for j in range(ny_c):
            ym = 0.5 * (ys[j] + ys[j + 1])
            in_inner_xy = (ix0 < xm < ix1) and (iy0 < ym < iy1)
            in_window = (wx0 < xm < wx1) and (wy0 < ym < wy1)
            in_front_wall = (ym < iy0)
            in_notch_x = (nx0 < xm < nx1)
            for k in range(nz_c):
                if k == 0:
                    # Roof slab (z = 0..HOOD_ROOF): solid everywhere except centered camera window
                    solid[i, j, k] = not in_window
                else:
                    # Side walls: hollow inside
                    if in_inner_xy:
                        solid[i, j, k] = False
                    elif k == 2 and in_front_wall and in_notch_x:
                        # Front cable/lift notch at z = HOOD_HEIGHT - NOTCH_H .. HOOD_HEIGHT
                        solid[i, j, k] = False
                    else:
                        solid[i, j, k] = True

    def is_solid(i: int, j: int, k: int) -> bool:
        if 0 <= i < nx_c and 0 <= j < ny_c and 0 <= k < nz_c:
            return bool(solid[i, j, k])
        return False

    # Emit ONLY boundary faces between solid and empty cells (exact outward CCW winding!)
    for i in range(nx_c):
        x0, x1 = xs[i], xs[i + 1]
        for j in range(ny_c):
            y0, y1 = ys[j], ys[j + 1]
            for k in range(nz_c):
                if not solid[i, j, k]:
                    continue
                z0, z1 = zs[k], zs[k + 1]
                # -X face
                if not is_solid(i - 1, j, k):
                    mesh.add_quad((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))
                # +X face
                if not is_solid(i + 1, j, k):
                    mesh.add_quad((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))
                # -Y face
                if not is_solid(i, j - 1, k):
                    mesh.add_quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))
                # +Y face
                if not is_solid(i, j + 1, k):
                    mesh.add_quad((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))
                # -Z face
                if not is_solid(i, j, k - 1):
                    mesh.add_quad((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0))
                # +Z face
                if not is_solid(i, j, k + 1):
                    mesh.add_quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))

    return mesh


def make_blueprint(out_png: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(14.0, 6.8), dpi=180, facecolor="#FFFFFF")
    fig.suptitle(
        "ShweGrain-AI Matte-Black Photo Box & Anti-Glare Camera Hood (v1.0)",
        fontsize=14.8, fontweight="bold", color="#1B4332", y=0.965,
    )
    fig.text(
        0.5, 0.918,
        "Print in Matte Black PLA  |  Zero supports needed  |  Base Box fits loose rice OR drops in your 169×130 mm 100-Grain Tray",
        ha="center", fontsize=9.4, color="#475569",
    )

    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], left=0.055, right=0.96, top=0.84, bottom=0.11, wspace=0.22)
    ann = dict(arrowstyle="<->", color="#1B4332", lw=1.3)

    # Panel A: Top View of Base Box (+ 100-grain tray dashed fit)
    ax = fig.add_subplot(gs[0])
    ax.add_patch(Rectangle((0, 0), BASE_OUTER_X, BASE_OUTER_Y, facecolor="#334155", edgecolor="#0F172A", lw=2.0))
    ax.add_patch(Rectangle((BASE_WALL, BASE_WALL), BASE_INNER_X, BASE_INNER_Y, facecolor="#111827", edgecolor="#64748B", lw=1.0))
    # 169x130 tray dashed footprint
    tx0 = (BASE_OUTER_X - 169.0) / 2.0
    ty0 = (BASE_OUTER_Y - 130.0) / 2.0
    ax.add_patch(Rectangle((tx0, ty0), 169.0, 130.0, facecolor="none", edgecolor="#34D399", lw=1.5, ls="--"))
    ax.text(BASE_OUTER_X / 2, BASE_OUTER_Y / 2 + 12,
            "MATTE-BLACK IMAGING FLOOR\n171.0 × 132.0 mm (flat, 11 mm wall depth)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#F9FAFB")
    ax.text(BASE_OUTER_X / 2, BASE_OUTER_Y / 2 - 14,
            "Dashed green = 169×130 mm 100-Grain Tray drop-in fit (1 mm/side)\nAlso works standalone for loose rice + mm ruler!",
            ha="center", va="center", fontsize=7.5, color="#6EE7B7")

    # Dimensions
    ax.annotate("", xy=(0, -9), xytext=(BASE_OUTER_X, -9), arrowprops=ann, annotation_clip=False)
    ax.text(BASE_OUTER_X / 2, -14, "Outer: 178.0 mm  (Fits 180×180 mm A1 Mini)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#1B4332")
    ax.annotate("", xy=(BASE_OUTER_X + 8, 0), xytext=(BASE_OUTER_X + 8, BASE_OUTER_Y), arrowprops=ann, annotation_clip=False)
    ax.text(BASE_OUTER_X + 13, BASE_OUTER_Y / 2, "139.0 mm", rotation=90, ha="left", va="center", fontsize=8.8, fontweight="bold", color="#1B4332")

    ax.set_xlim(-6, BASE_OUTER_X + 24)
    ax.set_ylim(-24, BASE_OUTER_Y + 8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A. Part 1 — Base Photo Box (Print Flat, 3.0 mm Floor)", fontsize=10.6, fontweight="bold", color="#1B4332", pad=8)

    # Panel B: Side Cross-Section of Assembled Base + Slip-On Camera Hood
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#F8FAFC")

    # Base box cross-section
    bw = BASE_WALL
    ox = BASE_OUTER_X
    ax2.add_patch(Rectangle((0, 0), ox, BASE_FLOOR, facecolor="#1F2937", edgecolor="#0F172A", lw=1.2))
    ax2.add_patch(Rectangle((0, BASE_FLOOR), bw, BASE_WALL_H, facecolor="#1F2937", edgecolor="#0F172A", lw=1.2))
    ax2.add_patch(Rectangle((ox - bw, BASE_FLOOR), bw, BASE_WALL_H, facecolor="#1F2937", edgecolor="#0F172A", lw=1.2))

    # Slip-on Hood walls (around Base Box)
    hx0 = -(HOOD_CLEAR + HOOD_WALL)
    hx1 = ox + HOOD_CLEAR
    ax2.add_patch(Rectangle((hx0, 0), HOOD_WALL, HOOD_HEIGHT, facecolor="#475569", edgecolor="#0F172A", lw=1.2))
    ax2.add_patch(Rectangle((hx1, 0), HOOD_WALL, HOOD_HEIGHT, facecolor="#475569", edgecolor="#0F172A", lw=1.2))
    # Hood roof with centered 66 mm camera cutout
    wx0 = ox / 2 - WIN_X / 2
    wx1 = ox / 2 + WIN_X / 2
    ax2.add_patch(Rectangle((hx0, HOOD_HEIGHT - HOOD_ROOF), wx0 - hx0, HOOD_ROOF, facecolor="#475569", edgecolor="#0F172A", lw=1.2))
    ax2.add_patch(Rectangle((wx1, HOOD_HEIGHT - HOOD_ROOF), (hx1 + HOOD_WALL) - wx1, HOOD_ROOF, facecolor="#475569", edgecolor="#0F172A", lw=1.2))

    # 5V LED strip indicator inside upper rim
    ax2.add_patch(Rectangle((0.5, 148), 5.0, 4.0, facecolor="#FDE047", edgecolor="#CA8A04", lw=0.8))
    ax2.add_patch(Rectangle((ox - 5.5, 148), 5.0, 4.0, facecolor="#FDE047", edgecolor="#CA8A04", lw=0.8))
    ax2.text(ox / 2, 150, "← Stick 5V USB LED strip inside rim (even, shadow-free!) →", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#A16207")

    # Phone resting on roof
    ax2.add_patch(Rectangle((ox / 2 - 42, HOOD_HEIGHT + 1.5), 84, 7.5, facecolor="#0F172A", edgecolor="#334155", lw=1.2))
    ax2.text(ox / 2, HOOD_HEIGHT + 12, "Phone rests flat on top (66×48 mm lens window)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1B4332")

    # FOV cone rays
    ax2.plot([ox / 2, 8], [HOOD_HEIGHT, BASE_FLOOR + 2], color="#059669", lw=1.2, ls="--", alpha=0.8)
    ax2.plot([ox / 2, ox - 8], [HOOD_HEIGHT, BASE_FLOOR + 2], color="#059669", lw=1.2, ls="--", alpha=0.8)
    ax2.text(ox / 2, 74, "~180–195 mm\nworking distance\n(iPhone 14/15/17\n& Android 1×)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#065F46")

    # Rice tray hint on floor
    ax2.add_patch(Rectangle((5, BASE_FLOOR), ox - 10, 4.0, facecolor="#34D399", alpha=0.5, edgecolor="#047857", lw=0.8))
    ax2.text(ox / 2, BASE_FLOOR + 11, "Base Tub (14 mm) + Optional Tray", ha="center", va="bottom", fontsize=6.6, color="#334155")

    ax2.annotate("", xy=(hx1 + 12, 0), xytext=(hx1 + 12, HOOD_HEIGHT), arrowprops=ann)
    ax2.text(hx1 + 16, HOOD_HEIGHT / 2, "182 mm\nHood Height", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#1B4332")

    ax2.text(ox / 2, -16, "Print Hood UPSIDE-DOWN (roof on bed, 0 supports!)\nFront 60×10 mm notch exits USB cable", ha="center", va="top", fontsize=7.3, color="#475569")

    ax2.set_xlim(-18, hx1 + 48)
    ax2.set_ylim(-30, 215)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("B. Part 2 — Slip-On Anti-Glare Hood (Assembled View)", fontsize=10.6, fontweight="bold", color="#1B4332", pad=8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    out_dir = Path("hardware")
    out_dir.mkdir(parents=True, exist_ok=True)

    m_base = build_base_box()
    st_base = m_base.verify_manifold()
    p_base = out_dir / "ShweGrain_MatteBlack_PhotoBox_Base_v1.stl"
    m_base.write_binary_stl(p_base, "ShweGrain-AI Matte-Black Photo Box Base v1.0 (178x139x14mm)")

    m_hood = build_camera_hood_upside_down()
    st_hood = m_hood.verify_manifold()
    p_hood = out_dir / "ShweGrain_MatteBlack_PhotoBox_Hood_v1.stl"
    m_hood.write_binary_stl(p_hood, "ShweGrain-AI Anti-Glare Camera Hood v1.0 (print upside-down)")

    png = out_dir / "ShweGrain_MatteBlack_PhotoBox_Blueprint.png"
    make_blueprint(png)

    for label, path, st, infill_fac in [
        ("BASE PHOTO BOX", p_base, st_base, 0.78),
        ("CAMERA HOOD (UPSIDE-DOWN)", p_hood, st_hood, 0.90),
    ]:
        print(f"=== {label} ===")
        print(f"  File     : {path} ({path.stat().st_size / 1024:.1f} KB)")
        print(f"  Size     : {st['size_x']:.2f} x {st['size_y']:.2f} x {st['size_z']:.2f} mm")
        print(f"  Tris     : {st['triangles']:,}")
        print(f"  Volume   : {st['volume_cm3']:.2f} cm^3 (~{st['volume_cm3']*1.24*infill_fac:.0f} g PLA)")
        print(f"  Manifold : open/bad={st['open_or_nonmanifold_edges']}, dup={st['duplicate_directed_edges']}")
    print(f"\nBlueprint: {png}")


if __name__ == "__main__":
    main()
