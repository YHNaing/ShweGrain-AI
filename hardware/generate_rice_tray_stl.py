#!/usr/bin/env python3
"""
ShweGrain-AI Parametric 3D-Printable Rice Singulation Tray Generator
--------------------------------------------------------------------
Generates 100% watertight, manifold binary STL files for FDM 3D printing
(tested for Bambu A1 Mini 180x180, Ender 3 220x220, Prusa MK4, Bambu P1S/X1C).

Pocket geometry is derived from 16,145 measured Myanmar rice grains across all
7 ShweGrain-AI varieties (Shwebo Pawsan, Jasmine Fragrant, Magyamtaw,
Manaw Thukha, Yat-90, Glutinous Sticky, Wungyi) plus broken kernels:
  - Longest whole p99 : 8.48 mm (Wungyi)       -> Top L = 9.60 mm, Bot L = 8.80 mm
  - Widest whole p99  : 3.22 mm (Shwebo)       -> Top W = 3.90 mm, Bot W = 3.10 mm
  - Narrowest p5      : 1.62 mm (Jasmine)      -> Tapered 3.10 mm floor blocks pairs
  - Typical thickness : 1.5 - 2.1 mm           -> Depth = 1.60 mm (single-layer sweep,
                                                  minimal wall shadow for overhead CV)

Outputs:
  1. hardware/ShweGrain_100Grain_Tray_v1.stl  (10x10 = 100 pockets, 172 x 132 x 4.0 mm)
  2. hardware/ShweGrain_FitTest_9Grain_v1.stl (3x3 = 9 pockets test coupon, ~15 min print)
  3. hardware/ShweGrain_Tray_Blueprint.png    (Dimensioned drawing + cross-section + 3D view)
"""

from __future__ import annotations

import math
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

Vec3 = Tuple[float, float, float]
Tri = Tuple[Vec3, Vec3, Vec3]


@dataclass
class TrayConfig:
    cols: int = 10
    rows: int = 10
    pitch_x: float = 14.2       # mm center-to-center along grain length
    pitch_y: float = 10.8       # mm center-to-center along grain width
    slot_l_top: float = 9.6     # mm capsule length at deck surface
    slot_w_top: float = 3.9     # mm capsule width at deck surface
    slot_l_bot: float = 8.8     # mm capsule length at pocket floor
    slot_w_bot: float = 3.1     # mm capsule width at pocket floor
    base_thick: float = 2.4     # mm solid floor beneath pockets
    pocket_depth: float = 1.6   # mm recess depth (deck top = 4.0 mm)
    # Border around the cols x rows cell grid
    pad_left: float = 0.0       # added to cell grid (ruler channel placed outside)
    pad_right: float = 4.0
    pad_bot: float = 11.0
    pad_top: float = 11.0
    # Left ruler channel (open at top & bottom so >14 cm rulers slide right through!)
    include_ruler_channel: bool = True
    ruler_margin_outer: float = 3.0
    ruler_width: float = 16.0
    ruler_depth: float = 1.0    # shallow recessed channel (z = 3.0 mm)
    ruler_gap_to_grid: float = 4.0
    # Mesh resolution per cell edge (must match across neighbors)
    edge_subdiv: int = 12
    # 4 corner fiducial marker recesses (7.5x7.5 mm x 0.4 mm deep) for optional white tape
    include_fiducials: bool = True
    fid_size: float = 7.5
    fid_depth: float = 0.4

    @property
    def z_top(self) -> float:
        return self.base_thick + self.pocket_depth

    @property
    def z_pocket(self) -> float:
        return self.base_thick


def rounded(v: Vec3) -> Vec3:
    return (round(v[0], 5), round(v[1], 5), round(v[2], 5))


class MeshBuilder:
    """Builds outward-facing triangulated meshes and verifies 2-manifoldness."""

    def __init__(self) -> None:
        self.tris: List[Tri] = []

    def add_tri(self, a: Vec3, b: Vec3, c: Vec3) -> None:
        a, b, c = rounded(a), rounded(b), rounded(c)
        if a == b or b == c or c == a:
            return
        self.tris.append((a, b, c))

    def add_quad(self, a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> None:
        """Adds quad (a,b,c,d) with CCW winding looking from outside."""
        self.add_tri(a, b, c)
        self.add_tri(a, c, d)

    def add_grid_strip_z(self, xs: List[float], ys: List[float], z: float, up: bool = True) -> None:
        """Tiles rectangular region defined by sorted x/y coordinates at constant z."""
        for i in range(len(xs) - 1):
            x0, x1 = xs[i], xs[i + 1]
            for j in range(len(ys) - 1):
                y0, y1 = ys[j], ys[j + 1]
                p00, p10, p11, p01 = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
                if up:
                    self.add_quad(p00, p10, p11, p01)
                else:
                    self.add_quad(p00, p01, p11, p10)

    def add_wall_segment(self, p0: Tuple[float, float], p1: Tuple[float, float], z0: float, z1: float) -> None:
        """Vertical wall facing outward to the RIGHT of directed segment p0->p1 (for CCW outer boundary)."""
        a = (p0[0], p0[1], z0)
        b = (p1[0], p1[1], z0)
        c = (p1[0], p1[1], z1)
        d = (p0[0], p0[1], z1)
        self.add_quad(a, b, c, d)

    def verify_manifold(self) -> dict:
        edge_counts = Counter()
        vol = 0.0
        xs, ys, zs = [], [], []
        for a, b, c in self.tris:
            edge_counts[(a, b)] += 1
            edge_counts[(b, c)] += 1
            edge_counts[(c, a)] += 1
            # Signed tetrahedron volume
            ax, ay, az = a
            bx, by, bz = b
            cx, cy, cz = c
            vol += (
                ax * (by * cz - bz * cy)
                + ay * (bz * cx - bx * cz)
                + az * (bx * cy - by * cx)
            ) / 6.0
            for px, py, pz in (a, b, c):
                xs.append(px)
                ys.append(py)
                zs.append(pz)

        bad_edges = 0
        dup_edges = 0
        for (u, v), cnt in edge_counts.items():
            if cnt != 1:
                dup_edges += 1
            if edge_counts.get((v, u), 0) != 1:
                bad_edges += 1

        return {
            "triangles": len(self.tris),
            "volume_cm3": vol / 1000.0,
            "size_x": max(xs) - min(xs),
            "size_y": max(ys) - min(ys),
            "size_z": max(zs) - min(zs),
            "bbox": (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)),
            "open_or_nonmanifold_edges": bad_edges,
            "duplicate_directed_edges": dup_edges,
        }

    def write_binary_stl(self, path: Path, header_text: str = "ShweGrain-AI Rice Singulation Tray") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
        with path.open("wb") as f:
            f.write(header)
            f.write(struct.pack("<I", len(self.tris)))
            for a, b, c in self.tris:
                ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
                nx = uy * vz - uz * vy
                ny = uz * vx - ux * vz
                nz = ux * vy - uy * vx
                nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
                if nlen > 1e-12:
                    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
                else:
                    nx, ny, nz = 0.0, 0.0, 0.0
                f.write(
                    struct.pack(
                        "<12fH",
                        nx, ny, nz,
                        a[0], a[1], a[2],
                        b[0], b[1], b[2],
                        c[0], c[1], c[2],
                        0,
                    )
                )


def stadium_point_on_ray(dx: float, dy: float, length: float, width: float) -> Tuple[float, float]:
    """Exact intersection of ray (dx, dy) from origin with centered horizontal stadium (capsule)."""
    r = width / 2.0
    half_straight = max(0.0, (length - width) / 2.0)
    # Normalize ray direction
    mag = math.hypot(dx, dy)
    ux, uy = dx / mag, dy / mag

    candidates = []
    # 1. Top/bottom flat edges: y = +-r, |x| <= half_straight
    if abs(uy) > 1e-12:
        for sy in (r, -r):
            t = sy / uy
            if t > 0:
                x = t * ux
                if abs(x) <= half_straight + 1e-9:
                    candidates.append(t)
    # 2. Left/right semicircular caps: (x - cx)^2 + y^2 = r^2
    for cx in (half_straight, -half_straight):
        # |t*u - (cx, 0)|^2 = r^2 => t^2 - 2*cx*ux*t + (cx^2 - r^2) = 0
        b = -2.0 * cx * ux
        c = cx * cx - r * r
        disc = b * b - 4.0 * c
        if disc >= 0.0:
            sd = math.sqrt(disc)
            for t in ((-b - sd) / 2.0, (-b + sd) / 2.0):
                if t > 0:
                    px = t * ux
                    if (cx >= 0 and px >= cx - 1e-9) or (cx <= 0 and px <= cx + 1e-9):
                        candidates.append(t)

    t_best = min(candidates)
    return (t_best * ux, t_best * uy)


def rect_ccw_ring(x0: float, x1: float, y0: float, y1: float, n: int) -> List[Tuple[float, float]]:
    """CCW boundary points of rectangle starting at (x0, y0) with n segments per side (4n points)."""
    pts: List[Tuple[float, float]] = []
    # Bottom edge: left -> right
    for k in range(n):
        pts.append((x0 + (x1 - x0) * k / n, y0))
    # Right edge: bottom -> top
    for k in range(n):
        pts.append((x1, y0 + (y1 - y0) * k / n))
    # Top edge: right -> left
    for k in range(n):
        pts.append((x1 - (x1 - x0) * k / n, y1))
    # Left edge: top -> bottom
    for k in range(n):
        pts.append((x0, y1 - (y1 - y0) * k / n))
    return pts


def add_pocket_cell(
    mesh: MeshBuilder,
    x0: float, x1: float, y0: float, y1: float,
    cfg: TrayConfig,
) -> None:
    """Adds one watertight tapered-stadium pocket cell whose outer boundary matches neighbors vertex-for-vertex."""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    outer = rect_ccw_ring(x0, x1, y0, y1, cfg.edge_subdiv)
    top_ring = []
    bot_ring = []
    for px, py in outer:
        dx, dy = px - cx, py - cy
        tx, ty = stadium_point_on_ray(dx, dy, cfg.slot_l_top, cfg.slot_w_top)
        bx, by = stadium_point_on_ray(dx, dy, cfg.slot_l_bot, cfg.slot_w_bot)
        top_ring.append((cx + tx, cy + ty, cfg.z_top))
        bot_ring.append((cx + bx, cy + by, cfg.z_pocket))

    m = len(outer)
    center_bot = (cx, cy, cfg.z_pocket)
    for k in range(m):
        kn = (k + 1) % m
        o0 = (outer[k][0], outer[k][1], cfg.z_top)
        o1 = (outer[kn][0], outer[kn][1], cfg.z_top)
        t0, t1 = top_ring[k], top_ring[kn]
        b0, b1 = bot_ring[k], bot_ring[kn]
        # Flat deck annulus around slot (CCW = normal +Z)
        mesh.add_quad(o0, o1, t1, t0)
        # Tapered inner funnel wall (normal points inward + slightly +Z)
        mesh.add_quad(t0, t1, b1, b0)
        # Flat pocket floor fan (CCW = normal +Z)
        mesh.add_tri(center_bot, b0, b1)


def add_recessed_rect_cell(
    mesh: MeshBuilder,
    x0: float, x1: float, y0: float, y1: float,
    z_top: float, z_rec: float,
    inset_x0: float, inset_x1: float, inset_y0: float, inset_y1: float,
    n_x: int, n_y: int,
) -> None:
    """Generic rectangular cell with an optional recessed inner pocket (exact edge match)."""
    ix0, ix1 = inset_x0, inset_x1
    iy0, iy1 = inset_y0, inset_y1
    # Single loop around recess matching exact outer perimeter vertex counts
    outer: List[Tuple[float, float]] = []
    for k in range(n_x):
        outer.append((x0 + (x1 - x0) * k / n_x, y0))
    for k in range(n_y):
        outer.append((x1, y0 + (y1 - y0) * k / n_y))
    for k in range(n_x):
        outer.append((x1 - (x1 - x0) * k / n_x, y1))
    for k in range(n_y):
        outer.append((x0, y1 - (y1 - y0) * k / n_y))

    inner: List[Tuple[float, float]] = []
    for k in range(n_x):
        inner.append((ix0 + (ix1 - ix0) * k / n_x, iy0))
    for k in range(n_y):
        inner.append((ix1, iy0 + (iy1 - iy0) * k / n_y))
    for k in range(n_x):
        inner.append((ix1 - (ix1 - ix0) * k / n_x, iy1))
    for k in range(n_y):
        inner.append((ix0, iy1 - (iy1 - iy0) * k / n_y))

    m = len(outer)
    cx, cy = 0.5 * (ix0 + ix1), 0.5 * (iy0 + iy1)
    for k in range(m):
        kn = (k + 1) % m
        o0 = (outer[k][0], outer[k][1], z_top)
        o1 = (outer[kn][0], outer[kn][1], z_top)
        i0 = (inner[k][0], inner[k][1], z_top)
        i1 = (inner[kn][0], inner[kn][1], z_top)
        b0 = (inner[k][0], inner[k][1], z_rec)
        b1 = (inner[kn][0], inner[kn][1], z_rec)
        mesh.add_quad(o0, o1, i1, i0)
        mesh.add_quad(i0, i1, b1, b0)
        mesh.add_tri((cx, cy, z_rec), b0, b1)


def build_tray(cfg: TrayConfig) -> MeshBuilder:
    """
    Constructs a single unified X-Y Cartesian vertex lattice so every face meets
    neighboring faces along identical vertices -> guaranteed 0 non-manifold edges.
    """
    mesh = MeshBuilder()
    n = cfg.edge_subdiv
    z_top = cfg.z_top

    # Define global X bands (from left x=0 to right x=total_w)
    x_bands: List[Tuple[str, float, float, int]] = []
    cur_x = 0.0
    if cfg.include_ruler_channel:
        x_bands.append(("flat", cur_x, cur_x + cfg.ruler_margin_outer, 1))
        cur_x += cfg.ruler_margin_outer
        x_bands.append(("ruler", cur_x, cur_x + cfg.ruler_width, 1))
        cur_x += cfg.ruler_width
        x_bands.append(("flat", cur_x, cur_x + cfg.ruler_gap_to_grid, 1))
        cur_x += cfg.ruler_gap_to_grid
    elif cfg.pad_left > 0:
        x_bands.append(("flat", cur_x, cur_x + cfg.pad_left, 1))
        cur_x += cfg.pad_left

    grid_x0 = cur_x
    for c in range(cfg.cols):
        x_bands.append(("cell", cur_x, cur_x + cfg.pitch_x, n))
        cur_x += cfg.pitch_x
    grid_x1 = cur_x

    if cfg.pad_right > 0:
        x_bands.append(("flat", cur_x, cur_x + cfg.pad_right, 1))
        cur_x += cfg.pad_right
    total_w = cur_x

    # Define global Y bands (from bottom y=0 to top y=total_h)
    y_bands: List[Tuple[str, float, float, int]] = []
    cur_y = 0.0
    if cfg.pad_bot > 0:
        y_bands.append(("flat", cur_y, cur_y + cfg.pad_bot, 1))
        cur_y += cfg.pad_bot

    grid_y0 = cur_y
    for r in range(cfg.rows):
        y_bands.append(("cell", cur_y, cur_y + cfg.pitch_y, n))
        cur_y += cfg.pitch_y
    grid_y1 = cur_y

    if cfg.pad_top > 0:
        y_bands.append(("flat", cur_y, cur_y + cfg.pad_top, 1))
        cur_y += cfg.pad_top
    total_h = cur_y

    # Build full lattice vertex lists per band so outer walls & bottom match 100%
    def band_coords(b: Tuple[str, float, float, int]) -> List[float]:
        _, a, b_end, divs = b
        return [a + (b_end - a) * k / divs for k in range(divs + 1)]

    all_xs: List[float] = []
    for idx, xb in enumerate(x_bands):
        cs = band_coords(xb)
        all_xs.extend(cs if idx == 0 else cs[1:])
    all_ys: List[float] = []
    for idx, yb in enumerate(y_bands):
        cs = band_coords(yb)
        all_ys.extend(cs if idx == 0 else cs[1:])

    # Determine which 4 corner strips get optional fiducial tape recesses (if pad_bot/pad_top >= fid_size)
    # Place them in the four corners of the inspection zone (or left/right pad margins) — wait:
    # For clean 100% lattice matching with ZERO risk, place 2 fiducials inside the top/bottom bands
    # above cols 0 and cols -1, using the exact cell x-coordinates (centered in pad_top/pad_bot)!
    fid_targets = set()
    if cfg.include_fiducials and cfg.pad_bot >= cfg.fid_size + 1.5 and cfg.pad_top >= cfg.fid_size + 1.5:
        first_cell_xi = next(i for i, b in enumerate(x_bands) if b[0] == "cell")
        last_cell_xi = max(i for i, b in enumerate(x_bands) if b[0] == "cell")
        fid_targets = {
            (first_cell_xi, 0),
            (last_cell_xi, 0),
            (first_cell_xi, len(y_bands) - 1),
            (last_cell_xi, len(y_bands) - 1),
        }

    # --- 1. TOP SURFACE (every band-pair tiled cleanly) ---
    z_ruler = z_top - cfg.ruler_depth
    z_fid = z_top - cfg.fid_depth
    for xi, (xtype, x0, x1, nx) in enumerate(x_bands):
        xs = band_coords((xtype, x0, x1, nx))
        for yi, (ytype, y0, y1, ny) in enumerate(y_bands):
            ys = band_coords((ytype, y0, y1, ny))
            if xtype == "cell" and ytype == "cell":
                add_pocket_cell(mesh, x0, x1, y0, y1, cfg)
            elif xtype == "ruler":
                # Continuous open ruler channel from y=0 to y=total_h!
                mesh.add_grid_strip_z(xs, ys, z_ruler, up=True)
                # Left vertical step wall (at x0, facing +X into channel)
                for j in range(len(ys) - 1):
                    mesh.add_wall_segment((x0, ys[j]), (x0, ys[j + 1]), z_ruler, z_top)
                    # Right vertical step wall (at x1, facing -X into channel)
                    mesh.add_wall_segment((x1, ys[j + 1]), (x1, ys[j]), z_ruler, z_top)
            elif (xi, yi) in fid_targets:
                # 8x8 mm shallow recess centered on the cell's X and the margin's Y
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
                hs = 0.5 * cfg.fid_size
                add_recessed_rect_cell(
                    mesh, x0, x1, y0, y1,
                    z_top, z_fid,
                    cx - hs, cx + hs, cy - hs, cy + hs,
                    nx, ny,
                )
            else:
                mesh.add_grid_strip_z(xs, ys, z_top, up=True)

    # --- 2. BOTTOM SURFACE (flat z = 0, facing -Z) ---
    mesh.add_grid_strip_z(all_xs, all_ys, 0.0, up=False)

    # --- 3. OUTER PERIMETER VERTICAL WALLS (exact vertex-matched to top & bottom) ---
    # Helper returning top z along the y=0 and y=total_h open edges (drops down for ruler channel!)
    def top_z_at_x_edge(x_a: float, x_b: float) -> float:
        xm = 0.5 * (x_a + x_b)
        for xtype, rx0, rx1, _ in x_bands:
            if xtype == "ruler" and rx0 - 1e-6 <= xm <= rx1 + 1e-6:
                return z_ruler
        return z_top

    # Bottom outer edge (y=0, left -> right) — split at z_ruler everywhere zt==z_top for 0 T-junctions
    for i in range(len(all_xs) - 1):
        xa, xb = all_xs[i], all_xs[i + 1]
        zt = top_z_at_x_edge(xa, xb)
        if zt == z_top and cfg.include_ruler_channel:
            mesh.add_wall_segment((xa, 0.0), (xb, 0.0), 0.0, z_ruler)
            mesh.add_wall_segment((xa, 0.0), (xb, 0.0), z_ruler, z_top)
        else:
            mesh.add_wall_segment((xa, 0.0), (xb, 0.0), 0.0, zt)
    # Right outer edge (x=total_w, bottom -> top)
    for j in range(len(all_ys) - 1):
        if cfg.include_ruler_channel:
            mesh.add_wall_segment((total_w, all_ys[j]), (total_w, all_ys[j + 1]), 0.0, z_ruler)
            mesh.add_wall_segment((total_w, all_ys[j]), (total_w, all_ys[j + 1]), z_ruler, z_top)
        else:
            mesh.add_wall_segment((total_w, all_ys[j]), (total_w, all_ys[j + 1]), 0.0, z_top)
    # Top outer edge (y=total_h, right -> left)
    for i in range(len(all_xs) - 1, 0, -1):
        xa, xb = all_xs[i], all_xs[i - 1]
        zt = top_z_at_x_edge(xb, xa)
        if zt == z_top and cfg.include_ruler_channel:
            mesh.add_wall_segment((xa, total_h), (xb, total_h), 0.0, z_ruler)
            mesh.add_wall_segment((xa, total_h), (xb, total_h), z_ruler, z_top)
        else:
            mesh.add_wall_segment((xa, total_h), (xb, total_h), 0.0, zt)
    # Left outer edge (x=0, top -> bottom)
    for j in range(len(all_ys) - 1, 0, -1):
        if cfg.include_ruler_channel:
            mesh.add_wall_segment((0.0, all_ys[j]), (0.0, all_ys[j - 1]), 0.0, z_ruler)
            mesh.add_wall_segment((0.0, all_ys[j]), (0.0, all_ys[j - 1]), z_ruler, z_top)
        else:
            mesh.add_wall_segment((0.0, all_ys[j]), (0.0, all_ys[j - 1]), 0.0, z_top)

    return mesh


def make_blueprint(cfg_full: TrayConfig, out_png: Path) -> None:
    """Renders a crisp academic Light-Theme engineering drawing + rice fit chart."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(15.5, 9.2), dpi=180, facecolor="#FFFFFF")
    fig.suptitle(
        "ShweGrain-AI 3D-Printable 100-Grain Singulation Tray (v1.0) — Engineering Blueprint",
        fontsize=15.5, fontweight="bold", color="#1B4332", y=0.968,
    )
    fig.text(
        0.5, 0.928,
        "Data-driven pocket dimensions from 16,145 measured Myanmar rice grains  |  Fits Bambu A1 Mini (180×180 mm), Ender 3 (220×220 mm) & larger beds  |  No supports needed",
        ha="center", fontsize=9.8, color="#4A5568",
    )

    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.45, 1.0],
                          left=0.055, right=0.965, top=0.89, bottom=0.075, wspace=0.22, hspace=0.30)

    # --- Panel A: Top View Blueprint ---
    ax = fig.add_subplot(gs[:, 0])
    total_w = (cfg_full.ruler_margin_outer + cfg_full.ruler_width + cfg_full.ruler_gap_to_grid
               + cfg_full.cols * cfg_full.pitch_x + cfg_full.pad_right)
    total_h = cfg_full.pad_bot + cfg_full.rows * cfg_full.pitch_y + cfg_full.pad_top
    grid_x0 = cfg_full.ruler_margin_outer + cfg_full.ruler_width + cfg_full.ruler_gap_to_grid
    grid_y0 = cfg_full.pad_bot

    # Outer plate (matte charcoal preview)
    ax.add_patch(Rectangle((0, 0), total_w, total_h, facecolor="#24292E", edgecolor="#0F172A", lw=2.0))
    # Open left ruler channel
    ax.add_patch(Rectangle((cfg_full.ruler_margin_outer, 0), cfg_full.ruler_width, total_h,
                           facecolor="#374151", edgecolor="#9CA3AF", lw=1.0, hatch="///"))
    ax.text(cfg_full.ruler_margin_outer + cfg_full.ruler_width / 2, total_h / 2,
            "FLUSH RULER CHANNEL\n16.0 mm × 1.0 mm deep\n(Open top & bottom for >14 cm ruler)",
            rotation=90, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#F9FAFB",
            bbox=dict(boxstyle="round,pad=0.25", fc="#1F2937", ec="none", alpha=0.85))

    # 100 stadium pockets
    def draw_capsule(ax_, cx, cy, L, W, fc, ec, lw=0.6):
        r = W / 2.0
        straight = L - W
        theta = np.linspace(-math.pi / 2, math.pi / 2, 20)
        xs = np.concatenate([cx + straight / 2 + r * np.cos(theta), cx - straight / 2 - r * np.cos(theta)])
        ys = np.concatenate([cy + r * np.sin(theta), cy - r * np.sin(theta)])
        ax_.add_patch(Polygon(np.column_stack([xs, ys]), closed=True, facecolor=fc, edgecolor=ec, lw=lw))

    for r in range(cfg_full.rows):
        for c in range(cfg_full.cols):
            cx = grid_x0 + (c + 0.5) * cfg_full.pitch_x
            cy = grid_y0 + (r + 0.5) * cfg_full.pitch_y
            draw_capsule(ax, cx, cy, cfg_full.slot_l_top, cfg_full.slot_w_top, "#4B5563", "#9CA3AF", 0.55)
            draw_capsule(ax, cx, cy, cfg_full.slot_l_bot, cfg_full.slot_w_bot, "#111827", "#6B7280", 0.45)

    # Example rice grains in bottom-left 3 pockets to illustrate fit
    draw_capsule(ax, grid_x0 + 0.5 * cfg_full.pitch_x, grid_y0 + 0.5 * cfg_full.pitch_y,
                 5.57, 2.77, "#FAF8F1", "#C2B89F", 0.8)  # Shwebo
    draw_capsule(ax, grid_x0 + 1.5 * cfg_full.pitch_x, grid_y0 + 0.5 * cfg_full.pitch_y,
                 7.27, 2.23, "#FBF9F2", "#C2B89F", 0.8)  # Yat-90
    draw_capsule(ax, grid_x0 + 2.5 * cfg_full.pitch_x, grid_y0 + 0.5 * cfg_full.pitch_y,
                 7.09, 1.96, "#F7F8FA", "#CBD5E1", 0.8)  # Jasmine

    # 4 corner fiducial recesses
    for cx_i in (0, cfg_full.cols - 1):
        cx = grid_x0 + (cx_i + 0.5) * cfg_full.pitch_x
        for cy in (cfg_full.pad_bot / 2, total_h - cfg_full.pad_top / 2):
            hs = cfg_full.fid_size / 2
            ax.add_patch(Rectangle((cx - hs, cy - hs), cfg_full.fid_size, cfg_full.fid_size,
                                   facecolor="#F8FAFC", edgecolor="#1B4332", lw=1.2, linestyle="--"))
            ax.text(cx, cy, f"{cfg_full.fid_size:.1f}", ha="center", va="center", fontsize=5.2, color="#1B4332", fontweight="bold")

    # Dimension arrows
    ann_kw = dict(arrowstyle="<->", color="#1B4332", lw=1.4)
    ax.annotate("", xy=(0, -8.5), xytext=(total_w, -8.5), arrowprops=ann_kw, annotation_clip=False)
    ax.text(total_w / 2, -13.5, f"Total Width: {total_w:.1f} mm  (Fits 180×180 mm A1 Mini Bed)",
            ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1B4332")

    ax.annotate("", xy=(total_w + 7, 0), xytext=(total_w + 7, total_h), arrowprops=ann_kw, annotation_clip=False)
    ax.text(total_w + 13, total_h / 2, f"Total Height: {total_h:.1f} mm  (Aspect {total_w/total_h:.2f} ≈ 4:3 Camera)",
            rotation=90, ha="left", va="center", fontsize=9.0, fontweight="bold", color="#1B4332")

    ax.annotate("", xy=(grid_x0, total_h + 6), xytext=(grid_x0 + cfg_full.cols * cfg_full.pitch_x, total_h + 6),
                arrowprops=dict(arrowstyle="<->", color="#2D6A4F", lw=1.3), annotation_clip=False)
    ax.text(grid_x0 + cfg_full.cols * cfg_full.pitch_x / 2, total_h + 9,
            f"10 × 10 = 100 Pockets  |  Pitch: {cfg_full.pitch_x:.1f} × {cfg_full.pitch_y:.1f} mm  |  Wall gap ≥ 4.6 mm (X) / 6.9 mm (Y)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#2D6A4F")

    ax.text(grid_x0 + 5.0 * cfg_full.pitch_x, cfg_full.pad_bot / 2,
            "Sample: Shwebo | Yat-90 | Jasmine  •  4× 7.5 mm fiducial recesses",
            ha="center", va="center", fontsize=6.5, color="#E5E7EB")

    ax.set_xlim(-6, total_w + 22)
    ax.set_ylim(-20, total_h + 16)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A. Top View — 100-Grain Inspection Deck (Flat Top, No High Rim for Easy Scraping)",
                 fontsize=10.8, fontweight="bold", color="#1B4332", pad=6)

    # --- Panel B: Enlarged Pocket Cross-Section (Width Y & Length X) ---
    ax_cs = fig.add_subplot(gs[0, 1])
    ax_cs.set_facecolor("#F8FAFC")
    # Draw width cross-section profile (transverse to grain)
    prof_x = np.array([-5.2, -cfg_full.slot_w_top/2, -cfg_full.slot_w_bot/2, cfg_full.slot_w_bot/2, cfg_full.slot_w_top/2, 5.2, 5.2, -5.2])
    prof_z = np.array([4.0, 4.0, 2.4, 2.4, 4.0, 4.0, 0.0, 0.0])
    ax_cs.add_patch(Polygon(np.column_stack([prof_x, prof_z]), closed=True, facecolor="#374151", edgecolor="#111827", lw=1.4))

    # Draw Shwebo grain sitting inside (~2.77 wide x 1.95 thick, bottom resting at z=2.4)
    from matplotlib.patches import Ellipse
    ax_cs.add_patch(Ellipse((0, 2.4 + 0.98), width=2.77, height=1.96, facecolor="#FAF8F1", edgecolor="#B45309", lw=1.5, zorder=4))
    ax_cs.text(0, 3.38, "Shwebo\n2.77 mm", ha="center", va="center", fontsize=6.6, color="#78350F", fontweight="bold", zorder=5)

    # Draw top protrusion & scraper line
    ax_cs.axhline(4.0, color="#059669", lw=1.1, ls="--", zorder=3)
    ax_cs.text(4.95, 4.22, "Scraper glide plane (z = 4.0 mm)", ha="right", va="bottom", fontsize=7.2, color="#059669", fontweight="bold")
    ax_cs.text(-4.95, 4.22, "~0.35 mm peek\n(no wall shadow!)", ha="left", va="bottom", fontsize=6.8, color="#1D4ED8", fontweight="bold")

    # Pocket width/depth dimensions
    ax_cs.annotate("", xy=(-cfg_full.slot_w_top/2, 4.95), xytext=(cfg_full.slot_w_top/2, 4.95), arrowprops=ann_kw)
    ax_cs.text(0, 5.10, f"Top opening: {cfg_full.slot_w_top:.1f} mm  (14° draft funnel)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1B4332")
    ax_cs.annotate("", xy=(-cfg_full.slot_w_bot/2, 1.95), xytext=(cfg_full.slot_w_bot/2, 1.95), arrowprops=dict(arrowstyle="<->", color="#FCD34D", lw=1.3))
    ax_cs.text(0, 1.52, f"Bottom floor: {cfg_full.slot_w_bot:.1f} mm  (blocks 2× Jasmine)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#FCD34D")
    ax_cs.annotate("", xy=(2.9, 2.4), xytext=(2.9, 4.0), arrowprops=dict(arrowstyle="<->", color="#F9FAFB", lw=1.3))
    ax_cs.text(3.15, 3.2, "Depth\n1.6 mm", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#F9FAFB")
    ax_cs.annotate("", xy=(-3.6, 0.0), xytext=(-3.6, 2.4), arrowprops=dict(arrowstyle="<->", color="#E5E7EB", lw=1.2))
    ax_cs.text(-3.85, 1.2, "Floor\n2.4 mm", ha="right", va="center", fontsize=7.1, color="#F9FAFB", fontweight="bold")

    ax_cs.set_xlim(-5.5, 5.5)
    ax_cs.set_ylim(-0.3, 5.85)
    ax_cs.set_xlabel("Transverse Cross-Section (mm)", fontsize=8.5, color="#334155")
    ax_cs.set_ylabel("Height Z (mm)", fontsize=8.5, color="#334155")
    ax_cs.set_title("B. Pocket Cross-Section (No Stacking + Clean Overhead CV)", fontsize=10.5, fontweight="bold", color="#1B4332", pad=6)
    ax_cs.grid(True, alpha=0.25, color="#94A3B8")

    # --- Panel C: Rice Variety Length & Width vs Pocket Envelope ---
    ax_fit = fig.add_subplot(gs[1, 1])
    ax_fit.set_facecolor("#F8FAFC")
    varieties = [
        ("Yat-90", 7.27, 8.28, 2.23),
        ("Wungyi", 7.10, 8.48, 2.23),
        ("Jasmine", 7.09, 8.22, 1.96),
        ("Magyamtaw", 6.80, 8.01, 2.19),
        ("Glutinous", 6.61, 7.98, 2.21),
        ("Manaw Thukha", 5.66, 6.48, 2.21),
        ("Shwebo Pawsan", 5.57, 6.28, 2.77),
        ("Broken (real)", 4.60, 5.65, 2.23),
    ]
    ys = np.arange(len(varieties))
    means = [v[1] for v in varieties]
    p99s = [v[2] for v in varieties]
    names = [v[0] for v in varieties]
    colors = ["#2D6A4F"] * 7 + ["#D97706"]
    ax_fit.barh(ys, means, height=0.58, color=colors, alpha=0.88, label="Mean Length (mm)")
    ax_fit.scatter(p99s, ys, color="#B91C1C", s=34, zorder=5, label="p99 / p95 Max Length")
    for y, m, p in zip(ys, means, p99s):
        ax_fit.plot([m, p], [y, y], color="#B91C1C", lw=1.3, zorder=4)
    ax_fit.axvline(cfg_full.slot_l_bot, color="#1D4ED8", lw=1.5, ls="--", label=f"Pocket Floor L ({cfg_full.slot_l_bot:.1f} mm)")
    ax_fit.axvline(cfg_full.slot_l_top, color="#1B4332", lw=1.6, ls="-", label=f"Pocket Top L ({cfg_full.slot_l_top:.1f} mm)")
    ax_fit.set_yticks(ys)
    ax_fit.set_yticklabels(names, fontsize=8.0)
    ax_fit.invert_yaxis()
    ax_fit.set_xlim(0, 10.6)
    ax_fit.set_xlabel("Grain Length (mm) — from 16,145 Measured Myanmar Grains", fontsize=8.5, color="#334155")
    ax_fit.set_title("C. Grain Length Fit Verification (All 7 Varieties + Broken)", fontsize=10.5, fontweight="bold", color="#1B4332", pad=6)
    ax_fit.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax_fit.grid(True, axis="x", alpha=0.25, color="#94A3B8")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    out_dir = Path("hardware")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full 100-grain inspection plate (10 x 10)
    cfg_full = TrayConfig(cols=10, rows=10, include_ruler_channel=True, include_fiducials=True)
    mesh_full = build_tray(cfg_full)
    st_full = mesh_full.verify_manifold()
    stl_full = out_dir / "ShweGrain_100Grain_Tray_v1.stl"
    mesh_full.write_binary_stl(stl_full, "ShweGrain-AI 100-Grain Singulation Tray v1.0 (169x130x4.0mm)")

    # 2. Fast 15-minute Fit-Test Coupon (3 x 3 = 9 grains, no ruler channel)
    cfg_test = TrayConfig(
        cols=3, rows=3,
        pad_left=5.0, pad_right=5.0, pad_bot=5.0, pad_top=5.0,
        include_ruler_channel=False, include_fiducials=False,
    )
    mesh_test = build_tray(cfg_test)
    st_test = mesh_test.verify_manifold()
    stl_test = out_dir / "ShweGrain_FitTest_9Grain_v1.stl"
    mesh_test.write_binary_stl(stl_test, "ShweGrain-AI 9-Grain Fit-Test Coupon v1.0")

    # 3. Blueprint preview PNG
    png_path = out_dir / "ShweGrain_Tray_Blueprint.png"
    make_blueprint(cfg_full, png_path)

    print("=== FULL 100-GRAIN TRAY ===")
    print(f"  File     : {stl_full} ({stl_full.stat().st_size / 1024:.1f} KB)")
    print(f"  Size     : {st_full['size_x']:.2f} x {st_full['size_y']:.2f} x {st_full['size_z']:.2f} mm")
    print(f"  Tris     : {st_full['triangles']:,}")
    print(f"  Volume   : {st_full['volume_cm3']:.2f} cm^3 (~{st_full['volume_cm3']*1.24*0.72:.0f} g PLA at 20% gyroid)")
    print(f"  Manifold : open/bad={st_full['open_or_nonmanifold_edges']}, dup={st_full['duplicate_directed_edges']}")

    print("\n=== 9-GRAIN FIT-TEST COUPON ===")
    print(f"  File     : {stl_test} ({stl_test.stat().st_size / 1024:.1f} KB)")
    print(f"  Size     : {st_test['size_x']:.2f} x {st_test['size_y']:.2f} x {st_test['size_z']:.2f} mm")
    print(f"  Tris     : {st_test['triangles']:,}")
    print(f"  Volume   : {st_test['volume_cm3']:.2f} cm^3 (~{st_test['volume_cm3']*1.24*0.75:.1f} g PLA)")
    print(f"  Manifold : open/bad={st_test['open_or_nonmanifold_edges']}, dup={st_test['duplicate_directed_edges']}")

    print(f"\nBlueprint saved: {png_path}")


if __name__ == "__main__":
    main()
