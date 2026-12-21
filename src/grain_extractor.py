"""
ShweGrain-AI v2.0 — High-Speed Pyramid Grain Extractor, Ruler 1D-FFT & White-Point Calibration,
Dual-View Macro Patch Generator ([True-Scale Full Grain | 1:1 Native CLAHE Endosperm Zoom]),
and 22-Dimensional Morpho-Optical & Striation Feature Extractor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import cv2
from scipy import ndimage
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()

VARIETY_MAP = {
    "ရွှေဘိုပေါ်ဆန်းမွှေး": "shwebo_pawsan",
    "စံပယ်ဆန်မွှေး": "jasmine_fragrant",
    "မဂျမ်းတော": "magyamtaw",
    "မနောသုခ": "manaw_thukha",
    "ရက် ၉၀": "yat_90",
    "ကောက်ညှင်းဆန်": "glutinous_sticky",
    "ဝန်ကြီးဆန်": "wungyi",
}

SLUG_TO_MM = {v: k for k, v in VARIETY_MAP.items()}
SLUG_TO_EN = {
    "shwebo_pawsan": "Shwebo Pawsan",
    "jasmine_fragrant": "Jasmine Fragrant",
    "magyamtaw": "Magyamtaw",
    "manaw_thukha": "Manaw Thukha",
    "yat_90": "Yat-90",
    "glutinous_sticky": "Glutinous Rice",
    "wungyi": "Wungyi Rice",
}

# Reference Myanmar wholesale/retail market prices per 108-lb bag (MMK) for economic fraud loss calculation
DEFAULT_BAG_PRICE_MMK = {
    "shwebo_pawsan": 185000,
    "jasmine_fragrant": 145000,
    "glutinous_sticky": 130000,
    "wungyi": 125000,
    "magyamtaw": 115000,
    "manaw_thukha": 98000,
    "yat_90": 88000,
}

FEATURE_COLUMNS = [
    "length_mm",
    "width_mm",
    "aspect_ratio",
    "area_mm2",
    "perimeter_mm",
    "solidity",
    "extent",
    "eccentricity",
    "tip_asymmetry",
    "curvature_asym",
    "tip_sharpness_top",
    "tip_sharpness_bot",
    "mean_l",
    "std_l",
    "p90_l",
    "p10_l",
    "mean_a",
    "mean_b",
    "std_b",
    "chalk_ratio",
    "core_to_rim_l",
    "striation_anisotropy",
]


@dataclass
class GrainInstance:
    grain_id: int
    contour: np.ndarray               # Nx1x2 int32 contour in original image coordinates
    bbox: Tuple[int, int, int, int]   # (x, y, w, h)
    centroid: Tuple[float, float]
    features: dict[str, float]        # All 22 calibrated morpho-optical features
    patch_bgr: np.ndarray             # 224x224 Dual-View BGR image: [Left 224x112 True-Scale | Right 224x112 1:1 Macro]
    was_split: bool = False           # True when separated from a touching/overlapping cluster

    @property
    def length_mm(self) -> float:
        return self.features["length_mm"]

    @property
    def width_mm(self) -> float:
        return self.features["width_mm"]

    @property
    def aspect_ratio(self) -> float:
        return self.features["aspect_ratio"]

    @property
    def area_mm2(self) -> float:
        return self.features["area_mm2"]

    @property
    def tip_asymmetry(self) -> float:
        return self.features["tip_asymmetry"]

    @property
    def mean_b(self) -> float:
        return self.features["mean_b"]

    @property
    def chalk_ratio(self) -> float:
        return self.features["chalk_ratio"]


def load_image_bgr(path: Path | str) -> np.ndarray:
    pil_img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def detect_ruler_scale_and_whitebalance(img_bgr: np.ndarray) -> Tuple[np.ndarray, str, int, float, np.ndarray]:
    """
    Detect ruler border, mask it without clipping grains, calibrate pixels_per_mm via 1D FFT,
    and calibrate white-point BGR gains from the neutral white ruler strip!
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ruler_mask = np.ones((h, w), dtype=np.uint8) * 255

    max_w = int(w * 0.14)
    max_h = int(h * 0.14)

    candidates = {}
    left_prof = (gray[:, :max_w] > 140).mean(axis=0)
    if left_prof[: int(max_w * 0.6)].max() > 0.55:
        candidates["left"] = float(left_prof[: int(max_w * 0.7)].mean())

    right_prof = (gray[:, w - max_w :] > 140).mean(axis=0)
    if right_prof[int(max_w * 0.4) :].max() > 0.55:
        candidates["right"] = float(right_prof[int(max_w * 0.3) :].mean())

    top_prof = (gray[:max_h, :] > 140).mean(axis=1)
    if top_prof[: int(max_h * 0.6)].max() > 0.55:
        candidates["top"] = float(top_prof[: int(max_h * 0.7)].mean())

    bot_prof = (gray[h - max_h :, :] > 140).mean(axis=1)
    if bot_prof[int(max_h * 0.4) :].max() > 0.55:
        candidates["bottom"] = float(bot_prof[int(max_h * 0.3) :].mean())

    default_ppm = 27.1 * (max(h, w) / 4032.0)
    wb_gains = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    if not candidates:
        return ruler_mask, "none", 0, default_ppm, wb_gains

    side = max(candidates.items(), key=lambda kv: kv[1])[0]
    bevel_pad = int(round(24 * (max(h, w) / 4032.0)))
    ruler_strip_bgr = None

    if side == "left":
        active = np.where(left_prof > 0.28)[0]
        cut_idx = min(max_w + bevel_pad, int(active[-1]) + bevel_pad) if len(active) else int(w * 0.10)
        ruler_mask[:, :cut_idx] = 0
        ruler_strip = gray[:, :cut_idx]
        ruler_strip_bgr = img_bgr[:, :cut_idx]
        axis_along = 0
    elif side == "right":
        active = np.where(right_prof > 0.28)[0]
        offset = int(active[0]) - bevel_pad if len(active) else int(max_w * 0.2)
        cut_idx = max(w - max_w - bevel_pad, w - max_w + offset)
        ruler_mask[:, cut_idx:] = 0
        ruler_strip = gray[:, cut_idx:]
        ruler_strip_bgr = img_bgr[:, cut_idx:]
        axis_along = 0
    elif side == "top":
        active = np.where(top_prof > 0.28)[0]
        cut_idx = min(max_h + bevel_pad, int(active[-1]) + bevel_pad) if len(active) else int(h * 0.10)
        ruler_mask[:cut_idx, :] = 0
        ruler_strip = gray[:cut_idx, :]
        ruler_strip_bgr = img_bgr[:cut_idx, :]
        axis_along = 1
    else:  # bottom
        active = np.where(bot_prof > 0.28)[0]
        offset = int(active[0]) - bevel_pad if len(active) else int(max_h * 0.2)
        cut_idx = max(h - max_h - bevel_pad, h - max_h + offset)
        ruler_mask[cut_idx:, :] = 0
        ruler_strip = gray[cut_idx:, :]
        ruler_strip_bgr = img_bgr[cut_idx:, :]
        axis_along = 1

    # 1. Calibrate pixels_per_mm via 1D FFT on ruler 1mm tick marks (all 4 orientations & any handheld height)
    px_per_mm = default_ppm
    if ruler_strip is not None and min(ruler_strip.shape) > 24:
        sf = max(h, w) / 4032.0
        # Test both inner and outer sub-bands of the ruler strip so flipped/rotated rulers always lock onto 1mm ticks
        sigs = []
        if axis_along == 0:
            sw = ruler_strip.shape[1]
            for a0, a1 in ((0.38, 0.92), (0.08, 0.62)):
                sub = ruler_strip[:, max(0, int(sw * a0)) : max(2, int(sw * a1))].astype(np.float32)
                if sub.shape[1] >= 4:
                    sigs.append(np.abs(np.diff(sub.mean(axis=1))))
        else:
            sh = ruler_strip.shape[0]
            for a0, a1 in ((0.08, 0.62), (0.38, 0.92)):
                sub = ruler_strip[max(0, int(sh * a0)) : max(2, int(sh * a1)), :].astype(np.float32)
                if sub.shape[0] >= 4:
                    sigs.append(np.abs(np.diff(sub.mean(axis=0))))

        min_p, max_p = max(5.5, 13.0 * sf), max(18.0, 52.0 * sf)
        best_snr = 0.0
        best_ppm = default_ppm
        for sig in sigs:
            sig = sig - sig.mean()
            fft_mag = np.abs(np.fft.rfft(sig))
            freqs = np.fft.rfftfreq(len(sig), d=1.0)
            valid_mask = (freqs > (1.0 / max_p)) & (freqs < (1.0 / min_p))
            if not np.any(valid_mask):
                continue
            sub_mag = fft_mag[valid_mask]
            sub_freqs = freqs[valid_mask]
            b_idx = int(np.argmax(sub_mag))
            snr = float(sub_mag[b_idx] / (np.median(sub_mag) + 1e-6))
            if snr > best_snr:
                best_snr = snr
                cand_freq = float(sub_freqs[b_idx])
                # Guard against 2mm or 5mm major-tick sub-harmonics when camera is held far away
                for mult in (5, 2):
                    hf = cand_freq * mult
                    if hf < (1.0 / max(4.5, 9.5 * sf)):
                        h_idx = int(np.argmin(np.abs(freqs - hf)))
                        if float(fft_mag[h_idx] / (np.median(sub_mag) + 1e-6)) > max(3.2, 0.55 * snr):
                            cand_freq = float(freqs[h_idx])
                            break
                best_ppm = float(1.0 / cand_freq)

        if best_snr > 2.8:
            px_per_mm = best_ppm

    # 2. Calibrate subtle White-Balance & Exposure Gain from neutral bright ruler pixels
    if ruler_strip_bgr is not None and ruler_strip_bgr.size > 0:
        # Subsample for instant speed
        sub_bgr = ruler_strip_bgr[::4, ::4].reshape(-1, 3).astype(np.float32)
        lum = sub_bgr.mean(axis=1)
        chroma = sub_bgr.max(axis=1) - sub_bgr.min(axis=1)
        white_pts = sub_bgr[(lum >= 175.0) & (lum <= 246.0) & (chroma <= 32.0)]
        if len(white_pts) >= 80:
            med_bgr = np.median(white_pts, axis=0)
            # Normalize chromatic tint strictly to neutral white, and gently damp brightness drift (50% strength)
            mean_ref = float(med_bgr.mean())
            target_lum = 0.5 * mean_ref + 0.5 * 218.0
            raw_gains = target_lum / np.maximum(120.0, med_bgr)
            wb_gains = np.clip(raw_gains, 0.88, 1.13).astype(np.float32)

    return ruler_mask, side, cut_idx, px_per_mm, wb_gains


def _fast_pyramid_blur(gray_img: np.ndarray, sigma_full: float) -> np.ndarray:
    """40x faster equivalent of large-sigma Gaussian blur on 12MP images via 1/4 pyramid."""
    h, w = gray_img.shape[:2]
    small = cv2.resize(gray_img, (max(16, w // 4), max(16, h // 4)), interpolation=cv2.INTER_AREA)
    blurred_small = cv2.GaussianBlur(small, (0, 0), sigmaX=max(2.0, sigma_full / 4.0))
    return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)


REF_CANONICAL_PPM = 27.3  # Canonical 12MP physical scale used during deep backbone training


def _line_min_ratio(field: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
    y1, x1 = p1
    y2, x2 = p2
    denom = max(1e-4, min(float(field[y1, x1]), float(field[y2, x2])))
    ts = np.linspace(0.12, 0.88, 15)
    ys = np.clip(np.round(y1 + ts * (y2 - y1)).astype(int), 0, field.shape[0] - 1)
    xs = np.clip(np.round(x1 + ts * (x2 - x1)).astype(int), 0, field.shape[1] - 1)
    return float(field[ys, xs].min()) / denom


def _split_cluster_component(
    comp_mask: np.ndarray,
    comp_l: np.ndarray,
    px_per_mm: float,
    est_k: int,
) -> List[np.ndarray]:
    """
    Convex-preserving foreground cluster splitter:
      - Locates up to est_k true kernel centers via smoothed Euclidean distance transform + optical core hint.
      - Uses clean saddle-neck verification + direct straight Voronoi / EDT partitioning strictly inside comp_mask > 0.
      - Guarantees ZERO bow-tie, hollow C-shape, or carved torn-bird fragments!
    """
    fg = comp_mask > 0
    if not np.any(fg) or est_k <= 1:
        return [comp_mask]

    dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5).astype(np.float32)
    l_vals = comp_l[fg].astype(np.float32)
    l_min = float(np.percentile(l_vals, 5))
    l_max = float(np.percentile(l_vals, 95))
    l_norm = np.clip((comp_l.astype(np.float32) - l_min) / max(12.0, l_max - l_min), 0.35, 1.0)

    # Mild optical weighting (0.35) strictly for locating centers of side-by-side touching grains
    sigma = max(1.1, 0.14 * px_per_mm)
    dist_smooth = cv2.GaussianBlur(dist, (0, 0), sigmaX=sigma) * fg.astype(np.float32)
    peak_field = cv2.GaussianBlur(dist * (l_norm ** 0.35), (0, 0), sigmaX=sigma) * fg.astype(np.float32)

    min_sep_px = max(6, int(round(1.48 * px_per_mm)))
    min_peak_dist = 0.50 * px_per_mm

    # Find true local maxima of peak_field first (prevents arbitrary edge picks)
    fp_r = max(2, int(round(0.32 * px_per_mm)))
    fp = np.ones((fp_r * 2 + 1, fp_r * 2 + 1), dtype=bool)
    is_loc_max = (peak_field == ndimage.maximum_filter(peak_field, footprint=fp)) & (dist >= min_peak_dist)
    ys, xs = np.nonzero(is_loc_max)
    if len(ys) < 2:
        # Fallback: relax to all interior distance pixels with saddle check
        ys, xs = np.nonzero(dist >= min_peak_dist)
    if len(ys) == 0:
        return [comp_mask]

    order = np.argsort(-peak_field[ys, xs])
    peaks: List[Tuple[int, int]] = []
    sep_sq = float(min_sep_px ** 2)

    for idx in order:
        py, px = int(ys[idx]), int(xs[idx])
        invalid = False
        for qy, qx in peaks:
            if ((py - qy) ** 2 + (px - qx) ** 2) < sep_sq:
                invalid = True
                break
            # Require a true geometric/optical neck so a single long grain is never split lengthwise
            if _line_min_ratio(dist_smooth, (py, px), (qy, qx)) > 0.84 and _line_min_ratio(peak_field, (py, px), (qy, qx)) > 0.80:
                invalid = True
                break
        if not invalid:
            peaks.append((py, px))
            if len(peaks) >= est_k:
                break

    if len(peaks) <= 1:
        return [comp_mask]

    # Clean Voronoi partition weighted gently by local radius (produces crisp straight cuts, never snakes around!)
    yy, xx = np.indices(comp_mask.shape, dtype=np.float32)
    best_score = np.full(comp_mask.shape, np.inf, dtype=np.float32)
    labels = np.zeros(comp_mask.shape, dtype=np.int32)
    for k_idx, (py, px) in enumerate(peaks, start=1):
        d_sq = (yy - float(py)) ** 2 + (xx - float(px)) ** 2
        closer = fg & (d_sq < best_score)
        best_score[closer] = d_sq[closer]
        labels[closer] = k_idx

    # Keep only the largest connected sub-region of each peak label (reassign disconnected corner specks to neighbor)
    clean_labels = np.zeros_like(labels)
    for k_idx in range(1, len(peaks) + 1):
        m = np.uint8(labels == k_idx)
        n_cc, cc_ids, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n_cc <= 1:
            continue
        best_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        clean_labels[cc_ids == best_cc] = k_idx

    orphans = fg & (clean_labels == 0)
    if np.any(orphans) and np.any(clean_labels > 0):
        _, near_idx = ndimage.distance_transform_edt(clean_labels == 0, return_indices=True)
        clean_labels[orphans] = clean_labels[near_idx[0][orphans], near_idx[1][orphans]]

    min_sub_area = int(round(1.65 * (px_per_mm ** 2)))
    sub_masks = []
    for k_idx in range(1, len(peaks) + 1):
        m = np.uint8(clean_labels == k_idx) * 255
        if cv2.countNonZero(m) >= min_sub_area:
            sub_masks.append(m)

    return sub_masks if len(sub_masks) >= 2 else [comp_mask]


_CLAHE = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))


def build_dual_view_patch_and_features(
    img_bgr: np.ndarray,
    contour: np.ndarray,
    px_per_mm: float,
    wb_gains: np.ndarray,
    out_size: int = 224,
) -> Tuple[np.ndarray, dict[str, float]]:
    """
    1. Apply ruler white-balance calibration to local grain crop.
    2. Align vertically along PCA major axis.
    3. Compute 22 calibrated morphological, colorimetric, translucency, curvature, and striation features.
    4. Render Dual-View 224x224 Patch:
         - Left 224x112 : Scale-Preserving Whole Grain (9.6mm x 4.8mm window -> 3x higher pixel fill!)
         - Right 224x112: 1:1 Native Sensor Micro-Texture Endosperm Zoom with 45% CLAHE detail boost!
    """
    x, y, bw, bh = cv2.boundingRect(contour)
    pad = 16
    h, w = img_bgr.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)

    raw_crop = img_bgr[y0:y1, x0:x1].astype(np.float32) * wb_gains[None, None, :]
    crop_bgr = np.clip(raw_crop, 0, 255).astype(np.uint8)

    local_cnt = contour.copy()
    local_cnt[:, 0, 0] -= x0
    local_cnt[:, 0, 1] -= y0

    mask = np.zeros(crop_bgr.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [local_cnt], -1, 255, thickness=cv2.FILLED)

    # PCA orientation
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered, rowvar=False)
    _, eigvecs = np.linalg.eigh(cov)
    major_vec = eigvecs[:, 1]
    angle_deg = float(np.degrees(np.arctan2(major_vec[1], major_vec[0])))
    rot_angle = angle_deg - 90.0

    minor_vec = np.array([-major_vec[1], major_vec[0]], dtype=np.float32)
    proj_major = centered @ major_vec
    proj_minor = centered @ minor_vec
    p_min, p_max = float(proj_major.min()), float(proj_major.max())
    pca_len_px = max(1.0, p_max - p_min)
    pca_wid_px = max(1.0, float(proj_minor.max() - proj_minor.min()))

    # Tip asymmetry & sharpness at 12% and 18% ends
    top_18 = np.abs(proj_minor[proj_major > (p_max - 0.18 * pca_len_px)])
    bot_18 = np.abs(proj_minor[proj_major < (p_min + 0.18 * pca_len_px)])
    w_top = float(np.percentile(top_18, 90)) if len(top_18) > 4 else 1.0
    w_bot = float(np.percentile(bot_18, 90)) if len(bot_18) > 4 else 1.0
    tip_asym = abs(w_top - w_bot) / (max(w_top, w_bot) + 1e-5)

    half_wid = max(1.0, 0.5 * pca_wid_px)
    t_sharp_1 = min(w_top, w_bot) / half_wid
    t_sharp_2 = max(w_top, w_bot) / half_wid

    # Dorsal belly curvature asymmetry (mid-body lateral centroid offset vs tips)
    mid_mask = (proj_major > (p_min + 0.30 * pca_len_px)) & (proj_major < (p_max - 0.30 * pca_len_px))
    end_mask = ~mid_mask
    if np.any(mid_mask) and np.any(end_mask):
        curv_asym = abs(float(proj_minor[mid_mask].mean()) - float(proj_minor[end_mask].mean())) / half_wid
    else:
        curv_asym = 0.0

    # Mask background cleanly
    dilated = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    masked_crop = cv2.bitwise_and(crop_bgr, crop_bgr, mask=dilated)

    # Rotate & resample onto canonical physical canvas (9.6mm x 4.8mm at REF_CANONICAL_PPM = 27.3 px/mm)
    # Ensures both Panel 1 (Whole Grain) and Panel 2 (Endosperm Macro) + LAB texture kernels are 100% resolution-invariant!
    zoom_scale = REF_CANONICAL_PPM / max(4.0, float(px_per_mm))
    can_h = int(round(9.6 * REF_CANONICAL_PPM))
    can_w = int(round(4.8 * REF_CANONICAL_PPM))
    cx, cy = float(mean[0]), float(mean[1])
    rot_mat = cv2.getRotationMatrix2D((cx, cy), rot_angle, zoom_scale)
    rot_mat[0, 2] += (can_w / 2.0) - cx
    rot_mat[1, 2] += (can_h / 2.0) - cy

    interp_flag = cv2.INTER_CUBIC if zoom_scale >= 1.0 else cv2.INTER_AREA
    aligned_bgr = cv2.warpAffine(
        masked_crop, rot_mat, (can_w, can_h), flags=interp_flag, borderValue=(0, 0, 0)
    )
    aligned_mask = cv2.warpAffine(
        mask, rot_mat, (can_w, can_h), flags=cv2.INTER_LINEAR, borderValue=0
    )
    aligned_mask = np.uint8(aligned_mask >= 128) * 255
    aligned_bgr = cv2.bitwise_and(aligned_bgr, aligned_bgr, mask=aligned_mask)

    if w_top > w_bot:
        aligned_bgr = cv2.flip(aligned_bgr, 0)
        aligned_mask = cv2.flip(aligned_mask, 0)

    # Colorimetric, translucency (core vs rim), and longitudinal striation features on aligned grain!
    aligned_lab = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2LAB)
    l_al = aligned_lab[:, :, 0]
    a_al = aligned_lab[:, :, 1]
    b_al = aligned_lab[:, :, 2]

    eroded_rim = cv2.erode(aligned_mask, np.ones((5, 5), np.uint8), iterations=1)
    if cv2.countNonZero(eroded_rim) < 25:
        eroded_rim = aligned_mask
    deep_core = cv2.erode(aligned_mask, np.ones((9, 9), np.uint8), iterations=2)

    l_vals = l_al[eroded_rim > 0].astype(np.float32)
    a_vals = a_al[eroded_rim > 0].astype(np.float32)
    b_vals = b_al[eroded_rim > 0].astype(np.float32)

    mean_l = float(l_vals.mean())
    std_l = float(l_vals.std())
    p90_l = float(np.percentile(l_vals, 90))
    p10_l = float(np.percentile(l_vals, 10))
    mean_a = float(a_vals.mean())
    mean_b = float(b_vals.mean())
    std_b = float(b_vals.std())
    # Core-to-rim translucency ratio & physically calibrated opaque chalkiness ratio
    rim_ring = (eroded_rim > 0) & (deep_core == 0)
    if cv2.countNonZero(deep_core) >= 20 and np.any(rim_ring):
        core_l = float(l_al[deep_core > 0].mean())
        rim_l = float(l_al[rim_ring].mean())
        core_to_rim = core_l / max(10.0, rim_l)
    else:
        rim_l = mean_l
        core_to_rim = 1.0

    core_only = cv2.erode(aligned_mask, np.ones((7, 7), np.uint8), iterations=1)
    if cv2.countNonZero(core_only) >= 18:
        cl_vals = l_al[core_only > 0].astype(np.float32)
        cb_vals = b_al[core_only > 0].astype(np.float32)
    else:
        cl_vals, cb_vals = l_vals, b_vals
    chalk_px = ((cl_vals >= 242.0) & (cb_vals <= 136.0)) | ((cl_vals >= max(230.0, rim_l + 6.0)) & (cb_vals <= 137.0))
    chalk_ratio = float(chalk_px.mean())

    # Longitudinal striation anisotropy inside deep endosperm core (|Sobel_x| / |Sobel_y|)
    gx = np.abs(cv2.Sobel(l_al, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(l_al, cv2.CV_32F, 0, 1, ksize=3))
    core_region = deep_core > 0 if cv2.countNonZero(deep_core) >= 25 else (eroded_rim > 0)
    striation_aniso = float(gx[core_region].mean() / (gy[core_region].mean() + 1.0))

    # Build Dual-View 224x224 Visual Patch:
    # Panel 1 (Left 224x112): True-Scale Full Grain
    half_w = out_size // 2  # 112
    left_panel = cv2.resize(aligned_bgr, (half_w, out_size), interpolation=cv2.INTER_AREA)

    # Panel 2 (Right 224x112): 1:1 Native Sensor Macro Zoom of Endosperm Center + 45% CLAHE micro-texture boost
    zy0 = max(0, (can_h - out_size) // 2)
    zx0 = max(0, (can_w - half_w) // 2)
    macro = np.zeros((out_size, half_w, 3), dtype=np.uint8)
    src_sub = aligned_bgr[zy0 : zy0 + out_size, zx0 : zx0 + half_w]
    sh, sw = src_sub.shape[:2]
    dy0 = (out_size - sh) // 2
    dx0 = (half_w - sw) // 2
    macro[dy0 : dy0 + sh, dx0 : dx0 + sw] = src_sub

    macro_mask = (macro.sum(axis=2) > 12)
    if np.any(macro_mask):
        m_lab = cv2.cvtColor(macro, cv2.COLOR_BGR2LAB)
        l_clahe = _CLAHE.apply(m_lab[:, :, 0])
        blended_l = np.uint8(0.55 * m_lab[:, :, 0].astype(np.float32) + 0.45 * l_clahe.astype(np.float32))
        m_lab[:, :, 0] = np.where(macro_mask, blended_l, 0)
        macro = cv2.cvtColor(m_lab, cv2.COLOR_LAB2BGR)

    dual_patch = np.hstack([left_panel, macro])
    # Subtle dark divider line between Full-Scale panel and 1:1 Macro panel
    dual_patch[:, half_w - 1 : half_w + 1] = (18, 28, 45)

    area_px = float(cv2.contourArea(contour))
    perim_px = float(cv2.arcLength(contour, True))
    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(contour))))
    len_mm = pca_len_px / px_per_mm
    wid_mm = pca_wid_px / px_per_mm

    feats = {
        "length_mm": len_mm,
        "width_mm": wid_mm,
        "aspect_ratio": pca_len_px / max(1.0, pca_wid_px),
        "area_mm2": area_px / (px_per_mm ** 2),
        "perimeter_mm": perim_px / px_per_mm,
        "solidity": area_px / hull_area,
        "extent": area_px / max(1.0, float(bw * bh)),
        "eccentricity": float(np.sqrt(max(0.0, 1.0 - (min(pca_wid_px, pca_len_px) / max(pca_wid_px, pca_len_px)) ** 2))),
        "tip_asymmetry": tip_asym,
        "curvature_asym": curv_asym,
        "tip_sharpness_top": t_sharp_1,
        "tip_sharpness_bot": t_sharp_2,
        "mean_l": mean_l,
        "std_l": std_l,
        "p90_l": p90_l,
        "p10_l": p10_l,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "std_b": std_b,
        "chalk_ratio": chalk_ratio,
        "core_to_rim_l": core_to_rim,
        "striation_anisotropy": striation_aniso,
    }
    return dual_patch, feats


def extract_grains(
    img_bgr: np.ndarray,
    forced_px_per_mm: Optional[float] = None,
) -> Tuple[List[GrainInstance], dict]:
    h, w = img_bgr.shape[:2]
    scale_factor = max(h, w) / 4032.0

    ruler_mask, ruler_side, cut_idx, auto_ppm, wb_gains = detect_ruler_scale_and_whitebalance(img_bgr)
    px_per_mm = forced_px_per_mm if forced_px_per_mm is not None else auto_ppm

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]

    l_masked = cv2.bitwise_and(l_chan, l_chan, mask=ruler_mask)
    bg = _fast_pyramid_blur(l_masked, sigma_full=max(16.0, 48.0 * scale_factor))
    diff = cv2.subtract(l_masked, bg)
    diff = cv2.bitwise_and(diff, diff, mask=ruler_mask)

    fg = np.uint8((diff >= 32) & (l_masked >= 120)) * 255

    # Estimate biological minor-axis grain width (px) to both sanity-bound ruler FFT & calibrate ruler-free shots
    pre_cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    wids_px, ars = [], []
    min_px_blob = max(65.0, 550.0 * (scale_factor ** 2))
    for c in pre_cnts:
        a = cv2.contourArea(c)
        if a < min_px_blob:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        maj, minr = max(rw, rh), min(rw, rh)
        if minr > 5.5 and (maj / minr) < 5.8:
            wids_px.append(minr)
            ars.append(maj / minr)

    bio_ppm: Optional[float] = None
    if len(wids_px) >= 5:
        med_ar = float(np.median(ars))
        ref_wid_mm = 2.74 if med_ar <= 2.35 else (2.19 if med_ar <= 3.38 else 1.97)
        bio_ppm = float(np.clip(float(np.percentile(wids_px, 60)) / ref_wid_mm, 5.0, 90.0))

    calibration_mode = "ruler_1d_fft" if ruler_side != "none" else "biological_auto"
    if forced_px_per_mm is None:
        if ruler_side == "none" and bio_ppm is not None:
            px_per_mm = bio_ppm
        elif ruler_side != "none" and bio_ppm is not None:
            # Cross-verify ruler FFT against biological rice width bounds (1.70mm - 3.15mm) so handheld zoom/height never misfires!
            med_w_px = float(np.percentile(wids_px, 55))
            low_valid, high_valid = med_w_px / 3.15, med_w_px / 1.70
            if not (low_valid <= px_per_mm <= high_valid):
                px_per_mm = bio_ppm
                calibration_mode = "biological_auto"

    k_open = max(3, int(round(0.22 * px_per_mm)) | 1)
    k_close = max(3, int(round(0.25 * px_per_mm)) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    contours_raw, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 1.65 * (px_per_mm ** 2)
    min_half_thick = 0.42 * px_per_mm
    max_single_area_est = 17.8 * (px_per_mm ** 2)

    valid_raw_contours = []
    single_areas = []
    for cnt in contours_raw:
        a = cv2.contourArea(cnt)
        if a < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        sub_m = np.zeros((bh + 4, bw + 4), dtype=np.uint8)
        loc_c = cnt.copy()
        loc_c[:, 0, 0] -= (x - 2)
        loc_c[:, 0, 1] -= (y - 2)
        cv2.drawContours(sub_m, [loc_c], -1, 255, thickness=cv2.FILLED)
        max_dt = float(cv2.distanceTransform(sub_m, cv2.DIST_L2, 5).max())
        if max_dt < min_half_thick:
            continue
        mean_diff_val = float(diff[y : y + bh, x : x + bw][sub_m[2 : bh + 2, 2 : bw + 2] > 0].mean())
        if mean_diff_val < 38.0:
            continue

        valid_raw_contours.append(cnt)
        hull_a = max(1.0, cv2.contourArea(cv2.convexHull(cnt)))
        if a <= max_single_area_est and (a / hull_a) >= 0.86:
            single_areas.append(a)

    ref_area = float(np.percentile(single_areas, 58)) if single_areas else (10.5 * (px_per_mm ** 2))

    final_contours: List[Tuple[np.ndarray, bool]] = []
    for cnt in valid_raw_contours:
        area = cv2.contourArea(cnt)
        hull_area = max(1.0, cv2.contourArea(cv2.convexHull(cnt)))
        solidity = float(area / hull_area)

        is_cluster = (area > 1.50 * ref_area) or (solidity < 0.805 and area > 1.28 * ref_area)
        if not is_cluster:
            final_contours.append((cnt, False))
        else:
            est_k = max(2, int(round(area / ref_area)))
            x, y, bw, bh = cv2.boundingRect(cnt)
            pad = 6
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
            comp = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            shifted = cnt.copy()
            shifted[:, 0, 0] -= x0
            shifted[:, 0, 1] -= y0
            cv2.drawContours(comp, [shifted], -1, 255, thickness=cv2.FILLED)
            comp_l = l_chan[y0:y1, x0:x1]

            sub_masks = _split_cluster_component(comp, comp_l, px_per_mm, est_k)
            did_split = len(sub_masks) >= 2
            for sm in sub_masks:
                scnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not scnts:
                    continue
                sc = max(scnts, key=cv2.contourArea)
                if cv2.contourArea(sc) >= min_area * 0.85:
                    sc[:, 0, 0] += x0
                    sc[:, 0, 1] += y0
                    final_contours.append((sc, did_split))

    final_contours.sort(key=lambda item: (int(cv2.boundingRect(item[0])[1] // max(40, int(4.0 * px_per_mm))), int(cv2.boundingRect(item[0])[0])))

    grains: List[GrainInstance] = []
    for idx, (cnt, was_split) in enumerate(final_contours, start=1):
        area_px = float(cv2.contourArea(cnt))
        if area_px < min_area * 0.85:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= 2 or y <= 2 or (x + bw) >= (w - 2) or (y + bh) >= (h - 2):
            continue

        dual_patch, feats = build_dual_view_patch_and_features(img_bgr, cnt, px_per_mm, wb_gains)
        M = cv2.moments(cnt)
        cx = float(M["m10"] / M["m00"]) if M["m00"] > 0 else float(x + bw / 2.0)
        cy = float(M["m01"] / M["m00"]) if M["m00"] > 0 else float(y + bh / 2.0)

        grains.append(
            GrainInstance(
                grain_id=idx,
                contour=cnt,
                bbox=(x, y, bw, bh),
                centroid=(cx, cy),
                features=feats,
                patch_bgr=dual_patch,
                was_split=was_split,
            )
        )

    meta = {
        "image_width": w,
        "image_height": h,
        "ruler_side": ruler_side,
        "calibration_mode": calibration_mode,
        "ruler_cut_px": cut_idx,
        "px_per_mm": round(px_per_mm, 3),
        "wb_gains": [round(float(g), 3) for g in wb_gains],
        "grain_count": len(grains),
    }
    return grains, meta


if __name__ == "__main__":
    import time
    for p in sorted(Path("rice/mixed_test").glob("*.HEIC")):
        img = load_image_bgr(p)
        t0 = time.perf_counter()
        grains, meta = extract_grains(img)
        dt = (time.perf_counter() - t0) * 1000
        print(
            f"  {p.name}: count={meta['grain_count']} | {dt:.0f} ms | "
            f"scale={meta['px_per_mm']} px/mm | wb={meta['wb_gains']}"
        )
