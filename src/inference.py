"""
ShweGrain-AI v2.0 Unified Dual-GPU Ensemble Inference Engine:
  - Stage 1: Pyramid Ruler 1D-FFT & White-Balance Calibration + YOLOv11s-Seg v2 + Precision Contours
  - Stage 2: Hybrid CNN + Vision Transformer Ensemble (ConvNeXt-Small on GPU 0 + Swin-Small on GPU 1)
             with Dual-Panel Horizontal Flip TTA + Saerens Empirical Bayes Mixture Calibration
  - Interactive Single-Grain Microscope & Live On-Demand Grad-CAM
  - Myanmar Rice Market Economic Fraud / Overcharge Calculator (MMK per 108-lb Bag & 100-Bag Lot)
  - Photo-Embedded Bilingual-Ready QR PDF Inspection Certificate & CSV Export
"""

from __future__ import annotations

import base64
import csv
import io
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

os.environ["YOLO_CONFIG_DIR"] = str((Path(".tools") / "ultralytics_cfg").resolve())

import numpy as np
import cv2
import joblib
import torch
import qrcode
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.lib.utils import ImageReader
from ultralytics import YOLO

from src.grain_extractor import (
    SLUG_TO_MM,
    SLUG_TO_EN,
    DEFAULT_BAG_PRICE_MMK,
    GrainInstance,
    load_image_bgr,
    extract_grains,
)
from src.models import ShweGrainNet, compute_gradcam_overlay
from src.mrf_spec import classify_mrf_kernel_size, evaluate_mrf_compliance

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _encode_jpg_b64(img_bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def flip_dual_tensor(x: torch.Tensor) -> torch.Tensor:
    """Panel-wise horizontal flip on [B, C, 224, 224] preserving [Left=Full | Right=Macro]."""
    xf = x.clone()
    xf[:, :, :, :111] = torch.flip(x[:, :, :, :111], dims=[3])
    xf[:, :, :, 113:] = torch.flip(x[:, :, :, 113:], dims=[3])
    return xf


def _tta_views_dual(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """4x Dual-Panel TTA preserving [Left=Full | Right=Macro] layout."""
    xh = flip_dual_tensor(x)
    xv = torch.flip(x, dims=[2])
    xhv = torch.flip(xh, dims=[2])
    return x, xh, xv, xhv


class ShweGrainInspector:
    def __init__(
        self,
        convnext_ckpt: Path | str = "weights/best_shwegrain_convnext_small.pt",
        swin_ckpt: Path | str = "weights/best_shwegrain_swin_small.pt",
        fallback_ckpt: Path | str = "weights/best_shwegrain_cls.pt",
        yolo_ckpt: Path | str = "weights/best_yolo_seg.pt",
    ):
        has_cuda = torch.cuda.is_available()
        n_gpus = torch.cuda.device_count() if has_cuda else 0
        self.dev0 = torch.device("cuda:0" if has_cuda else "cpu")
        self.dev1 = torch.device("cuda:1" if n_gpus >= 2 else ("cuda:0" if has_cuda else "cpu"))

        primary_path = Path(convnext_ckpt) if Path(convnext_ckpt).exists() else Path(fallback_ckpt)
        ckpt0 = torch.load(primary_path, map_location="cpu", weights_only=False)
        self.info = ckpt0["dataset_info"]
        self.slugs: List[str] = self.info["slugs"]
        self.varieties_meta: Dict[str, dict] = self.info["varieties"]
        self.feat_cols: List[str] = self.info["feature_norm"]["columns"]
        self.feat_mean = np.array(self.info["feature_norm"]["mean"], dtype=np.float32)
        self.feat_std = np.array(self.info["feature_norm"]["std"], dtype=np.float32)

        arch0 = ckpt0.get("backbone_arch", "convnext_small")
        self.model_cnn = ShweGrainNet(
            num_varieties=self.info["num_varieties"],
            morph_dim=len(self.feat_cols),
            backbone_arch=arch0,
            pretrained_backbone_path=None,
        )
        self.model_cnn.load_state_dict(ckpt0["model_state"], strict=True)
        self.model_cnn.to(self.dev0).eval()

        # Optional Swin-Small Vision Transformer second ensemble member on GPU 1!
        self.model_vit: Optional[ShweGrainNet] = None
        if Path(swin_ckpt).exists():
            ckpt1 = torch.load(swin_ckpt, map_location="cpu", weights_only=False)
            if len(ckpt1["dataset_info"]["feature_norm"]["columns"]) == len(self.feat_cols):
                self.model_vit = ShweGrainNet(
                    num_varieties=self.info["num_varieties"],
                    morph_dim=len(self.feat_cols),
                    backbone_arch=ckpt1.get("backbone_arch", "swin_small"),
                    pretrained_backbone_path=None,
                )
                self.model_vit.load_state_dict(ckpt1["model_state"], strict=True)
                self.model_vit.to(self.dev1).eval()

        self.yolo_model: Optional[YOLO] = None
        if Path(yolo_ckpt).exists():
            self.yolo_model = YOLO(str(yolo_ckpt))

        self.gbdt_model = None
        gbdt_path = Path("weights/gbdt_metrology.joblib")
        if gbdt_path.exists():
            bundle = joblib.load(gbdt_path)
            if bundle.get("columns") == self.feat_cols:
                self.gbdt_model = bundle["model"]

        # Warmup fixed batch size B=64 on both GPUs so Swin window-attention never recompiles on arbitrary grain counts!
        self._fixed_bs = 64
        if has_cuda:
            with torch.no_grad():
                dx0 = torch.zeros((self._fixed_bs, 3, 224, 224), device=self.dev0)
                dm0 = torch.zeros((self._fixed_bs, len(self.feat_cols)), device=self.dev0)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    self.model_cnn(dx0, dm0)
                torch.cuda.synchronize(self.dev0)
                if self.model_vit is not None:
                    dx1 = torch.zeros((self._fixed_bs, 3, 224, 224), device=self.dev1)
                    dm1 = torch.zeros((self._fixed_bs, len(self.feat_cols)), device=self.dev1)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        self.model_vit(dx1, dm1)
                    torch.cuda.synchronize(self.dev1)
                if self.yolo_model is not None:
                    dummy_bgr = np.zeros((768, 1024, 3), dtype=np.uint8)
                    self.yolo_model.predict(
                        dummy_bgr, imgsz=1024, conf=0.25, retina_masks=False, verbose=False,
                        device=1 if n_gpus >= 2 else 0,
                    )

    @property
    def ensemble_name(self) -> str:
        if self.model_vit is not None and self.gbdt_model is not None:
            return "Tri-Paradigm Dual-GPU Ensemble (ConvNeXt-Small + Swin-Small ViT + GBDT + YOLOv11s-Seg)"
        if self.model_vit is not None:
            return "Hybrid Dual-GPU Ensemble (ConvNeXt-Small + Swin-Small ViT + YOLOv11s-Seg)"
        return "ConvNeXt-Small + YOLOv11s-Seg"

    def _forward_single_chunk(
        self,
        xs_chunk: np.ndarray,
        ms_chunk: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        x0 = torch.from_numpy(xs_chunk).to(self.dev0)
        m0 = torch.from_numpy(ms_chunk).to(self.dev0)
        v0_list = _tta_views_dual(x0)

        with torch.no_grad():
            p_cnn = torch.zeros((x0.size(0), len(self.slugs)), device=self.dev0, dtype=torch.float32)
            b_cnn = torch.zeros((x0.size(0),), device=self.dev0, dtype=torch.float32)
            if self.dev0.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    for xv in v0_list:
                        o = self.model_cnn(xv, m0)
                        p_cnn += torch.softmax(o["variety_logits"].float(), dim=1)
                        b_cnn += torch.sigmoid(o["broken_logit"].float())
            else:
                for xv in v0_list:
                    o = self.model_cnn(xv, m0)
                    p_cnn += torch.softmax(o["variety_logits"].float(), dim=1)
                    b_cnn += torch.sigmoid(o["broken_logit"].float())
            p_cnn *= 0.25
            b_cnn *= 0.25

            if self.model_vit is not None:
                x1 = x0.to(self.dev1)
                m1 = m0.to(self.dev1)
                v1_list = _tta_views_dual(x1)
                p_vit = torch.zeros((x1.size(0), len(self.slugs)), device=self.dev1, dtype=torch.float32)
                b_vit = torch.zeros((x1.size(0),), device=self.dev1, dtype=torch.float32)
                if self.dev1.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        for xv in v1_list:
                            v = self.model_vit(xv, m1)
                            p_vit += torch.softmax(v["variety_logits"].float(), dim=1)
                            b_vit += torch.sigmoid(v["broken_logit"].float())
                else:
                    for xv in v1_list:
                        v = self.model_vit(xv, m1)
                        p_vit += torch.softmax(v["variety_logits"].float(), dim=1)
                        b_vit += torch.sigmoid(v["broken_logit"].float())
                p_vit *= 0.25
                b_vit *= 0.25

                p_ens = (0.52 * p_cnn.cpu() + 0.48 * p_vit.cpu()).numpy()
                b_ens = (0.53 * b_cnn.cpu() + 0.47 * b_vit.cpu()).numpy()
            else:
                p_ens = p_cnn.cpu().numpy()
                b_ens = b_cnn.cpu().numpy()
        return p_ens, b_ens

    def predict_batch_tensors(
        self,
        xs_np: np.ndarray,
        ms_np: np.ndarray,
        raw_feats_np: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run CNN (GPU 0) + Swin ViT (GPU 1) in fixed-shape B=64 padded chunks for zero JIT recompilation."""
        n = len(xs_np)
        bs = self._fixed_bs
        p_list, b_list = [], []
        for s in range(0, n, bs):
            xc = xs_np[s : s + bs]
            mc = ms_np[s : s + bs]
            valid_len = len(xc)
            if valid_len < bs and self.dev0.type == "cuda":
                pad_n = bs - valid_len
                xc = np.pad(xc, ((0, pad_n), (0, 0), (0, 0), (0, 0)), mode="constant")
                mc = np.pad(mc, ((0, pad_n), (0, 0)), mode="constant")
            pc, bc = self._forward_single_chunk(xc, mc)
            p_list.append(pc[:valid_len])
            b_list.append(bc[:valid_len])

        p_ens = np.concatenate(p_list, axis=0)
        b_ens = np.concatenate(b_list, axis=0)

        if self.gbdt_model is not None:
            rf = raw_feats_np if raw_feats_np is not None else (ms_np * self.feat_std[None, :] + self.feat_mean[None, :])
            p_gbdt = self.gbdt_model.predict_proba(rf).astype(np.float32)
            p_ens = 0.94 * p_ens + 0.06 * p_gbdt

        return p_ens, b_ens

    def compute_single_grain_gradcam(self, patch_bgr: np.ndarray, norm_morph: np.ndarray, target_slug: str) -> str:
        """On-demand live Grad-CAM for any grain clicked in the interactive UI microscope."""
        rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        xt = torch.from_numpy(np.transpose(rgb, (2, 0, 1))[None, ...]).to(self.dev0)
        mt = torch.from_numpy(norm_morph[None, ...]).to(self.dev0)
        t_idx = self.slugs.index(target_slug) if target_slug in self.slugs else None
        cam_bgr = compute_gradcam_overlay(self.model_cnn, xt, mt, patch_bgr, target_class=t_idx)
        pair = np.hstack([patch_bgr, cam_bgr])
        return _encode_jpg_b64(pair, quality=92)

    def inspect_image(
        self,
        img_bgr: np.ndarray,
        expected_variety_slug: Optional[str] = None,
        bag_prices_mmk: Optional[Dict[str, float]] = None,
        generate_visuals: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prices = dict(DEFAULT_BAG_PRICE_MMK)
        if bag_prices_mmk:
            prices.update(bag_prices_mmk)

        h_orig, w_orig = img_bgr.shape[:2]
        grains, seg_meta = extract_grains(img_bgr)

        yolo_det_count = 0
        if self.yolo_model is not None:
            scale_y = min(1.0, 1024.0 / max(h_orig, w_orig))
            y_in = cv2.resize(img_bgr, (int(w_orig * scale_y), int(h_orig * scale_y))) if scale_y < 1.0 else img_bgr
            y_res = self.yolo_model.predict(
                y_in, imgsz=1024, conf=0.25, iou=0.5, max_det=450, retina_masks=False, verbose=False,
                device=1 if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else (0 if torch.cuda.is_available() else "cpu"),
            )
            if y_res and y_res[0].boxes is not None:
                yolo_det_count = int(len(y_res[0].boxes))

        if not grains:
            return {
                "grain_count": 0,
                "yolo_count": yolo_det_count,
                "error": "No rice grains detected on tray.",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        n = len(grains)
        xs = np.empty((n, 3, 224, 224), dtype=np.float32)
        ms = np.empty((n, len(self.feat_cols)), dtype=np.float32)

        for i, g in enumerate(grains):
            rgb = cv2.cvtColor(g.patch_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
            xs[i] = np.transpose(rgb, (2, 0, 1))
            raw_f = np.array([float(g.features[c]) for c in self.feat_cols], dtype=np.float32)
            ms[i] = (raw_f - self.feat_mean) / self.feat_std

        raw_probs, brk_probs = self.predict_batch_tensors(xs, ms)

        # Saerens Empirical Bayes Tray-Mixture Calibration
        train_priors = np.full(len(self.slugs), 1.0 / len(self.slugs), dtype=np.float64)
        post = raw_probs.astype(np.float64).copy()
        high_conf_support = (raw_probs >= 0.78).sum(axis=0)
        for _ in range(4):
            est_prior = post.mean(axis=0)
            for c_idx in range(len(self.slugs)):
                if high_conf_support[c_idx] == 0 and est_prior[c_idx] < 0.14:
                    est_prior[c_idx] *= 0.25
            est_prior = np.clip(est_prior, 1e-4, 1.0)
            est_prior /= est_prior.sum()
            weighted = raw_probs * (est_prior / train_priors)[None, :]
            post = weighted / np.maximum(1e-8, weighted.sum(axis=1, keepdims=True))
        probs = post.astype(np.float32)

        pred_indices = probs.argmax(axis=1)
        pred_confs = probs.max(axis=1)

        if expected_variety_slug and expected_variety_slug in self.slugs:
            primary_slug = expected_variety_slug
        else:
            counts = np.bincount(pred_indices, minlength=len(self.slugs))
            primary_slug = self.slugs[int(counts.argmax())]

        primary_idx = self.slugs.index(primary_slug)
        primary_ref_len = float(self.varieties_meta[primary_slug]["ref_whole_length_mm"])
        primary_ref_area = float(self.varieties_meta[primary_slug]["ref_whole_area_mm2"])

        grain_records = []
        internal_patches: Dict[int, tuple[np.ndarray, np.ndarray]] = {}
        variety_counts = {s: 0 for s in self.slugs}
        variety_masses = {s: 0.0 for s in self.slugs}

        total_mass_mg = 0.0
        broken_count = 0
        broken_mass_mg = 0.0
        small_whole_count = 0
        small_whole_mass_mg = 0.0
        chalky_count = 0
        yellow_count = 0
        red_streaked_count = 0
        damaged_count = 0
        discolored_count = 0
        size_counts = {"head": 0, "big_broken": 0, "broken_23": 0, "small_broken": 0}
        whole_primary_lengths: List[float] = []

        for i, g in enumerate(grains):
            v_idx = int(pred_indices[i])
            v_slug = self.slugs[v_idx]
            v_conf = float(pred_confs[i])

            v_ref_len = float(self.varieties_meta[v_slug]["ref_whole_length_mm"])
            v_ref_area = float(self.varieties_meta[v_slug]["ref_whole_area_mm2"])

            # Separate TRUE fractured BROKEN kernels from:
            #   (a) naturally SMALL/MINI intact whole kernels (smooth rounded ends)
            #   (b) contact/touching grains whose flat edge came strictly from the Voronoi neighbor-separation seam!
            len_ratio = g.length_mm / max(1.0, v_ref_len)
            area_ratio = g.area_mm2 / max(1.0, v_ref_area)
            tb = float(g.features["tip_sharpness_bot"])
            ta = float(g.features["tip_asymmetry"])
            sol = float(g.features["solidity"])
            bp = float(brk_probs[i])
            was_split = bool(getattr(g, "was_split", False))

            if was_split:
                # Contact-separated grain: ignore flat Voronoi seam / slight notch (tb, ta, sol)!
                # Flag as broken ONLY if clearly a short fragment (< 0.65 length) AND genuinely small area!
                is_broken = bool((len_ratio < 0.65) and (area_ratio < 0.68))
                is_small_whole = bool((not is_broken) and (0.65 <= len_ratio < 0.77) and (area_ratio < 0.78))
            else:
                has_fracture_cut = (
                    (tb >= 0.76)
                    or (ta >= 0.25)
                    or (sol < 0.84)
                    or (len_ratio < 0.62)
                    or (bp >= 0.90 and len_ratio < 0.76 and (tb >= 0.72 or ta >= 0.20))
                )
                is_short_candidate = (len_ratio < 0.78) or (area_ratio < 0.70 and len_ratio < 0.84) or (bp >= 0.52 and len_ratio < 0.83)
                is_broken = bool(is_short_candidate and has_fracture_cut)
                is_small_whole = bool(is_short_candidate and not is_broken)

            if (is_broken or is_small_whole) and v_slug != primary_slug and (g.length_mm < 0.78 * primary_ref_len):
                prim_prob = float(probs[i, primary_idx])
                prim_ref_wid = float(self.varieties_meta[primary_slug]["ref_whole_width_mm"])
                if prim_prob >= 0.20 and abs(g.width_mm - prim_ref_wid) <= 0.45:
                    v_idx = primary_idx
                    v_slug = primary_slug
                    v_conf = prim_prob
                    v_ref_len = primary_ref_len

            # Intact mini/small whole kernels and non-broken contact grains stay counted as 'head' in MRF compliance!
            if is_small_whole or (was_split and not is_broken):
                mrf_size = "head"
            else:
                mrf_size = classify_mrf_kernel_size(g.length_mm, v_ref_len, neural_broken=(bp >= 0.52 and not was_split))
            size_counts[mrf_size] += 1
            if mrf_size == "head" and v_slug == primary_slug and not is_broken and not is_small_whole:
                whole_primary_lengths.append(g.length_mm)

            # Calibrated physical kernel weight in milligrams (mg): ellipsoid volume * starch density (~0.76)
            weight_mg = float(max(1.2, g.area_mm2 * g.width_mm * 0.76))
            total_mass_mg += weight_mg
            variety_counts[v_slug] += 1
            variety_masses[v_slug] += weight_mg

            if is_broken:
                broken_count += 1
                broken_mass_mg += weight_mg
            elif is_small_whole:
                small_whole_count += 1
                small_whole_mass_mg += weight_mg

            # Official MRF visual defect classifications (thresholds grounded in sound-white-rice CIE-LAB 99.9th percentiles)
            is_chalky = bool(v_slug != "glutinous_sticky" and g.chalk_ratio >= 0.50)
            if is_chalky:
                chalky_count += 1

            is_yellow = bool(g.mean_b >= 141.5)
            if is_yellow:
                yellow_count += 1

            is_red_streaked = bool(g.features["mean_a"] >= 131.5)
            if is_red_streaked:
                red_streaked_count += 1

            is_damaged = bool(
                g.features["p10_l"] < 175.0 or g.features["std_b"] >= 6.8 or g.features["mean_l"] < 192.0
            )
            if is_damaged:
                damaged_count += 1

            is_discolored = bool(is_yellow or is_red_streaked or is_damaged)
            if is_discolored:
                discolored_count += 1

            is_adulterant = bool(v_slug != primary_slug)
            status = (
                "adulterant"
                if is_adulterant
                else (
                    "broken"
                    if is_broken
                    else ("small_whole" if is_small_whole else ("discolored" if is_discolored else "pure_whole"))
                )
            )

            # Top-3 variety probabilities for interactive microscope popup
            top3_idx = np.argsort(probs[i])[::-1][:3]
            top3 = [
                {
                    "slug": self.slugs[int(k)],
                    "mm": SLUG_TO_MM[self.slugs[int(k)]],
                    "en": SLUG_TO_EN[self.slugs[int(k)]],
                    "prob": round(float(probs[i, int(k)]) * 100.0, 1),
                }
                for k in top3_idx
            ]

            bx, by, b_w, b_h = g.bbox
            internal_patches[g.grain_id] = (g.patch_bgr, ms[i])
            grain_records.append(
                {
                    "grain_id": g.grain_id,
                    "idx": i,
                    "variety_slug": v_slug,
                    "variety_mm": SLUG_TO_MM[v_slug],
                    "variety_en": SLUG_TO_EN[v_slug],
                    "confidence": round(v_conf * 100.0, 1),
                    "broken_prob": round(float(brk_probs[i]) * 100.0, 1),
                    "is_broken": is_broken,
                    "is_small_whole": is_small_whole,
                    "mrf_size": mrf_size,
                    "is_adulterant": is_adulterant,
                    "is_chalky": is_chalky,
                    "is_yellow": is_yellow,
                    "is_red_streaked": is_red_streaked,
                    "is_damaged": is_damaged,
                    "is_discolored": is_discolored,
                    "status": status,
                    "length_mm": round(g.length_mm, 2),
                    "width_mm": round(g.width_mm, 2),
                    "area_mm2": round(g.area_mm2, 2),
                    "aspect_ratio": round(g.aspect_ratio, 2),
                    "weight_mg": round(weight_mg, 1),
                    "chalk_pct": round(g.chalk_ratio * 100.0, 1),
                    "striation_idx": round(g.features["striation_anisotropy"], 2),
                    "norm_bbox": [
                        round(bx / float(w_orig), 5),
                        round(by / float(h_orig), 5),
                        round(b_w / float(w_orig), 5),
                        round(b_h / float(h_orig), 5),
                    ],
                    "top3": top3,
                }
            )

        if not expected_variety_slug:
            primary_slug = max(variety_counts.items(), key=lambda kv: kv[1])[0]
            for rec in grain_records:
                rec["is_adulterant"] = bool(rec["variety_slug"] != primary_slug)
                rec["status"] = (
                    "adulterant"
                    if rec["is_adulterant"]
                    else (
                        "broken"
                        if rec["is_broken"]
                        else ("small_whole" if rec.get("is_small_whole") else ("discolored" if rec["is_discolored"] else "pure_whole"))
                    )
                )

        pure_count = variety_counts[primary_slug]
        adulterant_count = n - pure_count
        purity_count_pct = round(100.0 * pure_count / n, 2)
        purity_weight_pct = round(100.0 * variety_masses[primary_slug] / max(1e-5, total_mass_mg), 2)
        adulteration_count_pct = round(100.0 - purity_count_pct, 2)
        adulteration_weight_pct = round(100.0 - purity_weight_pct, 2)

        broken_count_pct = round(100.0 * broken_count / n, 2)
        broken_weight_pct = round(100.0 * broken_mass_mg / max(1e-5, total_mass_mg), 2)
        small_whole_pct = round(100.0 * small_whole_count / n, 2)
        head_rice_pct = round(100.0 - broken_count_pct, 2)
        chalky_pct = round(100.0 * chalky_count / n, 2)
        yellow_pct = round(100.0 * yellow_count / n, 2)
        red_streaked_pct = round(100.0 * red_streaked_count / n, 2)
        damaged_pct = round(100.0 * damaged_count / n, 2)
        discolored_pct = round(100.0 * discolored_count / n, 2)

        avg_whole_len = float(np.mean(whole_primary_lengths)) if whole_primary_lengths else primary_ref_len
        mrf_compliance = evaluate_mrf_compliance(
            primary_slug=primary_slug,
            avg_whole_length_mm=avg_whole_len,
            size_counts=size_counts,
            total_grains=n,
            chalky_pct=chalky_pct,
            yellow_pct=yellow_pct,
            damaged_pct=damaged_pct,
            red_streaked_pct=red_streaked_pct,
            foreign_var_pct=adulteration_count_pct,
        )

        # Economic Valuation & Adulteration Financial Fraud Calculator (MMK per 108-lb Bag)
        claimed_price = float(prices.get(primary_slug, 130000))
        weighted_variety_price = sum(
            (variety_masses[s] / max(1e-5, total_mass_mg)) * float(prices.get(s, 110000))
            for s in self.slugs
        )
        # Apply excess broken-rice market discount (0.65% discount per 1% broken above 10% standard allowance)
        excess_broken = max(0.0, broken_weight_pct - 10.0)
        broken_discount_factor = max(0.70, 1.0 - 0.0065 * excess_broken)
        fair_bag_value = round(weighted_variety_price * broken_discount_factor)
        loss_per_bag = max(0, round(claimed_price - fair_bag_value))
        loss_per_100_bags = loss_per_bag * 100

        economics = {
            "claimed_variety_mm": SLUG_TO_MM[primary_slug],
            "claimed_bag_price_mmk": round(claimed_price),
            "fair_bag_value_mmk": fair_bag_value,
            "loss_per_bag_mmk": loss_per_bag,
            "loss_per_100_bags_mmk": loss_per_100_bags,
            "loss_pct": round(100.0 * loss_per_bag / max(1.0, claimed_price), 2),
        }

        if adulteration_count_pct > 5.0:
            grade_en = f"REJECTED / ADULTERATED ({adulteration_count_pct:.1f}% Foreign Variety)"
            grade_mm = f"အရည်အသွေးမမီ — အခြားဆန် {adulteration_count_pct:.1f}% ရောနှောနေပါသည်"
            grade_tier = "ADULTERATED"
        elif broken_count_pct <= 5.5:
            grade_en = "Myanmar Special Export Grade (5% Broken Standard)"
            grade_mm = "အထူးပို့ကုန်အဆင့်မီ (Export Grade 5% Broken)"
            grade_tier = "EXPORT_5"
        elif broken_count_pct <= 10.5:
            grade_en = "Myanmar Premium Export Grade (10% Broken Standard)"
            grade_mm = "ပို့ကုန်အဆင့်မီ (Export Grade 10% Broken)"
            grade_tier = "EXPORT_10"
        elif broken_count_pct <= 16.5:
            grade_en = "Myanmar Standard Export Grade (15% Broken Standard)"
            grade_mm = "သာမန်ပို့ကုန်အဆင့်မီ (Export Grade 15% Broken)"
            grade_tier = "EXPORT_15"
        elif broken_count_pct <= 26.0:
            grade_en = "Domestic Commercial Grade (25% Broken Standard)"
            grade_mm = "ပြည်တွင်းဈေးကွက်အဆင့် (25% Broken)"
            grade_tier = "DOMESTIC_25"
        else:
            grade_en = "Sub-Standard / High Broken Milling Lot (>25% Broken)"
            grade_mm = "ဆန်ကွဲပါဝင်နှုန်း အလွန်များနေပါသည် (ကြိတ်ခွဲစက် ပြန်လည်ချိန်ညှိရန်)"
            grade_tier = "SUB_STANDARD"

        variety_breakdown = []
        for s, cnt in sorted(variety_counts.items(), key=lambda kv: kv[1], reverse=True):
            if cnt == 0:
                continue
            variety_breakdown.append(
                {
                    "variety_slug": s,
                    "variety_mm": SLUG_TO_MM[s],
                    "variety_en": SLUG_TO_EN[s],
                    "is_primary": (s == primary_slug),
                    "count": cnt,
                    "count_pct": round(100.0 * cnt / n, 2),
                    "weight_pct": round(100.0 * variety_masses[s] / max(1e-5, total_mass_mg), 2),
                    "bag_price_mmk": round(float(prices.get(s, 110000))),
                }
            )

        foreign_strs = [
            f"{b['variety_mm']} ({b['count']} စေ့ / {b['count_pct']:.1f}%)"
            for b in variety_breakdown
            if not b["is_primary"]
        ]
        summary_mm = (
            f"စုစုပေါင်း ဆန်အစေ့ ({n}) စေ့ [နမူနာအလေးချိန် ~{total_mass_mg/1000.0:.2f} g] အား စစ်ဆေးရာ "
            f"အဓိကဆန်အမျိုးအစားမှာ 【{SLUG_TO_MM[primary_slug]}】 ({pure_count} စေ့၊ သန့်စင်မှု {purity_count_pct:.1f}%) ဖြစ်ပါသည်။ "
        )
        if foreign_strs:
            summary_mm += (
                f"သတိပေးချက် — အခြားဆန် ရောနှောမှုအနေဖြင့် {', '.join(foreign_strs)} တွေ့ရှိရပြီး "
                f"တစ်အိတ်လျှင် ခန့်မှန်းတန်ဖိုး ကျပ် {loss_per_bag:,} (အိတ် ၁၀၀ လျှင် ကျပ် {loss_per_100_bags:,}) နစ်နာနိုင်ပါသည်။ "
            )
        else:
            summary_mm += "အခြားဆန်အမျိုးအစား ရောနှောမှု လုံးဝမရှိပါ (100% မျိုးသန့်)။ "
        summary_mm += (
            f"ဆန်သားအပြည့် (Head Rice) {head_rice_pct:.1f}% နှင့် ဆန်ကွဲ (Broken Rice) {broken_count} စေ့ ({broken_count_pct:.1f}%) "
            f"ပါဝင်သဖြင့် 【{grade_mm}】 အဖြစ် သုံးသပ်အကြံပြုအပ်ပါသည်။"
        )

        # Automated Rice Mill Engineering & Trade Diagnostics (Stage 3 Decision-Support Advisor)
        diagnostics = []
        if adulteration_count_pct > 5.0:
            prim_len = float(self.varieties_meta[primary_slug]["ref_whole_length_mm"])
            foreign_slugs = [b["variety_slug"] for b in variety_breakdown if not b["is_primary"]]
            max_len_diff = max([abs(prim_len - float(self.varieties_meta[fs]["ref_whole_length_mm"])) for fs in foreign_slugs] or [0.0])
            if max_len_diff >= 1.1:
                diagnostics.append({
                    "severity": "high",
                    "title_mm": "အလျားမတူသော ဆန်ရောနှောမှု (Length-Separable Adulteration)",
                    "detail_mm": f"အဓိကဆန်နှင့် ရောနှောဆန်ကြား အလျား {max_len_diff:.1f} mm ကွာခြားသဖြင့် ဆန်စက်ရှိ Indented Cylinder Grader (ဆန်လုံးရွေးစက်) ဖြင့် ပြန်လည်သန့်စင်ခွဲထုတ်နိုင်ပါသည်။",
                })
            else:
                diagnostics.append({
                    "severity": "critical",
                    "title_mm": "အရွယ်တူ ဆန်ရှည်ချင်း ရောနှောထားမှု (Same-Length Blending Alert!)",
                    "detail_mm": f"အလျားတူ ဆန်အမျိုးအစားချင်း ({max_len_diff:.2f} mm သာကွာ) ရောနှောထားသဖြင့် သာမန်ဆန်ခါ/စက်ဖြင့် ခွဲထုတ်မရနိုင်ပါ။ အမှန်တကယ်တန်ဖိုး ကျပ် {fair_bag_value:,}/အိတ် ဖြင့်သာ ဈေးညှိဝယ်ယူသင့်ပါသည်။",
                })
        else:
            diagnostics.append({
                "severity": "good",
                "title_mm": "မျိုးသန့်စင်မှု စံချိန်မီ (Verified Varietal Purity >= 95%)",
                "detail_mm": f"{SLUG_TO_MM[primary_slug]} မျိုးသန့်စင်မှု {purity_count_pct:.1f}% ရှိသဖြင့် ပြည်ပပို့ကုန်နှင့် အထူးတန်း ဈေးကွက်စံနှုန်း ကိုက်ညီပါသည်။",
            })

        if broken_count_pct > 15.0:
            diagnostics.append({
                "severity": "warn",
                "title_mm": "ဆန်ကွဲနှုန်း မြင့်မားနေခြင်း — ကြိတ်ခွဲစက် ချိန်ညှိရန် (Milling Optimization)",
                "detail_mm": f"ဆန်ကွဲ {broken_count_pct:.1f}% ရှိနေပါသည်။ စပါးအစိုဓာတ် 14.0% ရှိ/မရှိ စစ်ဆေးပြီး Rubber-Roll Huller (ရာဘာလုံး) အကွာအဝေးကို 0.5–0.7 mm သို့ ပြန်ချဲ့ရန်နှင့် Whitener ဖိအားလျှော့ရန် အကြံပြုပါသည်။",
            })
        elif broken_count_pct > 5.5:
            diagnostics.append({
                "severity": "info",
                "title_mm": "ပုံမှန် ကြိတ်ခွဲမှုအဆင့် (Standard Milling Yield)",
                "detail_mm": f"ဆန်ကွဲနှုန်း {broken_count_pct:.1f}% သည် ပို့ကုန် 10%–15% Broken စံနှုန်းအတွင်း ရှိပါသည်။ Special 5% အဆင့်ရရန် Length Grader ထပ်မံဖြတ်သန်းနိုင်ပါသည်။",
            })

        if chalky_pct > 6.0 and primary_slug not in ("glutinous_sticky", "shwebo_pawsan"):
            diagnostics.append({
                "severity": "info",
                "title_mm": f"ဗိုက်ဖြူစေ့ MRF စံနှုန်းထက် ကျော်လွန်နေခြင်း (Chalky {chalky_pct:.1f}% > 6.0% Max)",
                "detail_mm": "MRF ပို့ကုန်စံနှုန်း (5%–15% Broken) တွင် ဗိုက်ဖြူစေ့ 6.0% Max (25% Grade တွင် 8.0%) သာ ခွင့်ပြုထားပါသည်။ Polishing ဖိအား လျှော့ချကြိတ်ခွဲသင့်ပါသည်။",
            })
        if yellow_pct > 0.5:
            diagnostics.append({
                "severity": "warn",
                "title_mm": f"အဝါစေ့ MRF စံနှုန်းထက် များနေခြင်း (Yellow {yellow_pct:.1f}% > 0.5% Max)",
                "detail_mm": "MRF အထူးတန်းတွင် အဝါစေ့ 0.5% Max သာ ခွင့်ပြုထားပါသည်။ Color Sortexer စက် ဖြတ်သန်းရန်နှင့် အစိုဓာတ် 14.0% အောက် ထိန်းရန် အကြံပြုပါသည်။",
            })
        if red_streaked_pct > 2.0:
            diagnostics.append({
                "severity": "warn",
                "title_mm": f"အနီစေ့/အနီစင်းပါစေ့ သတိပေးချက် (Red/Streaked {red_streaked_pct:.1f}% > 2.0% Max)",
                "detail_mm": "MRF စံနှုန်း (2.0% Max for 5%–10% Grade) ထက် ကျော်လွန်နေသဖြင့် Whitener အဆင့် ပိုမိုတိုက်ချွတ်ရန် သို့မဟုတ် Sortex လုပ်ရန် အကြံပြုပါသည်။",
            })
        if damaged_pct > 2.0:
            diagnostics.append({
                "severity": "warn",
                "title_mm": f"ပျက်စီး/အရောင်ပျက်စေ့ သတိပေးချက် (Damaged {damaged_pct:.1f}% > 2.0% Max)",
                "detail_mm": "MRF စံနှုန်း (2.0% Max) ထက် ကျော်လွန်နေသဖြင့် သိုလှောင်ရုံ လေဝင်လေထွက်၊ ပိုးမွှားနှင့် အစိုဓာတ် စစ်ဆေးသင့်ပါသည်။",
            })

        # Measure pure AI & CV latency BEFORE optional Grad-CAM gallery rendering
        core_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        annotated_b64 = ""
        original_b64 = ""
        gradcam_cards = []
        if generate_visuals:
            scale_o = min(1.0, 1800.0 / max(h_orig, w_orig))
            orig_resized = cv2.resize(img_bgr, (int(w_orig * scale_o), int(h_orig * scale_o)), interpolation=cv2.INTER_AREA)
            original_b64 = _encode_jpg_b64(orig_resized, quality=86)
            annotated_bgr = self._draw_annotated_tray(img_bgr, grains, grain_records)
            annotated_b64 = _encode_jpg_b64(annotated_bgr, quality=87)
            x_t0 = torch.from_numpy(xs).to(self.dev0)
            m_t0 = torch.from_numpy(ms).to(self.dev0)
            gradcam_cards = self._build_gradcam_gallery(grains, grain_records, x_t0, m_t0)

        avg_len = round(float(np.mean([g.length_mm for g in grains])), 2)
        avg_wid = round(float(np.mean([g.width_mm for g in grains])), 2)

        return {
            "inspection_id": "SG2-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4].upper(),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "ensemble_arch": self.ensemble_name,
            "latency_ms": core_latency_ms,
            "grain_count": n,
            "yolo_count": yolo_det_count if yolo_det_count > 0 else n,
            "sample_weight_g": round(total_mass_mg / 1000.0, 2),
            "px_per_mm": seg_meta["px_per_mm"],
            "calibration_mode": seg_meta.get("calibration_mode", "ruler_1d_fft"),
            "wb_gains": seg_meta["wb_gains"],
            "ruler_side": seg_meta["ruler_side"],
            "primary_variety_slug": primary_slug,
            "primary_variety_mm": SLUG_TO_MM[primary_slug],
            "primary_variety_en": SLUG_TO_EN[primary_slug],
            "purity_count_pct": purity_count_pct,
            "purity_weight_pct": purity_weight_pct,
            "adulteration_count_pct": adulteration_count_pct,
            "adulteration_weight_pct": adulteration_weight_pct,
            "adulterant_count": adulterant_count,
            "head_rice_pct": head_rice_pct,
            "broken_count": broken_count,
            "broken_count_pct": broken_count_pct,
            "broken_weight_pct": broken_weight_pct,
            "small_whole_count": small_whole_count,
            "small_whole_pct": small_whole_pct,
            "chalky_count": chalky_count,
            "chalky_pct": chalky_pct,
            "yellow_count": yellow_count,
            "yellow_pct": yellow_pct,
            "red_streaked_count": red_streaked_count,
            "red_streaked_pct": red_streaked_pct,
            "damaged_count": damaged_count,
            "damaged_pct": damaged_pct,
            "discolored_count": discolored_count,
            "discolored_pct": discolored_pct,
            "avg_length_mm": avg_len,
            "avg_width_mm": avg_wid,
            "avg_whole_length_mm": round(avg_whole_len, 2),
            "broken_cutoff_mm": round(0.765 * primary_ref_len, 2),
            "broken_23_cutoff_mm": round((2.0 / 3.0) * primary_ref_len, 2),
            "ref_whole_length_mm": round(primary_ref_len, 2),
            "mrf_compliance": mrf_compliance,
            "grade_tier": grade_tier,
            "grade_en": grade_en,
            "grade_mm": grade_mm,
            "economics": economics,
            "diagnostics": diagnostics,
            "summary_mm": summary_mm,
            "variety_breakdown": variety_breakdown,
            "grains": grain_records,
            "original_image_b64": original_b64,
            "annotated_image_b64": annotated_b64,
            "gradcam_cards": gradcam_cards,
            "_internal_patches": internal_patches,
        }

    def _draw_annotated_tray(
        self,
        img_bgr: np.ndarray,
        grains: List[GrainInstance],
        records: List[dict],
    ) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        scale = min(1.0, 1800.0 / max(h, w))
        canvas = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        overlay = canvas.copy()

        palette = {
            "pure_whole": (110, 225, 45),
            "small_whole": (235, 160, 40),
            "adulterant": (60, 45, 250),
            "broken": (20, 195, 255),
            "discolored": (30, 125, 255),
        }

        for g, rec in zip(grains, records):
            cnt = (g.contour.astype(np.float32) * scale).astype(np.int32)
            color = palette.get(rec["status"], (110, 225, 45))
            cv2.drawContours(overlay, [cnt], -1, color, thickness=cv2.FILLED)

        vis = cv2.addWeighted(overlay, 0.34, canvas, 0.66, 0)

        for g, rec in zip(grains, records):
            cnt = (g.contour.astype(np.float32) * scale).astype(np.int32)
            color = palette.get(rec["status"], (110, 225, 45))
            thick = 3 if rec["status"] in ("adulterant", "broken", "small_whole") else 2
            cv2.drawContours(vis, [cnt], -1, color, thickness=thick, lineType=cv2.LINE_AA)

            cx = int(g.centroid[0] * scale)
            cy = int(g.centroid[1] * scale)
            if rec["status"] in ("adulterant", "broken", "small_whole"):
                tag = (
                    f"!{rec['variety_en'].split()[0]}"
                    if rec["status"] == "adulterant"
                    else (f"MINI {rec['length_mm']:.1f}mm" if rec["status"] == "small_whole" else f"BRK {rec['length_mm']:.1f}mm")
                )
                cv2.putText(vis, tag, (max(4, cx - 28), max(16, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, tag, (max(4, cx - 28), max(16, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        return vis

    def _build_gradcam_gallery(
        self,
        grains: List[GrainInstance],
        records: List[dict],
        x_tensor: torch.Tensor,
        m_tensor: torch.Tensor,
    ) -> List[dict]:
        adulterants = sorted([r for r in records if r["is_adulterant"]], key=lambda r: r["confidence"], reverse=True)
        brokens = sorted([r for r in records if r["is_broken"] and not r["is_adulterant"]], key=lambda r: r["broken_prob"], reverse=True)
        pures = sorted([r for r in records if r["status"] == "pure_whole"], key=lambda r: r["confidence"], reverse=True)

        picks = adulterants[:2] + brokens[:2] + pures[:2]
        if len(picks) < 6:
            used = {p["grain_id"] for p in picks}
            for r in pures + adulterants + brokens:
                if r["grain_id"] not in used:
                    picks.append(r)
                    used.add(r["grain_id"])
                if len(picks) >= 6:
                    break

        selected = []
        for rec in picks[:6]:
            i = rec["idx"]
            g = grains[i]
            target_cls = self.slugs.index(rec["variety_slug"])
            cam_bgr = compute_gradcam_overlay(
                self.model_cnn, x_tensor[i : i + 1], m_tensor[i : i + 1], g.patch_bgr, target_class=target_cls
            )
            pair = np.hstack([g.patch_bgr, cam_bgr])
            selected.append(
                {
                    "grain_id": rec["grain_id"],
                    "status": rec["status"],
                    "variety_mm": rec["variety_mm"],
                    "variety_en": rec["variety_en"],
                    "confidence": rec["confidence"],
                    "is_broken": rec["is_broken"],
                    "length_mm": rec["length_mm"],
                    "width_mm": rec["width_mm"],
                    "weight_mg": rec["weight_mg"],
                    "pair_b64": _encode_jpg_b64(pair, quality=90),
                }
            )
        return selected


def generate_grains_csv(result: Dict[str, Any]) -> str:
    """Export per-grain morphological, purity, and defect table as UTF-8-SIG CSV for Excel."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Grain_ID", "Variety_MM", "Variety_EN", "Confidence_%", "Status",
        "MRF_Size_Class", "Is_Broken", "Is_Small_Whole", "Is_Adulterant", "Is_Chalky", "Is_Yellow",
        "Is_Red_Streaked", "Is_Damaged", "Length_mm", "Width_mm", "Area_mm2",
        "Aspect_Ratio", "Est_Weight_mg", "Chalk_%", "Striation_Index",
    ])
    for g in result.get("grains", []):
        writer.writerow([
            g["grain_id"], g["variety_mm"], g["variety_en"], g["confidence"], g["status"],
            g.get("mrf_size", ""), g["is_broken"], g.get("is_small_whole", False), g["is_adulterant"], g.get("is_chalky", False),
            g.get("is_yellow", False), g.get("is_red_streaked", False), g.get("is_damaged", False),
            g["length_mm"], g["width_mm"], g["area_mm2"],
            g["aspect_ratio"], g["weight_mg"], g["chalk_pct"], g["striation_idx"],
        ])
    return "\ufeff" + buf.getvalue()


def generate_certificate_pdf(result: Dict[str, Any]) -> bytes:
    """Generate Photo-Embedded Export Inspection Certificate PDF with QR Verification & Economic Analysis."""
    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf, pagesize=A4)
    width, height = A4

    # Header (Clean Paddy-Forest-Green Academic Certificate matching Web Workbench)
    c.setFillColor(colors.HexColor("#1B4332"))
    c.rect(0, height - 86, width, 86, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 15.2)
    c.drawString(36, height - 35, "SHWEGRAIN-AI | MRF-ALIGNED GRAIN INSPECTION CERTIFICATE")
    c.setFillColor(colors.HexColor("#D8F3DC"))
    c.setFont("Helvetica", 8.8)
    c.drawString(36, height - 52, f"Reference Standard: Myanmar Rice Federation (myanmarricefederation.org/rice-specification/)")
    c.drawString(36, height - 67, f"Certificate ID: {result['inspection_id']}   |   Date: {result['timestamp']}   |   100% Offline Edge AI")

    # QR Code
    econ = result.get("economics", {})
    mrf = result.get("mrf_compliance", {})
    sf = mrf.get("size_fractions", {})
    qr_payload = (
        f"ID:{result['inspection_id']}|Primary:{result['primary_variety_en']}|"
        f"Class:{mrf.get('variety_code','')}|Purity:{result['purity_count_pct']}%|"
        f"MRF_Brk23:{sf.get('broken_23_pct',0)}%|MRF_Rec:{mrf.get('recommended_grade','')}|"
        f"FairVal:{econ.get('fair_bag_value_mmk', 0)}MMK"
    )
    qr_img = qrcode.make(qr_payload)
    qr_buf = io.BytesIO()
    qr_img.save(qr_buf, format="PNG")
    qr_buf.seek(0)
    c.drawImage(ImageReader(qr_buf), width - 110, height - 172, width=74, height=74)

    # Verdict Summary
    y = height - 108
    c.setFillColor(colors.HexColor("#1E293B"))
    c.setFont("Helvetica-Bold", 11.2)
    c.drawString(36, y, f"Primary Variety: {result['primary_variety_en']}  [{mrf.get('variety_class_en', '')}]")
    y -= 15
    c.setFont("Helvetica", 8.9)
    c.setFillColor(colors.HexColor("#475569"))
    c.drawString(36, y, f"Length Class: {mrf.get('length_class_en', '')}  |  Mass: ~{result.get('sample_weight_g', 0)} g  |  {result['grain_count']} Kernels")
    y -= 16
    verdict_col = colors.HexColor("#B91C1C") if result["grade_tier"] in ("ADULTERATED", "SUB_STANDARD") else colors.HexColor("#1B4332")
    c.setFillColor(verdict_col)
    c.setFont("Helvetica-Bold", 9.6)
    c.drawString(36, y, f"Verdict: {result['grade_en']}")
    y -= 13
    c.setFont("Helvetica-Bold", 9.2)
    c.drawString(36, y, f"MRF Recommended Optical Grade: {mrf.get('recommended_grade', 'N/A')}")

    # Section 1: Quantitative Summary
    y -= 22
    c.setFillColor(colors.HexColor("#1B4332"))
    c.setFont("Helvetica-Bold", 9.8)
    c.drawString(36, y, "1. QUANTITATIVE KERNEL COMPOSITION & ECONOMIC VALUATION")
    y -= 6
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.line(36, y, width - 36, y)

    rows = [
        ("Scale Calibration & Speed", f"{result['px_per_mm']} px/mm ({result.get('calibration_mode','ruler_1d_fft')})  |  {result['latency_ms']} ms"),
        ("Mean Unbroken / All Size", f"Whole: {result.get('avg_whole_length_mm', result['avg_length_mm'])} mm  |  All: {result['avg_length_mm']} x {result['avg_width_mm']} mm"),
        ("Variety Purity (Count / Weight)", f"{result['purity_count_pct']}%  /  {result['purity_weight_pct']}%  (Foreign: {result['adulteration_count_pct']}%)"),
        ("MRF Size Fractions (Count %)", f"Head (>=3/4): {sf.get('head_pct',0)}%  |  Big Brk (2/3-3/4): {sf.get('big_broken_pct',0)}%  |  Brk (<2/3): {sf.get('broken_23_pct',0)}%"),
        ("ISO 7301 Broken (<3/4 Basis)", f"Broken: {result['broken_count_pct']}% ({result['broken_count']})  |  Small Intact: {result.get('small_whole_pct',0)}% ({result.get('small_whole_count',0)})"),
        ("Bag Valuation (108-lb Bag)", f"Claimed: {econ.get('claimed_bag_price_mmk', 0):,} MMK  ->  Fair Value: {econ.get('fair_bag_value_mmk', 0):,} MMK  (Loss: {econ.get('loss_per_bag_mmk', 0):,} MMK)"),
    ]
    c.setFont("Helvetica", 8.9)
    for lbl, val in rows:
        y -= 14.5
        c.setFillColor(colors.HexColor("#475569"))
        c.drawString(42, y, lbl)
        c.setFillColor(colors.HexColor("#1E293B"))
        c.setFont("Helvetica-Bold", 8.9)
        c.drawString(218, y, val)
        c.setFont("Helvetica", 8.9)

    # Section 2: Official MRF Specification Compliance Table (10% / 15% / 25% Reference Columns)
    y -= 20
    c.setFillColor(colors.HexColor("#1B4332"))
    c.setFont("Helvetica-Bold", 9.8)
    c.drawString(36, y, "2. MYANMAR RICE FEDERATION (MRF) DEFECT ALLOWANCE COMPLIANCE CHECK")
    y -= 6
    c.line(36, y, width - 36, y)

    y -= 14
    c.setFillColor(colors.HexColor("#F1F5F9"))
    c.rect(36, y - 3, width - 72, 14, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#1E293B"))
    c.setFont("Helvetica-Bold", 8.3)
    c.drawString(42, y, "MRF Parameter")
    c.drawString(205, y, "Measured")
    c.drawString(278, y, "5% Max")
    c.drawString(338, y, "10% Max")
    c.drawString(402, y, "15% Max")
    c.drawString(466, y, "25% Max")
    c.drawString(520, y, "5% Status")

    g5 = mrf.get("grades", {}).get("5%", {})
    g10 = mrf.get("grades", {}).get("10%", {})
    g15 = mrf.get("grades", {}).get("15%", {})
    g25 = mrf.get("grades", {}).get("25%", {})
    c.setFont("Helvetica", 8.3)
    for idx_chk, chk in enumerate(g5.get("checks", [])):
        y -= 13.5
        c.setFillColor(colors.HexColor("#1E293B"))
        c.drawString(42, y, chk["param_en"])
        c.setFont("Helvetica-Bold", 8.3)
        c.drawString(205, y, f"{chk['measured']:.2f}%")
        c.setFont("Helvetica", 8.3)
        c.drawString(278, y, f"{chk['limit']:.1f}%")
        c.drawString(338, y, f"{g10['checks'][idx_chk]['limit']:.1f}%")
        c.drawString(402, y, f"{g15['checks'][idx_chk]['limit']:.1f}%")
        c.drawString(466, y, f"{g25['checks'][idx_chk]['limit']:.1f}%")
        is_ok = chk["pass"]
        c.setFillColor(colors.HexColor("#1B4332") if is_ok else colors.HexColor("#B91C1C"))
        c.setFont("Helvetica-Bold", 8.2)
        c.drawString(520, y, "PASS" if is_ok else "EXCEEDS")
        c.setFont("Helvetica", 8.3)

    y -= 13.5
    c.setFillColor(colors.HexColor("#64748B"))
    c.setFont("Helvetica-Oblique", 7.6)
    c.drawString(42, y, "Lab/Manual MRF parameters (not optically inferred): Moisture <= 14.0% (Meter/NIR)  |  Paddy <= 10-30 pcs/kg  |  Foreign Matter <= 0.5-1.0%")

    # Section 3: Variety Composition
    y -= 18
    c.setFillColor(colors.HexColor("#1B4332"))
    c.setFont("Helvetica-Bold", 9.8)
    c.drawString(36, y, "3. DETECTED VARIETY COMPOSITION")
    y -= 6
    c.line(36, y, width - 36, y)
    c.setFont("Helvetica", 8.7)
    for b in result["variety_breakdown"][:5]:
        y -= 13.5
        role = "[PRIMARY]" if b["is_primary"] else "[FOREIGN]"
        c.setFillColor(colors.HexColor("#1B4332") if b["is_primary"] else colors.HexColor("#B91C1C"))
        c.drawString(42, y, f"{b['variety_en']} {role}")
        c.setFillColor(colors.HexColor("#1E293B"))
        c.drawString(218, y, f"{b['count']} grains  |  Count: {b['count_pct']}%  |  Weight: {b['weight_pct']}%  |  Ref: {b.get('bag_price_mmk', 0):,} MMK")

    # Section 4: Embedded Annotated Tray Photo
    b64_img = result.get("annotated_image_b64", "")
    if b64_img and "," in b64_img and y > 130:
        y -= 18
        c.setFont("Helvetica-Bold", 9.8)
        c.setFillColor(colors.HexColor("#1B4332"))
        c.drawString(36, y, "4. VISUAL EVIDENCE (GREEN=WHOLE, BLUE=SMALL WHOLE, RED=FOREIGN, GOLD=BROKEN)")
        img_bytes = base64.b64decode(b64_img.split(",", 1)[1])
        img_reader = ImageReader(io.BytesIO(img_bytes))
        iw, ih = img_reader.getSize()
        avail_h = max(90, y - 56)
        avail_w = width - 72
        scale_f = min(avail_w / float(iw), avail_h / float(ih))
        dw, dh = iw * scale_f, ih * scale_f
        c.drawImage(img_reader, 36 + (avail_w - dw) / 2.0, y - dh - 8, width=dw, height=dh)

    c.setFillColor(colors.HexColor("#64748B"))
    c.setFont("Helvetica-Oblique", 7.0)
    c.drawString(36, 28, "Human-in-the-Loop Decision-Support Prototype aligned with Myanmar Rice Federation (MRF) specifications. Final trade grading requires authorized human inspection.")
    c.showPage()
    c.save()
    return buf.getvalue()
