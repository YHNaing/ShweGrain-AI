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
        x0_f = flip_dual_tensor(x0)

        with torch.no_grad():
            if self.dev0.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    o1 = self.model_cnn(x0, m0)
                    o2 = self.model_cnn(x0_f, m0)
            else:
                o1 = self.model_cnn(x0, m0)
                o2 = self.model_cnn(x0_f, m0)

            p_cnn = 0.5 * (torch.softmax(o1["variety_logits"].float(), dim=1) + torch.softmax(o2["variety_logits"].float(), dim=1))
            b_cnn = 0.5 * (torch.sigmoid(o1["broken_logit"].float()) + torch.sigmoid(o2["broken_logit"].float()))

            if self.model_vit is not None:
                x1 = x0.to(self.dev1)
                m1 = m0.to(self.dev1)
                x1_f = x0_f.to(self.dev1)
                if self.dev1.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        v1 = self.model_vit(x1, m1)
                        v2 = self.model_vit(x1_f, m1)
                else:
                    v1 = self.model_vit(x1, m1)
                    v2 = self.model_vit(x1_f, m1)
                p_vit = 0.5 * (torch.softmax(v1["variety_logits"].float(), dim=1) + torch.softmax(v2["variety_logits"].float(), dim=1))
                b_vit = 0.5 * (torch.sigmoid(v1["broken_logit"].float()) + torch.sigmoid(v2["broken_logit"].float()))

                p_ens = (0.53 * p_cnn.cpu() + 0.47 * p_vit.cpu()).numpy()
                b_ens = (0.54 * b_cnn.cpu() + 0.46 * b_vit.cpu()).numpy()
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
        chalky_count = 0
        discolored_count = 0

        for i, g in enumerate(grains):
            v_idx = int(pred_indices[i])
            v_slug = self.slugs[v_idx]
            v_conf = float(pred_confs[i])

            v_ref_len = float(self.varieties_meta[v_slug]["ref_whole_length_mm"])
            v_ref_area = float(self.varieties_meta[v_slug]["ref_whole_area_mm2"])

            # ISO 7301 length (<75%) + area loss (<73% of whole kernel area catches diagonal/longitudinal fractures!)
            iso_short_pred = (g.length_mm < 0.765 * v_ref_len) or (g.area_mm2 < 0.73 * v_ref_area)
            iso_short_prim = (g.length_mm < 0.765 * primary_ref_len) or (g.area_mm2 < 0.73 * primary_ref_area)
            neural_brk = float(brk_probs[i]) >= 0.45
            big_fracture = (g.length_mm < 0.84 * v_ref_len) and (
                float(brk_probs[i]) >= 0.28 or g.tip_asymmetry >= 0.23 or g.area_mm2 < 0.78 * v_ref_area
            )
            is_broken = bool(iso_short_pred or (neural_brk and g.length_mm < 0.83 * v_ref_len) or big_fracture)

            if is_broken and v_slug != primary_slug and iso_short_prim:
                prim_prob = float(probs[i, primary_idx])
                prim_ref_wid = float(self.varieties_meta[primary_slug]["ref_whole_width_mm"])
                if prim_prob >= 0.20 and abs(g.width_mm - prim_ref_wid) <= 0.45:
                    v_idx = primary_idx
                    v_slug = primary_slug
                    v_conf = prim_prob

            # Calibrated physical kernel weight in milligrams (mg): ellipsoid volume * starch density (~0.76)
            weight_mg = float(max(1.2, g.area_mm2 * g.width_mm * 0.76))
            total_mass_mg += weight_mg
            variety_counts[v_slug] += 1
            variety_masses[v_slug] += weight_mg

            if is_broken:
                broken_count += 1
                broken_mass_mg += weight_mg

            is_chalky = bool(v_slug != "glutinous_sticky" and g.chalk_ratio >= 0.42)
            if is_chalky:
                chalky_count += 1

            is_discolored = bool(g.mean_b >= 144.5)
            if is_discolored:
                discolored_count += 1

            is_adulterant = bool(v_slug != primary_slug)
            status = (
                "adulterant"
                if is_adulterant
                else ("broken" if is_broken else ("discolored" if is_discolored else "pure_whole"))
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
                    "is_adulterant": is_adulterant,
                    "is_chalky": is_chalky,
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
                    else ("broken" if rec["is_broken"] else ("discolored" if rec["is_discolored"] else "pure_whole"))
                )

        pure_count = variety_counts[primary_slug]
        adulterant_count = n - pure_count
        purity_count_pct = round(100.0 * pure_count / n, 2)
        purity_weight_pct = round(100.0 * variety_masses[primary_slug] / max(1e-5, total_mass_mg), 2)
        adulteration_count_pct = round(100.0 - purity_count_pct, 2)
        adulteration_weight_pct = round(100.0 - purity_weight_pct, 2)

        broken_count_pct = round(100.0 * broken_count / n, 2)
        broken_weight_pct = round(100.0 * broken_mass_mg / max(1e-5, total_mass_mg), 2)
        head_rice_pct = round(100.0 - broken_count_pct, 2)
        chalky_pct = round(100.0 * chalky_count / n, 2)
        discolored_pct = round(100.0 * discolored_count / n, 2)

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

        if chalky_pct > 18.0:
            diagnostics.append({
                "severity": "info",
                "title_mm": "ဗိုက်ဖြူစေ့ ပါဝင်မှု သတိပြုရန် (High Chalkiness Notice)",
                "detail_mm": f"ဗိုက်ဖြူစေ့ {chalky_pct:.1f}% တွေ့ရှိရသဖြင့် ကြိတ်ခွဲချိန် အက်ကွဲလွယ်နိုင်ပါသည်။ Polishing ဖိအား လျှော့ချကြိတ်ခွဲသင့်ပါသည်။",
            })
        if discolored_pct > 2.5:
            diagnostics.append({
                "severity": "warn",
                "title_mm": "အပူလောင်/အရောင်ပျက်စေ့ သတိပေးချက် (Moisture & Heat Damage)",
                "detail_mm": f"အရောင်ပျက်စေ့ {discolored_pct:.1f}% တွေ့ရသဖြင့် သိုလှောင်ရုံ လေဝင်လေထွက်နှင့် အစိုဓာတ် စစ်ဆေးသင့်ပါသည်။",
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
            "chalky_count": chalky_count,
            "chalky_pct": chalky_pct,
            "discolored_count": discolored_count,
            "discolored_pct": discolored_pct,
            "avg_length_mm": avg_len,
            "avg_width_mm": avg_wid,
            "broken_cutoff_mm": round(0.765 * primary_ref_len, 2),
            "ref_whole_length_mm": round(primary_ref_len, 2),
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
            thick = 3 if rec["status"] in ("adulterant", "broken") else 2
            cv2.drawContours(vis, [cnt], -1, color, thickness=thick, lineType=cv2.LINE_AA)

            cx = int(g.centroid[0] * scale)
            cy = int(g.centroid[1] * scale)
            if rec["status"] in ("adulterant", "broken"):
                tag = f"!{rec['variety_en'].split()[0]}" if rec["status"] == "adulterant" else f"BRK {rec['length_mm']:.1f}mm"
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
        "Is_Broken", "Is_Adulterant", "Length_mm", "Width_mm", "Area_mm2",
        "Aspect_Ratio", "Est_Weight_mg", "Chalk_%", "Striation_Index",
    ])
    for g in result.get("grains", []):
        writer.writerow([
            g["grain_id"], g["variety_mm"], g["variety_en"], g["confidence"], g["status"],
            g["is_broken"], g["is_adulterant"], g["length_mm"], g["width_mm"], g["area_mm2"],
            g["aspect_ratio"], g["weight_mg"], g["chalk_pct"], g["striation_idx"],
        ])
    return "\ufeff" + buf.getvalue()


def generate_certificate_pdf(result: Dict[str, Any]) -> bytes:
    """Generate Photo-Embedded Export Inspection Certificate PDF with QR Verification & Economic Analysis."""
    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf, pagesize=A4)
    width, height = A4

    # Header
    c.setFillColor(colors.HexColor("#091120"))
    c.rect(0, height - 92, width, 92, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#10B981"))
    c.setFont("Helvetica-Bold", 19)
    c.drawString(36, height - 38, "SHWEGRAIN-AI v2.0 | OFFICIAL GRAIN INSPECTION CERTIFICATE")
    c.setFillColor(colors.HexColor("#CBD5E1"))
    c.setFont("Helvetica", 9.5)
    c.drawString(36, height - 56, f"Architecture: {result.get('ensemble_arch', 'Hybrid CNN-ViT Ensemble')}")
    c.drawString(36, height - 72, f"Certificate ID: {result['inspection_id']}   |   Date: {result['timestamp']}   |   100% Offline Edge AI")

    # QR Code
    econ = result.get("economics", {})
    qr_payload = (
        f"ID:{result['inspection_id']}|Primary:{result['primary_variety_en']}|"
        f"Purity:{result['purity_count_pct']}%|Broken:{result['broken_count_pct']}%|"
        f"FairVal:{econ.get('fair_bag_value_mmk', 0)}MMK|Grade:{result['grade_tier']}"
    )
    qr_img = qrcode.make(qr_payload)
    qr_buf = io.BytesIO()
    qr_img.save(qr_buf, format="PNG")
    qr_buf.seek(0)
    c.drawImage(ImageReader(qr_buf), width - 126, height - 198, width=90, height=90)

    # Verdict Summary
    y = height - 122
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 12.5)
    c.drawString(36, y, f"Primary Variety: {result['primary_variety_en']}   (Sample Mass: ~{result.get('sample_weight_g', 0)} g)")
    y -= 20
    verdict_col = colors.HexColor("#DC2626") if result["grade_tier"] in ("ADULTERATED", "SUB_STANDARD") else colors.HexColor("#059669")
    c.setFillColor(verdict_col)
    c.setFont("Helvetica-Bold", 11.5)
    c.drawString(36, y, f"Verdict: {result['grade_en']}")

    # Metrics Table
    y -= 28
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 10.5)
    c.drawString(36, y, "1. QUANTITATIVE QUALITY & ECONOMIC VALUATION (ISO 7301 / MYANMAR STANDARD)")
    y -= 7
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.line(36, y, width - 36, y)

    rows = [
        ("Kernels Inspected & GPU Speed", f"{result['grain_count']} kernels  |  Core AI Latency: {result['latency_ms']} ms"),
        ("Optical Ruler Calibration", f"{result['px_per_mm']} px/mm (Side: {result['ruler_side']})"),
        ("Mean Kernel Size", f"{result['avg_length_mm']} mm (L) x {result['avg_width_mm']} mm (W)"),
        ("Variety Purity (Count / Weight)", f"{result['purity_count_pct']}%  /  {result['purity_weight_pct']}%"),
        ("Foreign Adulteration", f"{result['adulteration_count_pct']}% ({result['adulterant_count']} foreign kernels)"),
        ("Head Rice vs Broken (<75% Ref)", f"Head Rice: {result['head_rice_pct']}%  |  Broken: {result['broken_count_pct']}% ({result['broken_count']} kernels)"),
        ("Market Valuation (Per 108-lb Bag)", f"Claimed Pure: {econ.get('claimed_bag_price_mmk', 0):,} MMK  ->  Fair Blend Value: {econ.get('fair_bag_value_mmk', 0):,} MMK"),
        ("Estimated Adulteration/Grade Loss", f"{econ.get('loss_per_bag_mmk', 0):,} MMK / bag   ({econ.get('loss_per_100_bags_mmk', 0):,} MMK per 100-bag lot)"),
    ]
    c.setFont("Helvetica", 9.5)
    for lbl, val in rows:
        y -= 17
        c.setFillColor(colors.HexColor("#475569"))
        c.drawString(42, y, lbl)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont("Helvetica-Bold", 9.5)
        c.drawString(245, y, val)
        c.setFont("Helvetica", 9.5)

    # Variety Composition
    y -= 24
    c.setFont("Helvetica-Bold", 10.5)
    c.drawString(36, y, "2. DETECTED VARIETY COMPOSITION")
    y -= 7
    c.line(36, y, width - 36, y)
    c.setFont("Helvetica", 9.5)
    for b in result["variety_breakdown"][:6]:
        y -= 16
        role = "[PRIMARY]" if b["is_primary"] else "[ADULTERANT]"
        c.setFillColor(colors.HexColor("#059669") if b["is_primary"] else colors.HexColor("#DC2626"))
        c.drawString(42, y, f"{b['variety_en']} {role}")
        c.setFillColor(colors.HexColor("#0F172A"))
        c.drawString(245, y, f"{b['count']} grains  |  Count: {b['count_pct']}%  |  Weight: {b['weight_pct']}%  |  Ref: {b.get('bag_price_mmk', 0):,} MMK")

    # Embed Annotated Tray Photo Evidence!
    b64_img = result.get("annotated_image_b64", "")
    if b64_img and "," in b64_img and y > 130:
        y -= 22
        c.setFont("Helvetica-Bold", 10.5)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.drawString(36, y, "3. VISUAL INSTANCE SEGMENTATION EVIDENCE (GREEN=PURE, RED=ADULTERANT, GOLD=BROKEN)")
        img_bytes = base64.b64decode(b64_img.split(",", 1)[1])
        img_reader = ImageReader(io.BytesIO(img_bytes))
        iw, ih = img_reader.getSize()
        avail_h = max(90, y - 64)
        avail_w = width - 72
        scale_f = min(avail_w / float(iw), avail_h / float(ih))
        dw, dh = iw * scale_f, ih * scale_f
        c.drawImage(img_reader, 36 + (avail_w - dw) / 2.0, y - dh - 8, width=dw, height=dh)

    c.setFillColor(colors.HexColor("#64748B"))
    c.setFont("Helvetica-Oblique", 8)
    c.drawString(36, 36, "Human-in-the-Loop Decision-Support Prototype: Assists rice millers, traders, and inspectors with transparent AI visual evidence.")
    c.showPage()
    c.save()
    return buf.getvalue()
