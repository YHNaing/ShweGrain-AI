"""
Generate clean, authentic academic light-theme figures (white background, forest-green & charcoal palette)
for a natural, human-crafted university engineering PowerPoint presentation.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str((Path(".tools") / "mpl_cache").resolve())

import numpy as np
import pandas as pd
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.grain_extractor import SLUG_TO_EN, load_image_bgr
from src.inference import ShweGrainInspector


def save_real_raw_tray_photo(out_path: Path) -> None:
    """Save a real unedited photo from our desk setup (black mat + clear ruler + rice) resized cleanly."""
    img = load_image_bgr("rice/ရွှေဘိုပေါ်ဆန်းမွှေး/IMG_4090.HEIC")
    h, w = img.shape[:2]
    scale = 1200.0 / max(h, w)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 90])


def make_clean_variety_strip(out_path: Path, info: dict) -> None:
    slugs = info["slugs"]
    vmeta = info["varieties"]
    df = pd.read_csv("dataset/classifier/metadata.csv")
    cls_root = Path("dataset/classifier")

    fig, axes = plt.subplots(1, len(slugs), figsize=(13.5, 2.9), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, slug in zip(axes, slugs):
        st = vmeta[slug]
        ref_l = float(st["ref_whole_length_mm"])
        ref_w = float(st["ref_whole_width_mm"])
        sub_df = df[(df["variety_slug"] == slug) & (df["split"] == "val") & (df["solidity"] >= 0.93)].copy()
        if len(sub_df) == 0:
            sub_df = df[(df["variety_slug"] == slug) & (df["split"] == "val")].copy()
        sub_df["dist"] = (sub_df["length_mm"] - ref_l).abs() + 1.5 * (sub_df["width_mm"] - ref_w).abs()
        best_row = sub_df.sort_values("dist").iloc[0]

        patch_bgr = cv2.imread(str(cls_root / best_row["patch_rel"]))
        patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)

        ax.imshow(patch_rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.2)

        ax.set_title(SLUG_TO_EN[slug], color="#1B4332", fontsize=9.8, fontweight="bold", pad=5)
        ax.set_xlabel(f"Avg: {ref_l:.1f} × {ref_w:.1f} mm\n(n = {st['train_grains']:,})", color="#475569", fontsize=8.4, labelpad=5)

    plt.tight_layout()
    fig.savefig(out_path, facecolor="#FFFFFF")
    plt.close(fig)


def make_clean_ablation_chart(out_path: Path) -> None:
    methods = [
        "OpenCV + GBDT\n(22 Handcrafted Feats)",
        "Swin-Small\nTransformer",
        "ConvNeXt-Small\nCNN",
        "Combined Model\n(ConvNeXt + Swin)",
        "Broken Rice\nDetection (F1)",
    ]
    scores = [78.08, 91.92, 91.95, 92.63, 96.38]
    colors_list = ["#94A3B8", "#52796F", "#40916C", "#1B4332", "#D97706"]

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    x = np.arange(len(methods))
    bars = ax.bar(x, scores, color=colors_list, width=0.52)

    ax.set_ylim(65, 103)
    ax.set_ylabel("Validation Score (%)", color="#1E293B", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, color="#1E293B", fontsize=8.5)
    ax.tick_params(axis="y", colors="#475569")
    ax.grid(axis="y", linestyle="-", alpha=0.25, color="#CBD5E1")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#94A3B8")

    for bar, sc in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            sc + 0.9,
            f"{sc:.1f}%",
            ha="center",
            va="bottom",
            color="#1E293B",
            fontsize=9.2,
            fontweight="bold",
        )

    ax.set_title("Model Comparison on Held-Out Trays (2,783 Grains)", color="#1E293B", fontsize=10.8, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(out_path, facecolor="#FFFFFF")
    plt.close(fig)


def make_clean_confusion_matrix(out_path: Path) -> None:
    # Load evaluation report to reconstruct or read confusion matrix cleanly on white paper style
    ck = torch.load("weights/best_shwegrain_convnext_small.pt", map_location="cpu", weights_only=False)
    cm = np.array(ck["confusion_matrix"], dtype=np.int32)
    slugs = ck["dataset_info"]["slugs"]
    labels = [SLUG_TO_EN[s] for s in slugs]

    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    cm_norm = cm.astype(np.float32) / np.maximum(1, cm.sum(axis=1, keepdims=True))
    im = ax.imshow(cm_norm, cmap="Greens", vmin=0.0, vmax=1.0)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", color="#1E293B", fontsize=8.8)
    ax.set_yticklabels(labels, color="#1E293B", fontsize=8.8)
    ax.set_xlabel("Predicted Variety", color="#1E293B", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Actual Variety", color="#1E293B", fontsize=9.5, fontweight="bold")
    ax.set_title("Confusion Matrix on Unseen Validation Trays", color="#1E293B", fontsize=10.8, fontweight="bold", pad=10)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            pct = cm_norm[i, j] * 100.0
            txt_col = "#FFFFFF" if cm_norm[i, j] > 0.55 else ("#1E293B" if val > 0 else "#CBD5E1")
            txt = f"{pct:.0f}%" if val > 0 else "0"
            ax.text(j, i, txt, ha="center", va="center", color=txt_col, fontsize=8.2, fontweight="bold")

    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_path, facecolor="#FFFFFF")
    plt.close(fig)


def make_clean_gradcam(out_path: Path, inspector: ShweGrainInspector) -> None:
    img1 = load_image_bgr("rice/mixed_test/စံပယ်(၇၀)ရက်၉၀(၃၀).HEIC")
    res1 = inspector.inspect_image(img1, generate_visuals=True)
    img3 = load_image_bgr("rice/mixed_test/ရွှေဘိုအကောင်း(၈၅)ဆန်ကွဲ(၁၅).HEIC")
    res3 = inspector.inspect_image(img3, generate_visuals=True)

    pure_card = next((c for c in res1["gradcam_cards"] if c["status"] == "pure_whole"), res1["gradcam_cards"][0])
    adult_card = next((c for c in res1["gradcam_cards"] if c["status"] == "adulterant"), res1["gradcam_cards"][0])
    brk_card = next((c for c in res3["gradcam_cards"] if c["status"] == "broken"), res3["gradcam_cards"][0])

    cards = [
        (pure_card, "Jasmine Fragrant (Smooth translucent core)", "#1B4332"),
        (adult_card, "Mixed-in Yat-90 (White chalk streaks)", "#B91C1C"),
        (brk_card, "Broken Shwebo Kernel (Fractured edge)", "#B45309"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, (card, caption, col) in zip(axes, cards):
        raw_bytes = base64.b64decode(card["pair_b64"].split(",", 1)[1])
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.8)
        ax.set_title(caption, color=col, fontsize=9.5, fontweight="bold", pad=5)
        ax.set_xlabel(f"Measured: {card['length_mm']} × {card['width_mm']} mm  |  Grad-CAM Heatmap", color="#475569", fontsize=8.3)

    plt.tight_layout()
    fig.savefig(out_path, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    asset_dir = Path("outputs/ppt_assets_human")
    asset_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads(Path("dataset/classifier/dataset_info.json").read_text(encoding="utf-8"))
    save_real_raw_tray_photo(asset_dir / "real_desk_tray.jpg")
    make_clean_variety_strip(asset_dir / "clean_varieties.png", info)
    make_clean_ablation_chart(asset_dir / "clean_ablation.png")
    make_clean_confusion_matrix(asset_dir / "clean_cm.png")
    inspector = ShweGrainInspector()
    make_clean_gradcam(asset_dir / "clean_gradcam.png", inspector)
    print("Generated clean light-theme human PPT assets!")


if __name__ == "__main__":
    main()
