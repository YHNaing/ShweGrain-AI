# ShweGrain-AI (ရွှေသီးနှံ AI)

**Deep Learning-Based Myanmar Rice Quality Grading and Variety Adulteration Inspection System**  
*AI Innovation Challenge and Technology Showcase, 2027 (Lancang-Mekong Cooperation Special Fund Project — Track 1: Computer Vision & Video Analytics)*

---

## 1. Project Overview

In Myanmar's domestic rice markets and export mills, premium rice varieties such as **Shwebo Pawsan** (`~195,000 MMK/bag`) and **Jasmine Fragrant** (`~165,000 MMK/bag`) are frequently mixed with cheaper, visually similar varieties like **Yat-90** (`~110,000 MMK/bag`). Because varieties such as Jasmine (`7.23 mm`) and Yat-90 (`7.40 mm`) have nearly identical physical lengths, simple caliper rules or traditional OpenCV pixel thresholds fail to separate them.

**ShweGrain-AI** is an offline **Human-in-the-Loop Decision-Support Workbench** that inspects 100+ rice kernels from a single smartphone photo (`.HEIC` or `.JPG`) in **~1.3 seconds**, measuring millimeter dimensions (`ISO 7301` broken-rice cutoff `<75%`), classifying each grain across 7 Myanmar cultivars, explaining decisions via **Spatial Grad-CAM**, and estimating fair market value per 108-lb bag.

![Sample Inspection Output](outputs/benchmark_results/bench_1_annotated.jpg)

---

## 2. Dataset & Supported Myanmar Rice Varieties

All training and validation data were originally photographed by our team across **129 full-tray 12MP `.HEIC` images** (`16,129` segmented single-kernel instances) using **iPhone 15 Plus** and **iPhone 14** cameras on a matte dark surface with millimeter scale verification.

| Myanmar Name | English Variety Name | Mean Whole Length × Width | Typical 108-lb Bag Price |
| :--- | :--- | :---: | :---: |
| ရွှေဘိုပေါ်ဆန်းမွှေး | Shwebo Pawsan | `5.58 × 2.75 mm` | `195,000 MMK` |
| စံပယ်ဆန်မွှေး | Jasmine Fragrant | `7.23 × 1.90 mm` | `165,000 MMK` |
| ကောက်ညှင်းဆန် | Glutinous Sticky Rice | `6.27 × 2.10 mm` | `145,000 MMK` |
| ဝန်ကြီးဆန် | Wungyi Rice | `7.26 × 2.20 mm` | `140,000 MMK` |
| မဂျမ်းတော | Magyamtaw | `6.95 × 2.17 mm` | `130,000 MMK` |
| မနောသုခ | Manaw Thukha | `5.78 × 2.19 mm` | `120,000 MMK` |
| ရက် ၉၀ | Yat-90 | `7.40 × 2.21 mm` | `110,000 MMK` |

---

## 3. System Pipeline & Proof of Deep Learning

1. **Scale & White-Balance Calibration (`src/grain_extractor.py`)**: 1D-FFT millimeter ruler detection (`~27.3 px/mm`) with neutral white-balance normalization, plus a biological minor-axis auto-calibration fallback when no ruler is in frame.
2. **Instance Segmentation (`YOLOv11s-Seg` + Watershed Split)**: Separates touching kernels (`95.8%` Mask Precision, `94.3%` Box mAP@50).
3. **Dual-View `224×224` Kernel Representation**: Pairs a calibrated true-scale whole-kernel view (`Left 224×112`, `9.6 × 4.8 mm` field) with a `1:1` CLAHE endosperm macro crop (`Right 224×112`) and 22 morpho-optical features.
4. **Hybrid CNN + Vision Transformer Ensemble (`src/models.py`, `src/inference.py`)**: Combines `ConvNeXt-Small` and `Swin-Small` with Supervised Contrastive Loss (`SupConLoss`) and Saerens Empirical Bayes mixture prior calibration.

### Ablation Study & Unseen Cross-Camera Validation

| Method / Model | Unseen Val Accuracy (`3,417` grains) | Notes |
| :--- | :---: | :--- |
| Traditional OpenCV + 22-Feature GBDT | `78.08%` | Fails on same-length translucent cultivars |
| Single Deep Backbone (`ConvNeXt-Small`) | `90.96%` | Dual-View visual + 22 morpho-optical features |
| **Hybrid Ensemble (`ConvNeXt-Small` + `Swin-Small`)** | **`92.04%` (`92.63%` w/ Mixture Prior)** | **`96.45%` Broken-Rice F1** |

- **Cross-Smartphone Generalization**: `92.06%` on unseen iPhone 15 Plus trays vs. `91.96%` on unseen iPhone 14 trays (`0.10%` gap).
- **Same-Length Adulteration Separation**: `99.8%` accuracy separating **Jasmine Fragrant** (`7.23 mm`) from **Yat-90** (`7.40 mm`).

![Validation Confusion Matrix](outputs/ppt_assets_human/clean_cm.png)

---

## 4. Quickstart (100% Offline Execution)

### Option A: One-Click Windows Launcher
```bat
git clone https://github.com/YHNaing/ShweGrain-AI.git
cd ShweGrain-AI
pip install -r requirements.txt
start_dashboard.bat
```
*(On first launch, `start_dashboard.bat` automatically calls `download_weights.py` to fetch the trained PyTorch `.pt` checkpoints from [GitHub Release v1.0.0](https://github.com/YHNaing/ShweGrain-AI/releases/tag/v1.0.0) into `weights/`, then opens `http://127.0.0.1:8000` and runs 100% offline).*

### Option B: Manual CLI Startup
```bash
python download_weights.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

---

## 5. Repository Structure

- `app.py` & `static/index.html` — Offline Bilingual (`MY + EN` / `EN`) Lab Workbench UI with `AI Mask ↔ Original Photo` toggle (`Spacebar`), `All / Mixed / Broken` SVG spotlight, `1:1` grain microscope, live `Grad-CAM`, `ISO 7301` length distribution histogram, CSV export, and QR PDF certificate generator.
- `src/grain_extractor.py` — 1D-FFT scale calibration, ruler-free fallback, contour/watershed extraction, and Dual-View `224×224` patch builder.
- `src/models.py` & `src/train_classifier.py` — Multi-task `ShweGrainNet` (`ConvNeXt-Small` & `Swin-Small`), `SupConLoss`, and Spatial `Grad-CAM`.
- `src/train_yolo_seg.py` — `YOLOv11s-Seg` grain instance segmentation trainer.
- `src/inference.py` — Unified Dual-GPU / Single-GPU / CPU inference engine, market price loss calculator, and ReportLab PDF certificate generator.
- `rice/` — 6 held-out `.HEIC` benchmark trays wired to the Web Workbench preset selector.
- `ShweGrain_AI_Proposal.md` — Complete 16-section competition proposal.
- `ShweGrain_AI_Proposal_Slides.pptx` & `ShweGrain_AI_5Min_Pitch_Script.md` — 5-minute presentation slide deck and spoken Myanmar pitch script.

---

## 6. Ethical Scope & Open-Source Attribution

- **Decision-Support Prototype Disclaimer**: ShweGrain-AI is designed strictly as a **Human-in-the-Loop Decision-Support Tool** to assist farmers, rice millers, and human quality inspectors with transparent visual evidence; final commercial grading and trade certification remain under qualified human authority.
- **Attributions**: Built on PyTorch, `timm` (`convnext_small.fb_in22k_ft_in1k`, `swin_small_patch4_window7_224` ImageNet pretrained backbones), Ultralytics (`YOLOv11s-Seg`), OpenCV, Scikit-Learn, FastAPI, and ReportLab. All 129 Myanmar rice sample photographs were captured originally by our team.
