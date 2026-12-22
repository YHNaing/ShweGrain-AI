# ShweGrain-AI (ရွှေသီးနှံ AI)

**Deep Learning-Based Myanmar Rice Quality Grading and Variety Adulteration Inspection System**  
*AI Innovation Challenge and Technology Showcase, 2027 (Lancang-Mekong Cooperation Special Fund Project — Track 1: AI Only — Computer Vision & Agriculture)*

---

## 1. Project Overview

In Myanmar's domestic rice markets and export mills, premium rice varieties such as **Shwebo Pawsan** (`~185,000 MMK/bag`) and **Jasmine Fragrant** (`~145,000 MMK/bag`) are frequently mixed with cheaper, visually similar varieties like **Yat-90** (`~88,000 MMK/bag`). Because long-grain varieties such as Jasmine (`7.23 mm`) and Yat-90 (`7.41 mm`) have nearly identical physical lengths, simple caliper rules or traditional OpenCV thresholds fail to separate them.

**ShweGrain-AI (`v4.0`)** is a **100% offline Human-in-the-Loop Decision-Support Workbench** that inspects 100–200+ rice kernels from a single smartphone photo (`.HEIC` or `.JPG`) in **~2.1 seconds**, aligns sizing and defect checks with official **[Myanmar Rice Federation (MRF) export specifications](https://www.myanmarricefederation.org/rice-specification/)** (`5%`, `10%`, `15%`, and `25%` grades), separates intact **Small Whole** mini kernels from fractured **Broken** kernels, explains decisions via **Spatial Grad-CAM**, and estimates fair 108-lb bag value in MMK.

![Sample Inspection Output](outputs/benchmark_results/bench_1_annotated.jpg)

---

## 2. Dataset & Supported Myanmar Rice Varieties

All training and validation data were originally photographed by our team across **129 full-tray 12MP `.HEIC` images** (`16,145` segmented single-kernel instances) using **iPhone 15 Plus** (`105` base trays) and **iPhone 14** (`18` valid cross-camera trays + `6` real physical broken-rice trays = `282` real broken kernels), with automated **MD5 cross-folder duplicate guarding** and strict **tray-level train/val splitting** (zero data leakage).

| Myanmar Name | English Variety | MRF Class | Mean Whole L × W | Val F1 (`v4.0`) | Ref. 108-lb Bag Price |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ရွှေဘိုပေါ်ဆန်းမွှေး | Shwebo Pawsan | `P` (Paw San) | `5.58 × 2.74 mm` | **`99.90%`** | `185,000 MMK` |
| ကောက်ညှင်းဆန် | Glutinous Rice | `G` (Glutinous) | `6.59 × 2.19 mm` | **`99.47%`** | `130,000 MMK` |
| ရက် ၉၀ | Yat-90 | `E` (Emata) | `7.41 × 2.21 mm` | **`98.03%`** | `88,000 MMK` |
| မနောသုခ | Manaw Thukha | `N` (Nga Sein) | `5.78 × 2.19 mm` | **`96.49%`** | `98,000 MMK` |
| မဂျမ်းတော | Magyamtaw | `E` (Emata) | `6.96 × 2.17 mm` | **`94.97%`** | `115,000 MMK` |
| ဝန်ကြီးဆန် | Wungyi Rice | `E` (Emata) | `7.24 × 2.19 mm` | **`91.75%`** | `125,000 MMK` |
| စံပယ်ဆန်မွှေး | Jasmine Fragrant | `E/Z` (Emata/Zeera) | `7.23 × 1.90 mm` | **`90.32%`** | `145,000 MMK` |

---

## 3. System Pipeline & Ablation Study (`v4.0`)

1. **Scale & Color Calibration (`src/grain_extractor.py`)**: 1D-FFT millimeter ruler detection (`~27.3 px/mm`) with neutral white-balance normalization, canonical `27.3 px/mm` resampling (mobile-resolution invariant), and a biological minor-axis auto-scale fallback when no ruler is in frame.
2. **Instance Segmentation & Convex-Preserving Splitting**: `YOLOv11s-Seg` (`95.8%` Mask Precision, `94.3%` Box mAP@50) + **Voronoi / EDT cluster splitter** with `was_split` tracking so touching-cluster seams never falsely trigger broken-rice alerts.
3. **Dual-View `224×224` Patch + 22 Calibrated Features**: Pairs a true-scale whole-kernel view (`Left 224×112`, `9.6 × 4.8 mm` field) with a `1:1` CLAHE endosperm macro crop (`Right 224×112`) and 22 geometric, CIE-LAB, calibrated core-vs-rim chalkiness, and Sobel striation features.
4. **Tri-Paradigm Hybrid Ensemble (`src/models.py`, `src/inference.py`)**: Combines **`ConvNeXt-Small`** (GPU 0) + **`Swin-Small`** Vision Transformer (GPU 1) + **22-feature `HistGradientBoosting` (GBDT)** with `SupConLoss`, mobile JPEG/blur augmentation, `ModelEMA`, `4× Dual-Panel TTA`, and Saerens Empirical Bayes tray-mixture calibration.
5. **MRF Compliance & Small-Whole Integrity Engine (`src/mrf_spec.py`)**: Grades kernels by both **MRF `2/3` Basis** (`Head ≥3/4`, `Big Broken 2/3–3/4`, `Broken <2/3`, `Small <1/4`) and **`ISO 7301` (`3/4` Basis)**, checks MRF `5%/10%/15%/25%` tolerances (`Chalky`, `Yellow`, `Damaged`, `Red/Red-Streaked`, `Foreign Variety`), honestly marks non-optical checks (`Moisture ≤14.0%`, `Paddy pcs/kg`, `Foreign Matter ≤0.5%`) as `LAB / MANUAL`, and separates smooth intact **Small Whole** mini kernels (`BLUE / MINI`) from fractured **Broken** kernels (`GOLD / BRK`).

### Unseen Validation & Cross-Camera Results (`3,417` Held-Out Kernels)

| Method / Model | Unseen Val Accuracy | Macro-F1 | Notes |
| :--- | :---: | :---: | :--- |
| Traditional OpenCV + 22-Feature GBDT | `82.18%` | `82.18%` | Fails on same-length translucent cultivars |
| Solo `Swin-Small` Vision Transformer (`v4.0`) | `94.94%` | `94.94%` | Global shape & texture attention |
| Solo `ConvNeXt-Small` CNN (`v4.0`) | `95.70%` | `95.70%` | Local endosperm striations & fractures |
| **Hybrid Ensemble (`v4.0`, `4× TTA`)** | **`95.84%`** | **`95.85%`** | **`+13.66%` over OpenCV+GBDT · `92.33%` Broken-F1** |

- **Cross-Smartphone Generalization**: **`95.80%`** on unseen **iPhone 15 Plus** trays (`2,788` grains) vs. **`96.03%`** on unseen **iPhone 14** trays (`629` grains) — only **`0.23%`** gap!
- **External Hand-Counted Blind Mixed Tests**:
  - `Jasmine (70) + Yat-90 (30)`: Detected `100` grains → **exact `30` Yat-90**, `66` Jasmine, `4` Wungyi, **`0` broken** (`-21,337 MMK/bag`).
  - `Shwebo (80) + Yat-90 (30)`: Detected `110` grains → **exact `80` Shwebo + `30` Yat-90**, **`0` broken** (`-21,850 MMK/bag`).
  - `Shwebo Whole (85) + Broken (15)`: Detected `100` grains → **`100.0%` Shwebo purity**, `9` fractured broken + `5` intact small whole (`MRF Grade 5%`).
  - Handheld Phone Upload (`Magyamtaw + Wungyi`): `135` grains → **`78` Magyamtaw + `57` Wungyi (`0` false varieties)**.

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
*(On first launch, `start_dashboard.bat` runs `download_weights.py` to fetch the trained **`v4.0` (`95.84%`)** PyTorch `.pt` checkpoints from [GitHub Release v2.0.0](https://github.com/YHNaing/ShweGrain-AI/releases/tag/v2.0.0) into `weights/`, pre-warms Dual GPUs, and opens `http://127.0.0.1:8000` for PC + Wi-Fi LAN access).*

### Option B: Manual CLI Startup
```bash
python download_weights.py
python run_local_server.py --open-browser
```

---

## 5. Repository Structure

- `app.py`, `run_local_server.py`, `static/index.html` — Offline Bilingual (`MY + EN` / `EN`) Lab Workbench UI with `AI Mask ↔ Original Photo` toggle (`Spacebar`), `All / Mixed / Broken / Small` SVG spotlight, `1:1` grain microscope, live `Grad-CAM`, **MRF `5%/10%/15%/25%` Compliance Panel**, dual `MRF 2/3` & `ISO 3/4` histogram, CSV export, and MRF-aligned QR PDF certificate generator.
- `src/mrf_spec.py` — Official Myanmar Rice Federation variety classes, `2/3` & `3/4` proportional broken sizing, and `5%–25%` defect tolerance engine.
- `src/grain_extractor.py` — 1D-FFT scale calibration, ruler-free fallback, canonical `27.3 px/mm` resampling, Voronoi contact splitter (`was_split` flag), calibrated chalkiness index, and Dual-View `224×224` patch builder.
- `src/models.py`, `src/train_classifier.py`, `src/retrain_gbdt.py` — Multi-task `ShweGrainNet` (`ConvNeXt-Small` & `Swin-Small`), `SupConLoss`, `ModelEMA`, mobile JPEG/blur augmentation, `4× TTA`, and `Grad-CAM`.
- `src/inference.py` — Unified Dual-GPU / Single-GPU / CPU inference engine, `Small Whole` vs `Broken` integrity separation, MMK bag valuation, CSV & MRF PDF certificate generator.
- `ShweGrain_AI_Proposed_Solution.pdf` & `ShweGrain_AI_System_Architecture.pdf` — Competition submission PDFs.
- `ShweGrain_AI_Proposal.md`, `ShweGrain_AI_Proposal_Slides.pptx`, `ShweGrain_AI_5Min_Pitch_Script.md` — Proposal, 5-minute English slide deck, and Myanmar speech script.
- `ShweGrain_AI_22_Physical_Features.xlsx` — Complete 22-feature specification & empirical variety means.

---

## 6. Ethical Scope & Open-Source Attribution

- **Decision-Support Prototype Disclaimer**: ShweGrain-AI is strictly a **Human-in-the-Loop Decision-Support Tool** assisting farmers, rice millers, and human inspectors with transparent visual evidence; final commercial grading and trade certification remain under authorized human authority.
- **Attributions**: Built on PyTorch, `timm` (`convnext_small.fb_in22k_ft_in1k`, `swin_small_patch4_window7_224` ImageNet pretrained backbones), Ultralytics (`YOLOv11s-Seg`), OpenCV, Scikit-Learn, FastAPI, and ReportLab. Grading aligned with the [Myanmar Rice Federation](https://www.myanmarricefederation.org/rice-specification/) & `ISO 7301`. All 129 Myanmar rice sample photographs were captured originally by our team.
