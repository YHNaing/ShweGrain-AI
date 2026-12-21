# ShweGrain-AI — Google Form Copy-Paste Submission Kit (`v4.0` + MRF Aligned)

* **Google Form Link:** https://docs.google.com/forms/d/e/1FAIpQLSdvdU7EadzEZIFBmYUR8PfbGBpWY4WBQhgJyvg5HSTv9YXoEA/viewform
* **Email Submission (To):** `researchict.edu@gmail.com`
* **Email CC:** `dastfrd@gmail.com`
* **Deadline:** **December 23, 2026**
* **GitHub Repository:** https://github.com/YHNaing/ShweGrain-AI

---

## 1. Project Title
**English:**
```
ShweGrain-AI: Deep Learning-Based Myanmar Rice Quality Grading and Variety Adulteration Inspection System
```
**Myanmar:**
```
ShweGrain-AI (ရွှေသီးနှံ AI) — Deep Learning နည်းပညာသုံး မြန်မာ့ဆန် အရည်အသွေးခွဲခြားခြင်းနှင့် အမျိုးအစားရောနှောမှု စစ်ဆေးရေး အထောက်အကူပြုစနစ်
```

---

## 2. Selected Track & Sub-field
```
Track 1: AI Only — Computer Vision & Video Analytics
(Cross-domain Impact: Digital Economy & Agricultural Trade)
```

---

## 3. Project Background / Problem Statement (Copy-Paste Ready)
```
In Myanmar's rice mills, wholesale markets, and cross-border agricultural trade (Lancang-Mekong region), three critical inspection problems persist:
1. Manual & Subjective Grading: Inspectors currently count broken kernels, chalky grains, discolored/damaged grains, and mixed varieties manually using tweezers—taking 20–30 minutes per sample and causing frequent buyer-seller disputes.
2. Prohibitive Equipment Cost: Commercial optical grain analyzers (e.g., Satake, Kett, Foss) cost $15,000–$40,000 per unit, making them inaccessible to 99% of local SME rice mills and traders.
3. Same-Length Variety Adulteration: Mixing lower-priced rice such as Yat-90 (~88,000 MMK/bag) into premium Shwebo Pawsan (~185,000 MMK/bag) or Jasmine Fragrant (~145,000 MMK/bag) causes >21,000 MMK loss per 108-lb bag. Because long-grain varieties like Jasmine Fragrant (7.23 mm) and Yat-90 (7.41 mm) share nearly identical physical lengths, neither human eye nor simple OpenCV length rules can reliably separate them.
```

---

## 4. Project Objectives
```
1. Build an offline Deep Learning pipeline that segments, measures, and classifies 100–300+ Myanmar rice kernels from a single smartphone photo (.HEIC/.JPG) in ~2 seconds.
2. Accurately detect same-length variety adulteration across 7 Myanmar rice varieties (exceeding 95% unseen cross-camera validation accuracy).
3. Align physical broken sizing and defect allowance checks directly with official Myanmar Rice Federation (MRF) export specifications (5%, 10%, 15%, and 25% broken grades; 2/3 broken basis + ISO 7301 3/4 basis).
4. Deliver a low-cost (< $50 imaging box + local PC) Human-in-the-Loop Decision-Support Prototype providing transparent Grad-CAM visual evidence, MMK market value estimation, and QR-verified PDF certificates without internet connectivity.
```

---

## 5. Proposed Solution
```
ShweGrain-AI is a 100% offline Human-in-the-Loop Decision-Support Workbench combining a matte-black diffused imaging tray (~$50 local build cost), a smartphone camera, and a Multi-Task Hybrid CNN + Vision Transformer pipeline. Users spread a representative rice sample (~100–200 grains) beside a standard millimeter ruler, capture one photo (.HEIC or .JPG), and receive within ~2 seconds:
- Color-coded instance masks (Green = Pure Whole, Red = Foreign Variety, Gold = Broken) with interactive Spacebar raw-photo comparison and click-any-grain 1:1 microscope.
- Official MRF Variety Class (Paw San P, Emata E, Zeera Z, Nga Sein N, Glutinous G), Grain Length Class (Super Long >=6.5mm / Long / Medium), and 4-tier proportional sizing (Head >=3/4, Big Broken 2/3-3/4, Broken <2/3, Small <1/4).
- MRF defect allowance compliance table (Broken, Foreign Variety, Chalky, Yellow, Damaged, Red & Red-Streaked) across 5%, 10%, 15%, and 25% grades—with honest manual/lab notes for non-optical parameters (Moisture <=14.0%, Paddy pcs/kg, Foreign Matter <=0.5%).
- Explainable Spatial Grad-CAM heatmaps, live 108-lb bag market value loss calculator (MMK), Excel CSV export, and a QR-verified PDF inspection certificate.
```

---

## 6. AI Technology & Methodology (Proof of Real AI)
```
Why traditional OpenCV/rules are insufficient: Using 22 handcrafted morphological and CIE-LAB optical features with a Gradient Boosted Decision Tree (GBDT) baseline achieves only 82.18% unseen validation accuracy because long-grain cultivars (Jasmine 7.23 mm, Wungyi 7.24 mm, Yat-90 7.41 mm) overlap in size.

ShweGrain-AI v4.0 Deep Learning Pipeline:
1. Scale & Color Calibration: 1D-FFT millimeter ruler detection (with biological minor-axis auto-scale fallback) and neutral white-balance normalization, plus canonical scale resampling (27.3 px/mm) for mobile resolution invariance.
2. Instance Segmentation: YOLOv11s-Seg (95.8% Mask Precision, 94.3% Box mAP@50) + Saddle-Valley & Convexity-Defect cluster splitting to separate touching kernels without contour erosion.
3. Dual-View 224×224 Patch + 22 Morpho-Optical Features: Left panel (224×112 true-scale whole kernel, 9.6×4.8 mm window) paired with Right panel (224×112 1:1 endosperm macro with 45% CLAHE enhancement) and 22 calibrated geometric/CIE-LAB/striation features.
4. Tri-Paradigm Hybrid Ensemble: ConvNeXt-Small CNN (GPU 0, local micro-texture & striations) + Swin-Small Vision Transformer (GPU 1, global shape-texture attention) + 22-feature GBDT, trained with Supervised Contrastive Loss (SupConLoss), mobile JPEG/blur augmentation, ModelEMA, modality dropout, and 4× Dual-Panel Test-Time Augmentation.
5. Mixture Calibration & Explainability: Saerens Empirical Bayes tray-mixture calibration + ConvNeXt Spatial Grad-CAM overlays for transparent human inspection.
```

---

## 7. System Architecture / Workflow
```
Smartphone Photo (.HEIC/.JPG) -> [1] 1D-FFT Ruler Scale & WB Calibration -> [2] YOLOv11s-Seg + Saddle-Valley Cluster Split -> [3] Canonical Dual-View 224×224 Patches & 22 Features -> [4] Hybrid Ensemble (ConvNeXt-Small + Swin-Small + GBDT, 4× TTA) -> [5] Saerens Mixture Prior & MRF Specification Engine (2/3 & 3/4 Sizing + Defects) -> [6] Offline Bilingual Workbench (Grad-CAM, MMK Valuation, CSV, QR PDF Certificate)
```

---

## 8. Data / Dataset & Open-Source Attribution
```
Original Self-Collected Dataset (100% captured by our team — no internet-scraped rice images):
- 129 full-tray 12MP .HEIC photographs yielding 16,145 segmented single-grain instances across 7 Myanmar rice varieties: Shwebo Pawsan, Jasmine Fragrant, Magyamtaw, Manaw Thukha, Yat-90, Glutinous Rice, and Wungyi Rice.
- Multi-smartphone capture: iPhone 15 Plus (105 base trays) + iPhone 14 (18 cross-camera trays) + 6 real physical broken-rice trays (282 real broken kernels).
- Strict leak-free tray-level stratified split with automated MD5 cross-folder duplicate guarding (Train = 12,617+ / Held-Out Val = 3,417 known-variety grains: 2,788 iPhone 15 Plus + 629 iPhone 14).
- 3 external hand-counted blind mixed_test benchmark trays for real-world adulteration verification.

Open-Source Frameworks & Reference Attributions:
- Pretrained ImageNet backbones: timm (convnext_small.fb_in22k_ft_in1k, swin_small_patch4_window7_224), Ultralytics YOLOv11s-Seg.
- Frameworks: PyTorch, OpenCV, Scikit-Learn, FastAPI, ReportLab.
- Grading Reference Standard: Myanmar Rice Federation (https://www.myanmarricefederation.org/rice-specification/) & ISO 7301.
```

---

## 9. Prototype Status & Verified Results (v4.0)
```
Working offline prototype already deployed at Local PC + Mobile LAN/HTTPS Workbench (GitHub: https://github.com/YHNaing/ShweGrain-AI).

Key Unseen Validation Results (3,417 held-out grains across 2 smartphones):
- Classical OpenCV + 22-Feature GBDT Baseline: 82.18%
- Solo Swin-Small Vision Transformer (v4.0): 94.94%
- Solo ConvNeXt-Small CNN (v4.0): 95.70%
- ShweGrain-AI v4.0 Hybrid Ensemble (4× TTA): 95.84% Accuracy / 95.85% Macro-F1 (+13.66% over OpenCV+GBDT!)
- Cross-Camera Consistency: iPhone 15 Plus = 95.80% | iPhone 14 = 96.03% (only 0.23% gap!)
- Per-Variety F1 (All 7 varieties > 90%): Shwebo Pawsan 99.90%, Glutinous 99.47%, Yat-90 98.03%, Manaw Thukha 96.49%, Magyamtaw 94.97%, Wungyi 91.75%, Jasmine Fragrant 90.32%.
- Broken Rice F1: 92.33% overall (96.81% recall on unseen iPhone 14 broken tray mix1.HEIC).

External Hand-Counted Blind Mixed Tests:
- Jasmine (70) + Yat-90 (30): Detected 100 grains -> EXACT 30 Yat-90 caught, 66 Jasmine, 4 Wungyi (Fair loss: -21,337 MMK/bag).
- Shwebo (80) + Yat-90 (30): Detected 110 grains -> EXACT 80 Shwebo + 30 Yat-90 (Fair loss: -21,850 MMK/bag).
- Shwebo Whole (85) + Broken (15): Detected 100 grains -> 100.0% Shwebo purity, 14 broken (14.0% ISO 3/4 | 4.0% MRF 2/3).
- Handheld Phone Upload (Magyamtaw + Wungyi mix): 138 grains -> 80 Magyamtaw + 58 Wungyi (0 false varieties).
```

---

## 10. Application & Benefits
```
- Rice Mills: Instant quality feedback on broken %, chalkiness, and milling calibration to reduce yield loss.
- Commodity Exchanges & Exporters: Cuts grading time from 20–30 minutes to ~2 seconds with standardized MRF 5%/10%/15%/25% compliance checks and QR-verified digital certificates.
- Consumers & Fair Trade: Protects buyers from hidden blending of lower-grade rice into premium Myanmar varieties (Shwebo Pawsan, Jasmine Fragrant).
- Human-in-the-Loop Safety: Transparent visual masks and Grad-CAM heatmaps support human inspectors rather than replacing human trade judgment.
```

---

## 11. Innovation / Novelty
```
1. Dual-View 224×224 Scale-Invariant Kernel Representation ([True Physical Scale | 1:1 CLAHE Endosperm Macro]) combined with 22 calibrated physical/optical features.
2. Original 16,145-grain Myanmar Rice Dataset spanning 7 local varieties and 2 smartphone cameras with MD5 duplicate guarding.
3. 1D-FFT ruler calibration + biological auto-scale fallback + canonical resampling (27.3 px/mm) enabling accurate mobile browser uploads from varying handheld heights.
4. Direct integration of official Myanmar Rice Federation (MRF) export tolerances (2/3 & 3/4 broken sizing + defect allowances) with real-time MMK financial impact estimation at <$50 setup cost (>300× cheaper than imported analyzers).
```

---

## 12. Future Scalability & Commercialization
```
- Local portable matte-black LED box can be built under 150,000 MMK (~$50) for SME rice mills and wholesale shops on an offline desktop license.
- Phase 2 Expansion (by Jan 21 NSPU Showcase): Multi-class defect head trained on real paddy husks, stones, yellow/damaged kernels, and Android cross-device samples.
- Modular Future Hardware: Optional integration of AS7263 6-channel NIR spectral sensor for moisture/aged-rice profiling and expansion to Myanmar pulses (black gram, green gram) and sesame.
```

---

## 13. Implementation Timeline
```
- Phase 1 (Completed — Dec 14–21, 2026): 129-tray multi-iPhone dataset (16,145 grains), YOLOv11s-Seg + ConvNeXt-Small + Swin-Small v4.0 training (95.84% unseen accuracy), MRF-aligned offline Web Workbench, PDF/CSV export, and live mobile testing.
- Phase 2 (Dec 22–Jan 5, 2027): Expand defect dataset (paddy/stones, discolored/damaged, chalky) + Manaw Thukha iPhone 14 replacement + Android device validation.
- Phase 3 (Jan 6–Jan 15, 2027): Build matte-black diffused-LED portable inspection box (incl. transmitted backlight option) and polish offline deployment package.
- Phase 4 (Jan 16–Jan 20, 2027): End-to-end offline stress testing, blind mixed-grain trials, and final live showcase preparation for Jan 21, 2027 at NSPU, Naypyitaw.
```

---

## 14. Required Hardware / Software / Resources
```
- Compute: Dual-GPU Workstation (NVIDIA RTX 4070 12GB + RTX 4060 Ti 16GB) / Standard Presentation Laptop.
- Imaging: Smartphone Camera (.HEIC/.JPG) + Matte-Black Diffused-LED Box & Millimeter Ruler.
- Software: Python 3.11, PyTorch, timm, Ultralytics YOLOv11s-Seg, OpenCV, Scikit-Learn, FastAPI, ReportLab, QRCode.
```

---

## 15. Team Members' Details *(Fill in your personal info)*
```
1. Team Leader: [Full Name | University/Org | Year/Role | Phone | Email]
2. Member 2:    [Full Name | University/Org | Year/Role | Phone | Email]
3. Member 3:    [Full Name | University/Org | Year/Role | Phone | Email]
```

## 16. Project In-charge Details *(If applicable)*
```
Supervisor: [Full Name | Position/Department | University/Org | Phone | Email]
```
