# ShweGrain-AI (ရွှေသီးနှံ AI) — Project Proposal
**AI Innovation Challenge and Technology Showcase, 2027**
*(Lancang - Mekong Cooperation Special Fund Project)*

* **GitHub Repository:** https://github.com/YHNaing/ShweGrain-AI
* **Trained Model Release (`v4.0`):** https://github.com/YHNaing/ShweGrain-AI/releases/tag/v2.0.0
* **Grading Reference Standard:** [Myanmar Rice Federation (MRF)](https://www.myanmarricefederation.org/rice-specification/) & `ISO 7301`

---

## 1. Project Title
* **English:** `ShweGrain-AI: Deep Learning-Based Myanmar Rice Quality Grading and Variety Adulteration Inspection System`
* **မြန်မာ:** `ShweGrain-AI (ရွှေသီးနှံ AI)` — Deep Learning နည်းပညာသုံး မြန်မာ့ဆန် အရည်အသွေးခွဲခြားခြင်းနှင့် အမျိုးအစားရောနှောမှု စစ်ဆေးရေး အထောက်အကူပြုစနစ်

## 2. Selected Track and Sub-field
* **Selected Track:** Track 1 — AI Only
* **Sub-field:** `Computer Vision` *(Application: Agriculture & Rice Quality Inspection)*

## 3. Project Background / Problem Statement
မြန်မာနိုင်ငံ၏ ဆန်စက်၊ ပွဲရုံ၊ ကုန်စည်ဒိုင်နှင့် မဲခေါင်ဒေသတွင်း (Lancang-Mekong) နယ်စပ်ကုန်သွယ်ရေးတွင် အောက်ပါ အဓိကပြဿနာ (၃) ရပ် ကြုံတွေ့နေရပါသည် —

1. **လူ့မျက်စိဖြင့် စစ်ဆေးနေရသဖြင့် အချိန်ကြာခြင်းနှင့် စံနှုန်းမတူညီခြင်း (Manual & Subjective Grading):**
   ဆန်ကွဲ (`Broken %`)၊ ဗိုက်ဖြူ (`Chalky`)၊ အဝါ/အနီစင်း/ပျက်စီးစေ့များနှင့် ရောနှောဆန်များကို လက်နှင့် ဇာဂနာသုံး၍ ရေတွက်နေရသဖြင့် နမူနာတစ်ခုလျှင် **၂၀–၃၀ မိနစ်** ကြာမြင့်ပြီး ရောင်းသူ/ဝယ်သူကြား ဈေးနှုန်းအငြင်းပွားမှုများ ဖြစ်ပေါ်နေပါသည်။
2. **ပြည်ပထုတ် စက်ကြီးများ ဈေးနှုန်းအဆမတန် ကြီးမြင့်ခြင်း (Prohibitive Equipment Cost):**
   Satake, Kett, Foss ကဲ့သို့ ပြည်ပ Commercial Optical Grain Analyzer စက်ကြီးများသည် တစ်လုံးလျှင် **$15,000 မှ $40,000** ကုန်ကျသဖြင့် ပြည်တွင်း SME ဆန်စက်နှင့် ပွဲရုံ ၉၉% လက်လှမ်းမမီပါ။
3. **အရွယ်တူ ဆန်အမျိုးအစား ရောနှောရောင်းချမှု (Same-Length Variety Adulteration):**
   တစ်အိတ် ~**185,000 MMK** တန် `ရွှေဘိုပေါ်ဆန်းမွှေး` သို့မဟုတ် ~**145,000 MMK** တန် `စံပယ်ဆန်မွှေး` ထဲသို့ ~**88,000 MMK** တန် `ရက် ၉၀` ကို ၂၀%–၃၀% ရောနှောပါက တစ်အိတ်လျှင် **21,000+ MMK** (အိတ် ၁၀၀ လျှင် **2.1M+ MMK**) နစ်နာပါသည်။ `စံပယ် (7.23 mm)` နှင့် `ရက် ၉၀ (7.41 mm)` အလျားတူနေသဖြင့် သာမန်မျက်စိနှင့် ရိုးရိုး `OpenCV` အလျား/အနံ စည်းမျဉ်းများဖြင့် တိကျစွာ မခွဲခြားနိုင်ပါ။

## 4. Project Objectives
1. Smartphone ဓာတ်ပုံ (`.HEIC` / `.JPG`) တစ်ပုံတည်းမှ ဆန်စေ့ `100–200+` စေ့ကို **~2 စက္ကန့်အတွင်း** Calibration၊ Segmentation နှင့် Quality Grading လုပ်ပေးနိုင်သော **100% Offline Deep Learning Pipeline** တည်ဆောက်ရန်။
2. ဖုန်းကင်မရာမတူညီသော Unseen Validation Trays များပေါ်တွင် မြန်မာ့ဆန်မျိုးကွဲ (၇) မျိုးကို **>95% Accuracy** ဖြင့် ခွဲခြားပြီး အရွယ်တူ ရောနှောဆန် (`စံပယ်` vs `ရက် ၉၀`) ကို တိကျစွာ ဖော်ထုတ်ရန်။
3. ဆန်ကွဲအရွယ်အစားနှင့် ချို့ယွင်းချက် စံနှုန်းများကို **တရားဝင် Myanmar Rice Federation (MRF)** ပို့ကုန်စံနှုန်း (`5%`, `10%`, `15%`, `25%` grades; `2/3` & `ISO 7301 3/4` basis) နှင့် တိုက်ရိုက်ချိတ်ဆက်ရန်။
4. **$50 အောက်** (ပြည်တွင်းထုတ် Matte-black LED Box + Laptop) ကုန်ကျပြီး `Grad-CAM` သက်သေပြချက်၊ ၁၀၈ ပေါင်တစ်အိတ် တန်ဖိုးတွက်ချက်မှု (MMK) နှင့် QR PDF Certificate ထုတ်ပေးနိုင်သော **`Human-in-the-Loop Decision-Support Prototype`** ဖန်တီးရန်။

## 5. Proposed Solution
**`ShweGrain-AI`** သည် အောက်ခံအနက်ရောင် LED ဗန်းပေါ်သို့ ဆန်လက်တစ်ဆုပ်စာ (`~100–200` စေ့) ဖြန့်ချပြီး ပေတံဘေးနားထားကာ Smartphone ဖြင့် တစ်ချက်ရိုက်တင်လိုက်ရုံဖြင့် အင်တာနက်မလိုဘဲ အောက်ပါအချက်များကို **~2.1 စက္ကန့်** အတွင်း ထုတ်ပေးပါသည် —
* **Color-Coded Instance Masks:** အစိမ်း (`Whole`), အပြာ (`Small Whole — မကျိုး အစေ့အသေး`), အနီ (`Foreign Mixed-In Variety`), အဝါ (`Broken Fractured`), လိမ္မော် (`Yellow / Damaged / Red-Streaked`) နှင့် `Spacebar` နှိပ်၍ မူရင်းပုံနှင့် တိုက်ရိုက်ယှဉ်ကြည့်နိုင်မှု။
* **MRF Official Specification Compliance Panel:** `Paw San (P)`, `Emata (E)`, `Emata/Zeera (E/Z)`, `Nga Sein (N)`, `Glutinous (G)` အုပ်စုခွဲခြားမှုနှင့် `5%/10%/15%/25%` Grade အလိုက် `PASS / EXCEEDS` ဇယား (ကင်မရာဖြင့် မတိုင်းနိုင်သော `Moisture ≤14.0%`, `Paddy pcs/kg`, `Foreign Matter ≤0.5%` တို့ကို **`LAB / MANUAL`** အဖြစ် ရိုးသားစွာ ဖော်ပြထားပါသည်)။
* **Interactive Explainability & Trade Records:** Click-any-grain `1:1` microscope + live `Grad-CAM` Heatmap၊ နေ့စဉ်ပေါက်ဈေး ပြင်ဆင်တွက်ချက်နိုင်သော MMK Bag Loss Calculator၊ Excel CSV Export နှင့် QR-Verified MRF PDF Certificate။

*(မှတ်ချက် — လူ၏ဆုံးဖြတ်ချက်ကို အစားထိုးခြင်း မဟုတ်ဘဲ စစ်ဆေးရေးမှူးနှင့် ကုန်သည်များအား မျက်မြင်သက်သေဖြင့် ကူညီပေးသော Human-in-the-Loop Decision-Support Prototype ဖြစ်ပါသည်။)*

## 6. AI Technology and Methodology (Proof of Real AI)
ရိုးရိုး `OpenCV` + 22 Handcrafted Physical Features (`GBDT`) ဖြင့် စမ်းသပ်ရာ Unseen Validation Accuracy **`82.18%`** သာ ရရှိခဲ့ပြီး အရွယ်တူ ဆန်ရှည်များ (`စံပယ် 7.23 mm`, `ဝန်ကြီး 7.24 mm`, `ရက် ၉၀ 7.41 mm`) တွင် အမှားများခဲ့ပါသည်။ **`ShweGrain-AI v4.0`** Pipeline ဖြင့် **`95.84%` (`+13.66%` တိုးတက်မှု)** ရရှိထားပါသည် —

1. **Scale & Color Calibration (`1D-FFT` + Canonical `27.3 px/mm`):** ပေတံပေါ်ရှိ `1 mm` မျဉ်းစိတ်များကို `1D-FFT` ဖြင့်ဖတ်၍ `px/mm` နှင့် neutral White-Balance ညှိပေးပြီး (ပေတံမပါပါက biological minor-axis fallback သုံး၍) မည်သည့်ဖုန်း/အရွယ်အစားမဆို `27.3 px/mm` စံနှုန်းသို့ ပြန်ညှိပေးပါသည်။
2. **Instance Segmentation (`YOLOv11s-Seg` + Voronoi Contact Splitter):** `YOLOv11s-Seg` (`95.8%` Mask Precision, `94.3%` Box mAP@50) နှင့် ဖြောင့်တန်းသန့်ရှင်းသော `EDT Voronoi` contact-cluster splitter (`was_split` flag ပါဝင်သဖြင့် ထိကပ်မျဉ်းကြောင့် ဆန်ကွဲအမှား မပြတော့ပါ)။
3. **Dual-View `224×224` Patch + 22 Calibrated Features:** ဘယ်ဘက် `224×112` (`True-Scale 9.6×4.8 mm` ဆန်တစ်စေ့လုံးပုံ) နှင့် ညာဘက် `224×112` (`1:1 Native CLAHE Endosperm Macro`) + Physical/CIE-LAB/Core-vs-Rim Chalkiness/Sobel Striation Feature (၂၂) ခု။
4. **Tri-Paradigm Hybrid Ensemble (`ConvNeXt-Small` + `Swin-Small` + `GBDT`):** `SupConLoss`, modality dropout (`12–20%`), mobile JPEG/blur & gamma augmentations, `ModelEMA`, **`4× Dual-Panel TTA`** နှင့် `Saerens Empirical Bayes` tray-mixture calibration။
5. **Explainability (`Grad-CAM`) & Integrity Separation:** `ConvNeXt` Spatial Grad-CAM heatmap နှင့် အရွယ်သေးမကျိုးသော `Small Whole` အစေ့များကို `Broken` မှ ခွဲထုတ်ပေးသော tip/fracture integrity check။

## 7. System Architecture / Workflow
`Smartphone Photo (.HEIC/.JPG)` → `[1] 1D-FFT Scale, WB & 27.3 px/mm Norm` → `[2] YOLOv11s-Seg + Voronoi Split` → `[3] Dual-View 224×224 Patches & 22 Features` → `[4] Hybrid Ensemble (ConvNeXt-S GPU 0 + Swin-S GPU 1 + GBDT, 4× TTA)` → `[5] Saerens Mixture Prior + MRF Compliance & Small-Whole Engine` → `[6] Offline Bilingual UI, Grad-CAM, MMK Valuation, CSV & QR PDF Certificate`
*(အသေးစိတ် Vector Diagram အား [ShweGrain_AI_System_Architecture.pdf](ShweGrain_AI_System_Architecture.pdf) တွင် ကြည့်ရှုနိုင်ပါသည်။)*

## 8. Data / Dataset and Source
* **Original Self-Collected Myanmar Rice Dataset (100% ကိုယ်တိုင်ရိုက်ကူး):**
  * ပြည်တွင်းဈေးကွက်မှ မြန်မာ့ဆန်မျိုးကွဲ **(၇) မျိုး** (`ရွှေဘိုပေါ်ဆန်းမွှေး`, `စံပယ်ဆန်မွှေး`, `မဂျမ်းတော`, `မနောသုခ`, `ရက် ၉၀`, `ကောက်ညှင်းဆန်`, `ဝန်ကြီးဆန်`) နှင့် ဆန်ကွဲအစစ်များပါဝင်သော **12MP `.HEIC` ဓာတ်ပုံ `129` ပုံ → ဆန်စေ့ပေါင်း `16,145` စေ့**।
  * ဖုန်း (၂) မျိုး: `iPhone 15 Plus` (`105` base trays) + `iPhone 14` (`18` valid cross-camera trays + `6` real broken trays = `282` broken kernels).
  * Automated **MD5 cross-folder duplicate guard** နှင့် strict **tray-level split** (Val = `3,417` known-variety grains: `2,788` iPhone 15 Plus + `629` iPhone 14) + ပြင်ပ လက်ဖြင့်ရေတွက်ထားသော `mixed_test` blind trays (၃) ခု।
* **Open-Source Attribution:** `timm` ImageNet pretrained backbones (`convnext_small.fb_in22k_ft_in1k`, `swin_small_patch4_window7_224`), `Ultralytics YOLOv11s-Seg`, `PyTorch`, `OpenCV`, `Scikit-Learn`, `FastAPI`, `ReportLab`, နှင့် `MRF Rice Specification`။

## 9. Working Prototype & Verified Results (`v4.0`)
| Evaluation Metric (`3,417` Unseen Validation Grains) | Score |
| :--- | :---: |
| Classical OpenCV + 22-Feature GBDT Baseline | `82.18%` |
| Solo `Swin-Small` Vision Transformer (`v4.0`) | `94.94%` |
| Solo `ConvNeXt-Small` CNN (`v4.0`) | `95.70%` |
| **Hybrid Ensemble (`v4.0`, `4× TTA`)** | **`95.84%` Acc / `95.85%` Macro-F1** |
| Cross-Camera Consistency (`iPhone 15 Plus` vs `iPhone 14`) | **`95.80%` vs `96.03%`** (`0.23%` gap) |
| Per-Variety F1 (All 7 Varieties > 90%!) | `Shwebo 99.90%`, `Glutinous 99.47%`, `Yat-90 98.03%`, `Manaw Thukha 96.49%`, `Magyamtaw 94.97%`, `Wungyi 91.75%`, `Jasmine 90.32%` |
| Broken Rice F1 (`mix1.HEIC` unseen recall) | `92.33%` (`87.2%` strict fracture / `96.8%` size+NN) |

**External Blind Mixed Tests:**
* `Jasmine (70) + Yat-90 (30)`: `100` grains → **exact `30` Yat-90**, `66` Jasmine, `4` Wungyi, **`0` broken** (`-21,337 MMK/bag`).
* `Shwebo (80) + Yat-90 (30)`: `110` grains → **exact `80` Shwebo + `30` Yat-90**, **`0` broken** (`-21,850 MMK/bag`).
* `Shwebo Whole (85) + Broken (15)`: `100` grains → **`100.0%` Shwebo**, `9` broken + `5` intact small whole (`MRF Grade 5%`).
* Handheld Mobile Upload (`Magyamtaw + Wungyi`): `135` grains → **`78` Magyamtaw + `57` Wungyi (`0` false varieties)**.

## 10. Application and Benefits
* **SME ဆန်စက်များ:** ကြိတ်ခွဲချိန် ဆန်ကွဲနှင့် ဗိုက်ဖြူနှုန်းကို စက္ကန့်ပိုင်းအတွင်း သိရှိပြီး စက်ချိန်ညှိနိုင်ခြင်း။
* **ကုန်စည်ဒိုင်နှင့် ပို့ကုန်လုပ်ငန်း:** မိနစ် (၃၀) ကြာ စစ်ဆေးမှုကို ~၂ စက္ကန့်သို့ လျှော့ချပြီး MRF `5%–25%` စံနှုန်းဖြင့် QR PDF Certificate ထုတ်ပေးနိုင်ခြင်း။
* **စားသုံးသူ ကာကွယ်ရေး:** တန်ဖိုးကြီး `ရွှေဘိုပေါ်ဆန်း`၊ `စံပယ်` ဆန်များ ရောနှောတုပခံရခြင်းမှ ကာကွယ်နိုင်ခြင်း။

## 11. Innovation / Novelty
1. **Dual-View `224×224` Scale-Invariant Patch (`True-Scale` + `1:1 CLAHE Macro`)** နှင့် 22 morpho-optical features ပေါင်းစပ်မှု။
2. **Original `16,145`-grain Multi-iPhone Myanmar Rice Dataset** (`MD5` duplicate guard + tray-level split)။
3. **`1D-FFT` Ruler Calibration + Canonical `27.3 px/mm` Resampling + Voronoi `was_split` Contact Fix**။
4. **Official MRF Export Specification Engine + `Small Whole` vs `Broken` Separation + `>300×` Cost Reduction (`<$50`)**။

## 12. Technology Transfer / Commercialization & Modular Scalability
* ပြည်တွင်း၌ ကျပ် `150,000` (`~$50`) အောက်ဖြင့် Matte-Black LED Inspection Box ထုတ်လုပ်ပြီး Offline Desktop License ဖြင့် ဆန်စက်နှင့် ပွဲရုံများတွင် ချက်ချင်း အသုံးပြုနိုင်ပါသည်။
* **Modular Future Expansion:** `AS7263` 6-Channel NIR Spectral Sensor (အစိုဓာတ်/ဆန်ဟောင်း-ဆန်သစ်) နှင့် မတ်ပဲ၊ ပဲတီစိမ်း၊ နှမ်း ကုန်စည်ဒိုင်များသို့ တိုးချဲ့နိုင်ပါသည်။

## 13. Implementation Plan
* **Phase 1 (Completed — Dec 14–22, 2026):** `129`-tray multi-iPhone dataset (`16,145` grains), `YOLOv11s-Seg` + `ConvNeXt-S` + `Swin-S` `v4.0` (`95.84%`), MRF compliance engine, `Small Whole` separation, offline Web Workbench, PDF/CSV export, GitHub Release `v2.0.0`.
* **Phase 2 (Dec 23 – Jan 5, 2027):** `Manaw Thukha` iPhone 14 replacement, dedicated defect classes (`small_whole`, `yellow_damaged`, `red_streaked`, `foreign_paddy`), Android phone samples & cross-mill blind lot testing.
* **Phase 3 (Jan 6 – Jan 15, 2027):** True matte-black velvet/felt diffused-LED portable inspection box (incl. backlight mode for `Jasmine vs Wungyi`) & `0.01g` digital-scale mass calibration.
* **Phase 4 (Jan 16 – Jan 20, 2027):** Offline stress-testing, final blind trials & NSPU Naypyitaw Final Showcase (Jan 21, 2027) preparation.

## 14. Required Hardware / Software / Resources
* **Compute:** Dual-GPU Workstation (`NVIDIA RTX 4070 12GB` + `RTX 4060 Ti 16GB`) / Standard Presentation Laptop.
* **Optical Setup:** Smartphone Camera (`.HEIC` / `.JPG`) + Matte-Black Diffused-LED Box & Millimeter Ruler.
* **Software:** `Python 3.11`, `PyTorch`, `timm`, `Ultralytics YOLOv11s-Seg`, `OpenCV`, `pillow-heif`, `Scikit-Learn`, `SciPy`, `FastAPI`, `ReportLab`, `QRCode`.

## 15. Team Members' Details *(ဖြည့်စွက်ရန်)*
1. **Team Leader:** `[အမည်၊ တက္ကသိုလ်၊ သင်တန်းနှစ်၊ ဖုန်း၊ Email]`
2. **Member 2:** `[အမည်၊ တက္ကသိုလ်၊ သင်တန်းနှစ်၊ ဖုန်း၊ Email]`
3. **Member 3:** `[အမည်၊ တက္ကသိုလ်၊ သင်တန်းနှစ်၊ ဖုန်း၊ Email]`

## 16. Project In-charge Details *(ရှိပါက ဖြည့်စွက်ရန်)*
* **ကြီးကြပ်သူ ဆရာ/ဆရာမ:** `[အမည်၊ ရာထူး၊ ဌာန၊ တက္ကသိုလ်၊ ဖုန်း၊ Email]`
