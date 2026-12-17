# ShweGrain-AI (ရွှေသီးနှံ AI) — Project Proposal
**AI Innovation Challenge and Technology Showcase, 2027**
*(Lancang - Mekong Cooperation Special Fund Project)*

---

## ၃၀ စက္ကန့်အတွင်း Idea ရှင်းပြရန် (Elevator Pitch for Teammates & Teachers)
မြန်မာ့ဆန်နှင့် ပဲမျိုးစုံ ပြည်တွင်း/ပြည်ပ ရောင်းဝယ်ရေးတွင် ဆန်ကွဲပါဝင်နှုန်း၊ ပျက်စီးစေ့နှင့် **တန်ဖိုးကြီး `ရွှေဘိုပေါ်ဆန်း` ထဲသို့ တန်ဖိုးနည်းဆန် ရောနှောထားမှု (`Variety Adulteration`)** တို့ကို လူ့မျက်စိဖြင့် စစ်ဆေးနေရသဖြင့် အချိန်ကြာပြီး အငြင်းပွားမှုများ ဖြစ်ပေါ်နေပါသည်။ နိုင်ငံခြားထုတ် Optical Grain Analyzer စက်ကြီးများမှာလည်း **$15,000 မှ $40,000** အထိ ဈေးကြီးသဖြင့် ပြည်တွင်း SME ဆန်စက်နှင့် ပွဲရုံများ မသုံးနိုင်ပါ။

**`ShweGrain-AI`** သည် **$50 အောက်** ကုန်ကျသည့် Controlled-LED Imaging Box + Camera နှင့် **3-Stage Deep Learning (`YOLOv11-Seg` + `Fine-Grained Metric Learning` + `Offline Burmese LLM`)** ကို ပေါင်းစပ်ပြီး **၁.၅ စက္ကန့်အတွင်း** ဆန်/ပဲ အစေ့ ၃၀၀ ကျော်ကို တစ်စေ့ချင်း အရည်အသွေးခွဲခြားကာ ဆန်ရောနှောမှု `%` နှင့် Export Grade Certificate ကို အင်တာနက်မလိုဘဲ (100% Offline) ထုတ်ပေးနိုင်သည့် AI စနစ် ဖြစ်ပါသည်။

---

## 1. Project Title
* **English:** `ShweGrain-AI: Deep Learning-Based Myanmar Rice Quality Grading and Variety Adulteration Inspection System`
* **မြန်မာ:** `ShweGrain-AI` — Deep Learning နည်းပညာသုံး မြန်မာ့ဆန် အရည်အသွေးခွဲခြားခြင်းနှင့် အမျိုးအစားရောနှောမှု စစ်ဆေးရေး အထောက်အကူပြုစနစ်

## 2. Selected Track and Sub-field
* **Selected Track:** Track 1 — AI Only
* **Sub-field:** `Computer Vision & Video Analytics` *(Cross-domain Impact: Digital Economy & Agricultural Trade)*

## 3. Project Background / Problem Statement
မြန်မာနိုင်ငံ၏ Digital Economy နှင့် မဲခေါင်ဒေသတွင်း (Lancang-Mekong) နယ်စပ်ကုန်သွယ်ရေးတွင် ဆန်စပါး (`Rice`) နှင့် ပဲမျိုးစုံ (`Pulses` — မတ်ပဲ၊ ပဲတီစိမ်း) သည် အဓိက ပို့ကုန်များ ဖြစ်ပါသည်။ သို့သော် လက်ရှိ အရည်အသွေးစစ်ဆေးမှု ကွင်းဆက်တွင် အောက်ပါ အဓိကပြဿနာ (၃) ရပ် ကြုံတွေ့နေရပါသည် —

1. **လူ့မျက်စိဖြင့် စစ်ဆေးနေရသဖြင့် အချိန်ကြာခြင်းနှင့် စံနှုန်းမတူညီခြင်း (Manual & Subjective Grading):**
   ဆန်စက်၊ ပွဲရုံနှင့် ကုန်စည်ဒိုင်များတွင် ဆန်ကွဲပါဝင်နှုန်း (`Broken Rice %`)၊ ဗိုက်ဖြူစေ့ (`Chalkiness`)၊ အဝါ/ပိုးစားစေ့ (`Damaged/Discolored Grains`) နှင့် အမှိုက်/စပါးလုံး (`Foreign Matter`) တို့ကို လူ့မျက်စိနှင့် ဇာဂနာသုံး၍ ရေတွက်စစ်ဆေးနေရသဖြင့် နမူနာတစ်ခုလျှင် မိနစ် (၂၀) မှ (၃၀) ခန့် ကြာမြင့်ပြီး ရောင်းသူနှင့် ဝယ်သူကြား ဈေးနှုန်းအငြင်းပွားမှုများ မကြာခဏ ဖြစ်ပေါ်နေပါသည်။
2. **ပြည်ပထုတ် စက်ကြီးများ ဈေးနှုန်းအဆမတန် ကြီးမြင့်ခြင်း (Prohibitive Hardware Cost):**
   ဂျပန်နှင့် ဥရောပထုတ် Commercial Optical Grain Scanner စက်များ (ဥပမာ Satake, Kett, Foss) သည် တစ်လုံးလျှင် **$15,000 မှ $40,000** ခန့် ကုန်ကျသဖြင့် မြန်မာနိုင်ငံရှိ အသေးစားနှင့် အလတ်စား (SME) ဆန်စက်၊ ပဲခွဲစက်နှင့် တောင်သူအစုအဖွဲ့ ၉၉% လက်လှမ်းမမီပါ။
3. **ဆန်အမျိုးအစား ရောနှောရောင်းချမှုကို သာမန်မျက်စိဖြင့် စစ်ဆေးရန် ခက်ခဲခြင်း (Variety Adulteration Problem):**
   ဈေးကွက်တန်ဖိုးမြင့် `ရွှေဘိုပေါ်ဆန်း` ကဲ့သို့ အထူးတန်းဝင် ဆန်များထဲသို့ ပုံသဏ္ဌာန်ဆင်တူပြီး ဈေးနှုန်းထက်ဝက်ခန့် သက်သာသော `ဧည့်မထ` သို့မဟုတ် အခြားဆန်များ ရောနှောမှု (`10%–30% Adulteration`) ကို သာမန်မျက်စိဖြင့်လည်းကောင်း၊ ရိုးရိုး Rule-based Image Processing (`OpenCV` အလျား/အနံ တိုင်းတာမှု) ဖြင့်လည်းကောင်း တိကျစွာ ခွဲခြားနိုင်ခြင်း မရှိပါ။

## 4. Project Objectives
1. ဆန်နှင့် ပဲနမူနာ တစ်ကြိမ်တင်ရုံဖြင့် အစေ့ပေါင်း (၂၀၀) မှ (၅၀၀) အထိကို **၂ စက္ကန့်အောက်** အချိန်အတွင်း တစ်စေ့ချင်း Pixel အတိအကျ ခွဲထုတ်စစ်ဆေးနိုင်သော `Instance Segmentation` မော်ဒယ် တည်ဆောက်ရန်။
2. ဆန်ကောင်း (`Head Rice`)၊ ဆန်ကွဲ (`Broken`)၊ ဗိုက်ဖြူ (`Chalky`)၊ ပျက်စီး/အရောင်ပျက်စေ့ (`Damaged`) နှင့် အမျိုးအစားရောနှောမှု (`Variety Adulteration %`) တို့ကို **Accuracy > 95%** ဖြင့် ခွဲခြားပေးနိုင်သော `Fine-Grained Deep Learning Classifier` တည်ဆောက်ရန်။
3. မြန်မာနိုင်ငံ၏ ဒေသရင်း ဆန်နှင့် ပဲမျိုးကွဲများ ပါဝင်သော **Original Myanmar Grain Benchmark Dataset** (အစေ့ပုံပေါင်း ၂၅,၀၀၀+) ကို ကိုယ်တိုင်ဖန်တီးတည်ဆောက်ရန်။
4. အင်တာနက်လိုင်း မလိုအပ်ဘဲ **100% Offline** အလုပ်လုပ်နိုင်ပြီး မြန်မာဘာသာဖြင့် အရည်အသွေးစစ်ဆေးချက် အစီရင်ခံစာ (`Digital Export Grade Certificate`) ထုတ်ပေးနိုင်သော တန်ဖိုးနည်း (**$50 အောက်**) `Human-in-the-Loop Decision-Support Prototype` ဖန်တီးရန်။

## 5. Proposed Solution
**`ShweGrain-AI`** သည် ဈေးသက်သာသော Controlled-Lighting Imaging Box (အလင်းရောင် ထိန်းညှိထားသော အောက်ခံအနက်ရောင် LED Box နှင့် High-Resolution Smartphone/USB Camera) ကို ခေတ်မီ **3-Stage Deep Learning Pipeline** နှင့် ချိတ်ဆက်ထားသည့် Software + Portable Optical Setup ဖြစ်ပါသည်။

အသုံးပြုသူ (ဆန်စက်ပိုင်ရှင်၊ ကုန်သည်၊ အရည်အသွေးစစ်ဆေးရေးမှူး) သည် ဆန် သို့မဟုတ် ပဲ လက်တစ်ဆုပ်စာကို Inspection Tray ပေါ် ဖြန့်ချပြီး ခလုတ်တစ်ချက် နှိပ်လိုက်ရုံဖြင့် —
* ကင်မရာမြင်ကွင်းရှိ အစေ့တိုင်းကို အရည်အသွေးအလိုက် အရောင် (`Color-coded Segmentation Masks`) ခွဲခြားပြသပေးခြင်း၊
* အလေးချိန်အချိုးအစား ခန့်မှန်းချက်ဖြင့် `Head Rice %`, `Broken %`, `Chalky %`, `Damaged %` နှင့် `Variety Purity / Adulteration %` တို့ကို တွက်ချက်ပေးခြင်း၊
* AI က မည်သည့်အချက်ပေါ် မူတည်၍ ဆန်ရောနှောမှု သို့မဟုတ် ချို့ယွင်းချက်ဟု ဆုံးဖြတ်ကြောင်း `Explainable AI (Grad-CAM Heatmap)` ဖြင့် ပွင့်လင်းမြင်သာစွာ ပြသပေးခြင်း၊
* မြန်မာ့ပို့ကုန် စံချိန်စံညွှန်း (ဥပမာ *Export Grade 5% Broken, 15% Broken, Domestic Standard*) နှင့် ကိုက်ညီမှု ရှိ/မရှိ အကြံပြုချက်နှင့် QR Code ပါဝင်သော မြန်မာ/အင်္ဂလိပ် စစ်ဆေးချက်လက်မှတ် ထုတ်ပေးခြင်းတို့ကို လုပ်ဆောင်ပေးပါသည်။

*(မှတ်ချက် — ဤစနစ်သည် လူ၏ဆုံးဖြတ်ချက်ကို အလိုအလျောက် အစားထိုးခြင်း မဟုတ်ဘဲ စစ်ဆေးရေးမှူးနှင့် ရောင်းသူ/ဝယ်သူများ မျက်မြင်သက်သေဖြင့် ပွင့်လင်းမြင်သာစွာ ဆုံးဖြတ်နိုင်ရန် ကူညီပေးသည့် Decision-Support Prototype ဖြစ်ပါသည်။)*

## 6. AI Technology and Methodology

### အဘယ်ကြောင့် သာမန် Programming / OpenCV ဖြင့် မလုံလောက်သနည်း? (True Role of AI)
ရိုးရိုး `OpenCV` (`Thresholding`, `Watershed`, `Aspect-Ratio Rules`) သည် —
1. ဆန်စေ့များ တစ်စေ့နှင့်တစ်စေ့ ထိကပ်နေချိန်တွင် အစေ့နှစ်စေ့ကို တစ်စေ့တည်းဟု မှားဖတ်ခြင်း၊
2. မီးအလင်းပြန်မှု (`Specular Highlight`) ကို ဗိုက်ဖြူစေ့ (`Chalkiness`) ဟု မှားယွင်းသတ်မှတ်ခြင်း၊
3. အရွယ်အစား ဆင်တူသော်လည်း အတွင်းသားဖွဲ့စည်းပုံ (`Micro-texture & Translucency`) ကွာခြားသည့် `ရွှေဘိုပေါ်ဆန်း` နှင့် ရောနှောဆန် (`ဧည့်မထ` / `ဧရာဝတီပေါ်ဆန်း`) တို့ကို လုံးဝ ခွဲခြားနိုင်စွမ်း မရှိခြင်းတို့ကြောင့် Deep Learning မော်ဒယ်များ မဖြစ်မနေ လိုအပ်ပါသည်။

### 3-Stage Deep Learning Pipeline
1. **Stage 1: High-Density Grain Instance Segmentation (`YOLOv11-Seg`)**
   * High-resolution image ထဲရှိ ထိကပ်နေသော အစေ့ပေါင်း (၃၀၀+) ကို Pixel-level polygon masks အဖြစ် သီးခြားစီ ခွဲထုတ်ပါသည်။
   * ရရှိလာသော Mask တစ်ခုချင်းစီကို `Principal Component Analysis (PCA)` ဖြင့် ဒေါင်လိုက်တည့်မတ် (`Canonical Orientation Alignment`) ပြီး Background ဖယ်ရှားကာ `224x224` single-grain patch အဖြစ် ထုတ်ယူပါသည်။
2. **Stage 2: Fine-Grained Multi-Head Classification & Metric Learning (`ConvNeXt-Small` / `DINOv2` + `Supervised Contrastive Loss`)**
   * ဆင်တူသော ဆန်မျိုးကွဲများကြားရှိ သိမ်မွေ့သော Micro-texture နှင့် အလင်းဖောက်နိုင်စွမ်း ကွာခြားချက်ကို သင်ယူနိုင်ရန် `Supervised Contrastive Learning (SupCon)` နှင့် `Cross-Entropy Loss` ပေါင်းစပ်၍ Multi-Head Network ကို လေ့ကျင့်ထားပါသည် —
     * **Head 1 (Physical Quality & Defect Classification):** `Whole Sound Grain`, `Broken Grain` (အလျား < 75% of whole grain reference), `Chalky Grain`, `Discolored/Heat-Damaged`, `Pest-Damaged`, `Paddy/Foreign Matter`.
     * **Head 2 (Variety Purity & Adulteration Head):** `Shwebo Pawsan`, `Ayeyarwady Pawsan`, `Emata`, `Manaw Thukha` စသည်ဖြင့် မျိုးကွဲစစ်မှန်မှုကို စစ်ဆေးပြီး ရောနှောပါဝင်နှုန်း (`Adulteration Ratio`) ကို တွက်ချက်ပါသည်။
   * **Explainable AI (`Grad-CAM`):** သံသယရှိသော အစေ့များအပေါ် AI က အာရုံစိုက်ကြည့်ရှုခဲ့သည့် Feature နေရာများကို Heatmap ဖြင့် ပြသပေးပါသည်။
3. **Stage 3: Offline Burmese AI Inspection Analyst (`Quantized Local LLM — Qwen2.5-7B-Instruct`)**
   * Stage 1 နှင့် 2 မှ ထွက်ပေါ်လာသော Structured JSON Metrics များကို အခြေခံ၍ မြန်မာ့ပို့ကုန် စံချိန်စံညွှန်း ဇယား (`Rule-grounded Context`) နှင့် တိုက်ဆိုင်ကာ မြန်မာဘာသာဖြင့် အရည်အသွေး သုံးသပ်ချက်၊ ဆန်စက်ကြိတ်ခွဲမှု အကြံပြုချက်နှင့် PDF Inspection Certificate ကို Offline ထုတ်ပေးပါသည်။

## 7. System Architecture / Workflow
1. **Input Acquisition:** Matte-black LED Tray ပေါ်ရှိ ဆန်/ပဲ နမူနာကို High-Res Camera ဖြင့် ရိုက်ကူးခြင်း။
2. **Dense Segmentation (`GPU 1 / TensorRT`):** `YOLOv11-Seg` ဖြင့် အစေ့တစ်စေ့ချင်း Mask ခွဲထုတ်ပြီး `PCA Alignment` ဖြင့် တည့်မတ်ခြင်း။
3. **Multi-Head Inference (`GPU 1 / TensorRT`):** `ConvNeXt / DINOv2` ဖြင့် Defect Class နှင့် Variety Purity ကို တစ်ပြိုင်နက် စစ်ဆေးပြီး `Grad-CAM` ထုတ်ယူခြင်း။
4. **Statistical & Mass-Ratio Aggregation:** အစေ့အရွယ်အစား/ဧရိယာ အချိုးအစားပေါ် မူတည်၍ အလေးချိန်အခြေပြု ရာခိုင်နှုန်း (`Weight-estimated Grade %`) တွက်ချက်ခြင်း။
5. **Offline Burmese Report (`GPU 2 / Local LLM`):** `Qwen2.5-7B` မှ မြန်မာဘာသာဖြင့် သုံးသပ်ချက်နှင့် QR Digital Inspection Certificate ထုတ်ပေးခြင်း။

## 8. Data / Dataset and Source
ပြိုင်ပွဲစည်းမျဉ်း (ဆ-၁၊ ဆ-၂၊ ဆ-၃) နှင့်အညီ Dataset ရင်းမြစ်နှင့် Open-source Model အသုံးပြုပုံကို အောက်ပါအတိုင်း ပွင့်လင်းတိကျစွာ ဖော်ပြအပ်ပါသည် —

* **Primary Dataset (100% Self-Collected Original Myanmar Rice Benchmark Dataset):** ပြည်တွင်းဈေးကွက်မှ မြန်မာ့ဆန်မျိုးကွဲ (၇) မျိုး (`ရွှေဘိုပေါ်ဆန်းမွှေး`၊ `စံပယ်ဆန်မွှေး`၊ `မဂျမ်းတော`၊ `မနောသုခ`၊ `ရက် ၉၀`၊ `ကောက်ညှင်းဆန်`၊ `ဝန်ကြီးဆန်`) နှင့် ချို့ယွင်းချက်/ဆန်ကွဲ နမူနာများကို Controlled Matte-Black Optical Setup အောက်တွင် High-Resolution (`4032×3024`) ဖြင့် ကိုယ်တိုင်ရိုက်ကူးပြီး **ပုံပေါင်း (၁၀၅) ပုံမှ ဆန်စေ့ပေါင်း `13,791` စေ့** (`Train = 11,013`, `Held-Out Val = 2,778`) + လက်ဖြင့် အစေ့အတိအကျ ရေတွက်ရောနှောထားသော ပြင်ပစမ်းသပ်ပုံ (`Blind Mixed Benchmarks`) များ ပါဝင်သည့် 100% Original Dataset ကို တည်ဆောက်ပြီး ဖြစ်ပါသည်။ (Final Showcase အမီ အစေ့ပေါင်း `25,000+` အထိ ထပ်မံတိုးချဲ့သွားပါမည်။)
* **Baseline Reference Dataset:** Open-source `UCI / Kaggle Rice Image Dataset` (Public Domain) ကို Baseline Architecture စမ်းသပ်နှိုင်းယှဉ်ရန်အတွက်သာ အသုံးပြုပါသည်။
* **Open-Source Frameworks & Pre-trained Models Attribution:** `Ultralytics YOLOv11-Seg` နှင့် `timm ConvNeXt / DINOv2` Pre-trained Backbones များကို Transfer Learning အခြေခံအဖြစ် အသုံးပြုပြီး Custom Multi-Head Architecture၊ `SupCon Loss` နှင့် Myanmar Dataset ပေါ်တွင် အဖွဲ့မှ ကိုယ်တိုင် Fine-tuning ပြုလုပ်ပါသည်။ `Qwen2.5-7B-Instruct` (Apache 2.0) ကို Offline မြန်မာဘာသာ အစီရင်ခံစာ ထုတ်ပေးသည့် အပိုင်းတွင်သာ အသုံးပြုပါသည်။

## 9. Prototype / Expected Output
1. **Portable Controlled-LED Inspection Box:** ပြင်ပအလင်းရောင် အနှောင့်အယှက် ကင်းစင်စေမည့် သယ်ဆောင်ရလွယ်ကူသော Matte-black LED စမ်းသပ်ဗန်း။
2. **Real-Time Interactive Web Application (`FastAPI` + Modern Web UI):** Live Camera Capture / Upload၊ Color-coded Grain Masks၊ Interactive `Grad-CAM` Viewer နှင့် `Variety Adulteration Alert` Dashboard။
3. **Bilingual Digital Inspection Certificate:** QR Code ပါဝင်သော မြန်မာ/အင်္ဂလိပ် PDF အရည်အသွေး စစ်ဆေးချက်လက်မှတ်။
4. **Verified Working Prototype v2.0 Metrics (Achieved on 13,856-Grain Dataset):**
   * `YOLOv11s-Seg v2` Dense Grain Segmentation: **Mask Precision `95.8%` (`Box mAP@50 = 94.3%`, `8.9 ms` GPU inference)**
   * `ShweGrain-AI v2.0` Tri-Paradigm Dual-GPU Ensemble (`ConvNeXt-Small` + `Swin-Small Vision Transformer` + `22-Feature GBDT Metrology`) Held-Out 7-Variety Classification: **Overall Accuracy `92.60%` / Macro-F1 `92.58%`** (`ရွှေဘိုပေါ်ဆန်းမွှေး` **`99.5%`**, `ကောက်ညှင်းဆန်` **`99.2%`**, `ရက် ၉၀` **`96.6%`**, `မနောသုခ` **`93.7%`**, `ဝန်ကြီးဆန်` **`92.9%`**) နှင့် Broken Kernel Detection **F1 `96.38%`** (100% Offline; Classical OpenCV+GBDT Baseline `78.08%` ထက် **`+14.52%`** ပိုမိုတိကျကြောင်း Ablation Study ဖြင့် သက်သေပြပြီး).

## 10. Application and Benefits
* **ဆန်စက်များ (`Rice Mills`):** ကြိတ်ခွဲနေစဉ် ဆန်ကွဲထွက်နှုန်းကို ချက်ချင်းသိရှိပြီး စက်ချိန်ညှိနိုင်သဖြင့် ဆုံးရှုံးမှု လျှော့ချနိုင်ခြင်း။
* **ကုန်စည်ဒိုင်နှင့် ပို့ကုန်လုပ်ငန်းများ:** မိနစ် (၃၀) ကြာ စစ်ဆေးမှုကို စက္ကန့်ပိုင်းသို့ လျှော့ချပြီး ပွင့်လင်းမြင်သာသော အရောင်းအဝယ် စံနှုန်း ဖော်ဆောင်နိုင်ခြင်း။
* **စားသုံးသူ ကာကွယ်ရေး:** တန်ဖိုးကြီး ပြည်တွင်းဆန်မျိုးကွဲများ (`ရွှေဘိုပေါ်ဆန်းမွှေး`၊ `စံပယ်ဆန်မွှေး`) အရည်အသွေးတုပ ရောနှောခံရခြင်းမှ ကာကွယ်ပေးခြင်း။

## 11. Innovation / Novelty
1. **First Fine-Grained Variety Adulteration AI for Myanmar Rice:** သာမန် ဆန်ကွဲရေတွက်ခြင်းထက် ကျော်လွန်၍ အရွယ်အစားတူ ဆန်ရှည်မျိုးကွဲချင်း ရောနှောမှု (`စံပယ်ဆန်မွှေး` vs `ရက် ၉၀`) အပါအဝင် မြန်မာ့ဆန်မျိုးကွဲ (၇) မျိုးကို `ConvNeXt + Supervised Contrastive Learning + Empirical Bayes Calibration` ဖြင့် တိကျစွာ ခွဲခြားနိုင်ခြင်း။
2. **1D-FFT Automatic Ruler Calibration & Original 13,791-Grain Dataset:** နိုင်ငံတကာတွင် မရှိသေးသော မြန်မာ့ဆန်မျိုးကွဲ (၇) မျိုး Dataset အသစ်နှင့် မည်သည့်ဖုန်းကင်မရာဖြင့် ရိုက်ကူးသည်ဖြစ်စေ ပေတံမှ `pixels/mm` ကို `1D-FFT` ဖြင့် အလိုအလျောက် ချိန်ညှိပေးနိုင်ခြင်း။
3. **500x Cost Reduction:** **$25,000+** တန် ပြည်ပစက်ကြီးများ၏ လုပ်ဆောင်ချက်ကို **$50 အောက်** Portable Setup နှင့် 100% Offline Local GPU AI ဖြင့် အစားထိုးနိုင်ခြင်း။

## 12. Technology Transfer / Commercialization Potential & Modular Scalability
* Portable LED Box + Camera Kit ကို ပြည်တွင်း၌ ကျပ် (၁) သိန်းခွဲအောက်ဖြင့် ထုတ်လုပ်နိုင်ပြီး ဆန်စက်၊ ပွဲရုံနှင့် ပို့ကုန်ကုမ္ပဏီများသို့ Software Subscription / Offline License စနစ်ဖြင့် ချက်ချင်း ဈေးကွက်တင် ရောင်းချနိုင်ပါသည်။
* **Modular Hardware & Crop Expansion:** စနစ်အား Modular Architecture ဖြင့် တည်ဆောက်ထားသဖြင့် အနာဂတ်တွင် **`AS7263` 6-Channel Near-Infrared (NIR) Spectral Sensor** တွဲဖက်၍ ဆန်အတွင်းသား အစိုဓာတ်/ဆန်ဟောင်း-ဆန်သစ် စစ်ဆေးခြင်းနှင့် မတ်ပဲ၊ ပဲတီစိမ်း၊ နှမ်း ကုန်စည်ဒိုင်များသို့ အလွယ်တကူ တိုးချဲ့ချိတ်ဆက်နိုင်ပါသည်။

## 13. Implementation Plan
* **Phase 1 (Dec 14 – Dec 22, 2026):** ဆန်နမူနာများ စုဆောင်းရိုက်ကူးခြင်း၊ `SAM 2` + Human Verification ဖြင့် ပထမအသုတ် Dataset (၁၀,၀၀၀+ grains) တည်ဆောက်ခြင်း၊ Baseline Model Train ခြင်း၊ **Partial Demo Video** ရိုက်ကူး၍ Proposal တင်သွင်းခြင်း (Dec 23)။
* **Phase 2 (Dec 24 – Jan 5, 2027):** Dataset ကို အစေ့ (၃၀,၀၀၀+) အထိ တိုးချဲ့ခြင်း (ပဲမျိုးစုံ ထည့်သွင်းခြင်း)၊ `SupCon Loss` နှင့် `Grad-CAM` အဆင့်မြှင့်တင်ခြင်း။
* **Phase 3 (Jan 6 – Jan 15, 2027):** Portable LED Box တည်ဆောက်ခြင်း၊ `ONNX / TensorRT FP16` Quantization၊ Offline Burmese LLM Certificate နှင့် Web UI အချောသတ်ခြင်း။
* **Phase 4 (Jan 16 – Jan 20, 2027):** Blind Sample Accuracy Validation၊ 100% Offline Stress-Testing နှင့် နေပြည်တော် (NSPU) Final Showcase (Jan 21) အတွက် ပြင်ဆင်ခြင်း။

## 14. Required Hardware / Software / Resources
* **Compute Hardware:** Local Dual-GPU Workstation (`NVIDIA GeForce RTX 4070` 12GB VRAM + `NVIDIA GeForce RTX 4060 Ti` 16GB VRAM — 28GB Total CUDA VRAM) & Presentation Laptop.
* **Optical Setup:** High-Resolution Smartphone/USB Camera + Custom Matte-Black Diffused-LED Inspection Box.
* **Software Stack:** `Python`, `PyTorch`, `TensorRT / ONNX Runtime`, `Ultralytics YOLOv11-Seg`, `timm` (`ConvNeXt`/`DINOv2`), `SAM 2`, `OpenCV`, `Ollama` (`Qwen2.5-7B`), `FastAPI`, Modern Web Frontend, `ReportLab`.

## 15. Team Members' Details
*(အဖွဲ့ဝင် အများဆုံး ၃ ဦး — အချက်အလက်များ ဖြည့်စွက်ရန်)*
1. **Team Leader (AI & Computer Vision Lead):** `[အမည်၊ တက္ကသိုလ်၊ သင်တန်းနှစ်၊ ဖုန်း၊ Email]`
2. **Member 2 (Data & Multimodal Backend Engineer):** `[အမည်၊ တက္ကသိုလ်၊ သင်တန်းနှစ်၊ ဖုန်း၊ Email]`
3. **Member 3 (Full-Stack UI, Hardware Box & Evaluation Lead):** `[အမည်၊ တက္ကသိုလ်၊ သင်တန်းနှစ်၊ ဖုန်း၊ Email]`

## 16. Project In-charge Details *(ရှိပါက ဖြည့်စွက်ရန်)*
* **ကြီးကြပ်သူ ဆရာ/ဆရာမ:** `[အမည်၊ ရာထူး၊ ဌာန၊ တက္ကသိုလ်၊ ဖုန်း၊ Email]`
