"""
ShweGrain-AI v2.0 FastAPI Backend Server:
  - Dual-GPU Hybrid CNN + Vision Transformer Ensemble (100% Offline)
  - Interactive Click-Any-Grain Digital Microscope + On-Demand Live Grad-CAM
  - Economic Fraud / Market Loss Calculator (MMK)
  - Photo-Embedded QR PDF Certificate & UTF-8 Excel CSV Export
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles

from src.grain_extractor import load_image_bgr, VARIETY_MAP, SLUG_TO_EN, DEFAULT_BAG_PRICE_MMK
from src.inference import ShweGrainInspector, generate_certificate_pdf, generate_grains_csv

app = FastAPI(title="ShweGrain-AI v2.0 Inspection Platform", version="2.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

INSPECTOR: Optional[ShweGrainInspector] = None
LAST_RESULTS: dict[str, dict] = {}
PATCH_CACHE: dict[str, dict[int, tuple]] = {}

PRESET_SAMPLES = {
    "mix_jasmine_yat90": {
        "label_mm": "စံပယ်ဆန်မွှေး (70) + ရက် ၉၀ (30)",
        "label_en": "Long-Grain Adulteration (70% Jasmine + 30% Yat-90)",
        "path": "rice/mixed_test/စံပယ်(၇၀)ရက်၉၀(၃၀).HEIC",
    },
    "mix_shwebo_yat90": {
        "label_mm": "ရွှေဘိုပေါ်ဆန်း (80) + ရက် ၉၀ (~30)",
        "label_en": "Premium Pawsan Adulteration (Shwebo + Yat-90)",
        "path": "rice/mixed_test/ရွှေဘို(၈၀)ရက်၉၀(၂၀).HEIC",
    },
    "mix_shwebo_broken": {
        "label_mm": "ရွှေဘို အကောင်း (85) + ဆန်ကွဲ (15)",
        "label_en": "Export Broken Grading (85% Head Rice + 15% Broken)",
        "path": "rice/mixed_test/ရွှေဘိုအကောင်း(၈၅)ဆန်ကွဲ(၁၅).HEIC",
    },
    "pure_shwebo": {
        "label_mm": "၁၀၀% မျိုးသန့် ရွှေဘိုပေါ်ဆန်းမွှေး",
        "label_en": "Pure Shwebo Pawsan Held-Out Tray",
        "path": "rice/ရွှေဘိုပေါ်ဆန်းမွှေး/IMG_4098.HEIC",
    },
    "pure_jasmine": {
        "label_mm": "၁၀၀% မျိုးသန့် စံပယ်ဆန်မွှေး",
        "label_en": "Pure Jasmine Fragrant Held-Out Tray",
        "path": "rice/စံပယ်ဆန်မွှေး/IMG_4119.HEIC",
    },
    "ip14_broken_mix": {
        "label_mm": "iPhone 14 ဆန်ကွဲနမူနာ (Unseen Broken Tray)",
        "label_en": "Cross-Camera iPhone 14 Broken Rice Test",
        "path": "rice/defects/broken/mix1.HEIC",
    },
}


def get_inspector() -> ShweGrainInspector:
    global INSPECTOR
    if INSPECTOR is None:
        INSPECTOR = ShweGrainInspector()
    return INSPECTOR


def _cache_and_clean(result: dict) -> dict:
    patches = result.pop("_internal_patches", None)
    insp_id = result.get("inspection_id")
    if insp_id:
        # Keep last 12 sessions in memory
        if len(LAST_RESULTS) >= 12:
            oldest = next(iter(LAST_RESULTS))
            LAST_RESULTS.pop(oldest, None)
            PATCH_CACHE.pop(oldest, None)
        LAST_RESULTS[insp_id] = result
        if patches is not None:
            PATCH_CACHE[insp_id] = patches
    return result


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return Path("static/index.html").read_text(encoding="utf-8")


@app.get("/api/meta")
def api_meta():
    eval_path = Path("outputs/benchmark_results/evaluation_report.json")
    eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    varieties = [
        {
            "slug": slug,
            "mm": mm,
            "en": SLUG_TO_EN[slug],
            "default_price_mmk": DEFAULT_BAG_PRICE_MMK.get(slug, 120000),
        }
        for mm, slug in VARIETY_MAP.items()
    ]
    presets = [
        {"key": k, "label_mm": v["label_mm"], "label_en": v["label_en"]}
        for k, v in PRESET_SAMPLES.items()
        if Path(v["path"]).exists()
    ]
    return {"varieties": varieties, "presets": presets, "evaluation": eval_data}


@app.post("/api/inspect")
async def api_inspect(
    file: UploadFile = File(...),
    expected_variety: str = Form(""),
    prices_json: str = Form(""),
):
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    raw_bytes = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        img_bgr = load_image_bgr(tmp_path)
        recent_dir = Path("outputs/recent_uploads")
        recent_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(recent_dir.glob("upload_*"), key=lambda p: p.stat().st_mtime)
        for old_p in existing[:-9]:
            old_p.unlink(missing_ok=True)
        import time as _t
        (recent_dir / f"upload_{int(_t.time() * 1000)}{suffix}").write_bytes(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    custom_prices = json.loads(prices_json) if prices_json.strip() else None
    inspector = get_inspector()
    exp_slug = expected_variety.strip() if expected_variety.strip() else None
    result = inspector.inspect_image(
        img_bgr, expected_variety_slug=exp_slug, bag_prices_mmk=custom_prices, generate_visuals=True
    )
    return _cache_and_clean(result)


@app.post("/api/inspect_preset/{preset_key}")
def api_inspect_preset(preset_key: str, expected_variety: str = "", prices_json: str = ""):
    if preset_key not in PRESET_SAMPLES:
        raise HTTPException(status_code=404, detail="Unknown preset sample")
    fpath = Path(PRESET_SAMPLES[preset_key]["path"])
    if not fpath.exists():
        raise HTTPException(status_code=404, detail=f"Sample file missing: {fpath}")

    custom_prices = json.loads(prices_json) if prices_json.strip() else None
    img_bgr = load_image_bgr(fpath)
    inspector = get_inspector()
    exp_slug = expected_variety.strip() if expected_variety.strip() else None
    result = inspector.inspect_image(
        img_bgr, expected_variety_slug=exp_slug, bag_prices_mmk=custom_prices, generate_visuals=True
    )
    result["preset_label_mm"] = PRESET_SAMPLES[preset_key]["label_mm"]
    result["preset_label_en"] = PRESET_SAMPLES[preset_key]["label_en"]
    return _cache_and_clean(result)


@app.get("/api/grain_detail/{inspection_id}/{grain_id}")
def api_grain_detail(inspection_id: str, grain_id: int):
    if inspection_id not in LAST_RESULTS or inspection_id not in PATCH_CACHE:
        raise HTTPException(status_code=404, detail="Inspection session not found")
    res = LAST_RESULTS[inspection_id]
    patches = PATCH_CACHE[inspection_id]
    if grain_id not in patches:
        raise HTTPException(status_code=404, detail=f"Grain #{grain_id} not found")

    rec = next((g for g in res["grains"] if g["grain_id"] == grain_id), None)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Grain record #{grain_id} missing")

    patch_bgr, norm_morph = patches[grain_id]
    inspector = get_inspector()
    pair_b64 = inspector.compute_single_grain_gradcam(patch_bgr, norm_morph, rec["variety_slug"])
    return {"grain": rec, "gradcam_pair_b64": pair_b64}


@app.get("/api/certificate/{inspection_id}")
def api_certificate(inspection_id: str):
    if inspection_id not in LAST_RESULTS:
        raise HTTPException(status_code=404, detail="Inspection session expired or not found")
    pdf_bytes = generate_certificate_pdf(LAST_RESULTS[inspection_id])
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{inspection_id}_Certificate.pdf"'},
    )


@app.get("/api/export_csv/{inspection_id}")
def api_export_csv(inspection_id: str):
    if inspection_id not in LAST_RESULTS:
        raise HTTPException(status_code=404, detail="Inspection session expired or not found")
    csv_str = generate_grains_csv(LAST_RESULTS[inspection_id])
    return Response(
        content=csv_str.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{inspection_id}_Grains.csv"'},
    )


@app.get("/api/confusion_matrix")
def api_confusion_matrix():
    clean_cm = Path("outputs/ppt_assets_human/clean_cm.png")
    if clean_cm.exists():
        return FileResponse(clean_cm)
    cm_path = Path("outputs/benchmark_results/confusion_matrix.png")
    if not cm_path.exists():
        raise HTTPException(status_code=404, detail="Confusion matrix not generated yet")
    return FileResponse(cm_path)
