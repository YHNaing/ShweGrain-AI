"""
Official Myanmar Rice Federation (MRF) Export Specification Compliance Engine
Reference: https://www.myanmarricefederation.org/rice-specification/

Covers:
  1. Official MRF Variety Class Grouping (Emata E, Zeera Z, Paw San P, Nga Sein N, Glutinous G)
  2. Official MRF Length-Proportional Kernel Sizing:
       - Head Rice / Whole Kernel : >= 3/4 (75.0%) of unbroken average length
       - Big Broken               : 2/3 to < 3/4 (66.7% - 74.9%)
       - Broken (MRF 2/3 Basis)   : 1/4 to < 2/3 (25.0% - 66.6%)
       - Small Broken / Chips     : < 1/4 (< 25.0%)
  3. Maximum Allowance of Defect Mixtures for 5%, 10%, 15%, and 25% Broken Export Grades
     (Chalky, Yellow, Damaged, Red & Red-Streaked, Foreign/Other Variety, plus honest
      manual/future-sensor slots for Moisture <= 14.0%, Paddy pcs/kg, and Foreign Matter <= 0.5%).
"""

from __future__ import annotations

from typing import Any, Dict, List

MRF_SOURCE_URL = "https://www.myanmarricefederation.org/rice-specification/"

# Official MRF Variety Type Classifications
MRF_VARIETY_CLASSES: Dict[str, Dict[str, str]] = {
    "shwebo_pawsan": {
        "code": "P",
        "class_en": "Paw San (Medium & Round)",
        "class_mm": "ပေါ်ဆန်းအုပ်စု (P)",
        "milling_default": "Well Milled, Double Polished & Sortexed",
    },
    "jasmine_fragrant": {
        "code": "E/Z",
        "class_en": "Emata / Zeera (Long Slender)",
        "class_mm": "ဧည့်မထ / ဇီယာ အုပ်စု (E/Z)",
        "milling_default": "Well Milled, Double Polished & Sortexed",
    },
    "magyamtaw": {
        "code": "E",
        "class_en": "Emata (Long Grain)",
        "class_mm": "ဧည့်မထ အုပ်စု (E)",
        "milling_default": "Well Milled, Sortexed",
    },
    "manaw_thukha": {
        "code": "N",
        "class_en": "Nga Sein / Short-Medium",
        "class_mm": "ငစိန် / မနောသုခ အုပ်စု (N)",
        "milling_default": "Well Milled / Reasonably Well Milled",
    },
    "yat_90": {
        "code": "E",
        "class_en": "Emata (Long Grain)",
        "class_mm": "ဧည့်မထ အုပ်စု (E)",
        "milling_default": "Well Milled, Sortexed",
    },
    "glutinous_sticky": {
        "code": "G",
        "class_en": "Glutinous / Sticky Rice",
        "class_mm": "ကောက်ညှင်းဆန် အုပ်စု (G)",
        "milling_default": "Well Milled, Polished",
    },
    "wungyi": {
        "code": "E",
        "class_en": "Emata (Long Grain)",
        "class_mm": "ဧည့်မထ အုပ်စု (E)",
        "milling_default": "Well Milled, Double Polished & Sortexed",
    },
}

# Official MRF Export Grade Maximum Allowances (%)
MRF_GRADE_SPECS: Dict[str, Dict[str, Any]] = {
    "5%": {
        "label_en": "5% Broken (Super / Special)",
        "label_mm": "ဆန်ကွဲ ၅% အထူးတန်း",
        "min_head_pct": 95.0,
        "max_broken_23_pct": 5.0,
        "max_chalky_pct": 6.0,
        "max_yellow_pct": 0.5,
        "max_damaged_pct": 2.0,
        "max_red_pct": 2.0,
        "max_foreign_var_pct": 3.0,
        "max_foreign_matter_pct": 0.5,
        "max_paddy_per_kg": 10,
        "max_moisture_pct": 14.0,
        "milling_degree": "Extra Well / Well Milled, Double Polished, Sortexed",
    },
    "10%": {
        "label_en": "10% Broken (Export Grade)",
        "label_mm": "ဆန်ကွဲ ၁၀% ပို့ကုန်အဆင့်",
        "min_head_pct": 90.0,
        "max_broken_23_pct": 10.0,
        "max_chalky_pct": 6.0,
        "max_yellow_pct": 0.5,
        "max_damaged_pct": 2.0,
        "max_red_pct": 2.0,
        "max_foreign_var_pct": 3.0,
        "max_foreign_matter_pct": 0.5,
        "max_paddy_per_kg": 10,
        "max_moisture_pct": 14.0,
        "milling_degree": "Well Milled, Double Polished, Sortexed",
    },
    "15%": {
        "label_en": "15% Broken (Standard Export)",
        "label_mm": "ဆန်ကွဲ ၁၅% သာမန်ပို့ကုန်",
        "min_head_pct": 85.0,
        "max_broken_23_pct": 15.0,
        "max_chalky_pct": 6.0,
        "max_yellow_pct": 1.0,
        "max_damaged_pct": 2.0,
        "max_red_pct": 2.5,
        "max_foreign_var_pct": 5.0,
        "max_foreign_matter_pct": 0.5,
        "max_paddy_per_kg": 20,
        "max_moisture_pct": 14.0,
        "milling_degree": "Well Milled / Reasonably Well Milled",
    },
    "25%": {
        "label_en": "25% Broken (Commercial)",
        "label_mm": "ဆန်ကွဲ ၂၅% ကုန်သွယ်မှုအဆင့်",
        "min_head_pct": 75.0,
        "max_broken_23_pct": 25.0,
        "max_chalky_pct": 8.0,
        "max_yellow_pct": 1.5,
        "max_damaged_pct": 3.0,
        "max_red_pct": 3.0,
        "max_foreign_var_pct": 5.0,
        "max_foreign_matter_pct": 1.0,
        "max_paddy_per_kg": 30,
        "max_moisture_pct": 14.0,
        "milling_degree": "Reasonably Well Milled",
    },
}


def classify_grain_length_class(avg_whole_length_mm: float) -> tuple[str, str]:
    """MRF / international average unbroken kernel length classification."""
    if avg_whole_length_mm >= 6.5:
        return "Super Long Grain (>= 6.5 mm)", "အလွန်ရှည် (Super Long >= 6.5 mm)"
    if avg_whole_length_mm >= 6.0:
        return "Long Grain (6.0 - 6.49 mm)", "ဆန်ရှည် (Long 6.0 - 6.49 mm)"
    if avg_whole_length_mm >= 5.2:
        return "Medium / Short Grain (5.2 - 5.99 mm)", "ဆန်လတ်/ဆန်ပု (5.2 - 5.99 mm)"
    return "Short Grain (< 5.2 mm)", "ဆန်တို (< 5.2 mm)"


def classify_mrf_kernel_size(length_mm: float, ref_whole_length_mm: float, neural_broken: bool = False) -> str:
    """
    Classify individual kernel by official MRF proportional length fractions:
      - 'head'         : >= 3/4 (75%) of unbroken average length
      - 'big_broken'   : 2/3 to < 3/4 (66.7% - 74.9%)
      - 'broken_23'    : 1/4 to < 2/3 (25.0% - 66.6%)  [Official MRF 2/3 Broken Basis]
      - 'small_broken' : < 1/4 (< 25.0%)
    """
    ratio = length_mm / max(1.0, ref_whole_length_mm)
    if ratio < 0.25:
        return "small_broken"
    if ratio < (2.0 / 3.0):
        return "broken_23"
    if ratio < 0.75:
        return "big_broken"
    # Diagonal/corner fracture caught by neural broken head slightly above 0.75 length
    if neural_broken and ratio < 0.83:
        return "big_broken"
    return "head"


def evaluate_mrf_compliance(
    primary_slug: str,
    avg_whole_length_mm: float,
    size_counts: Dict[str, int],
    total_grains: int,
    chalky_pct: float,
    yellow_pct: float,
    damaged_pct: float,
    red_streaked_pct: float,
    foreign_var_pct: float,
) -> Dict[str, Any]:
    """Compute official MRF compliance across all 4 export grades (5%, 10%, 15%, 25%)."""
    n = max(1, total_grains)
    head_pct = round(100.0 * size_counts.get("head", 0) / n, 2)
    big_brk_pct = round(100.0 * size_counts.get("big_broken", 0) / n, 2)
    brk_23_pct = round(100.0 * (size_counts.get("broken_23", 0) + size_counts.get("small_broken", 0)) / n, 2)
    small_brk_pct = round(100.0 * size_counts.get("small_broken", 0) / n, 2)
    # Note: Glutinous (naturally opaque) & Shwebo Pawsan (signature pearly white-belly trait) are shown
    # transparently as measured %, while Emata/White Rice enforces strict MRF 6%-8% chalky maximum!
    chalky_exempt = primary_slug in ("glutinous_sticky", "shwebo_pawsan")
    chalky_note = (
        "Natural opaque trait (Glutinous)"
        if primary_slug == "glutinous_sticky"
        else ("Pearly white-belly trait (Pawsan)" if primary_slug == "shwebo_pawsan" else "")
    )
    effective_chalky_for_limit = 0.0 if chalky_exempt else chalky_pct

    mrf_cls = MRF_VARIETY_CLASSES.get(
        primary_slug,
        {"code": "E", "class_en": "Emata (Long Grain)", "class_mm": "ဧည့်မထ အုပ်စု (E)", "milling_default": "Well Milled"},
    )
    len_cls_en, len_cls_mm = classify_grain_length_class(avg_whole_length_mm)

    grade_evaluations: Dict[str, Dict[str, Any]] = {}
    recommended_grade = "SUB_STANDARD"

    for g_key in ("5%", "10%", "15%", "25%"):
        spec = MRF_GRADE_SPECS[g_key]
        checks: List[Dict[str, Any]] = [
            {
                "key": "broken_23",
                "param_en": "Broken Kernels (2/3 Basis)",
                "param_mm": "ဆန်ကွဲ (< ၂/၃ အလျား)",
                "measured": brk_23_pct,
                "limit": spec["max_broken_23_pct"],
                "unit": "%",
                "op": "<=",
                "pass": brk_23_pct <= spec["max_broken_23_pct"],
                "mode": "ai_optical",
            },
            {
                "key": "foreign_var",
                "param_en": "Other / Foreign Varieties",
                "param_mm": "အခြားဆန် ရောနှောမှု",
                "measured": foreign_var_pct,
                "limit": spec["max_foreign_var_pct"],
                "unit": "%",
                "op": "<=",
                "pass": foreign_var_pct <= spec["max_foreign_var_pct"],
                "mode": "ai_optical",
            },
            {
                "key": "chalky",
                "param_en": "Chalky Kernels (>=50% chalk)",
                "param_mm": "ဗိုက်ဖြူ / ထုံးဖြူစေ့",
                "measured": chalky_pct,
                "limit": spec["max_chalky_pct"],
                "unit": "%",
                "op": "<=",
                "pass": (True if chalky_exempt else effective_chalky_for_limit <= spec["max_chalky_pct"]),
                "mode": "ai_optical",
                "exempt_note": chalky_note,
            },
            {
                "key": "yellow",
                "param_en": "Yellow Kernels",
                "param_mm": "အဝါစေ့",
                "measured": yellow_pct,
                "limit": spec["max_yellow_pct"],
                "unit": "%",
                "op": "<=",
                "pass": yellow_pct <= spec["max_yellow_pct"],
                "mode": "ai_optical",
            },
            {
                "key": "damaged",
                "param_en": "Damaged / Discolored",
                "param_mm": "ပျက်စီး / အရောင်ပျက်စေ့",
                "measured": damaged_pct,
                "limit": spec["max_damaged_pct"],
                "unit": "%",
                "op": "<=",
                "pass": damaged_pct <= spec["max_damaged_pct"],
                "mode": "ai_optical",
            },
            {
                "key": "red_streaked",
                "param_en": "Red & Red-Streaked",
                "param_mm": "အနီစေ့ / အနီစင်းပါစေ့",
                "measured": red_streaked_pct,
                "limit": spec["max_red_pct"],
                "unit": "%",
                "op": "<=",
                "pass": red_streaked_pct <= spec["max_red_pct"],
                "mode": "ai_optical",
            },
        ]
        failed = [c["param_en"] for c in checks if not c["pass"]]
        all_pass = len(failed) == 0
        if all_pass and recommended_grade == "SUB_STANDARD":
            recommended_grade = g_key

        grade_evaluations[g_key] = {
            "label_en": spec["label_en"],
            "label_mm": spec["label_mm"],
            "milling_degree": spec["milling_degree"],
            "compliant": all_pass,
            "failed_params": failed,
            "checks": checks,
            "lab_requirements": [
                {"param_en": "Moisture Content", "param_mm": "အစိုဓာတ်", "limit": f"<= {spec['max_moisture_pct']}%", "note": "Moisture meter / Future NIR"},
                {"param_en": "Paddy Grains", "param_mm": "စပါးလုံးပါဝင်မှု", "limit": f"<= {spec['max_paddy_per_kg']} pcs/kg", "note": "Manual / Phase 2 Defect Head"},
                {"param_en": "Foreign Matter", "param_mm": "အမှိုက် / ခဲ", "limit": f"<= {spec['max_foreign_matter_pct']}%", "note": "Manual / Phase 2 Defect Head"},
            ],
        }

    return {
        "source_url": MRF_SOURCE_URL,
        "variety_code": mrf_cls["code"],
        "variety_class_en": mrf_cls["class_en"],
        "variety_class_mm": mrf_cls["class_mm"],
        "length_class_en": len_cls_en,
        "length_class_mm": len_cls_mm,
        "milling_default": mrf_cls["milling_default"],
        "recommended_grade": recommended_grade,
        "size_fractions": {
            "head_pct": head_pct,
            "big_broken_pct": big_brk_pct,
            "broken_23_pct": brk_23_pct,
            "small_broken_pct": small_brk_pct,
            "head_count": size_counts.get("head", 0),
            "big_broken_count": size_counts.get("big_broken", 0),
            "broken_23_count": size_counts.get("broken_23", 0),
            "small_broken_count": size_counts.get("small_broken", 0),
        },
        "defects": {
            "chalky_pct": chalky_pct,
            "yellow_pct": yellow_pct,
            "damaged_pct": damaged_pct,
            "red_streaked_pct": red_streaked_pct,
            "foreign_var_pct": foreign_var_pct,
        },
        "grades": grade_evaluations,
        "spec_table": MRF_GRADE_SPECS,
    }
