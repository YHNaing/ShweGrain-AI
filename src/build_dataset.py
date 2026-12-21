"""
ShweGrain-AI v3.5 Cross-Camera & Multi-Defect Dataset Builder:
  - Ingests base variety photos (iPhone 15 Plus) + variedad/add/ photos (iPhone 14)
  - Automatic MD5 cross-variety duplicate guard (prevents accidental copy-paste label collisions!)
  - Ingests rice/defects/{broken, chalky, discolored_damaged, foreign_paddy}/ with variety-masked
    multi-task support (variety_idx = -1 when mixed, or exact variety_idx when filename names variety!)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.grain_extractor import (
    VARIETY_MAP,
    SLUG_TO_MM,
    SLUG_TO_EN,
    FEATURE_COLUMNS,
    load_image_bgr,
    extract_grains,
)

# Map short Myanmar filenames inside rice/defects/* (e.g. စံပယ်.HEIC) to variety slug
FILENAME_VARIETY_HINTS = {
    "ရွှေဘို": "shwebo_pawsan",
    "စံပယ်": "jasmine_fragrant",
    "မဂျမ်းတော": "magyamtaw",
    "မနောသုခ": "manaw_thukha",
    "ရက်၉၀": "yat_90",
    "ရက် ၉၀": "yat_90",
    "ကောက်ညှင်း": "glutinous_sticky",
    "ဝန်ကြီး": "wungyi",
}


def resample_polygon(contour: np.ndarray, max_pts: int = 32) -> np.ndarray:
    pts = contour.reshape(-1, 2)
    if len(pts) <= max_pts:
        return pts
    idxs = np.linspace(0, len(pts) - 1, max_pts, dtype=int)
    return pts[idxs]


def choose_train_val_files(base_files: list[Path], add_files: list[Path], slug: str) -> tuple[list[Path], list[Path]]:
    base_sorted = sorted(base_files, key=lambda p: p.name)
    n = len(base_sorted)
    val_indices = {n - 1, n - 3, n - 5}
    if slug == "shwebo_pawsan":
        val_indices = {n - 1, n - 2, n - 3}

    train_f, val_f = [], []
    for i, f in enumerate(base_sorted):
        (val_f if i in val_indices else train_f).append(f)

    # Stratified split on add/ (iPhone 14) photos: 2 train, 1 val so both cameras are trained & validated!
    add_sorted = sorted(add_files, key=lambda p: p.name)
    for i, f in enumerate(add_sorted):
        if len(add_sorted) >= 3 and i == len(add_sorted) - 1:
            val_f.append(f)
        else:
            train_f.append(f)

    return train_f, val_f


def main() -> None:
    rice_root = Path("rice")
    cls_root = Path("dataset/classifier")
    yolo_root = Path("dataset/yolo_seg")

    for split in ("train", "val"):
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    ordered_mm_names = list(VARIETY_MAP.keys())
    slugs = [VARIETY_MAP[k] for k in ordered_mm_names]

    # Pre-scan MD5 hashes across varieties to quarantine any accidental cross-folder copy-paste duplicates!
    md5_owners: dict[str, list[tuple[str, Path]]] = {}
    for mm_name in ordered_mm_names:
        slug = VARIETY_MAP[mm_name]
        folder = rice_root / mm_name
        all_heic = sorted({f.resolve(): f for f in list(folder.rglob("*.HEIC")) + list(folder.rglob("*.heic"))}.values())
        for f in all_heic:
            h = hashlib.md5(f.read_bytes()).hexdigest()
            md5_owners.setdefault(h, []).append((slug, f))

    quarantined_paths: set[Path] = set()
    for h, owners in md5_owners.items():
        distinct_slugs = {s for s, _ in owners}
        if len(distinct_slugs) > 1:
            # Keep glutinous_sticky if IMG_4907..4909 collision, quarantine the accidental duplicate copy!
            kept = owners[0]
            for s, fp in owners:
                if s == "glutinous_sticky":
                    kept = (s, fp)
                    break
            for s, fp in owners:
                if fp != kept[1]:
                    quarantined_paths.add(fp)
                    print(f"  [MD5 Guard] Quarantined duplicate cross-folder file: {fp.relative_to(rice_root)} (belongs to {kept[0]})")

    rows = []
    total_imgs = 0

    print("\nBuilding ShweGrain-AI v3.5 Cross-iPhone (15 Plus + 14) & Real Defect Dataset...")
    for class_idx, mm_name in enumerate(ordered_mm_names):
        slug = VARIETY_MAP[mm_name]
        folder = rice_root / mm_name

        base_files = [
            f for f in sorted({p.resolve(): p for p in list(folder.glob("*.HEIC")) + list(folder.glob("*.heic"))}.values())
            if f not in quarantined_paths
        ]
        add_dir = folder / "add"
        add_files = []
        if add_dir.exists():
            add_files = [
                f for f in sorted({p.resolve(): p for p in list(add_dir.glob("*.HEIC")) + list(add_dir.glob("*.heic"))}.values())
                if f not in quarantined_paths
            ]

        train_files, val_files = choose_train_val_files(base_files, add_files, slug)

        for split, split_files in (("train", train_files), ("val", val_files)):
            patch_dir = cls_root / split / slug
            patch_dir.mkdir(parents=True, exist_ok=True)

            for img_path in split_files:
                total_imgs += 1
                is_add = ("add" in img_path.parts)
                cam_tag = "ip14" if is_add else "ip15p"
                img_bgr = load_image_bgr(img_path)
                h, w = img_bgr.shape[:2]
                grains, meta = extract_grains(img_bgr)

                stem = f"{slug}_{cam_tag}_{img_path.stem}"
                scale_yolo = 1600.0 / max(h, w)
                nh, nw = int(round(h * scale_yolo)), int(round(w * scale_yolo))
                yolo_img = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(yolo_root / "images" / split / f"{stem}.jpg"), yolo_img, [cv2.IMWRITE_JPEG_QUALITY, 93])

                yolo_lines = []
                for g in grains:
                    pts = resample_polygon(g.contour, max_pts=32).astype(np.float32)
                    pts[:, 0] = np.clip(pts[:, 0] / float(w), 0.0, 1.0)
                    pts[:, 1] = np.clip(pts[:, 1] / float(h), 0.0, 1.0)
                    if len(pts) >= 4:
                        yolo_lines.append("0 " + " ".join(f"{x:.5f} {y:.5f}" for x, y in pts))

                    patch_name = f"{stem}_g{g.grain_id:03d}.jpg"
                    patch_rel = Path(split) / slug / patch_name
                    cv2.imwrite(str(cls_root / patch_rel), g.patch_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

                    row_dict = {
                        "split": split,
                        "camera": cam_tag,
                        "defect_source": "none",
                        "variety_idx": class_idx,
                        "variety_slug": slug,
                        "variety_mm": mm_name,
                        "variety_en": SLUG_TO_EN[slug],
                        "source_image": img_path.name,
                        "grain_id": g.grain_id,
                        "patch_rel": str(patch_rel).replace("\\", "/"),
                        "px_per_mm": meta["px_per_mm"],
                    }
                    for fc in FEATURE_COLUMNS:
                        row_dict[fc] = round(float(g.features[fc]), 4)
                    rows.append(row_dict)

                (yolo_root / "labels" / split / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

        n_tr = sum(1 for r in rows if r["variety_slug"] == slug and r["split"] == "train")
        n_va = sum(1 for r in rows if r["variety_slug"] == slug and r["split"] == "val")
        print(f"  [{class_idx}] {mm_name} ({slug}): base={len(base_files)} + ip14_add={len(add_files)} -> train={n_tr} | val={n_va}")

    # Ingest real physical defect folders under rice/defects/*
    defects_root = rice_root / "defects"
    defect_grains_added = 0
    if defects_root.exists():
        for def_dir in sorted(defects_root.iterdir()):
            if not def_dir.is_dir():
                continue
            def_type = def_dir.name.lower()  # e.g. 'broken', 'chalky', 'discolored_damaged', 'foreign_paddy'
            def_files = sorted({p.resolve(): p for p in list(def_dir.glob("*.HEIC")) + list(def_dir.glob("*.heic")) + list(def_dir.glob("*.jpg"))}.values())
            if not def_files:
                continue

            for f_idx, img_path in enumerate(def_files):
                total_imgs += 1
                # Hold out 1 mixed broken tray into val, put remaining into train
                split = "val" if (len(def_files) >= 4 and f_idx == 0) else "train"
                patch_dir = cls_root / split / f"defect_{def_type}"
                patch_dir.mkdir(parents=True, exist_ok=True)

                # Check if filename explicitly identifies a single rice variety (e.g. စံပယ်.HEIC -> jasmine_fragrant)
                matched_slug = "unknown"
                matched_idx = -1
                for hint_mm, hint_slug in FILENAME_VARIETY_HINTS.items():
                    if hint_mm in img_path.stem:
                        matched_slug = hint_slug
                        matched_idx = slugs.index(hint_slug)
                        break

                img_bgr = load_image_bgr(img_path)
                grains, meta = extract_grains(img_bgr)
                for g in grains:
                    defect_grains_added += 1
                    safe_stem = img_path.stem if img_path.stem.isascii() else f"{matched_slug}_{f_idx}"
                    patch_name = f"def_{def_type}_{safe_stem}_g{g.grain_id:03d}.jpg"
                    patch_rel = Path(split) / f"defect_{def_type}" / patch_name
                    cv2.imwrite(str(cls_root / patch_rel), g.patch_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

                    row_dict = {
                        "split": split,
                        "camera": "ip14",
                        "defect_source": def_type,
                        "variety_idx": matched_idx,
                        "variety_slug": matched_slug,
                        "variety_mm": SLUG_TO_MM.get(matched_slug, "ရောနှောဆန်ကွဲ"),
                        "variety_en": SLUG_TO_EN.get(matched_slug, "Mixed Defect"),
                        "source_image": img_path.name,
                        "grain_id": g.grain_id,
                        "patch_rel": str(patch_rel).replace("\\", "/"),
                        "px_per_mm": meta["px_per_mm"],
                    }
                    for fc in FEATURE_COLUMNS:
                        row_dict[fc] = round(float(g.features[fc]), 4)
                    rows.append(row_dict)

            print(f"  [Defect Folder: {def_type}] {len(def_files)} trays -> extracted {defect_grains_added} real defect grains!")

    df = pd.DataFrame(rows)

    # Compute whole-grain reference dimensions strictly from pure non-defect train splits
    variety_stats = {}
    ref_len_map, ref_area_map = {}, {}
    for class_idx, slug in enumerate(slugs):
        sub_tr = df[(df["variety_slug"] == slug) & (df["split"] == "train") & (df["defect_source"] == "none")]
        ref_len = float(np.percentile(sub_tr["length_mm"], 65))
        ref_wid = float(np.percentile(sub_tr["width_mm"], 55))
        ref_area = float(np.percentile(sub_tr["area_mm2"], 60))
        ref_len_map[slug] = ref_len
        ref_area_map[slug] = ref_area
        variety_stats[slug] = {
            "variety_idx": class_idx,
            "variety_slug": slug,
            "variety_mm": SLUG_TO_MM[slug],
            "variety_en": SLUG_TO_EN[slug],
            "ref_whole_length_mm": round(ref_len, 3),
            "ref_whole_width_mm": round(ref_wid, 3),
            "ref_whole_area_mm2": round(ref_area, 3),
            "broken_length_thresh_mm": round(0.75 * ref_len, 4),
            "train_grains": int((df["variety_slug"] == slug).sum()),
        }

    is_broken_list = []
    for _, r in df.iterrows():
        if r["defect_source"] == "broken":
            is_broken_list.append(1)
        elif r["variety_slug"] in ref_len_map:
            rl = ref_len_map[r["variety_slug"]]
            ra = ref_area_map[r["variety_slug"]]
            is_brk = 1 if (float(r["length_mm"]) < 0.75 * rl or float(r["area_mm2"]) < 0.70 * ra) else 0
            is_broken_list.append(is_brk)
        else:
            is_broken_list.append(0)
    df["is_broken"] = is_broken_list

    tr_df = df[df["split"] == "train"]
    feat_norm = {
        "columns": FEATURE_COLUMNS,
        "mean": [float(tr_df[c].mean()) for c in FEATURE_COLUMNS],
        "std": [float(max(1e-5, tr_df[c].std())) for c in FEATURE_COLUMNS],
    }

    meta_bundle = {
        "version": "3.5",
        "num_varieties": len(slugs),
        "slugs": slugs,
        "varieties": variety_stats,
        "feature_norm": feat_norm,
        "total_images": total_imgs,
        "total_grains": len(df),
        "train_grains": int((df["split"] == "train").sum()),
        "val_grains": int((df["split"] == "val").sum()),
        "real_defect_grains": defect_grains_added,
    }

    df.to_csv(cls_root / "metadata.csv", index=False, encoding="utf-8-sig")
    (cls_root / "dataset_info.json").write_text(
        json.dumps(meta_bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n=== DATASET v3.5 COMPLETE: {len(df):,} grains ({total_imgs} photos across iPhone 15 Plus & iPhone 14) ===")


if __name__ == "__main__":
    main()
