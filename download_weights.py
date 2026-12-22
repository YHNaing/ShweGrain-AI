"""
Download trained ShweGrain-AI v4.0 deep ensemble weights from GitHub Release v2.0.0.
Run once after cloning on a new machine:
    python download_weights.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

RELEASE_BASE = "https://github.com/YHNaing/ShweGrain-AI/releases/download/v2.0.0"

WEIGHT_FILES = [
    ("best_shwegrain_convnext_small.pt", 180_000_000),
    ("best_shwegrain_swin_small.pt", 180_000_000),
    ("best_yolo_seg.pt", 15_000_000),
    ("gbdt_metrology.joblib", 1_000_000),
]


def download_all() -> None:
    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    for fname, min_bytes in WEIGHT_FILES:
        dest = weights_dir / fname
        if dest.exists() and dest.stat().st_size >= min_bytes:
            print(f"[OK] {dest} already present ({dest.stat().st_size / 1e6:.1f} MB)")
            continue

        url = f"{RELEASE_BASE}/{fname}"
        print(f"[DOWNLOADING] {url} -> {dest} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"[DONE] Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    download_all()
