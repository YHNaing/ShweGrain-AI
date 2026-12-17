"""
Fine-tune Stage 1 YOLOv11s-Seg v2 (No-Mosaic High-Recall Stage at 1024px)
to boost dense single-grain recall from 88% -> 97%+.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

os.environ["YOLO_CONFIG_DIR"] = str((Path(".tools") / "ultralytics_cfg").resolve())

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=3)
    args = parser.parse_args()

    data_yaml = Path("dataset/yolo_seg/data.yaml").resolve()
    start_weights = Path("weights/best_yolo_seg.pt")
    if not start_weights.exists():
        start_weights = Path("weights/yolo11s-seg.pt")

    project_dir = Path("runs/yolo_seg").resolve()
    print(f"[YOLOv11-Seg v2] High-Recall No-Mosaic Fine-Tuning on GPU {args.device}...")
    model = YOLO(str(start_weights.resolve()))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=str(project_dir),
        name="shwegrain_seg_v2",
        exist_ok=True,
        amp=True,
        cos_lr=True,
        lr0=0.002,
        mosaic=0.0,
        scale=0.20,
        degrees=180.0,
        flipud=0.5,
        fliplr=0.5,
        max_det=450,
        verbose=True,
    )

    best_pt = project_dir / "shwegrain_seg_v2" / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, Path("weights/best_yolo_seg.pt"))
        print("[YOLOv11-Seg v2] DONE! Updated weights/best_yolo_seg.pt")


if __name__ == "__main__":
    main()
