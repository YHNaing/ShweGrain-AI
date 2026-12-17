"""
Prefetch pretrained weights (ConvNeXt-Small, Swin-Small Vision Transformer, YOLOv11s-Seg)
into ./weights/ so all training and stage inference run 100% offline.
"""

import os
import shutil
from pathlib import Path

os.environ["HF_HOME"] = str((Path(".tools") / "hf_cache").resolve())
os.environ["TORCH_HOME"] = str((Path(".tools") / "torch_cache").resolve())
os.environ["YOLO_CONFIG_DIR"] = str((Path(".tools") / "ultralytics_cfg").resolve())

import torch
import timm
from ultralytics import YOLO


def main() -> None:
    wdir = Path("weights")
    wdir.mkdir(parents=True, exist_ok=True)

    # 1. ConvNeXt-Small
    cnx_path = wdir / "convnext_small_pretrained.pth"
    if not cnx_path.exists():
        print("Downloading convnext_small.fb_in22k_ft_in1k...")
        m = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=True, num_classes=0)
        torch.save(m.state_dict(), cnx_path)
    else:
        print(f"Exists: {cnx_path}")

    # 2. Swin-Small Vision Transformer
    swin_path = wdir / "swin_small_pretrained.pth"
    if not swin_path.exists():
        print("Downloading swin_small_patch4_window7_224...")
        ms = timm.create_model("swin_small_patch4_window7_224", pretrained=True, num_classes=0)
        torch.save(ms.state_dict(), swin_path)
        print(f"Saved: {swin_path} ({swin_path.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"Exists: {swin_path}")

    # 3. YOLOv11s-Seg
    yolo_path = wdir / "yolo11s-seg.pt"
    if not yolo_path.exists():
        YOLO(str(yolo_path))
    else:
        print(f"Exists: {yolo_path}")

    amp_path = Path("yolo11n.pt")
    if not amp_path.exists():
        YOLO(str(amp_path))
        shutil.copy2(amp_path, wdir / "yolo11n.pt")


if __name__ == "__main__":
    main()
