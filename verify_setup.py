import sys
from pathlib import Path
import numpy as np
import torch
import cv2
import timm
import ultralytics
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    print(f"OpenCV: {cv2.__version__} | Ultralytics: {ultralytics.__version__} | timm: {timm.__version__}")

    assert torch.cuda.is_available(), "CUDA is NOT available!"
    gpu_count = torch.cuda.device_count()
    print(f"Detected GPUs: {gpu_count}")
    for idx in range(gpu_count):
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        # Run a quick FP16 matrix multiplication test on each GPU
        x = torch.randn((1024, 1024), device=f"cuda:{idx}", dtype=torch.float16)
        y = torch.matmul(x, x)
        torch.cuda.synchronize(idx)
        print(f"  [GPU {idx}] {props.name} ({vram_gb:.1f} GB VRAM) -> FP16 Tensor Compute OK (mean={y.mean().item():.4f})")

    # Verify reading Myanmar Unicode folder names and .HEIC images
    rice_root = Path("rice")
    print("\nScanning rice dataset folders:")
    total_images = 0
    sample_tested = False
    for folder in sorted(rice_root.iterdir()):
        if not folder.is_dir():
            continue
        heic_files = sorted(folder.glob("*.HEIC")) + sorted(folder.glob("*.heic"))
        # Deduplicate case-insensitive glob on Windows
        unique_files = sorted({f.resolve(): f for f in heic_files}.values())
        print(f"  - {folder.name}: {len(unique_files)} HEIC images")
        total_images += len(unique_files)
        if not sample_tested and folder.name != "test" and unique_files:
            img_path = unique_files[0]
            pil_img = ImageOps.exif_transpose(Image.open(img_path))
            arr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            print(f"    Sample decode OK -> {img_path.name}: shape={arr.shape}, dtype={arr.dtype}")
            sample_tested = True

    print(f"\nTotal HEIC files found (including test): {total_images}")
    print("ALL CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
