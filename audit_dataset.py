from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()


def mask_ruler_border(gray: np.ndarray) -> np.ndarray:
    """Zero out the plastic/paper ruler strip located along one of the 4 image borders."""
    h, w = gray.shape
    cleaned = gray.copy()
    strip_h = int(h * 0.13)
    strip_w = int(w * 0.13)

    # Ruler strip has high mean brightness stretching almost continuously along one border
    borders = {
        "left": gray[:, :strip_w],
        "right": gray[:, w - strip_w :],
        "top": gray[:strip_h, :],
        "bottom": gray[h - strip_h :, :],
    }
    means = {k: float((v > 140).mean()) for k, v in borders.items()}
    best_side, best_frac = max(means.items(), key=lambda kv: kv[1])
    if best_frac > 0.20:
        if best_side == "left":
            cleaned[:, :strip_w] = 0
        elif best_side == "right":
            cleaned[:, w - strip_w :] = 0
        elif best_side == "top":
            cleaned[:strip_h, :] = 0
        elif best_side == "bottom":
            cleaned[h - strip_h :, :] = 0
    return cleaned, best_side, best_frac


def count_grains_quick(img_bgr: np.ndarray) -> tuple[int, str]:
    # Use blue/saturation-aware foreground extraction against dark leather mat (eliminate faint mat specular highlights)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    cleaned_l, ruler_side, _ = mask_ruler_border(l_chan)

    # Local background subtraction removes uneven desk lamp sheen on the black mat
    bg = cv2.GaussianBlur(cleaned_l, (0, 0), sigmaX=45)
    diff = cv2.subtract(cleaned_l, bg)
    _, bw = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    # Distance-transform watershed to split any lightly touching grain pairs
    dist = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    # Typical single grain half-width at 4032x3024 is ~22-35 px
    _, sure_fg = cv2.threshold(dist, 12.0, 255, 0)
    sure_fg = np.uint8(sure_fg)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sure_fg)

    valid = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if 80 <= area <= 45000:
            valid += 1
    return valid, ruler_side


def main() -> None:
    rice_root = Path("rice")
    total_train_imgs = 0
    total_train_grains = 0

    print("=== DATASET INTEGRITY & GRAIN COUNT AUDIT ===")
    for folder in sorted(rice_root.iterdir()):
        if not folder.is_dir() or folder.name == "test":
            continue
        files = sorted({f.resolve(): f for f in list(folder.glob("*.HEIC")) + list(folder.glob("*.heic"))}.values())
        if not files:
            continue

        folder_grains = 0
        resolutions = set()
        ruler_sides = {}
        per_file_counts = []
        for f in files:
            pil_img = ImageOps.exif_transpose(Image.open(f))
            arr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            resolutions.add((arr.shape[1], arr.shape[0]))
            n_grains, r_side = count_grains_quick(arr)
            folder_grains += n_grains
            ruler_sides[r_side] = ruler_sides.get(r_side, 0) + 1
            per_file_counts.append((f.name, n_grains, r_side))

        print(f"\n[{folder.name}] -> {len(files)} files | ~{folder_grains} grains | res={resolutions} | ruler={ruler_sides}")
        if folder.name == "mixed_test":
            for fname, cnt, rside in per_file_counts:
                print(f"   * {fname}: detected {cnt} grains (ruler={rside})")
        else:
            total_train_imgs += len(files)
            total_train_grains += folder_grains
            counts_only = [c for _, c, _ in per_file_counts]
            print(f"   min={min(counts_only)}, max={max(counts_only)}, avg={folder_grains / len(files):.1f} grains/photo")

    print(f"\nSUMMARY: {total_train_imgs} pure variety training photos -> ~{total_train_grains:,} extracted Myanmar rice grains!")


if __name__ == "__main__":
    main()
