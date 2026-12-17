"""
Train ShweGrainNet v2.0 (Supports both --arch convnext_small and --arch swin_small)
on Dual-View 224x224 Macro Patches + 22-Dimensional Morpho-Optical Features.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models import ShweGrainNet, SupConLoss

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def flip_dual_panels_horizontal(rgb: np.ndarray) -> np.ndarray:
    """Flip Left (Full-Grain) and Right (1:1 Macro) panels independently so panel layout stays fixed."""
    out = rgb.copy()
    out[:, :111] = cv2.flip(out[:, :111], 1)
    out[:, 113:] = cv2.flip(out[:, 113:], 1)
    return out


def simulate_fracture_dual(img_rgb: np.ndarray, raw_feats: np.ndarray, col_idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Simulate transverse/diagonal broken kernel on Left Full-Scale panel + update physical features."""
    out = img_rgb.copy()
    left = out[:, :111]
    gray = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    ys, xs = np.nonzero(gray > 12)
    if len(ys) < 40:
        return img_rgb, raw_feats

    y_min, y_max = int(ys.min()), int(ys.max())
    span = y_max - y_min
    if span < 24:
        return img_rgb, raw_feats

    keep_ratio = random.uniform(0.45, 0.70)
    cut_from_top = random.random() < 0.5
    slope = random.uniform(-0.22, 0.22)
    cx = 0.5 * (xs.min() + xs.max())

    h = left.shape[0]
    yy, xx = np.meshgrid(np.arange(h), np.arange(left.shape[1]), indexing="ij")
    if cut_from_top:
        cut_y = y_max - keep_ratio * span + slope * (xx - cx)
        left[yy < cut_y] = 0
        out[: int(h * (1.0 - keep_ratio) * 0.5), 113:] = 0
    else:
        cut_y = y_min + keep_ratio * span + slope * (xx - cx)
        left[yy > cut_y] = 0
        out[int(h * (0.5 + 0.5 * keep_ratio)) :, 113:] = 0

    nys, nxs = np.nonzero(cv2.cvtColor(left, cv2.COLOR_RGB2GRAY) > 12)
    if len(nys) > 20:
        dy = int(round(h / 2.0 - nys.mean()))
        dx = int(round(left.shape[1] / 2.0 - nxs.mean()))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        left = cv2.warpAffine(left, M, (left.shape[1], h), borderValue=(0, 0, 0))
    out[:, :111] = left

    f = raw_feats.copy()
    i_len = col_idx["length_mm"]
    i_wid = col_idx["width_mm"]
    i_ar = col_idx["aspect_ratio"]
    i_area = col_idx["area_mm2"]
    i_per = col_idx["perimeter_mm"]
    i_ecc = col_idx["eccentricity"]
    i_ta = col_idx["tip_asymmetry"]

    f[i_len] *= keep_ratio
    f[i_ar] = max(1.05, f[i_len] / max(0.8, f[i_wid]))
    f[i_area] *= (keep_ratio * 0.95)
    f[i_per] *= (0.62 + 0.38 * keep_ratio)
    f[i_ecc] = float(np.sqrt(max(0.0, 1.0 - (min(f[i_wid], f[i_len]) / max(f[i_wid], f[i_len])) ** 2)))
    f[i_ta] = min(0.70, f[i_ta] + random.uniform(0.16, 0.34))
    return out, f


class GrainPatchDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cls_root: Path, feat_norm: dict, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.cls_root = cls_root
        self.is_train = is_train
        self.feat_cols = feat_norm["columns"]
        self.col_idx = {c: i for i, c in enumerate(self.feat_cols)}
        self.mean = np.array(feat_norm["mean"], dtype=np.float32)
        self.std = np.array(feat_norm["std"], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        bgr = cv2.imread(str(self.cls_root / row["patch_rel"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        raw_feats = np.array([float(row[c]) for c in self.feat_cols], dtype=np.float32)
        y_var = int(row["variety_idx"])
        y_brk = float(row["is_broken"])

        if self.is_train:
            if y_brk < 0.5 and random.random() < 0.14:
                rgb, raw_feats = simulate_fracture_dual(rgb, raw_feats, self.col_idx)
                y_brk = 1.0

            if random.random() < 0.5:
                rgb = flip_dual_panels_horizontal(rgb)
            if random.random() < 0.5:
                rgb = cv2.flip(rgb, 0)

            # Mild cross-camera radiometric augmentation on foreground grain pixels
            if random.random() < 0.7:
                fg = (rgb.sum(axis=2) > 25)
                gains = np.array(
                    [random.uniform(0.94, 1.06), random.uniform(0.95, 1.05), random.uniform(0.94, 1.06)],
                    dtype=np.float32,
                )
                rgb_f = rgb.astype(np.float32)
                rgb_f[fg] = np.clip(rgb_f[fg] * gains, 0, 255)
                rgb = rgb_f.astype(np.uint8)

        norm_feats = (raw_feats - self.mean) / self.std
        x = rgb.astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x = np.transpose(x, (2, 0, 1))

        return (
            torch.from_numpy(x),
            torch.from_numpy(norm_feats),
            torch.tensor(y_var, dtype=torch.long),
            torch.tensor(y_brk, dtype=torch.float32),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="convnext_small", choices=["convnext_small", "swin_small"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--resume", type=str, default="", help="Optional fine-tune starting checkpoint")
    args = parser.parse_args()

    seed_everything(42 if args.arch == "convnext_small" else 1337)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_ckpt = Path(args.out) if args.out else Path(f"weights/best_shwegrain_{args.arch}.pt")
    pretrained_file = Path(f"weights/{args.arch}_pretrained.pth")

    print(f"[{args.arch}] Training ShweGrainNet v2.0 on {device} ({torch.cuda.get_device_name(device)})")

    cls_root = Path("dataset/classifier")
    df = pd.read_csv(cls_root / "metadata.csv")
    info = json.loads((cls_root / "dataset_info.json").read_text(encoding="utf-8"))

    train_ds = GrainPatchDataset(df[df["split"] == "train"], cls_root, info["feature_norm"], is_train=True)
    val_ds = GrainPatchDataset(df[df["split"] == "val"], cls_root, info["feature_norm"], is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = ShweGrainNet(
        num_varieties=info["num_varieties"],
        morph_dim=len(info["feature_norm"]["columns"]),
        backbone_arch=args.arch,
        pretrained_backbone_path=None if args.resume else pretrained_file,
        modality_dropout_p=0.20,
    ).to(device)

    if args.resume and Path(args.resume).exists():
        r_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(r_ck["model_state"], strict=True)
        print(f"[{args.arch}] Loaded warm-start weights from {args.resume}!")

    lr_scale = 0.45 if (args.resume and Path(args.resume).exists()) else 1.0
    backbone_lr = (1.0e-4 if args.arch == "convnext_small" else 8.0e-5) * lr_scale
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": backbone_lr},
            {"params": model.morph_net.parameters(), "lr": 4.5e-4 * lr_scale},
            {"params": model.variety_head.parameters(), "lr": 4.5e-4 * lr_scale},
            {"params": model.broken_head.parameters(), "lr": 4.5e-4 * lr_scale},
            {"params": model.proj_head.parameters(), "lr": 4.5e-4 * lr_scale},
        ],
        weight_decay=1.5e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda")

    ce_criterion = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.04)
    bce_criterion = nn.BCEWithLogitsLoss()
    supcon_criterion = SupConLoss(temperature=0.08)

    best_f1 = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0

        for imgs, morphs, y_var, y_brk in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            morphs = morphs.to(device, non_blocking=True)
            y_var = y_var.to(device, non_blocking=True)
            y_brk = y_brk.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(imgs, morphs)
                valid_v = (y_var >= 0)
                loss_var = ce_criterion(out["variety_logits"], y_var) if torch.any(valid_v) else torch.tensor(0.0, device=device)
                loss_brk = bce_criterion(out["broken_logit"], y_brk)
                loss_con = supcon_criterion(out["proj"][valid_v].float(), y_var[valid_v]) if int(valid_v.sum()) > 4 else torch.tensor(0.0, device=device)
                loss = loss_var + 0.40 * loss_brk + 0.20 * loss_con

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss += loss.item() * imgs.size(0)
            if torch.any(valid_v):
                tr_correct += int((out["variety_logits"][valid_v].argmax(dim=1) == y_var[valid_v]).sum().item())
                tr_total += int(valid_v.sum().item())

        scheduler.step()

        model.eval()
        va_preds, va_targets, brk_preds, brk_targets = [], [], [], []
        with torch.no_grad():
            for imgs, morphs, y_var, y_brk in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                morphs = morphs.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out1 = model(imgs, morphs)
                    # Panel-wise horizontal flip TTA during validation
                    imgs_flip = imgs.clone()
                    imgs_flip[:, :, :, :111] = torch.flip(imgs[:, :, :, :111], dims=[3])
                    imgs_flip[:, :, :, 113:] = torch.flip(imgs[:, :, :, 113:], dims=[3])
                    out2 = model(imgs_flip, morphs)
                    probs = 0.5 * (torch.softmax(out1["variety_logits"].float(), dim=1) + torch.softmax(out2["variety_logits"].float(), dim=1))
                    bprob = 0.5 * (torch.sigmoid(out1["broken_logit"].float()) + torch.sigmoid(out2["broken_logit"].float()))

                valid_v = (y_var >= 0)
                if torch.any(valid_v):
                    va_preds.extend(probs[valid_v.to(probs.device)].argmax(dim=1).cpu().tolist())
                    va_targets.extend(y_var[valid_v].tolist())
                brk_preds.extend((bprob >= 0.5).int().cpu().tolist())
                brk_targets.extend(y_brk.int().tolist())

        va_acc = float(np.mean(np.array(va_preds) == np.array(va_targets)))
        va_f1 = float(f1_score(va_targets, va_preds, average="macro"))
        brk_f1 = float(f1_score(brk_targets, brk_preds, average="binary", zero_division=1))
        dt = time.time() - t0

        history.append({"epoch": epoch, "val_acc": round(va_acc, 4), "val_macro_f1": round(va_f1, 4), "val_broken_f1": round(brk_f1, 4)})
        print(
            f"[{args.arch}] Ep {epoch:02d}/{args.epochs:02d} [{dt:.1f}s] | "
            f"Train: {100*tr_correct/max(1,tr_total):.2f}% | "
            f"Val Acc: {va_acc*100:.2f}% | Macro-F1: {va_f1*100:.2f}% | Broken-F1: {brk_f1*100:.2f}%"
        )

        if va_f1 >= best_f1:
            best_f1 = va_f1
            cm = confusion_matrix(va_targets, va_preds).tolist()
            report = classification_report(va_targets, va_preds, target_names=info["slugs"], output_dict=True, digits=4)
            torch.save(
                {
                    "backbone_arch": args.arch,
                    "model_state": model.state_dict(),
                    "dataset_info": info,
                    "best_epoch": epoch,
                    "best_val_acc": va_acc,
                    "best_val_macro_f1": va_f1,
                    "best_val_broken_f1": brk_f1,
                    "confusion_matrix": cm,
                    "classification_report": report,
                },
                out_ckpt,
            )

    # Keep backwards-compatible alias if convnext_small
    if args.arch == "convnext_small":
        import shutil
        shutil.copy2(out_ckpt, Path("weights/best_shwegrain_cls.pt"))

    print(f"\n[{args.arch}] DONE! Best Val Macro-F1: {best_f1*100:.2f}% -> {out_ckpt}")


if __name__ == "__main__":
    main()
