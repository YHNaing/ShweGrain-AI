"""
Train ShweGrainNet v4.0 (Supports --arch convnext_small and --arch swin_small)
Upgrades over v3.5:
  - Mobile Resolution + JPEG Compression Augmentation (matches handheld phone uploads!)
  - Cross-lighting Gamma / Brightness / Contrast Augmentation
  - 4x Dual-Panel Test-Time Augmentation (Orig, H-Flip, V-Flip, HV-Flip)
  - Linear Warmup + Cosine Annealing LR Schedule
  - Exponential Moving Average (ModelEMA, decay=0.996) for sharper generalization
  - Reduced Modality Dropout (0.12) so calibrated morpho-optical cues (incl. chalk_ratio) stay strong
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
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


def simulate_mobile_jpeg_blur(rgb: np.ndarray) -> np.ndarray:
    """Simulate smartphone browser resize (0.48x–0.78x) + JPEG compression + slight handheld softness."""
    h, w = rgb.shape[:2]
    fg_mask = rgb.sum(axis=2) > 15
    scale = random.uniform(0.48, 0.78)
    small = cv2.resize(rgb, (max(48, int(w * scale)), max(48, int(h * scale))), interpolation=cv2.INTER_AREA)
    if random.random() < 0.45:
        small = cv2.GaussianBlur(small, (3, 3), sigmaX=random.uniform(0.35, 0.75))
    q = random.randint(68, 92)
    _, enc = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    rec = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    up = cv2.resize(rec, (w, h), interpolation=cv2.INTER_CUBIC)
    out = np.zeros_like(rgb)
    out[fg_mask] = up[fg_mask]
    out[:, 111:113] = rgb[:, 111:113]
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


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.996):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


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

            # Mobile browser resolution + JPEG compression robustness augmentation
            if random.random() < 0.30:
                rgb = simulate_mobile_jpeg_blur(rgb)

            # Cross-camera radiometric & gamma augmentation on foreground pixels
            if random.random() < 0.72:
                fg = (rgb.sum(axis=2) > 25)
                rgb_f = rgb.astype(np.float32) / 255.0
                gamma = random.uniform(0.88, 1.12)
                gains = np.array(
                    [random.uniform(0.93, 1.07), random.uniform(0.94, 1.06), random.uniform(0.93, 1.07)],
                    dtype=np.float32,
                )
                rgb_f[fg] = np.clip((rgb_f[fg] ** gamma) * gains, 0.0, 1.0)
                rgb = (rgb_f * 255.0).astype(np.uint8)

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


@torch.no_grad()
def predict_4x_tta(model: nn.Module, imgs: torch.Tensor, morphs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """4x Dual-Panel Test-Time Augmentation: (orig, panel H-flip, V-flip, panel H+V flip)."""
    imgs_h = imgs.clone()
    imgs_h[:, :, :, :111] = torch.flip(imgs[:, :, :, :111], dims=[3])
    imgs_h[:, :, :, 113:] = torch.flip(imgs[:, :, :, 113:], dims=[3])
    imgs_v = torch.flip(imgs, dims=[2])
    imgs_hv = torch.flip(imgs_h, dims=[2])

    p_sum = torch.zeros((imgs.size(0), model.num_varieties), device=imgs.device, dtype=torch.float32)
    b_sum = torch.zeros((imgs.size(0),), device=imgs.device, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for view in (imgs, imgs_h, imgs_v, imgs_hv):
            out = model(view, morphs)
            p_sum += torch.softmax(out["variety_logits"].float(), dim=1)
            b_sum += torch.sigmoid(out["broken_logit"].float())
    return p_sum * 0.25, b_sum * 0.25


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="convnext_small", choices=["convnext_small", "swin_small"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--resume", type=str, default="", help="Optional fine-tune starting checkpoint")
    args = parser.parse_args()

    seed_everything(42 if args.arch == "convnext_small" else 1337)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_ckpt = Path(args.out) if args.out else Path(f"weights/best_shwegrain_{args.arch}.pt")
    pretrained_file = Path(f"weights/{args.arch}_pretrained.pth")

    print(f"[{args.arch}] Training ShweGrainNet v4.0 on {device} ({torch.cuda.get_device_name(device)})")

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
        modality_dropout_p=0.12,
    ).to(device)

    if args.resume and Path(args.resume).exists():
        r_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(r_ck["model_state"], strict=True)
        print(f"[{args.arch}] Loaded warm-start weights from {args.resume}!")

    ema = ModelEMA(model, decay=0.995)

    lr_scale = 0.50 if (args.resume and Path(args.resume).exists()) else 1.0
    backbone_lr = (1.1e-4 if args.arch == "convnext_small" else 8.5e-5) * lr_scale
    head_lr = 4.8e-4 * lr_scale
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": backbone_lr},
            {"params": model.morph_net.parameters(), "lr": head_lr},
            {"params": model.variety_head.parameters(), "lr": head_lr},
            {"params": model.broken_head.parameters(), "lr": head_lr},
            {"params": model.proj_head.parameters(), "lr": head_lr},
        ],
        weight_decay=2.0e-2,
    )

    warmup_epochs = 2
    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    ce_criterion = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.03)
    bce_criterion = nn.BCEWithLogitsLoss()
    supcon_criterion = SupConLoss(temperature=0.08)

    best_f1 = 0.0
    best_src = "raw"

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
                loss = loss_var + 0.40 * loss_brk + 0.22 * loss_con

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            tr_loss += loss.item() * imgs.size(0)
            if torch.any(valid_v):
                tr_correct += int((out["variety_logits"][valid_v].argmax(dim=1) == y_var[valid_v]).sum().item())
                tr_total += int(valid_v.sum().item())

        scheduler.step()

        # Evaluate both live model and EMA shadow model with 4x Dual-Panel TTA
        def eval_net(net: nn.Module):
            net.eval()
            va_preds, va_targets, brk_preds, brk_targets = [], [], [], []
            for imgs, morphs, y_var, y_brk in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                morphs = morphs.to(device, non_blocking=True)
                probs, bprob = predict_4x_tta(net, imgs, morphs)
                valid_v = (y_var >= 0)
                if torch.any(valid_v):
                    va_preds.extend(probs[valid_v.to(probs.device)].argmax(dim=1).cpu().tolist())
                    va_targets.extend(y_var[valid_v].tolist())
                brk_preds.extend((bprob >= 0.5).int().cpu().tolist())
                brk_targets.extend(y_brk.int().tolist())
            acc = float(np.mean(np.array(va_preds) == np.array(va_targets)))
            f1 = float(f1_score(va_targets, va_preds, average="macro"))
            bf1 = float(f1_score(brk_targets, brk_preds, average="binary", zero_division=1))
            return acc, f1, bf1, va_preds, va_targets

        acc_raw, f1_raw, bf1_raw, vp_r, vt_r = eval_net(model)
        acc_ema, f1_ema, bf1_ema, vp_e, vt_e = eval_net(ema.ema) if epoch >= 4 else (0.0, 0.0, 0.0, [], [])

        if f1_ema > f1_raw:
            pick_acc, pick_f1, pick_bf1, pick_vp, pick_vt, pick_net, pick_tag = acc_ema, f1_ema, bf1_ema, vp_e, vt_e, ema.ema, "EMA"
        else:
            pick_acc, pick_f1, pick_bf1, pick_vp, pick_vt, pick_net, pick_tag = acc_raw, f1_raw, bf1_raw, vp_r, vt_r, model, "RAW"

        dt = time.time() - t0
        print(
            f"[{args.arch}] Ep {epoch:02d}/{args.epochs:02d} [{dt:.1f}s] | "
            f"Train: {100*tr_correct/max(1,tr_total):.2f}% | "
            f"Val({pick_tag}): {pick_acc*100:.2f}% | Macro-F1: {pick_f1*100:.2f}% | Broken-F1: {pick_bf1*100:.2f}%",
            flush=True,
        )

        if pick_f1 >= best_f1:
            best_f1 = pick_f1
            best_src = pick_tag
            cm = confusion_matrix(pick_vt, pick_vp).tolist()
            report = classification_report(pick_vt, pick_vp, target_names=info["slugs"], output_dict=True, digits=4)
            torch.save(
                {
                    "backbone_arch": args.arch,
                    "model_state": pick_net.state_dict(),
                    "dataset_info": info,
                    "best_epoch": epoch,
                    "best_source": pick_tag,
                    "best_val_acc": pick_acc,
                    "best_val_macro_f1": pick_f1,
                    "best_val_broken_f1": pick_bf1,
                    "confusion_matrix": cm,
                    "classification_report": report,
                },
                out_ckpt,
            )

    if args.arch == "convnext_small":
        shutil.copy2(out_ckpt, Path("weights/best_shwegrain_cls.pt"))

    print(f"\n[{args.arch}] DONE! Best Val Macro-F1 ({best_src}): {best_f1*100:.2f}% -> {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
