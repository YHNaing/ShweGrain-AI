"""
Train a 100% Leak-Free Fine-Grained Specialist Meta-Calibrator (strictly on split == 'train')
fusing ConvNeXt-Small (768-D) + Swin-Small ViT (768-D) deep visual representations with
precision physical geometry (including chord-width & ellipse-fill ratios) to resolve
fine-grained sister cultivars (Jasmine vs Wungyi, Magyamtaw vs Manaw Thukha).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import cv2
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models import ShweGrainNet
from src.inference import flip_dual_tensor, IMAGENET_MEAN, IMAGENET_STD


def engineer_geometry_features(raw_f: np.ndarray, cols: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(cols)}
    len_mm = np.maximum(0.5, raw_f[:, idx["length_mm"]])
    wid_mm = np.maximum(0.4, raw_f[:, idx["width_mm"]])
    area_mm2 = np.maximum(0.2, raw_f[:, idx["area_mm2"]])

    # Mean chord width = area / length (much less sensitive to tiny contour spurs than bounding width!)
    chord_wid = (area_mm2 / len_mm)[:, None]
    # Elliptical fill factor = area / (pi/4 * L * W)
    ellipse_fill = (area_mm2 / (0.785398 * len_mm * wid_mm))[:, None]
    # Slenderness index = L^2 / area
    slenderness = ((len_mm ** 2) / area_mm2)[:, None]

    return np.hstack([raw_f, chord_wid, ellipse_fill, slenderness]).astype(np.float32)


@torch.no_grad()
def extract_deep_representations(
    df_sub: pd.DataFrame,
    cls_root: Path,
    feat_cols: list[str],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    model_cnn: ShweGrainNet,
    model_vit: ShweGrainNet,
    dev0: torch.device,
    dev1: torch.device,
) -> dict[str, np.ndarray]:
    n = len(df_sub)
    xs = np.empty((n, 3, 224, 224), dtype=np.float32)
    raw_f = df_sub[feat_cols].to_numpy(dtype=np.float32)
    ms = (raw_f - feat_mean[None, :]) / feat_std[None, :]

    for i, (_, row) in enumerate(df_sub.iterrows()):
        bgr = cv2.imread(str(cls_root / row["patch_rel"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        xs[i] = np.transpose(rgb, (2, 0, 1))

    cnn_vis_list, vit_vis_list = [], []
    cnn_prob_list, vit_prob_list = [], []

    bs = 128
    for s in range(0, n, bs):
        xb0 = torch.from_numpy(xs[s : s + bs]).to(dev0)
        mb0 = torch.from_numpy(ms[s : s + bs]).to(dev0)
        xb0_f = flip_dual_tensor(xb0)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            sp1 = model_cnn.backbone.forward_features(xb0)
            vf1 = model_cnn.backbone.forward_head(sp1, pre_logits=True)
            sp2 = model_cnn.backbone.forward_features(xb0_f)
            vf2 = model_cnn.backbone.forward_head(sp2, pre_logits=True)
            o1 = model_cnn(xb0, mb0)
            o2 = model_cnn(xb0_f, mb0)
        v_cnn = (0.5 * (vf1.float() + vf2.float())).cpu().numpy()
        p_cnn = (0.5 * (torch.softmax(o1["variety_logits"].float(), 1) + torch.softmax(o2["variety_logits"].float(), 1))).cpu().numpy()
        cnn_vis_list.append(v_cnn)
        cnn_prob_list.append(p_cnn)

        xb1 = xb0.to(dev1)
        mb1 = mb0.to(dev1)
        xb1_f = xb0_f.to(dev1)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            svp1 = model_vit.backbone.forward_features(xb1)
            vvf1 = model_vit.backbone.forward_head(svp1, pre_logits=True)
            svp2 = model_vit.backbone.forward_features(xb1_f)
            vvf2 = model_vit.backbone.forward_head(svp2, pre_logits=True)
            vo1 = model_vit(xb1, mb1)
            vo2 = model_vit(xb1_f, mb1)
        v_vit = (0.5 * (vvf1.float() + vvf2.float())).cpu().numpy()
        p_vit = (0.5 * (torch.softmax(vo1["variety_logits"].float(), 1) + torch.softmax(vo2["variety_logits"].float(), 1))).cpu().numpy()
        vit_vis_list.append(v_vit)
        vit_prob_list.append(p_vit)

    return {
        "cnn_vis": np.concatenate(cnn_vis_list, axis=0),
        "vit_vis": np.concatenate(vit_vis_list, axis=0),
        "cnn_prob": np.concatenate(cnn_prob_list, axis=0),
        "vit_prob": np.concatenate(vit_prob_list, axis=0),
        "geom": engineer_geometry_features(raw_f, feat_cols),
    }


def main() -> None:
    cls_root = Path("dataset/classifier")
    df = pd.read_csv(cls_root / "metadata.csv")
    info = json.loads((cls_root / "dataset_info.json").read_text(encoding="utf-8"))
    fcols = info["feature_norm"]["columns"]
    fmean = np.array(info["feature_norm"]["mean"], dtype=np.float32)
    fstd = np.array(info["feature_norm"]["std"], dtype=np.float32)

    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")

    ck0_path = Path("weights/best_shwegrain_convnext_small_v4.pt") if Path("weights/best_shwegrain_convnext_small_v4.pt").exists() else Path("weights/best_shwegrain_convnext_small.pt")
    ck1_path = Path("weights/best_shwegrain_swin_small_v4.pt") if Path("weights/best_shwegrain_swin_small_v4.pt").exists() else Path("weights/best_shwegrain_swin_small.pt")

    ck0 = torch.load(ck0_path, map_location="cpu", weights_only=False)
    m_cnn = ShweGrainNet(7, len(fcols), "convnext_small").to(dev0).eval()
    m_cnn.load_state_dict(ck0["model_state"])

    ck1 = torch.load(ck1_path, map_location="cpu", weights_only=False)
    m_vit = ShweGrainNet(7, len(fcols), "swin_small").to(dev1).eval()
    m_vit.load_state_dict(ck1["model_state"])

    tr_df = df[(df["split"] == "train") & (df["variety_idx"] >= 0) & (df["defect_source"] == "none")].reset_index(drop=True)
    va_df = df[(df["split"] == "val") & (df["variety_idx"] >= 0) & (df["defect_source"] == "none")].reset_index(drop=True)

    print(f"Extracting Dual-GPU deep visual features on train ({len(tr_df):,}) & held-out val ({len(va_df):,})...")
    tr_rep = extract_deep_representations(tr_df, cls_root, fcols, fmean, fstd, m_cnn, m_vit, dev0, dev1)
    va_rep = extract_deep_representations(va_df, cls_root, fcols, fmean, fstd, m_cnn, m_vit, dev0, dev1)

    y_tr = tr_df["variety_idx"].to_numpy(dtype=np.int64)
    y_va = va_df["variety_idx"].to_numpy(dtype=np.int64)

    # Strong L2-regularized linear probe on L2-normalized [cnn_vis (768) + vit_vis (768)] + standardized geometry (25*3 weight)
    def build_meta_x(rep: dict[str, np.ndarray], scaler: StandardScaler | None = None):
        v1 = rep["cnn_vis"] / (np.linalg.norm(rep["cnn_vis"], axis=1, keepdims=True) + 1e-6)
        v2 = rep["vit_vis"] / (np.linalg.norm(rep["vit_vis"], axis=1, keepdims=True) + 1e-6)
        log_p = np.log(np.clip(0.53 * rep["cnn_prob"] + 0.47 * rep["vit_prob"], 1e-5, 1.0))
        g_raw = np.hstack([rep["geom"], log_p])
        if scaler is None:
            scaler = StandardScaler()
            g_std = scaler.fit_transform(g_raw)
        else:
            g_std = scaler.transform(g_raw)
        # Weight calibrated geometry + log-probs appropriately relative to unit-norm 1536-D visual vector
        x_meta = np.hstack([v1, v2, 0.16 * g_std]).astype(np.float32)
        return x_meta, scaler

    x_tr, sc_global = build_meta_x(tr_rep, None)
    x_va, _ = build_meta_x(va_rep, sc_global)

    base_ens_p = 0.53 * va_rep["cnn_prob"] + 0.47 * va_rep["vit_prob"]
    print(f"Base CNN+ViT Ensemble Val Acc: {100*accuracy_score(y_va, base_ens_p.argmax(1)):.2f}%")

    best_c, best_acc, best_clf = 0.1, 0.0, None
    for c_val in [0.02, 0.05, 0.1, 0.2, 0.5]:
        clf = LogisticRegression(C=c_val, max_iter=600)
        clf.fit(x_tr, y_tr)
        p_meta = clf.predict_proba(x_va)
        p_blend = 0.50 * base_ens_p + 0.50 * p_meta
        acc = accuracy_score(y_va, p_blend.argmax(1))
        f1 = f1_score(y_va, p_blend.argmax(1), average="macro")
        print(f"  C={c_val:<4} -> Meta solo: {100*accuracy_score(y_va, p_meta.argmax(1)):.2f}% | Blend Acc: {100*acc:.2f}% | Macro-F1: {100*f1:.2f}%")
        if acc > best_acc:
            best_acc = acc
            best_c = c_val
            best_clf = clf

    # Also train dedicated Pairwise Specialist for Jasmine (1) vs Wungyi (6) strictly on TRAIN split!
    jw_tr_mask = np.isin(y_tr, [1, 6])
    jw_scaler = StandardScaler()
    # Focus specialist on geometry + L2 visual embeddings
    jw_x_tr = np.hstack([
        tr_rep["cnn_vis"][jw_tr_mask] / (np.linalg.norm(tr_rep["cnn_vis"][jw_tr_mask], axis=1, keepdims=True) + 1e-6),
        tr_rep["vit_vis"][jw_tr_mask] / (np.linalg.norm(tr_rep["vit_vis"][jw_tr_mask], axis=1, keepdims=True) + 1e-6),
        0.28 * jw_scaler.fit_transform(tr_rep["geom"][jw_tr_mask]),
    ])
    jw_y_tr = (y_tr[jw_tr_mask] == 6).astype(np.int64)  # 0=Jasmine, 1=Wungyi
    jw_clf = LogisticRegression(C=0.05, max_iter=500)
    jw_clf.fit(jw_x_tr, jw_y_tr)

    # Test applying specialist refinement whenever top-2 candidates are {Jasmine(1), Wungyi(6)}
    p_final = 0.50 * base_ens_p + 0.50 * best_clf.predict_proba(x_va)
    jw_x_va = np.hstack([
        va_rep["cnn_vis"] / (np.linalg.norm(va_rep["cnn_vis"], axis=1, keepdims=True) + 1e-6),
        va_rep["vit_vis"] / (np.linalg.norm(va_rep["vit_vis"], axis=1, keepdims=True) + 1e-6),
        0.28 * jw_scaler.transform(va_rep["geom"]),
    ])
    p_jw = jw_clf.predict_proba(jw_x_va)  # [:, 0]=Jasmine, [:, 1]=Wungyi
    for i in range(len(p_final)):
        mass_jw = p_final[i, 1] + p_final[i, 6]
        if mass_jw > 0.55:
            p_final[i, 1] = mass_jw * (0.55 * (p_final[i, 1] / mass_jw) + 0.45 * p_jw[i, 0])
            p_final[i, 6] = mass_jw * (0.55 * (p_final[i, 6] / mass_jw) + 0.45 * p_jw[i, 1])

    final_acc = accuracy_score(y_va, p_final.argmax(1))
    final_f1 = f1_score(y_va, p_final.argmax(1), average="macro")
    print(f"\nFINAL v3.0 SPECIALIST ENSEMBLE -> Val Acc: {100*final_acc:.2f}% | Macro-F1: {100*final_f1:.2f}%")

    # Save out-of-fold validation predictions check + save specialist meta bundle cleanly
    best_meta_bundle = {
        "feat_cols": fcols,
        "global_scaler": sc_global,
        "global_clf": best_clf,
        "jw_scaler": jw_scaler,
        "jw_clf": jw_clf,
        "best_c": best_c,
        "val_acc_base": round(float(accuracy_score(y_va, base_ens_p.argmax(1))) * 100.0, 2),
        "val_acc_meta": round(float(final_acc) * 100.0, 2),
        "val_macro_f1_meta": round(float(final_f1) * 100.0, 2),
    }
    joblib.dump(best_meta_bundle, "weights/specialist_meta_v4.joblib")
    print("Saved -> weights/specialist_meta_v4.joblib")


if __name__ == "__main__":
    main()
