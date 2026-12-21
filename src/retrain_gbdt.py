"""
Train/Refresh the 22-feature Morpho-Optical GBDT baseline (ablation benchmark + 6% ensemble member)
strictly on split == 'train' and evaluate on unseen split == 'val' (variety_idx >= 0).
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score


def main() -> None:
    cls_root = Path("dataset/classifier")
    df = pd.read_csv(cls_root / "metadata.csv")
    info = json.loads((cls_root / "dataset_info.json").read_text(encoding="utf-8"))
    fcols = info["feature_norm"]["columns"]

    tr_df = df[(df["split"] == "train") & (df["variety_idx"] >= 0)].reset_index(drop=True)
    va_df = df[(df["split"] == "val") & (df["variety_idx"] >= 0)].reset_index(drop=True)

    X_tr = tr_df[fcols].to_numpy(dtype=np.float32)
    y_tr = tr_df["variety_idx"].to_numpy(dtype=np.int64)
    X_va = va_df[fcols].to_numpy(dtype=np.float32)
    y_va = va_df["variety_idx"].to_numpy(dtype=np.int64)

    clf = HistGradientBoostingClassifier(
        max_iter=350,
        learning_rate=0.06,
        max_depth=7,
        l2_regularization=1.5,
        random_state=42,
    )
    clf.fit(X_tr, y_tr)

    preds = clf.predict(X_va)
    acc = accuracy_score(y_va, preds)
    f1 = f1_score(y_va, preds, average="macro")
    print(f"GBDT 22-Feature Metrology Baseline -> Train={len(tr_df)}, Val={len(va_df)}")
    print(f"  Unseen Val Acc: {acc*100:.2f}% | Macro-F1: {f1*100:.2f}%")

    joblib.dump({"model": clf, "columns": fcols}, "weights/gbdt_metrology.joblib")
    Path("weights/gbdt_metrics.json").write_text(
        json.dumps({"val_acc": round(acc * 100.0, 2), "val_macro_f1": round(f1 * 100.0, 2), "val_grains": len(va_df)}, indent=2),
        encoding="utf-8",
    )
    print("Saved -> weights/gbdt_metrology.joblib")


if __name__ == "__main__":
    main()
