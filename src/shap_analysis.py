"""Compute TreeSHAP feature importances for log10(k_total) and log10(k_L)."""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import get_feature_columns


def compute_mean_abs_shap(X: np.ndarray, y: np.ndarray, sample_size: int = 1500, seed: int = 42) -> np.ndarray:
    """Fit LightGBM regressor and return mean(|SHAP|) across a deterministic subsample."""
    model = LGBMRegressor(
        n_estimators=450, learning_rate=0.045, num_leaves=45,
        colsample_bytree=0.75, subsample=0.85, random_state=seed, n_jobs=-1, verbose=-1,
    )
    model.fit(X, y)

    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X[idx])
    return np.mean(np.abs(shap_vals), axis=0)


def main():
    df = pd.read_csv(ROOT / "data" / "sysTEm_featurized.csv", low_memory=False)
    all_feats, _ = get_feature_columns(df)

    df_ktot = df[df["k_total_raw"].notna() & (df["k_total_raw"] > 0)].copy().reset_index(drop=True)
    X_ktot = df_ktot[all_feats].fillna(0).values.astype(np.float32)
    y_ktot = np.log10(df_ktot["k_total_raw"].values)
    shap_ktot = compute_mean_abs_shap(X_ktot, y_ktot, sample_size=1500, seed=42)

    df_kL = df[df["k_L_harm"].notna() & (df["k_L_harm"] > 0) & (df["k_e_harm"] > 0)].copy().reset_index(drop=True)
    X_kL = df_kL[all_feats].fillna(0).values.astype(np.float32)
    y_kL = np.log10(df_kL["k_L_harm"].values)
    shap_kL = compute_mean_abs_shap(X_kL, y_kL, sample_size=1500, seed=42)

    shap_df = pd.DataFrame({
        "feature": all_feats,
        "tier": [f.split("_")[0] for f in all_feats],
        "mean_abs_shap_ktotal_dex": np.round(shap_ktot, 6),
        "mean_abs_shap_kL_dex": np.round(shap_kL, 6),
    }).sort_values(by="mean_abs_shap_ktotal_dex", ascending=False).reset_index(drop=True)

    out_path = ROOT / "data" / "shap_feature_importance.csv"
    shap_df.to_csv(out_path, index=False)

    print("Top 15 features by mean |SHAP| for log10(k_total):")
    print(shap_df.head(15).to_string(index=False))
    print(f"\nSaved SHAP feature rankings to {out_path}")


if __name__ == "__main__":
    main()
