"""Train temperature-regime classifier, slope regressor, and bipolar T_min predictor (5-fold CV)."""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import get_feature_columns


def extract_curve_dataset(df_ktot: pd.DataFrame, comp_only_feats: list[str]) -> pd.DataFrame:
    """Summarize complete curves (>=4 points, delta T >= 150 K) and assign transport regimes."""
    df_ktot = df_ktot.copy()
    df_ktot["curve_id"] = df_ktot["Source Paper"].astype(str) + " || " + df_ktot["Pretty Formula"].astype(str)

    records = []
    for cid, grp in df_ktot.groupby("curve_id"):
        grp_s = grp.sort_values("T_K")
        t_vals = grp_s["T_K"].values
        k_vals = grp_s["k_total_raw"].values
        if len(t_vals) < 4 or (t_vals[-1] - t_vals[0]) < 150.0:
            continue

        ln_t = np.log(t_vals)
        ln_k = np.log(k_vals)
        overall_slope = float(np.polyfit(ln_t, ln_k, 1)[0])

        low_mask = t_vals <= max(550.0, np.percentile(t_vals, 50))
        slope_low = float(np.polyfit(ln_t[low_mask], ln_k[low_mask], 1)[0]) if np.sum(low_mask) >= 2 else overall_slope

        high_mask = t_vals >= min(500.0, np.percentile(t_vals, 50))
        slope_high = float(np.polyfit(ln_t[high_mask], ln_k[high_mask], 1)[0]) if np.sum(high_mask) >= 2 else overall_slope

        quad_coeffs = np.polyfit(ln_t, ln_k, 2)
        k_min_idx = int(np.argmin(k_vals))
        t_min_emp = float(t_vals[k_min_idx])
        k_min_emp = float(k_vals[k_min_idx])
        k_end = float(k_vals[-1])

        bipolar_rise_frac = (k_end - k_min_emp) / max(k_min_emp, 1e-3)
        has_bipolar = int(
            (k_min_idx < len(t_vals) - 1 and bipolar_rise_frac >= 0.05 and t_vals[-1] - t_min_emp >= 40)
            or (slope_high > 0.12 and slope_low < 0.05)
        )

        if has_bipolar:
            regime, regime_id = "Regime_III_Bipolar_Upturn", 2
        elif overall_slope < -0.25:
            regime, regime_id = "Regime_I_Umklapp_Decay", 0
        else:
            regime, regime_id = "Regime_II_Glass_Plateau", 1

        first_row = grp_s.iloc[0]
        rec = {
            "curve_id": cid,
            "reduced_compositions": first_row["reduced_compositions"],
            "Pretty Formula": first_row["Pretty Formula"],
            "chem_family": first_row["chem_family"],
            "fold_tier_B_comp": int(first_row["fold_tier_B_comp"]),
            "n_points": len(t_vals),
            "T_min_meas": float(t_vals[0]),
            "T_max_meas": float(t_vals[-1]),
            "k_300K": float(k_vals[0]),
            "k_min_val": k_min_emp,
            "T_inv_K": t_min_emp,
            "k_end_val": k_end,
            "bipolar_rise_frac": float(bipolar_rise_frac),
            "bipolar_rise_abs": float(k_end - k_min_emp),
            "overall_dlnk_dlnT": overall_slope,
            "umklapp_alpha_low": float(-slope_low),
            "highT_slope_beta": slope_high,
            "quad_curvature_a": float(quad_coeffs[0]),
            "has_bipolar_upturn": has_bipolar,
            "regime": regime,
            "regime_id": regime_id,
            "S_mean_abs": float(grp_s["S_uV_K"].abs().mean()) if grp_s["S_uV_K"].notna().any() else 120.0,
            "sigma_mean_log10": float(np.log10(grp_s["sigma_S_cm"].clip(lower=1e-2).mean())) if grp_s["sigma_S_cm"].notna().any() else 2.0,
        }
        for c in comp_only_feats:
            rec[c] = float(first_row[c]) if pd.notna(first_row[c]) else 0.0
        records.append(rec)

    return pd.DataFrame(records)


def main():
    np.random.seed(42)
    df = pd.read_csv(ROOT / "data" / "sysTEm_featurized.csv", low_memory=False)
    df_ktot = df[df["k_total_raw"].notna() & (df["k_total_raw"] > 0)].copy().reset_index(drop=True)
    _, comp_only_feats = get_feature_columns(df_ktot)

    df_curves = extract_curve_dataset(df_ktot, comp_only_feats)
    print(f"Analyzed {len(df_curves)} complete curves:")
    print(df_curves["regime"].value_counts().to_string())

    X_curves = np.column_stack([
        df_curves[comp_only_feats].fillna(0).values,
        df_curves[["T_min_meas", "T_max_meas", "S_mean_abs", "sigma_mean_log10"]].values,
    ])
    folds_c = df_curves["fold_tier_B_comp"].values

    oof_bipolar_prob = np.zeros(len(df_curves))
    oof_slope_pred = np.zeros(len(df_curves))
    for fold in range(5):
        tr = np.where(folds_c != fold)[0]
        va = np.where(folds_c == fold)[0]
        clf_et = ExtraTreesClassifier(n_estimators=300, max_features=0.6, min_samples_leaf=2, random_state=42 + fold, n_jobs=-1)
        clf_lgb = LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=25, random_state=42 + fold, n_jobs=-1, verbose=-1)
        clf_et.fit(X_curves[tr], df_curves["has_bipolar_upturn"].values[tr])
        clf_lgb.fit(X_curves[tr], df_curves["has_bipolar_upturn"].values[tr])
        oof_bipolar_prob[va] = 0.5 * clf_et.predict_proba(X_curves[va])[:, 1] + 0.5 * clf_lgb.predict_proba(X_curves[va])[:, 1]

        reg_s = ExtraTreesRegressor(n_estimators=300, max_features=0.7, random_state=42 + fold, n_jobs=-1)
        reg_s.fit(X_curves[tr], df_curves["overall_dlnk_dlnT"].values[tr])
        oof_slope_pred[va] = reg_s.predict(X_curves[va])

    df_curves["oof_bipolar_prob"] = oof_bipolar_prob
    df_curves["oof_slope_pred"] = oof_slope_pred

    y_bip = df_curves["has_bipolar_upturn"].values
    bip_auc = float(roc_auc_score(y_bip, oof_bipolar_prob))
    bip_pred_bin = (oof_bipolar_prob >= 0.5).astype(int)
    bip_acc = float(accuracy_score(y_bip, bip_pred_bin))
    bip_f1 = float(f1_score(y_bip, bip_pred_bin))
    slope_r2 = float(r2_score(df_curves["overall_dlnk_dlnT"], oof_slope_pred))
    slope_mae = float(mean_absolute_error(df_curves["overall_dlnk_dlnT"], oof_slope_pred))
    slope_rmse = float(np.sqrt(mean_squared_error(df_curves["overall_dlnk_dlnT"], oof_slope_pred)))

    df_bip = df_curves[df_curves["has_bipolar_upturn"] == 1].copy().reset_index(drop=True)
    X_bip = np.column_stack([
        df_bip[comp_only_feats].fillna(0).values,
        df_bip[["T_min_meas", "T_max_meas", "S_mean_abs", "sigma_mean_log10"]].values,
    ])
    folds_bip = df_bip["fold_tier_B_comp"].values
    oof_tinv = np.zeros(len(df_bip))

    for fold in range(5):
        tr = np.where(folds_bip != fold)[0]
        va = np.where(folds_bip == fold)[0]
        if len(va) > 0 and len(tr) > 5:
            reg_t = ExtraTreesRegressor(n_estimators=300, max_features=0.7, random_state=42 + fold, n_jobs=-1)
            reg_t.fit(X_bip[tr], df_bip["T_inv_K"].values[tr])
            oof_tinv[va] = reg_t.predict(X_bip[va])

    df_bip["oof_T_inv_pred"] = oof_tinv
    tinv_r2 = float(r2_score(df_bip["T_inv_K"], oof_tinv))
    tinv_mae = float(mean_absolute_error(df_bip["T_inv_K"], oof_tinv))
    tinv_rmse = float(np.sqrt(mean_squared_error(df_bip["T_inv_K"], oof_tinv)))

    print(f"Bipolar upturn classifier: ROC-AUC = {bip_auc:.4f}, Accuracy = {bip_acc * 100:.1f}%, F1 = {bip_f1:.3f}")
    print(f"Slope d(ln k)/d(ln T): R2 = {slope_r2:.4f}, MAE = {slope_mae:.3f}, RMSE = {slope_rmse:.3f}")
    print(f"T_min prediction (n={len(df_bip)}): R2 = {tinv_r2:.4f}, MAE = {tinv_mae:.1f} K, RMSE = {tinv_rmse:.1f} K")

    df_curves.to_csv(ROOT / "data" / "thermal_regimes_curves.csv", index=False)
    df_bip.to_csv(ROOT / "data" / "bipolar_curves_Tmin_oof.csv", index=False)

    metrics = pd.DataFrame([
        {"task": "bipolar_classification", "n_samples": len(df_curves), "roc_auc": bip_auc, "accuracy": bip_acc, "f1": bip_f1},
        {"task": "slope_regression", "n_samples": len(df_curves), "r2": slope_r2, "mae": slope_mae, "rmse": slope_rmse},
        {"task": "T_min_regression", "n_samples": len(df_bip), "r2": tinv_r2, "mae": tinv_mae, "rmse": tinv_rmse},
    ])
    metrics.to_csv(ROOT / "data" / "regime_metrics.csv", index=False)


if __name__ == "__main__":
    main()
