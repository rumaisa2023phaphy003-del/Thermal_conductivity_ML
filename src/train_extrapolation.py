"""Train high-temperature k_total(T) extrapolation models and CQR intervals (5-fold CV)."""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import get_feature_columns


def calibrate_cqr_intervals(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    alpha_low: float = 0.10,
    alpha_high: float = 0.90,
    target_coverage: float = 0.80,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit 5-fold LightGBM quantile regressors and compute conformalized prediction bounds."""
    oof_q10 = np.zeros(len(y))
    oof_q90 = np.zeros(len(y))

    for fold in range(5):
        tr = np.where(folds != fold)[0]
        va = np.where(folds == fold)[0]
        q10_m = LGBMRegressor(
            objective="quantile", alpha=alpha_low, n_estimators=400, learning_rate=0.04,
            num_leaves=25, random_state=seed + fold, n_jobs=-1, verbose=-1,
        )
        q90_m = LGBMRegressor(
            objective="quantile", alpha=alpha_high, n_estimators=400, learning_rate=0.04,
            num_leaves=25, random_state=seed + fold, n_jobs=-1, verbose=-1,
        )
        q10_m.fit(X[tr], y[tr])
        q90_m.fit(X[tr], y[tr])
        oof_q10[va] = q10_m.predict(X[va])
        oof_q90[va] = q90_m.predict(X[va])

    q_lo = np.minimum(oof_q10, oof_q90)
    q_hi = np.maximum(oof_q10, oof_q90)
    nonconf = np.maximum(q_lo - y, y - q_hi)
    cqr_pad = float(np.quantile(nonconf, target_coverage))
    return q_lo - cqr_pad, q_hi + cqr_pad, cqr_pad


def evaluate_predictions(y_true_log: np.ndarray, y_pred_log: np.ndarray, label: str) -> dict[str, float | str]:
    """Evaluate predictions in log10 (dex) and physical (W/mK) units."""
    r2 = float(r2_score(y_true_log, y_pred_log))
    mae_dex = float(mean_absolute_error(y_true_log, y_pred_log))
    rmse_dex = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))

    y_true = 10.0 ** y_true_log
    y_pred = 10.0 ** y_pred_log
    mae_lin = float(mean_absolute_error(y_true, y_pred))
    rel_err = np.abs(y_true - y_pred) / y_true
    med_ape = float(np.median(rel_err) * 100.0)
    within_10 = float(np.mean(rel_err <= 0.10) * 100.0)
    within_20 = float(np.mean(rel_err <= 0.20) * 100.0)

    print(
        f"  {label:<38} | R2={r2:.3f} | MAE={mae_dex:.3f} dex ({mae_lin:.3f} W/mK) | "
        f"MedAPE={med_ape:.2f}% | <=10%={within_10:.1f}% | <=20%={within_20:.1f}%"
    )
    return {
        "mode": label,
        "r2_log10": r2,
        "mae_dex": mae_dex,
        "rmse_dex": rmse_dex,
        "mae_W_mK": mae_lin,
        "med_ape_pct": med_ape,
        "within_10pct": within_10,
        "within_20pct": within_20,
    }


def main():
    np.random.seed(42)
    df = pd.read_csv(ROOT / "data" / "sysTEm_featurized.csv", low_memory=False)
    df_ktot = df[df["k_total_raw"].notna() & (df["k_total_raw"] > 0)].copy().reset_index(drop=True)
    df_ktot["log10_k_tot"] = np.log10(df_ktot["k_total_raw"])

    all_feats, _ = get_feature_columns(df_ktot)
    X_all = df_ktot[all_feats].fillna(0).values
    y_all = df_ktot["log10_k_tot"].values
    folds_b = df_ktot["fold_tier_B_comp"].values

    oof_mode1 = np.zeros(len(df_ktot))
    for fold in range(5):
        tr = np.where(folds_b != fold)[0]
        va = np.where(folds_b == fold)[0]
        m_et = ExtraTreesRegressor(n_estimators=300, max_features=0.7, min_samples_leaf=2, random_state=42 + fold, n_jobs=-1)
        m_lgb = LGBMRegressor(n_estimators=600, learning_rate=0.04, num_leaves=31, subsample_for_bin=50000, random_state=42 + fold, n_jobs=-1, verbose=-1)
        m_cat = CatBoostRegressor(iterations=700, learning_rate=0.05, depth=6, random_seed=42 + fold, verbose=0)
        m_et.fit(X_all[tr], y_all[tr])
        m_lgb.fit(X_all[tr], y_all[tr])
        m_cat.fit(X_all[tr], y_all[tr])
        oof_mode1[va] = 0.40 * m_et.predict(X_all[va]) + 0.30 * m_lgb.predict(X_all[va]) + 0.30 * m_cat.predict(X_all[va])

    df_ktot["oof_log10_ktot_mode1"] = oof_mode1
    df_ktot["oof_ktot_mode1"] = 10.0 ** oof_mode1

    q10_log, q90_log, cqr_pad = calibrate_cqr_intervals(X_all, y_all, folds_b, seed=42)
    df_ktot["oof_log10_ktot_q10"] = q10_log
    df_ktot["oof_log10_ktot_q90"] = q90_log
    df_ktot["oof_ktot_q10"] = 10.0 ** q10_log
    df_ktot["oof_ktot_q90"] = 10.0 ** q90_log
    df_ktot["cqr_span_W_mK"] = df_ktot["oof_ktot_q90"] - df_ktot["oof_ktot_q10"]

    cov_80 = np.mean((y_all >= q10_log) & (y_all <= q90_log)) * 100.0
    print(f"CQR 80% interval empirical coverage: {cov_80:.2f}% (pad={cqr_pad:.4f} dex)")

    family_rows = []
    for fam, grp in df_ktot.groupby("chem_family"):
        family_rows.append({
            "chem_family": fam,
            "n_points": int(len(grp)),
            "n_compositions": int(grp["reduced_compositions"].nunique()),
            "median_theta_D_K": float(grp["F2_theta_D_proxy"].median()),
            "median_q10_W_mK": float(grp["oof_ktot_q10"].median()),
            "median_ktot_exp_W_mK": float(grp["k_total_raw"].median()),
            "median_q90_W_mK": float(grp["oof_ktot_q90"].median()),
            "median_span_W_mK": float(grp["cqr_span_W_mK"].median()),
            "coverage_pct": float(np.mean((grp["log10_k_tot"] >= grp["oof_log10_ktot_q10"]) & (grp["log10_k_tot"] <= grp["oof_log10_ktot_q90"])) * 100.0),
        })
    pd.DataFrame(family_rows).to_csv(ROOT / "data" / "cqr_family_summary.csv", index=False)

    df_ktot["curve_id"] = df_ktot["Source Paper"].astype(str) + " || " + df_ktot["Pretty Formula"].astype(str)
    anchored_rows = []
    for cid, grp in df_ktot.groupby("curve_id"):
        grp_s = grp.sort_values("T_K")
        rt_candidates = grp_s[(grp_s["T_K"] >= 270) & (grp_s["T_K"] <= 350)]
        ht_points = grp_s[grp_s["T_K"] > 350]
        if len(rt_candidates) >= 1 and len(ht_points) >= 1:
            rt_row = grp_s.loc[(rt_candidates["T_K"] - 300.0).abs().idxmin()]
            t0 = rt_row["T_K"]
            logk0_exp = rt_row["log10_k_tot"]
            logk0_pred = rt_row["oof_log10_ktot_mode1"]
            rt_res = logk0_exp - logk0_pred
            sig0 = np.log10(max(rt_row["sigma_S_cm"], 1e-3)) if pd.notna(rt_row["sigma_S_cm"]) and rt_row["sigma_S_cm"] > 0 else 0.0
            s0 = abs(rt_row["S_uV_K"]) if pd.notna(rt_row["S_uV_K"]) else 100.0

            for idx, hrow in ht_points.iterrows():
                anchored_rows.append({
                    "orig_idx": idx,
                    "curve_id": cid,
                    "reduced_compositions": hrow["reduced_compositions"],
                    "Pretty Formula": hrow["Pretty Formula"],
                    "chem_family": hrow["chem_family"],
                    "fold_tier_B_comp": hrow["fold_tier_B_comp"],
                    "T0": t0,
                    "T_K": hrow["T_K"],
                    "delta_T": hrow["T_K"] - t0,
                    "ratio_T": hrow["T_K"] / t0,
                    "ln_ratio_T": np.log(hrow["T_K"] / t0),
                    "log10_k0_exp": logk0_exp,
                    "log10_k0_pred": logk0_pred,
                    "rt_residual": rt_res,
                    "sigma0_log10": sig0,
                    "S0_abs": s0,
                    "sigma_T_log10": np.log10(max(hrow["sigma_S_cm"], 1e-3)) if pd.notna(hrow["sigma_S_cm"]) and hrow["sigma_S_cm"] > 0 else sig0,
                    "S_T_abs": abs(hrow["S_uV_K"]) if pd.notna(hrow["S_uV_K"]) else s0,
                    "log10_ktot_exp": hrow["log10_k_tot"],
                    "ktot_exp": hrow["k_total_raw"],
                    "log10_ktot_mode1": hrow["oof_log10_ktot_mode1"],
                    "delta_logk_exp": hrow["log10_k_tot"] - logk0_exp,
                    "delta_logk_mode1": hrow["oof_log10_ktot_mode1"] - logk0_pred,
                })

    df_ht = pd.DataFrame(anchored_rows)
    X_comp_ht = df_ktot.loc[df_ht["orig_idx"], all_feats].fillna(0).values
    folds_ht = df_ht["fold_tier_B_comp"].values
    y_ht = df_ht["log10_ktot_exp"].values
    y_delta_ht = df_ht["delta_logk_exp"].values

    ke_ht = df_ktot.loc[df_ht["orig_idx"], "k_e_harm"].fillna(0.01).clip(lower=1e-4).values
    X_mode2 = np.column_stack([X_comp_ht, df_ht[["sigma_T_log10", "S_T_abs"]].values, np.log10(ke_ht)])
    X_mode3 = np.column_stack([
        X_comp_ht,
        df_ht[["T0", "delta_T", "ratio_T", "ln_ratio_T", "log10_k0_exp", "rt_residual", "delta_logk_mode1", "sigma0_log10", "S0_abs"]].values,
    ])
    X_mode4 = np.column_stack([X_mode3, df_ht[["sigma_T_log10", "S_T_abs"]].values, np.log10(ke_ht)])

    pred_mode2 = np.zeros(len(df_ht))
    pred_mode3_delta = np.zeros(len(df_ht))
    pred_mode4_delta = np.zeros(len(df_ht))

    for fold in range(5):
        tr = np.where(folds_ht != fold)[0]
        va = np.where(folds_ht == fold)[0]

        m2_et = ExtraTreesRegressor(n_estimators=300, max_features=0.7, random_state=42 + fold, n_jobs=-1)
        m2_cat = CatBoostRegressor(iterations=600, learning_rate=0.05, depth=6, random_seed=42 + fold, verbose=0)
        m2_et.fit(X_mode2[tr], y_ht[tr])
        m2_cat.fit(X_mode2[tr], y_ht[tr])
        pred_mode2[va] = 0.5 * m2_et.predict(X_mode2[va]) + 0.5 * m2_cat.predict(X_mode2[va])

        m3_et = ExtraTreesRegressor(n_estimators=300, max_features=0.7, random_state=42 + fold, n_jobs=-1)
        m3_cat = CatBoostRegressor(iterations=600, learning_rate=0.04, depth=6, random_seed=42 + fold, verbose=0)
        m3_lgb = LGBMRegressor(n_estimators=500, learning_rate=0.04, num_leaves=31, random_state=42 + fold, n_jobs=-1, verbose=-1)
        m3_et.fit(X_mode3[tr], y_delta_ht[tr])
        m3_cat.fit(X_mode3[tr], y_delta_ht[tr])
        m3_lgb.fit(X_mode3[tr], y_delta_ht[tr])
        pred_mode3_delta[va] = 0.4 * m3_et.predict(X_mode3[va]) + 0.35 * m3_cat.predict(X_mode3[va]) + 0.25 * m3_lgb.predict(X_mode3[va])

        m4_et = ExtraTreesRegressor(n_estimators=300, max_features=0.7, random_state=42 + fold, n_jobs=-1)
        m4_cat = CatBoostRegressor(iterations=600, learning_rate=0.04, depth=6, random_seed=42 + fold, verbose=0)
        m4_et.fit(X_mode4[tr], y_delta_ht[tr])
        m4_cat.fit(X_mode4[tr], y_delta_ht[tr])
        pred_mode4_delta[va] = 0.5 * m4_et.predict(X_mode4[va]) + 0.5 * m4_cat.predict(X_mode4[va])

    df_ht["pred_log10_mode1"] = df_ht["log10_ktot_mode1"]
    df_ht["pred_log10_mode2"] = pred_mode2
    df_ht["pred_log10_mode3_shift"] = df_ht["log10_ktot_mode1"] + df_ht["rt_residual"]
    df_ht["pred_log10_mode3_ml"] = df_ht["log10_k0_exp"] + pred_mode3_delta
    df_ht["pred_log10_mode4"] = df_ht["log10_k0_exp"] + pred_mode4_delta

    print(f"\nHigh-T extrapolation (T > 350 K, N={len(df_ht)}, {df_ht['curve_id'].nunique()} curves, {df_ht['reduced_compositions'].nunique()} compositions):")
    metrics_rows = [
        evaluate_predictions(y_ht, df_ht["pred_log10_mode1"].values, "Composition + T only"),
        evaluate_predictions(y_ht, df_ht["pred_log10_mode2"].values, "Composition + T + sigma(T), S(T)"),
        evaluate_predictions(y_ht, df_ht["pred_log10_mode3_shift"].values, "Composition + T + additive k(300K) shift"),
        evaluate_predictions(y_ht, df_ht["pred_log10_mode3_ml"].values, "Composition + T + k(300K)"),
        evaluate_predictions(y_ht, df_ht["pred_log10_mode4"].values, "Composition + T + k(300K) + sigma(T), S(T)"),
    ]

    df_ht.to_csv(ROOT / "data" / "highT_trajectories_oof.csv", index=False)
    pd.DataFrame(metrics_rows).to_csv(ROOT / "data" / "extrapolation_metrics.csv", index=False)


if __name__ == "__main__":
    main()
