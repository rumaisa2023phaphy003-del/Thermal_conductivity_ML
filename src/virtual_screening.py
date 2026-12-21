"""Screen virtual doped and composite thermoelectric candidates with conformal uncertainty bounds."""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import featurize_sample, get_feature_columns


def generate_candidate_library() -> list[dict]:
    """Generate candidate compositions across five thermoelectric host and composite families."""
    candidates = []

    bi_dopants = [
        ("Pb", [0.02, 0.04, 0.06, 0.08, 0.10]),
        ("Sr", [0.02, 0.04, 0.06, 0.08]),
        ("Ba", [0.02, 0.04, 0.06, 0.08]),
    ]
    cu_dopants = [("Ag", [0.01, 0.02, 0.04]), ("Zn", [0.01, 0.02])]
    for d1, x_vals in bi_dopants:
        for x in x_vals:
            bi_amt = round(1.0 - x, 4)
            p_comp = f"Bi{bi_amt} {d1}{x} Cu1 Se1 O1"
            pretty = f"Bi{bi_amt}{d1}{x}CuSeO"
            for T in [600.0, 700.0, 773.0, 850.0]:
                candidates.append({
                    "family": "1_BiCuSeO_Oxychalcogenide",
                    "Pymatgen_Composition": p_comp, "Pretty_Formula": pretty,
                    "Type_of_Formula": "Stoichiometric Formula", "T_K": T,
                })
            for d2, z_vals in cu_dopants:
                for z in z_vals:
                    cu_amt = round(1.0 - z, 4)
                    candidates.append({
                        "family": "1_BiCuSeO_Oxychalcogenide",
                        "Pymatgen_Composition": f"Bi{bi_amt} {d1}{x} Cu{cu_amt} {d2}{z} Se1 O1",
                        "Pretty_Formula": f"Bi{bi_amt}{d1}{x}Cu{cu_amt}{d2}{z}SeO",
                        "Type_of_Formula": "Stoichiometric Formula", "T_K": 773.0,
                    })

    cu_subs = [("Ag", [0.02, 0.04, 0.06]), ("In", [0.01, 0.02, 0.03]), ("Bi", [0.01, 0.02, 0.04]), ("Pb", [0.01, 0.02, 0.04]), ("Sn", [0.01, 0.02])]
    for d1, y_vals in cu_subs:
        for y in y_vals:
            cu_amt = round(2.0 - y - 0.02, 4)
            p_comp = f"Cu{cu_amt} {d1}{y} Se1"
            pretty = f"Cu{cu_amt}{d1}{y}Se"
            for T in [500.0, 600.0, 700.0, 800.0]:
                candidates.append({
                    "family": "2_Cu2Se_Superionic",
                    "Pymatgen_Composition": p_comp, "Pretty_Formula": pretty,
                    "Type_of_Formula": "Stoichiometric Formula", "T_K": T,
                })
            for se_sub, w in [("S", 0.02), ("S", 0.05), ("Te", 0.02), ("Te", 0.05)]:
                se_amt = round(1.0 - w, 4)
                candidates.append({
                    "family": "2_Cu2Se_Superionic",
                    "Pymatgen_Composition": f"Cu{cu_amt} {d1}{y} Se{se_amt} {se_sub}{w}",
                    "Pretty_Formula": f"Cu{cu_amt}{d1}{y}Se{se_amt}{se_sub}{w}",
                    "Type_of_Formula": "Stoichiometric Formula", "T_K": 700.0,
                })

    for x in [0.04, 0.08, 0.10]:
        for y in [0.02, 0.04, 0.06]:
            for z in [0.0, 0.01, 0.02]:
                ge_amt = round(1.0 - x - y - z, 4)
                if ge_amt <= 0.6:
                    continue
                p_comp = f"Ge{ge_amt} Sb{x} Bi{y} Te1" if z == 0 else f"Ge{ge_amt} Sb{x} Bi{y} In{z} Te1"
                pretty = f"Ge{ge_amt}Sb{x}Bi{y}Te" if z == 0 else f"Ge{ge_amt}Sb{x}Bi{y}In{z}Te"
                for T in [500.0, 600.0, 700.0]:
                    candidates.append({
                        "family": "3_GeTe_SnTe_Chalcogenides",
                        "Pymatgen_Composition": p_comp, "Pretty_Formula": pretty,
                        "Type_of_Formula": "Stoichiometric Formula", "T_K": T,
                    })

    for x in [0.03, 0.06, 0.09]:
        for y in [0.02, 0.04]:
            sn_amt = round(1.0 - x - y, 4)
            for T in [500.0, 650.0, 750.0]:
                candidates.append({
                    "family": "3_GeTe_SnTe_Chalcogenides",
                    "Pymatgen_Composition": f"Sn{sn_amt} Ge{x} Bi{y} Te1",
                    "Pretty_Formula": f"Sn{sn_amt}Ge{x}Bi{y}Te",
                    "Type_of_Formula": "Stoichiometric Formula", "T_K": T,
                })

    for z in [0.4, 0.6, 0.8]:
        sb_amt = round(2.0 - z - 0.02, 4)
        for yb in [0.0, 0.02, 0.04, 0.08]:
            mg_amt = round(3.2 - yb, 4)
            p_comp = f"Mg{mg_amt} Yb{yb} Sb{sb_amt} Bi{z} Te0.02" if yb > 0 else f"Mg{mg_amt} Sb{sb_amt} Bi{z} Te0.02"
            pretty = f"Mg{mg_amt}Yb{yb}Sb{sb_amt}Bi{z}Te0.02" if yb > 0 else f"Mg{mg_amt}Sb{sb_amt}Bi{z}Te0.02"
            for T in [500.0, 600.0, 700.0, 800.0]:
                candidates.append({
                    "family": "4_Mg3Sb2_Zintl_Alloys",
                    "Pymatgen_Composition": p_comp, "Pretty_Formula": pretty,
                    "Type_of_Formula": "Stoichiometric Formula", "T_K": T,
                })

    nanocomposites = [
        ("Cu1.98 Se1 Zn0.015 O0.015", "99 wt% (Cu1.98Se) + 1 wt% (ZnO)", [600.0, 700.0, 750.0, 800.0]),
        ("Cu1.98 Se1 Zn0.03 O0.03", "98 wt% (Cu1.98Se) + 2 wt% (ZnO)", [600.0, 700.0, 750.0, 800.0]),
        ("Cu1.98 Se1 Zn0.045 O0.045", "97 wt% (Cu1.98Se) + 3 wt% (ZnO)", [600.0, 700.0, 750.0, 800.0]),
        ("Bi0.96 Pb0.04 Cu1 Se1 O1 C0.005", "Bi0.96Pb0.04CuSeO + 0.25 wt% C", [600.0, 700.0, 773.0]),
        ("Bi0.96 Pb0.04 Cu1 Se1 O1 C0.01", "Bi0.96Pb0.04CuSeO + 0.5 wt% C", [600.0, 700.0, 773.0]),
        ("Bi0.96 Pb0.04 Cu1 Se1 O1 C0.02", "Bi0.96Pb0.04CuSeO + 1.0 wt% C", [600.0, 700.0, 773.0]),
        ("Bi0.5 Sb1.5 Te3 C0.01", "Bi0.5Sb1.5Te3 + 0.3 wt% C", [300.0, 350.0, 400.0, 450.0]),
        ("Bi0.5 Sb1.5 Te3 C0.02", "Bi0.5Sb1.5Te3 + 0.6 wt% C", [300.0, 350.0, 400.0, 450.0]),
        ("Bi0.5 Sb1.5 Te3 Si0.01 C0.01", "Bi0.5Sb1.5Te3 + 0.5 wt% SiC", [300.0, 350.0, 400.0, 450.0]),
        ("W0.044 O1.22 Zn1.10", "10 wt% (W18O49) + 90 wt% (ZnO)", [700.0, 850.0, 1000.0]),
        ("W0.088 O1.22 Zn0.98", "20 wt% (W18O49) + 80 wt% (ZnO)", [700.0, 850.0, 1000.0]),
    ]
    for p_comp, pretty, t_list in nanocomposites:
        for T in t_list:
            candidates.append({
                "family": "5_Multiphase_Nanocomposites",
                "Pymatgen_Composition": p_comp, "Pretty_Formula": pretty,
                "Type_of_Formula": "Mixed Formula", "T_K": T,
            })

    return candidates


def calibrate_conformal_multiplier(
    X: np.ndarray, y: np.ndarray, folds: np.ndarray, floor_sigma: float, seeds: list[int]
) -> float:
    """Calibrate split-conformal 90% residual multiplier under composition-grouped 5-fold CV."""
    oof_preds = np.zeros((len(seeds), len(y)))
    for fold in range(5):
        tr = folds != fold
        te = folds == fold
        for idx, s in enumerate(seeds):
            m = LGBMRegressor(
                n_estimators=450, learning_rate=0.045, num_leaves=45,
                colsample_bytree=0.75, subsample=0.85, random_state=s + fold, n_jobs=-1, verbose=-1,
            )
            m.fit(X[tr], y[tr])
            oof_preds[idx, te] = m.predict(X[te])

    pred_mean = np.mean(oof_preds, axis=0)
    sigma_hat = np.sqrt(np.std(oof_preds, axis=0) ** 2 + floor_sigma ** 2)
    q_folds = []
    for fold in range(5):
        tr = folds != fold
        scores = np.abs(y[tr] - pred_mean[tr]) / sigma_hat[tr]
        q_folds.append(float(np.quantile(scores, 0.90)))
    return float(np.mean(q_folds))


def main():
    df = pd.read_csv(ROOT / "data" / "sysTEm_featurized.csv", low_memory=False)
    valid = df[df["k_L_harm"].notna() & (df["k_L_harm"] > 0) & (df["k_e_harm"] > 0)].copy().reset_index(drop=True)

    all_feats, _ = get_feature_columns(valid)
    X_train = valid[all_feats].fillna(0).values.astype(np.float32)
    y_kL = np.log10(valid["k_L_harm"].values).astype(np.float64)
    y_ktot = np.log10(valid["k_total_raw"].values).astype(np.float64)
    y_pf = np.log10(np.maximum(valid["PF_uW_cmK2"].values, 1e-4)).astype(np.float64)
    y_zt = np.log10(np.maximum(valid["zT_val"].values, 1e-4)).astype(np.float64)
    folds_b = valid["fold_tier_B_comp"].values

    seeds = [42, 101, 202, 303, 404]
    q_mult_kL = calibrate_conformal_multiplier(X_train, y_kL, folds_b, floor_sigma=0.05, seeds=seeds)
    q_mult_ktot = calibrate_conformal_multiplier(X_train, y_ktot, folds_b, floor_sigma=0.04, seeds=seeds)

    models_kL, models_ktot, models_pf, models_zt = [], [], [], []
    for s in seeds:
        m_kL = LGBMRegressor(n_estimators=450, learning_rate=0.045, num_leaves=45, colsample_bytree=0.75, subsample=0.85, random_state=s, n_jobs=-1, verbose=-1)
        m_kL.fit(X_train, y_kL)
        models_kL.append(m_kL)

        m_kt = LGBMRegressor(n_estimators=450, learning_rate=0.045, num_leaves=45, colsample_bytree=0.75, subsample=0.85, random_state=s + 10, n_jobs=-1, verbose=-1)
        m_kt.fit(X_train, y_ktot)
        models_ktot.append(m_kt)

        m_pf = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=35, colsample_bytree=0.80, subsample=0.85, random_state=s + 20, n_jobs=-1, verbose=-1)
        m_pf.fit(X_train, y_pf)
        models_pf.append(m_pf)

        m_zt = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=35, colsample_bytree=0.80, subsample=0.85, random_state=s + 30, n_jobs=-1, verbose=-1)
        m_zt.fit(X_train, y_zt)
        models_zt.append(m_zt)

    cand_df = pd.DataFrame(generate_candidate_library())
    feat_rows = [
        featurize_sample(r["Pymatgen_Composition"], r["Pretty_Formula"], r["Type_of_Formula"], r["T_K"])
        for _, r in cand_df.iterrows()
    ]
    cand_feat_df = pd.DataFrame(feat_rows)
    X_cand = cand_feat_df[all_feats].values.astype(np.float32)

    p_kL = np.array([m.predict(X_cand) for m in models_kL])
    p_ktot = np.array([m.predict(X_cand) for m in models_ktot])
    p_pf = np.array([m.predict(X_cand) for m in models_pf])
    p_zt = np.array([m.predict(X_cand) for m in models_zt])

    std_kL = np.sqrt(np.std(p_kL, axis=0) ** 2 + 0.05 ** 2)
    std_ktot = np.sqrt(np.std(p_ktot, axis=0) ** 2 + 0.04 ** 2)

    kL_unrec = 10.0 ** np.mean(p_kL, axis=0)
    ktot_unrec = 10.0 ** np.mean(p_ktot, axis=0)
    ke_est = np.maximum(ktot_unrec - kL_unrec, 0.05 * ktot_unrec)
    scale = np.sqrt(ktot_unrec / (kL_unrec + ke_est))
    kL_rec = scale * kL_unrec
    ke_rec = scale * ke_est
    ktot_rec = kL_rec + ke_rec

    half_w_kL = q_mult_kL * std_kL
    half_w_ktot = q_mult_ktot * std_ktot
    pf_pred = 10.0 ** np.mean(p_pf, axis=0)

    cand_df["pred_k_L_W_mK"] = np.round(kL_rec, 3)
    cand_df["k_L_lower_90pct_W_mK"] = np.round(10.0 ** (np.log10(kL_rec) - half_w_kL), 3)
    cand_df["k_L_upper_90pct_W_mK"] = np.round(10.0 ** (np.log10(kL_rec) + half_w_kL), 3)
    cand_df["pred_k_total_W_mK"] = np.round(ktot_rec, 3)
    cand_df["k_total_lower_90pct_W_mK"] = np.round(10.0 ** (np.log10(ktot_rec) - half_w_ktot), 3)
    cand_df["k_total_upper_90pct_W_mK"] = np.round(10.0 ** (np.log10(ktot_rec) + half_w_ktot), 3)
    cand_df["pred_k_e_W_mK"] = np.round(ke_rec, 3)
    cand_df["pred_PF_uW_cmK2"] = np.round(pf_pred, 2)
    cand_df["pred_zT_reconciled"] = np.round(pf_pred * 1e-4 * cand_df["T_K"].values / ktot_rec, 3)
    cand_df["pred_zT_direct_ML"] = np.round(10.0 ** np.mean(p_zt, axis=0), 3)
    cand_df["Klemens_Gamma_total"] = np.round(cand_feat_df["F2_klemens_gamma_total"].values, 4)
    cand_df["Lone_Pair_Fraction"] = np.round(cand_feat_df["F2_lone_pair_frac"].values, 3)
    cand_df["Debye_Temp_Proxy_K"] = np.round(cand_feat_df["F2_theta_D_proxy"].values, 1)
    cand_df["Kapitza_Contrast"] = np.round(cand_feat_df["F3_kapitza_impedance_contrast"].values, 3)
    cand_df["is_ultralow_kL_guaranteed"] = cand_df["k_L_upper_90pct_W_mK"] <= 0.60
    cand_df["is_high_zT"] = cand_df["pred_zT_reconciled"] >= 1.20
    cand_df["is_pgec_champion"] = cand_df["is_ultralow_kL_guaranteed"] & (cand_df["pred_zT_reconciled"] >= 1.30)

    out_path = ROOT / "data" / "virtual_screening_candidates.csv"
    cand_df.to_csv(out_path, index=False)
    print(f"Screened {len(cand_df)} candidates (q_mult_kL={q_mult_kL:.3f}, q_mult_ktot={q_mult_ktot:.3f}) -> {out_path}")


if __name__ == "__main__":
    main()
