"""Train intralaboratory parent-to-doped differential model and screen host dopant recipes."""

import re
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import pearsonr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import featurize_sample, get_feature_columns
from train_extrapolation import calibrate_cqr_intervals

HOST_BASELINES_TOP_W_MK = {
    "GeTe (IV-VI)": 2.65,
    "PbTe (IV-VI)": 1.65,
    "Mg3Sb2 (Zintl)": 1.15,
    "ZrNiSn (Half-Heusler)": 4.65,
    "Bi2Te3 (Tetradymite)": 1.62,
    "Cu2Se (Superionic)": 0.82,
}


def get_major_elements(p_comp_str: str) -> frozenset[str]:
    """Identify host framework elements occupying >=12 at.% of a formula unit."""
    el_amts = []
    total_amt = 0.0
    for tok in str(p_comp_str).split():
        m = re.match(r"^([A-Z][a-z]?)([0-9.]+)$", tok.strip())
        if m:
            amt = float(m.group(2))
            el_amts.append((m.group(1), amt))
            total_amt += amt
    if total_amt <= 0:
        return frozenset()
    return frozenset(el for el, amt in el_amts if (amt / total_amt) >= 0.12)


def extract_intralab_doping_pairs(df_ktot: pd.DataFrame) -> pd.DataFrame:
    """Match undoped/baseline host rows to doped derivatives within the same source paper and T."""
    df_ktot = df_ktot.copy()
    df_ktot["host_elements_set"] = df_ktot["Pymatgen Composition"].apply(get_major_elements)

    pairs = []
    for (paper, h_set), pgrp in df_ktot.groupby(["Source Paper", "host_elements_set"]):
        if not h_set:
            continue
        min_n_el = pgrp["F1_n_elements"].min()
        min_dop = pgrp[pgrp["F1_n_elements"] == min_n_el]["F2_dopant_total_frac"].min()
        hosts = pgrp[(pgrp["F1_n_elements"] == min_n_el) & (pgrp["F2_dopant_total_frac"] <= min_dop + 1e-4)]
        doped = pgrp[(pgrp["F1_n_elements"] > min_n_el) | (pgrp["F2_dopant_total_frac"] > min_dop + 0.005)]
        if len(hosts) == 0 or len(doped) == 0:
            continue

        for d_idx, drow in doped.iterrows():
            t_matches = hosts[(hosts["T_K"] - drow["T_K"]).abs() <= 15.0]
            if len(t_matches) == 0:
                continue
            h_idx = (t_matches["T_K"] - drow["T_K"]).abs().idxmin()
            hrow = t_matches.loc[h_idx]
            if hrow["reduced_compositions"] != drow["reduced_compositions"]:
                pairs.append({
                    "h_idx": int(h_idx),
                    "d_idx": int(d_idx),
                    "Source_Paper": paper,
                    "chem_family": drow["chem_family"],
                    "host_elements": "-".join(sorted(list(h_set))),
                    "host_formula": hrow["Pretty Formula"],
                    "doped_formula": drow["Pretty Formula"],
                    "fold_tier_B_comp": int(drow["fold_tier_B_comp"]),
                    "T_K": float(drow["T_K"]),
                    "dopant_frac": float(drow["F2_dopant_total_frac"]),
                    "klemens_gamma": float(drow["F2_klemens_gamma_total"] - hrow["F2_klemens_gamma_total"]),
                    "k_host_exp": float(hrow["k_total_raw"]),
                    "k_doped_exp": float(drow["k_total_raw"]),
                    "delta_k_exp": float(drow["k_total_raw"] - hrow["k_total_raw"]),
                    "delta_logk_exp": float(drow["log10_k_tot"] - hrow["log10_k_tot"]),
                    "pct_change_exp": float((drow["k_total_raw"] - hrow["k_total_raw"]) / hrow["k_total_raw"] * 100.0),
                })

    return pd.DataFrame(pairs)


def build_host_dopant_candidates() -> list[dict]:
    """Generate single- and co-doped candidate compositions across six thermoelectric hosts."""
    candidates = []

    candidates.append({"host_family": "GeTe (IV-VI)", "is_pristine": 1, "dopant_recipe": "Pristine GeTe", "p_comp": "Ge1 Te1", "pretty": "GeTe", "T_op": 700.0})
    for d1 in ["Sb", "Bi", "Pb", "In", "Ag", "Mn", "Cd", "Sn"]:
        for x1 in [0.02, 0.05, 0.08, 0.10]:
            g_rem = round(1.0 - x1, 4)
            candidates.append({
                "host_family": "GeTe (IV-VI)", "is_pristine": 0, "dopant_recipe": f"{int(x1*100)}% {d1}",
                "p_comp": f"Ge{g_rem} {d1}{x1} Te1", "pretty": f"Ge{g_rem}{d1}{x1}Te", "T_op": 700.0,
            })
    for d1, x1 in [("Sb", 0.06), ("Sb", 0.08), ("Bi", 0.06), ("Bi", 0.04)]:
        for d2, x2 in [("In", 0.01), ("In", 0.02), ("Pb", 0.04), ("Ag", 0.02), ("Cd", 0.03), ("Bi", 0.04)]:
            if d1 != d2:
                g_rem = round(1.0 - x1 - x2, 4)
                candidates.append({
                    "host_family": "GeTe (IV-VI)", "is_pristine": 0,
                    "dopant_recipe": f"{int(x1*100)}% {d1} + {int(x2*100)}% {d2}",
                    "p_comp": f"Ge{g_rem} {d1}{x1} {d2}{x2} Te1", "pretty": f"Ge{g_rem}{d1}{x1}{d2}{x2}Te", "T_op": 700.0,
                })

    candidates.append({"host_family": "PbTe (IV-VI)", "is_pristine": 1, "dopant_recipe": "Pristine PbTe", "p_comp": "Pb1 Te1", "pretty": "PbTe", "T_op": 700.0})
    for d1 in ["Na", "Eu", "Sr", "Mg", "Mn", "Bi", "Sb", "Ag", "In", "Tl"]:
        for x1 in [0.01, 0.02, 0.04, 0.06]:
            pb_rem = round(1.0 - x1, 4)
            candidates.append({
                "host_family": "PbTe (IV-VI)", "is_pristine": 0, "dopant_recipe": f"{int(x1*100)}% {d1}",
                "p_comp": f"Pb{pb_rem} {d1}{x1} Te1", "pretty": f"Pb{pb_rem}{d1}{x1}Te", "T_op": 700.0,
            })
    for d1, x1 in [("Na", 0.02), ("Na", 0.03)]:
        for d2, x2 in [("Sr", 0.04), ("Eu", 0.03), ("Mg", 0.03), ("Mn", 0.03), ("Ag", 0.02)]:
            pb_rem = round(1.0 - x1 - x2, 4)
            for se_z in [0.0, 0.15]:
                te_rem = round(1.0 - se_z, 4)
                se_str = f" Se{se_z}" if se_z > 0 else ""
                se_p = f"Se{se_z}" if se_z > 0 else ""
                rec_str = f"{int(x1*100)}% {d1} + {int(x2*100)}% {d2}" + (f" + {int(se_z*100)}% Se" if se_z > 0 else "")
                candidates.append({
                    "host_family": "PbTe (IV-VI)", "is_pristine": 0, "dopant_recipe": rec_str,
                    "p_comp": f"Pb{pb_rem} {d1}{x1} {d2}{x2} Te{te_rem}{se_str}",
                    "pretty": f"Pb{pb_rem}{d1}{x1}{d2}{x2}Te{te_rem}{se_p}", "T_op": 700.0,
                })

    candidates.append({"host_family": "Mg3Sb2 (Zintl)", "is_pristine": 1, "dopant_recipe": "Pristine Mg3Sb2", "p_comp": "Mg3 Sb2", "pretty": "Mg3Sb2", "T_op": 773.0})
    for bi_y in [0.0, 0.40, 0.60, 0.80]:
        for mg_d, x1 in [("Yb", 0.02), ("Yb", 0.04), ("Ca", 0.04), ("Zn", 0.04), ("Mn", 0.03), ("Na", 0.02)]:
            for ch_d, z1 in [("Te", 0.02), ("Se", 0.02), ("Te", 0.0)]:
                mg_amt = round(3.20 - x1, 4)
                sb_amt = round(2.0 - bi_y - z1, 4)
                bi_str = f" Bi{bi_y}" if bi_y > 0 else ""
                ch_str = f" {ch_d}{z1}" if z1 > 0 else ""
                bi_p = f"Bi{bi_y}" if bi_y > 0 else ""
                ch_p = f"{ch_d}{z1}" if z1 > 0 else ""
                rec_str = f"{mg_d}({x1})" + (f" + Bi({bi_y})" if bi_y > 0 else "") + (f" + {ch_d}({z1})" if z1 > 0 else "")
                candidates.append({
                    "host_family": "Mg3Sb2 (Zintl)", "is_pristine": 0, "dopant_recipe": rec_str,
                    "p_comp": f"Mg{mg_amt} {mg_d}{x1} Sb{sb_amt}{bi_str}{ch_str}",
                    "pretty": f"Mg{mg_amt}{mg_d}{x1}Sb{sb_amt}{bi_p}{ch_p}", "T_op": 773.0,
                })

    candidates.append({"host_family": "ZrNiSn (Half-Heusler)", "is_pristine": 1, "dopant_recipe": "Pristine ZrNiSn", "p_comp": "Zr1 Ni1 Sn1", "pretty": "ZrNiSn", "T_op": 800.0})
    for hf_x in [0.0, 0.25, 0.50]:
        for ti_y in [0.0, 0.15, 0.30]:
            for sb_z in [0.01, 0.02, 0.04]:
                if hf_x == 0 and ti_y == 0:
                    continue
                zr_rem = round(1.0 - hf_x - ti_y, 4)
                sn_rem = round(1.0 - sb_z, 4)
                hf_s = f" Hf{hf_x}" if hf_x > 0 else ""
                ti_s = f" Ti{ti_y}" if ti_y > 0 else ""
                hf_p = f"Hf{hf_x}" if hf_x > 0 else ""
                ti_p = f"Ti{ti_y}" if ti_y > 0 else ""
                rec_str = (f"Hf({hf_x}) " if hf_x > 0 else "") + (f"Ti({ti_y}) " if ti_y > 0 else "") + f"+ Sb({sb_z})"
                candidates.append({
                    "host_family": "ZrNiSn (Half-Heusler)", "is_pristine": 0, "dopant_recipe": rec_str.strip(),
                    "p_comp": f"Zr{zr_rem}{hf_s}{ti_s} Ni1 Sn{sn_rem} Sb{sb_z}",
                    "pretty": f"Zr{zr_rem}{hf_p}{ti_p}NiSn{sn_rem}Sb{sb_z}", "T_op": 800.0,
                })

    candidates.append({"host_family": "Bi2Te3 (Tetradymite)", "is_pristine": 1, "dopant_recipe": "Pristine Bi2Te3", "p_comp": "Bi2 Te3", "pretty": "Bi2Te3", "T_op": 400.0})
    for sb_x in [0.0, 0.5, 1.5]:
        for d1, y1 in [("Cu", 0.02), ("Ag", 0.02), ("In", 0.02), ("Pb", 0.02), ("Ce", 0.02), ("I", 0.0)]:
            for se_z in [0.0, 0.3, 0.6]:
                if sb_x == 0 and y1 == 0 and se_z == 0:
                    continue
                bi_rem = round(2.0 - sb_x - y1, 4)
                te_rem = round(3.0 - se_z, 4)
                sb_s = f" Sb{sb_x}" if sb_x > 0 else ""
                d1_s = f" {d1}{y1}" if y1 > 0 else ""
                se_s = f" Se{se_z}" if se_z > 0 else ""
                sb_p = f"Sb{sb_x}" if sb_x > 0 else ""
                d1_p = f"{d1}{y1}" if y1 > 0 else ""
                se_p = f"Se{se_z}" if se_z > 0 else ""
                rec_str = (f"Sb({sb_x}) " if sb_x > 0 else "") + (f"{d1}({y1}) " if y1 > 0 else "") + (f"Se({se_z})" if se_z > 0 else "")
                candidates.append({
                    "host_family": "Bi2Te3 (Tetradymite)", "is_pristine": 0, "dopant_recipe": rec_str.strip(),
                    "p_comp": f"Bi{bi_rem}{sb_s}{d1_s} Te{te_rem}{se_s}",
                    "pretty": f"Bi{bi_rem}{sb_p}{d1_p}Te{te_rem}{se_p}", "T_op": 400.0,
                })

    candidates.append({"host_family": "Cu2Se (Superionic)", "is_pristine": 1, "dopant_recipe": "Pristine Cu2Se", "p_comp": "Cu2 Se1", "pretty": "Cu2Se", "T_op": 800.0})
    for d1, x1 in [("Ag", 0.04), ("Ag", 0.06), ("In", 0.02), ("Bi", 0.02), ("Pb", 0.02), ("Sn", 0.02)]:
        for s_z in [0.0, 0.05, 0.10]:
            cu_rem = round(1.98 - x1, 4)
            se_rem = round(1.0 - s_z, 4)
            s_str = f" S{s_z}" if s_z > 0 else ""
            s_p = f"S{s_z}" if s_z > 0 else ""
            rec_str = f"{d1}({x1})" + (f" + S({s_z})" if s_z > 0 else "")
            candidates.append({
                "host_family": "Cu2Se (Superionic)", "is_pristine": 0, "dopant_recipe": rec_str,
                "p_comp": f"Cu{cu_rem} {d1}{x1} Se{se_rem}{s_str}",
                "pretty": f"Cu{cu_rem}{d1}{x1}Se{se_rem}{s_p}", "T_op": 800.0,
            })

    return candidates


def main():
    np.random.seed(42)
    df = pd.read_csv(ROOT / "data" / "sysTEm_featurized.csv", low_memory=False)
    df_ktot = df[df["k_total_raw"].notna() & (df["k_total_raw"] > 0)].copy().reset_index(drop=True)
    df_ktot["log10_k_tot"] = np.log10(df_ktot["k_total_raw"])

    all_feats, _ = get_feature_columns(df_ktot)
    X_all = df_ktot[all_feats].fillna(0).values
    y_all = df_ktot["log10_k_tot"].values
    folds_b = df_ktot["fold_tier_B_comp"].values

    # 1. Pairwise differential doping model across intralaboratory pairs
    df_pairs = extract_intralab_doping_pairs(df_ktot)
    X_host_p = X_all[df_pairs["h_idx"].values]
    X_doped_p = X_all[df_pairs["d_idx"].values]
    X_pair = np.column_stack([X_host_p, X_doped_p, X_doped_p - X_host_p, np.log10(df_pairs["k_host_exp"].values)])

    y_delta_logk = df_pairs["delta_logk_exp"].values
    folds_p = df_pairs["fold_tier_B_comp"].values
    oof_delta_logk = np.zeros(len(df_pairs))

    for fold in range(5):
        tr = np.where(folds_p != fold)[0]
        va = np.where(folds_p == fold)[0]
        m_et = ExtraTreesRegressor(n_estimators=300, max_features=0.6, min_samples_leaf=2, random_state=42 + fold, n_jobs=-1)
        m_lgb = LGBMRegressor(n_estimators=400, learning_rate=0.04, num_leaves=31, random_state=42 + fold, n_jobs=-1, verbose=-1)
        m_et.fit(X_pair[tr], y_delta_logk[tr])
        m_lgb.fit(X_pair[tr], y_delta_logk[tr])
        oof_delta_logk[va] = 0.55 * m_et.predict(X_pair[va]) + 0.45 * m_lgb.predict(X_pair[va])

    df_pairs["delta_logk_pred"] = oof_delta_logk
    df_pairs["k_doped_pred"] = df_pairs["k_host_exp"] * (10.0 ** oof_delta_logk)
    df_pairs["delta_k_pred"] = df_pairs["k_doped_pred"] - df_pairs["k_host_exp"]
    df_pairs["pct_change_pred"] = (df_pairs["k_doped_pred"] - df_pairs["k_host_exp"]) / df_pairs["k_host_exp"] * 100.0

    pair_r2_delta = float(r2_score(df_pairs["delta_k_exp"], df_pairs["delta_k_pred"]))
    pair_r2_log = float(r2_score(df_pairs["delta_logk_exp"], df_pairs["delta_logk_pred"]))
    pair_corr = float(pearsonr(df_pairs["delta_k_exp"], df_pairs["delta_k_pred"])[0])
    sig_pairs = df_pairs[df_pairs["delta_k_exp"].abs() > 0.10]
    dir_acc = float(np.mean(np.sign(sig_pairs["delta_k_exp"]) == np.sign(sig_pairs["delta_k_pred"])) * 100.0)

    print(
        f"Intralaboratory doping pairs (N={len(df_pairs)}, {df_pairs['Source_Paper'].nunique()} papers): "
        f"Delta k R2={pair_r2_delta:.4f}, log-ratio R2={pair_r2_log:.4f}, r={pair_corr:.4f}, "
        f"sign accuracy={dir_acc:.2f}%"
    )
    df_pairs.to_csv(ROOT / "data" / "doping_pairs_oof.csv", index=False)

    # 2. Multi-seed ensembles + CQR bounds for screening 287 doped host recipes
    _, _, cqr_pad_80 = calibrate_cqr_intervals(X_all, y_all, folds_b, seed=42)

    df_pf = df_ktot[df_ktot["PF_uW_cmK2"].notna() & (df_ktot["PF_uW_cmK2"] > 0)].copy()
    X_pf = df_pf[all_feats].fillna(0).values
    y_pf = np.log10(df_pf["PF_uW_cmK2"].values)

    models_ktot, models_pf = [], []
    for s in [42, 101, 202, 303, 404]:
        mk = LGBMRegressor(n_estimators=500, learning_rate=0.04, num_leaves=40, colsample_bytree=0.75, subsample=0.85, random_state=s, n_jobs=-1, verbose=-1)
        mk.fit(X_all, y_all)
        models_ktot.append(mk)

        mp = LGBMRegressor(n_estimators=450, learning_rate=0.045, num_leaves=35, colsample_bytree=0.80, subsample=0.85, random_state=s + 10, n_jobs=-1, verbose=-1)
        mp.fit(X_pf, y_pf)
        models_pf.append(mp)

    q10_prod = LGBMRegressor(objective="quantile", alpha=0.10, n_estimators=500, learning_rate=0.04, num_leaves=25, random_state=42, n_jobs=-1, verbose=-1)
    q90_prod = LGBMRegressor(objective="quantile", alpha=0.90, n_estimators=500, learning_rate=0.04, num_leaves=25, random_state=42, n_jobs=-1, verbose=-1)
    q10_prod.fit(X_all, y_all)
    q90_prod.fit(X_all, y_all)

    df_atlas = pd.DataFrame(build_host_dopant_candidates())
    X_op, X_300, klemens_vals, theta_vals = [], [], [], []
    for _, row in df_atlas.iterrows():
        f_op = featurize_sample(row["p_comp"], row["pretty"], "Stoichiometric Formula", row["T_op"])
        f_300 = featurize_sample(row["p_comp"], row["pretty"], "Stoichiometric Formula", 300.0)
        X_op.append([f_op.get(c, 0.0) for c in all_feats])
        X_300.append([f_300.get(c, 0.0) for c in all_feats])
        klemens_vals.append(f_op["F2_klemens_gamma_total"])
        theta_vals.append(f_op["F2_theta_D_proxy"])

    X_op = np.array(X_op, dtype=np.float32)
    X_300 = np.array(X_300, dtype=np.float32)

    df_atlas["k_tot_300K"] = 10.0 ** np.mean([m.predict(X_300) for m in models_ktot], axis=0)
    df_atlas["k_tot_Top"] = 10.0 ** np.mean([m.predict(X_op) for m in models_ktot], axis=0)
    df_atlas["k_tot_min_bound"] = 10.0 ** (q10_prod.predict(X_op) - cqr_pad_80)
    df_atlas["k_tot_max_bound"] = 10.0 ** (q90_prod.predict(X_op) + cqr_pad_80)
    df_atlas["PF_Top_uW_cmK2"] = 10.0 ** np.mean([m.predict(X_op) for m in models_pf], axis=0)
    df_atlas["zT_Top"] = (df_atlas["PF_Top_uW_cmK2"] * 1e-4 * df_atlas["T_op"]) / df_atlas["k_tot_Top"]
    df_atlas["klemens_gamma"] = klemens_vals
    df_atlas["theta_D_K"] = theta_vals
    df_atlas["host_k_tot_Top"] = df_atlas["host_family"].map(HOST_BASELINES_TOP_W_MK)
    df_atlas["k_tot_suppression_pct"] = (df_atlas["k_tot_Top"] - df_atlas["host_k_tot_Top"]) / df_atlas["host_k_tot_Top"] * 100.0

    out_atlas = ROOT / "data" / "dopant_screening_atlas.csv"
    df_atlas.to_csv(out_atlas, index=False)
    print(f"Saved {len(df_atlas)} screened host-dopant candidates to {out_atlas}")


if __name__ == "__main__":
    main()
