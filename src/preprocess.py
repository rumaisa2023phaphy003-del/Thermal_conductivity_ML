"""Preprocess raw thermoelectric measurements, harmonize k_L/k_e, and build CV splits."""

import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(__file__).resolve().parent.parent


def kim_lorenz_number(seebeck_uv_k: np.ndarray | pd.Series) -> np.ndarray:
    """Seebeck-dependent SPB Lorenz number in units of 1e-8 W Ohm K^-2 (Kim et al., 2015)."""
    s_abs = np.abs(np.asarray(seebeck_uv_k, dtype=float))
    return 1.5 + np.exp(-s_abs / 116.0)


def classify_chemical_family(comp_str: str) -> str:
    """Assign a composition to one of five broad thermoelectric chemical families."""
    elems = set(re.findall(r"[A-Z][a-z]?", str(comp_str)))
    if "O" in elems:
        return "0_Oxides_Oxychalcogenides"
    if "Te" in elems:
        return "1_Tellurides"
    if "Se" in elems:
        return "2_Selenides"
    if "S" in elems:
        return "3_Sulfides"
    return "4_Pnictides_Silicides_Intermetallics"


def compute_noise_floor(df: pd.DataFrame) -> dict[str, float]:
    """Estimate cross-laboratory aleatoric variance across duplicate (composition, T) pairs."""
    valid_k = df[df["k_total_raw"].notna() & (df["k_total_raw"] > 0)].copy()
    valid_k["log10_k_total"] = np.log10(valid_k["k_total_raw"])
    valid_k["T_bin"] = (valid_k["T_K"] / 10.0).round() * 10.0

    paper_means = (
        valid_k.groupby(["reduced_compositions", "T_bin", "Source Paper"], as_index=False)
        .agg(k_total=("k_total_raw", "mean"), log10_k_total=("log10_k_total", "mean"))
    )
    pair_counts = paper_means.groupby(["reduced_compositions", "T_bin"])["Source Paper"].transform("count")
    multi_paper = paper_means[pair_counts >= 2].copy()

    multi_paper["pair_mean_logk"] = multi_paper.groupby(["reduced_compositions", "T_bin"])["log10_k_total"].transform("mean")
    n_obs = len(multi_paper)
    n_groups = multi_paper.groupby(["reduced_compositions", "T_bin"]).ngroups
    dof = n_obs - n_groups

    ss_within = np.sum((multi_paper["log10_k_total"] - multi_paper["pair_mean_logk"]) ** 2)
    var_lab = float(ss_within / dof)
    var_tot = float(np.var(valid_k["log10_k_total"], ddof=1))

    pair_stats = (
        multi_paper.groupby(["reduced_compositions", "T_bin"])["k_total"]
        .agg(["min", "max", "mean"])
    )
    rel_spread = ((pair_stats["max"] - pair_stats["min"]) / pair_stats["mean"]).median() * 100.0

    return {
        "n_duplicate_pairs": int(n_groups),
        "n_duplicate_rows": int(n_obs),
        "n_unique_compositions": int(multi_paper["reduced_compositions"].nunique()),
        "sigma_lab_dex": float(np.sqrt(var_lab)),
        "median_spread_pct": float(rel_spread),
        "r2_ceiling_logk": float(1.0 - var_lab / var_tot),
    }


def assign_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Attach deterministic 5-fold CV and out-of-distribution split indices."""
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    df["fold_tier_A_random"] = -1
    for fold, (_, test_idx) in enumerate(kf.split(df)):
        df.loc[test_idx, "fold_tier_A_random"] = fold

    rng = np.random.RandomState(seed)
    unique_comps = df["reduced_compositions"].unique()
    comp_perm = {c: i for i, c in enumerate(rng.permutation(unique_comps))}
    comp_groups = df["reduced_compositions"].map(comp_perm).values
    df["fold_tier_B_comp"] = -1
    for fold, (_, test_idx) in enumerate(GroupKFold(n_splits=5).split(df, groups=comp_groups)):
        df.loc[test_idx, "fold_tier_B_comp"] = fold

    unique_papers = df["Source Paper"].unique()
    paper_perm = {p: i for i, p in enumerate(rng.permutation(unique_papers))}
    paper_groups = df["Source Paper"].map(paper_perm).values
    df["fold_tier_C_paper"] = -1
    for fold, (_, test_idx) in enumerate(GroupKFold(n_splits=5).split(df, groups=paper_groups)):
        df.loc[test_idx, "fold_tier_C_paper"] = fold

    df["chem_family"] = df["Pymatgen Composition"].apply(classify_chemical_family)
    family_to_fold = {
        "0_Oxides_Oxychalcogenides": 0,
        "1_Tellurides": 1,
        "2_Selenides": 2,
        "3_Sulfides": 3,
        "4_Pnictides_Silicides_Intermetallics": 4,
    }
    df["fold_tier_D_family"] = df["chem_family"].map(family_to_fold)
    df["is_temporal_test_2023_2024"] = df["Year"] >= 2023
    return df


def run_preprocessing(input_path: str | Path | None = None) -> pd.DataFrame:
    if input_path is None:
        input_path = ROOT / "data" / "sysTEm_raw.csv"
    df = pd.read_csv(input_path)
    cols = df.columns.tolist()

    df["T_K"] = df[cols[8]].astype(float)
    df["sigma_S_cm"] = df[cols[9]].astype(float)
    df["S_uV_K"] = df[cols[10]].astype(float)
    df["PF_uW_cmK2"] = df[cols[11]].astype(float)
    df["zT_val"] = df[cols[12]].astype(float)
    df["k_total_raw"] = df[cols[13]].astype(float)
    df["k_L_raw"] = df[cols[14]].astype(float)
    df["k_e_raw"] = df[cols[15]].astype(float)

    has_raw_decomp = df["k_L_raw"].notna() & df["k_e_raw"].notna() & (df["sigma_S_cm"] > 0)
    df["L_implied_1e8"] = np.nan
    df.loc[has_raw_decomp, "L_implied_1e8"] = (
        df.loc[has_raw_decomp, "k_e_raw"]
        / (df.loc[has_raw_decomp, "sigma_S_cm"] * 100.0 * df.loc[has_raw_decomp, "T_K"])
        * 1e8
    )

    df["L_kim_1e8"] = np.where(df["S_uV_K"].notna(), kim_lorenz_number(df["S_uV_K"]), np.nan)
    has_transport = (
        df["k_total_raw"].notna()
        & df["sigma_S_cm"].notna()
        & (df["sigma_S_cm"] > 0)
        & df["S_uV_K"].notna()
        & df["T_K"].notna()
    )

    df["ke_L0_unbounded"] = np.where(has_transport, 2.44e-8 * df["sigma_S_cm"] * 100.0 * df["T_K"], np.nan)
    df["kL_L0_unbounded"] = df["k_total_raw"] - df["ke_L0_unbounded"]
    df["ke_kim_unbounded"] = np.where(
        has_transport, df["L_kim_1e8"] * 1e-8 * df["sigma_S_cm"] * 100.0 * df["T_K"], np.nan
    )
    df["kL_kim_unbounded"] = df["k_total_raw"] - df["ke_kim_unbounded"]

    # Soft saturation keeps k_e < k_total when L_kim * sigma * T approaches total thermal conductivity.
    ratio_e = df["ke_kim_unbounded"] / df["k_total_raw"]
    threshold, max_frac = 0.85, 0.95
    scale = max_frac - threshold
    eff_ratio_e = np.where(ratio_e <= threshold, ratio_e, threshold + scale * np.tanh((ratio_e - threshold) / scale))

    df["k_e_harm"] = np.where(has_transport, eff_ratio_e * df["k_total_raw"], np.nan)
    df["k_L_harm"] = np.where(has_transport, df["k_total_raw"] - df["k_e_harm"], np.nan)
    df["L_harm_1e8"] = np.where(
        has_transport, df["k_e_harm"] / (df["sigma_S_cm"] * 100.0 * df["T_K"]) * 1e8, np.nan
    )
    df["is_lorenz_clamped"] = has_transport & (ratio_e > threshold)

    curve_slopes = {}
    for (paper, comp), g in df[df["k_total_raw"].notna()].groupby(["Source Paper", "Pymatgen Composition"]):
        if len(g) >= 4 and g["T_K"].nunique() >= 4 and (g["k_total_raw"] > 0).all():
            curve_slopes[(paper, comp)] = float(np.polyfit(np.log(g["T_K"].values), np.log(g["k_total_raw"].values), 1)[0])
    df["curve_dlnk_dlnT"] = [
        curve_slopes.get((p, c), np.nan) for p, c in zip(df["Source Paper"], df["Pymatgen Composition"])
    ]

    df = assign_splits(df, seed=42)
    nf = compute_noise_floor(df)

    out_path = ROOT / "data" / "sysTEm_harmonized.csv"
    df.to_csv(out_path, index=False)

    print(f"Saved harmonized dataset ({len(df)} rows, {int(has_transport.sum())} complete transport rows) to {out_path}")
    print(
        f"Cross-lab noise floor ({nf['n_duplicate_pairs']} pairs, {nf['n_duplicate_rows']} rows, "
        f"{nf['n_unique_compositions']} compositions): sigma_lab = {nf['sigma_lab_dex']:.4f} dex, "
        f"median spread = {nf['median_spread_pct']:.1f}%, R2_max = {nf['r2_ceiling_logk']:.4f}"
    )
    return df


if __name__ == "__main__":
    run_preprocessing(sys.argv[1] if len(sys.argv) > 1 else None)
