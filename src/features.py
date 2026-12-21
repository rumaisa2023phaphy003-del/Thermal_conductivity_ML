"""Build compositional, host-dopant/Klemens/Lindemann, composite, and temperature descriptors."""

import re
from pathlib import Path
import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

ROOT = Path(__file__).resolve().parent.parent

ELEM_TABLE = {}
LONE_PAIR_ELEMS = {"Pb", "Bi", "Sn", "Sb", "Te", "Tl", "In", "As", "Ge", "Se"}
CHALCOGEN_ELEMS = {"Te", "Se", "S"}
PNICTIDE_ELEMS = {"Sb", "Bi", "As", "P"}

ELEM_K_FALLBACK = {
    "H": 0.18, "Li": 85, "Be": 200, "B": 27, "C": 140, "N": 0.026, "O": 0.027, "F": 0.028,
    "Na": 142, "Mg": 156, "Al": 237, "Si": 149, "P": 0.236, "S": 0.205, "Cl": 0.009,
    "K": 102, "Ca": 201, "Sc": 15.8, "Ti": 21.9, "V": 30.7, "Cr": 93.9, "Mn": 7.81,
    "Fe": 80.4, "Co": 100, "Ni": 90.9, "Cu": 401, "Zn": 116, "Ga": 40.6, "Ge": 60.2,
    "As": 50.2, "Se": 0.52, "Br": 0.12, "Rb": 58.2, "Sr": 35.4, "Y": 17.2, "Zr": 22.6,
    "Nb": 53.7, "Mo": 138, "Ru": 117, "Rh": 150, "Pd": 71.8, "Ag": 429, "Cd": 96.6,
    "In": 81.8, "Sn": 66.8, "Sb": 24.4, "Te": 3.0, "I": 0.45, "Cs": 35.9, "Ba": 18.4,
    "La": 13.4, "Ce": 11.3, "Pr": 12.5, "Nd": 16.5, "Sm": 13.3, "Eu": 13.9, "Gd": 10.5,
    "Tb": 11.1, "Dy": 10.7, "Ho": 16.2, "Er": 14.5, "Tm": 16.9, "Yb": 38.5, "Lu": 16.4,
    "Hf": 23.0, "Ta": 57.5, "W": 173, "Re": 48.0, "Os": 87.6, "Ir": 147, "Pt": 71.6,
    "Au": 318, "Hg": 8.3, "Tl": 46.1, "Pb": 35.3, "Bi": 7.97,
}

PROP_KEYS = [
    "Z", "M", "row", "group", "r", "chi", "mend",
    "Tm", "k_elem", "ie", "Vm", "s_elec", "p_elec", "d_elec",
]

TEMP_FEATURES = [
    "F1_T_K",
    "F1_inv_T_1000",
    "F1_ln_T",
    "F1_T_norm_300",
    "F2_T_over_theta_D",
    "F2_log10_slack_k_proxy",
    "F2_klemens_T_scattering",
]


def get_elem_props(sym: str) -> dict[str, float]:
    """Return cached elemental properties for symbol `sym`."""
    if sym in ELEM_TABLE:
        return ELEM_TABLE[sym]
    el = Element(sym)
    es = el.electronic_structure
    outer_s = [int(m.group(2)) for m in re.finditer(r"(\d)s(\d+)", es)]
    outer_p = [int(m.group(2)) for m in re.finditer(r"(\d)p(\d+)", es)]
    outer_d = [int(m.group(2)) for m in re.finditer(r"(\d)d(\d+)", es)]
    n_val = (outer_s[-1] if outer_s else 0) + (outer_p[-1] if outer_p else 0)

    props = {
        "Z": float(el.Z),
        "M": float(el.atomic_mass),
        "row": float(el.row),
        "group": float(el.group),
        "r": float(el.atomic_radius_calculated or el.atomic_radius or 1.4),
        "chi": float(el.X) if el.X and not np.isnan(el.X) else 1.8,
        "mend": float(el.mendeleev_no) if el.mendeleev_no and not np.isnan(el.mendeleev_no) else 50.0,
        "Tm": float(el.melting_point) if el.melting_point and not np.isnan(el.melting_point) else 800.0,
        "k_elem": float(ELEM_K_FALLBACK.get(sym, 25.0)),
        "ie": float(el.ionization_energy) if el.ionization_energy and not np.isnan(el.ionization_energy) else 7.5,
        "Vm": float(el.molar_volume) if el.molar_volume and not np.isnan(el.molar_volume) else 15.0,
        "s_elec": float(outer_s[-1] if outer_s else 0),
        "p_elec": float(outer_p[-1] if outer_p else 0),
        "d_elec": float(outer_d[-1] if outer_d else 0),
        "n_val": float(n_val),
    }
    ELEM_TABLE[sym] = props
    return props


def parse_simple_formula(f_str: str) -> dict[str, float]:
    """Parse a phase formula snippet into normalized elemental fractions."""
    try:
        cleaned = re.sub(r"^\s*[\d\.]+\s*(wt%|mol%|vol%|at%|wt\.%|mol\.%)?\s*", "", f_str).strip()
        if cleaned.startswith("(") and cleaned.endswith(")"):
            cleaned = cleaned[1:-1]
        d = Composition(cleaned).get_el_amt_dict()
        tot = sum(d.values())
        if tot > 0:
            return {k: v / tot for k, v in d.items() if k in ELEM_K_FALLBACK or len(k) <= 2}
    except Exception:
        pass

    d = {}
    for el_sym, amt_str in re.findall(r"([A-Z][a-z]?)([0-9\.]*)", f_str):
        try:
            Element(el_sym)
            d[el_sym] = d.get(el_sym, 0.0) + (float(amt_str) if amt_str else 1.0)
        except Exception:
            continue
    tot = sum(d.values())
    return {k: v / tot for k, v in d.items()} if tot > 0 else {}


def extract_composite_features(pretty_formula: str, formula_type: str, bulk_fracs: dict[str, float]) -> dict[str, float]:
    """Extract multiphase/nanocomposite inclusion and impedance-mismatch descriptors (F3)."""
    is_mixed = 1.0 if (formula_type == "Mixed Formula" or "+" in str(pretty_formula)) else 0.0
    pf = str(pretty_formula)

    if not is_mixed:
        return {
            "F3_is_mixed_composite": 0.0,
            "F3_n_distinct_phases": 1.0,
            "F3_secondary_phase_frac": 0.0,
            "F3_phase_mass_contrast": 0.0,
            "F3_phase_radius_contrast": 0.0,
            "F3_phase_chi_contrast": 0.0,
            "F3_phase_Tm_contrast": 0.0,
            "F3_kapitza_impedance_contrast": 0.0,
            "F3_has_carbon_nanoadditive": 0.0,
            "F3_has_oxide_nanoinclusion": 0.0,
        }

    has_carbon_add = 1.0 if re.search(r"(\+\s*[\d\.]+.*?\bC\b|CNT|graphene|SiC)", pf) else 0.0
    has_oxide_add = 1.0 if ("O" in bulk_fracs and bulk_fracs.get("O", 0) < 0.25) else 0.0

    parts = [p.strip() for p in pf.split("+") if p.strip()]
    n_phases = float(max(len(parts), 2))

    pcts = [float(m.group(1)) for m in re.finditer(r"([\d\.]+)\s*(?:wt|mol|vol|at)?\s*%", pf, re.IGNORECASE)]
    if len(pcts) >= 2:
        sec_frac = min(pcts) / 100.0
    elif len(pcts) == 1:
        sec_frac = min(pcts[0], 100.0 - pcts[0]) / 100.0 if pcts[0] > 1.0 else pcts[0] / 100.0
    else:
        sub_fracs = [float(m.group(1)) for m in re.finditer(r"\)\s*(0\.\d+)", pf)]
        sec_frac = min(sub_fracs) if sub_fracs else 0.02

    p1_dict = parse_simple_formula(parts[0]) if len(parts) >= 1 else bulk_fracs
    p2_dict = parse_simple_formula(parts[-1]) if len(parts) >= 2 else bulk_fracs
    p1_dict = p1_dict or bulk_fracs
    p2_dict = p2_dict or bulk_fracs

    def avg_prop(f_dict: dict[str, float], key: str) -> float:
        return sum(w * get_elem_props(e)[key] for e, w in f_dict.items())

    m1, m2 = avg_prop(p1_dict, "M"), avg_prop(p2_dict, "M")
    r1, r2 = avg_prop(p1_dict, "r"), avg_prop(p2_dict, "r")
    c1, c2 = avg_prop(p1_dict, "chi"), avg_prop(p2_dict, "chi")
    tm1, tm2 = avg_prop(p1_dict, "Tm"), avg_prop(p2_dict, "Tm")
    v1, v2 = avg_prop(p1_dict, "Vm"), avg_prop(p2_dict, "Vm")

    z1 = np.sqrt(max(m1 * tm1, 1.0)) / max(v1, 1.0)
    z2 = np.sqrt(max(m2 * tm2, 1.0)) / max(v2, 1.0)

    return {
        "F3_is_mixed_composite": 1.0,
        "F3_n_distinct_phases": n_phases,
        "F3_secondary_phase_frac": float(sec_frac),
        "F3_phase_mass_contrast": abs(m1 - m2) / max(m1, 1.0),
        "F3_phase_radius_contrast": abs(r1 - r2) / max(r1, 0.5),
        "F3_phase_chi_contrast": abs(c1 - c2),
        "F3_phase_Tm_contrast": abs(tm1 - tm2) / max(tm1, 100.0),
        "F3_kapitza_impedance_contrast": float(abs(z1 - z2) / max(z1 + z2, 1e-6)),
        "F3_has_carbon_nanoadditive": has_carbon_add,
        "F3_has_oxide_nanoinclusion": has_oxide_add,
    }


def extract_composition_features(pymatgen_comp: str, pretty_formula: str, formula_type: str) -> dict[str, float]:
    """Compute temperature-independent compositional descriptors (F1, F2, F3)."""
    el_amt = Composition(pymatgen_comp).get_el_amt_dict()
    total_atoms = sum(el_amt.values())
    fracs = {el: amt / total_atoms for el, amt in el_amt.items()}
    elems = list(fracs.keys())
    weights = np.array([fracs[e] for e in elems], dtype=float)

    feats = {}
    for pk in PROP_KEYS:
        vals = np.array([get_elem_props(e)[pk] for e in elems], dtype=float)
        w_mean = float(np.sum(weights * vals))
        w_std = float(np.sqrt(max(float(np.sum(weights * (vals - w_mean) ** 2)), 0.0)))
        v_min, v_max = float(np.min(vals)), float(np.max(vals))
        feats[f"F1_{pk}_mean"] = w_mean
        feats[f"F1_{pk}_std"] = w_std
        feats[f"F1_{pk}_min"] = v_min
        feats[f"F1_{pk}_max"] = v_max
        feats[f"F1_{pk}_range"] = v_max - v_min

    feats["F1_n_elements"] = float(len(elems))
    feats["F1_norm_L2"] = float(np.sqrt(np.sum(weights ** 2)))
    feats["F1_norm_L3"] = float(np.sum(weights ** 3) ** (1.0 / 3.0))
    feats["F1_norm_L5"] = float(np.sum(weights ** 5) ** (1.0 / 5.0))
    feats["F1_shannon_entropy"] = float(-np.sum(weights * np.log(np.clip(weights, 1e-12, 1.0))))
    feats["F1_max_elem_frac"] = float(np.max(weights))
    feats["F1_min_elem_frac"] = float(np.min(weights))

    max_w = np.max(weights)
    dopant_mask = weights < (0.12 * max_w)
    host_mask = ~dopant_mask
    if not np.any(host_mask):
        host_mask = np.ones_like(weights, dtype=bool)
        dopant_mask = np.zeros_like(weights, dtype=bool)

    x_dop = float(np.sum(weights[dopant_mask]))
    n_dop = float(np.sum(dopant_mask))
    host_w = weights[host_mask] / np.sum(weights[host_mask])

    M_vals = np.array([get_elem_props(e)["M"] for e in elems], dtype=float)
    r_vals = np.array([get_elem_props(e)["r"] for e in elems], dtype=float)
    chi_vals = np.array([get_elem_props(e)["chi"] for e in elems], dtype=float)
    val_vals = np.array([get_elem_props(e)["n_val"] for e in elems], dtype=float)

    M_host = float(np.sum(host_w * M_vals[host_mask]))
    r_host = float(np.sum(host_w * r_vals[host_mask]))
    chi_host = float(np.sum(host_w * chi_vals[host_mask]))
    val_host = float(np.sum(host_w * val_vals[host_mask]))

    if n_dop > 0 and x_dop > 0:
        dop_w = weights[dopant_mask] / x_dop
        M_dop = float(np.sum(dop_w * M_vals[dopant_mask]))
        r_dop = float(np.sum(dop_w * r_vals[dopant_mask]))
        chi_dop = float(np.sum(dop_w * chi_vals[dopant_mask]))
        val_dop = float(np.sum(dop_w * val_vals[dopant_mask]))
        host_dop_mass_contrast = (M_dop - M_host) / max(M_host, 1.0)
        host_dop_radius_contrast = (r_dop - r_host) / max(r_host, 0.5)
        host_dop_chi_contrast = chi_dop - chi_host
        host_dop_val_contrast = val_dop - val_host
    else:
        host_dop_mass_contrast = 0.0
        host_dop_radius_contrast = 0.0
        host_dop_chi_contrast = 0.0
        host_dop_val_contrast = 0.0

    M_bar, r_bar, chi_bar = feats["F1_M_mean"], feats["F1_r_mean"], feats["F1_chi_mean"]
    gamma_M = float(np.sum(weights * ((M_vals - M_bar) / max(M_bar, 1.0)) ** 2))
    gamma_r = float(np.sum(weights * ((r_vals - r_bar) / max(r_bar, 0.5)) ** 2))
    gamma_chi = float(np.sum(weights * ((chi_vals - chi_bar) / max(chi_bar, 0.5)) ** 2))
    gamma_klemens_tot = gamma_M + 35.0 * gamma_r

    lone_pair_frac = float(sum(fracs[e] for e in elems if e in LONE_PAIR_ELEMS))
    chalcogen_frac = float(sum(fracs[e] for e in elems if e in CHALCOGEN_ELEMS))
    oxide_frac = float(fracs.get("O", 0.0))
    pnictide_frac = float(sum(fracs[e] for e in elems if e in PNICTIDE_ELEMS))
    heavy_elem_frac = float(sum(fracs[e] for e in elems if get_elem_props(e)["Z"] >= 50))
    ionic_character = float(1.0 - np.exp(-0.25 * (feats["F1_chi_range"] ** 2)))

    Tm_bar, Vm_bar = feats["F1_Tm_mean"], feats["F1_Vm_mean"]
    theta_D_proxy = float(135.0 * np.sqrt(max(Tm_bar, 50.0) / (max(M_bar, 1.0) * (max(Vm_bar, 1.0) ** (2.0 / 3.0)))))
    sound_vel_proxy = float(np.sqrt(max(Tm_bar, 50.0) / max(M_bar, 1.0)))
    gruneisen_proxy = float(0.8 + 1.2 * lone_pair_frac + 2.5 * np.sqrt(gamma_r) + 0.15 * feats["F1_p_elec_mean"])

    feats["F2_is_doped"] = 1.0 if x_dop > 0 else 0.0
    feats["F2_dopant_total_frac"] = x_dop
    feats["F2_log10_dopant_frac"] = float(np.log10(max(x_dop, 1e-5)))
    feats["F2_n_dopant_species"] = n_dop
    feats["F2_M_host"] = M_host
    feats["F2_r_host"] = r_host
    feats["F2_host_dop_mass_contrast"] = float(host_dop_mass_contrast)
    feats["F2_host_dop_abs_mass_contrast"] = float(abs(host_dop_mass_contrast))
    feats["F2_host_dop_radius_contrast"] = float(host_dop_radius_contrast)
    feats["F2_host_dop_abs_radius_contrast"] = float(abs(host_dop_radius_contrast))
    feats["F2_host_dop_chi_contrast"] = float(host_dop_chi_contrast)
    feats["F2_host_dop_val_contrast"] = float(host_dop_val_contrast)
    feats["F2_klemens_gamma_M"] = gamma_M
    feats["F2_klemens_gamma_r"] = gamma_r
    feats["F2_klemens_gamma_chi"] = gamma_chi
    feats["F2_klemens_gamma_total"] = gamma_klemens_tot
    feats["F2_lone_pair_frac"] = lone_pair_frac
    feats["F2_chalcogen_frac"] = chalcogen_frac
    feats["F2_oxide_frac"] = oxide_frac
    feats["F2_pnictide_frac"] = pnictide_frac
    feats["F2_heavy_Z50_frac"] = heavy_elem_frac
    feats["F2_pauling_ionicity"] = ionic_character
    feats["F2_theta_D_proxy"] = theta_D_proxy
    feats["F2_sound_vel_proxy"] = sound_vel_proxy
    feats["F2_gruneisen_proxy"] = gruneisen_proxy

    feats.update(extract_composite_features(pretty_formula, formula_type, fracs))
    return feats


def add_temperature_features(feats: dict[str, float], temp_k: float) -> dict[str, float]:
    """Append the 7 temperature-coupled descriptors to a composition feature dict."""
    t_val = float(temp_k)
    theta_d = feats["F2_theta_D_proxy"]
    m_bar = feats["F1_M_mean"]
    vm_bar = feats["F1_Vm_mean"]
    gamma_g = feats["F2_gruneisen_proxy"]
    n_el = feats["F1_n_elements"]

    feats["F1_T_K"] = t_val
    feats["F1_inv_T_1000"] = 1000.0 / max(t_val, 10.0)
    feats["F1_ln_T"] = float(np.log(max(t_val, 10.0)))
    feats["F1_T_norm_300"] = t_val / 300.0
    feats["F2_T_over_theta_D"] = t_val / max(theta_d, 10.0)
    slack_k = (
        m_bar * ((theta_d / 100.0) ** 3) * (vm_bar ** (1.0 / 3.0))
        / (max(gamma_g ** 2, 0.1) * (t_val / 300.0) * (n_el ** (2.0 / 3.0)) * 50.0)
    )
    feats["F2_log10_slack_k_proxy"] = float(np.log10(max(slack_k, 1e-4)))
    feats["F2_klemens_T_scattering"] = float(np.log10(1.0 + feats["F2_klemens_gamma_total"] * (t_val / 300.0)))
    return feats


def featurize_sample(pymatgen_comp: str, pretty_formula: str, formula_type: str, temp_k: float) -> dict[str, float]:
    """Compute all 119 compositional and temperature-coupled descriptors for one sample."""
    feats = extract_composition_features(pymatgen_comp, pretty_formula, formula_type)
    return add_temperature_features(feats, temp_k)


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (all_119_features, 112_composition_only_features) from a featurized dataframe."""
    f1 = [c for c in df.columns if c.startswith("F1_")]
    f2 = [c for c in df.columns if c.startswith("F2_")]
    f3 = [c for c in df.columns if c.startswith("F3_")]
    all_feats = f1 + f2 + f3
    comp_only = [c for c in all_feats if c not in TEMP_FEATURES]
    return all_feats, comp_only


def run_featurization() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "sysTEm_harmonized.csv")
    unique_keys = df[["Pymatgen Composition", "Pretty Formula", "Type of Formula"]].drop_duplicates()
    comp_cache = {
        (r["Pymatgen Composition"], r["Pretty Formula"], r["Type of Formula"]): extract_composition_features(
            r["Pymatgen Composition"], r["Pretty Formula"], r["Type of Formula"]
        )
        for _, r in unique_keys.iterrows()
    }

    records = [
        add_temperature_features(dict(comp_cache[(c, pf, ft)]), t_val)
        for c, pf, ft, t_val in zip(df["Pymatgen Composition"], df["Pretty Formula"], df["Type of Formula"], df["T_K"])
    ]
    feat_df = pd.DataFrame(records, index=df.index)
    full_df = pd.concat([df, feat_df], axis=1)

    out_path = ROOT / "data" / "sysTEm_featurized.csv"
    full_df.to_csv(out_path, index=False)

    all_feats, comp_only = get_feature_columns(full_df)
    print(
        f"Saved featurized dataset ({len(full_df)} rows, {len(all_feats)} features: "
        f"{len(comp_only)} composition-only + {len(all_feats) - len(comp_only)} temperature-coupled) to {out_path}"
    )
    return full_df


if __name__ == "__main__":
    run_featurization()
