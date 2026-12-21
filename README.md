# Thermal Conductivity ML

Machine learning preprocessing, feature generation, training, SHAP feature-importance, and virtual screening code accompanying the manuscript:

> **Data-Driven Modeling of Temperature-Dependent Thermal Conductivity, Bipolar Conduction, and Doping Effects in Thermoelectric Materials**  
> Rumaisa Jan, Nowsheena Ayoub, Sukanya Ghosh, and Seemin Rubab

## Repository Structure

```text
Thermal_conductivity_ML/
├── README.md
├── requirements.txt
├── data/
│   ├── sysTEm_raw.csv                       # Raw thermoelectric transport compilation (8,650 rows)
│   ├── sysTEm_harmonized.csv                # Lorenz-harmonized transport data with 5-fold CV splits
│   ├── sysTEm_featurized.csv                # Full ML dataset with 119 compositional and thermal features
│   ├── highT_trajectories_oof.csv           # Out-of-sample high-T (>350 K) k_total predictions (5,266 points)
│   ├── cqr_family_summary.csv               # Conformal quantile bounds across chemical families
│   ├── extrapolation_metrics.csv            # Cross-validation summary for high-T extrapolation modes
│   ├── thermal_regimes_curves.csv           # Curve-level transport regimes and OOF predictions (1,106 curves)
│   ├── bipolar_curves_Tmin_oof.csv          # Bipolar upturn curves and OOF T_min predictions (336 curves)
│   ├── regime_metrics.csv                   # Cross-validation summary for regime, slope, and T_min models
│   ├── doping_pairs_oof.csv                 # Intralaboratory parent-to-doped pairs and OOF predictions (4,081 pairs)
│   ├── dopant_screening_atlas.csv           # Screened doped compositions across six host matrices (287 candidates)
│   ├── shap_feature_importance.csv          # Mean |SHAP| feature rankings for log10(k_total) and log10(k_L)
│   └── virtual_screening_candidates.csv     # Multi-family virtual candidate screening results (415 candidates)
└── src/
    ├── preprocess.py                        # Lorenz harmonization, cross-lab noise floor, and CV/OOD splits
    ├── features.py                          # 119 elemental, host-dopant, Klemens/Lindemann, and composite features
    ├── train_extrapolation.py               # High-T k_total(T) trajectory extrapolation (Modes 1-4) and CQR bounds
    ├── train_regimes.py                     # Thermal regime classification, slope regression, and T_min prediction
    ├── train_doping.py                      # Intralaboratory doping perturbation model and host dopant screening
    ├── shap_analysis.py                     # TreeSHAP feature importance analysis
    └── virtual_screening.py                 # Candidate library generation and conformal screening inference
```

## Installation

Tested with Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run scripts from the repository root in the following order (pre-generated CSV outputs are already stored in `data/`):

```bash
# 1. Preprocessing and feature extraction
python src/preprocess.py
python src/features.py

# 2. Cross-validated model training and evaluation
python src/train_extrapolation.py
python src/train_regimes.py
python src/train_doping.py

# 3. TreeSHAP feature importance and virtual screening
python src/shap_analysis.py
python src/virtual_screening.py
```

## Data Sources

The raw dataset in `data/sysTEm_raw.csv` is compiled from the `sysTEm` thermoelectric literature database and upstream sources:
- Gaultois, M. W. et al., *Chem. Mater.* **25**, 2911–2920 (2013).
- Katsura, Y. et al., *Sci. Technol. Adv. Mater.* **20**, 511–520 (2019).
- Na, G. S. et al., *npj Comput. Mater.* **8**, 1–9 (2022).
