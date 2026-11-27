# Reproducibility package

Code, data and derived results for

> **Disentangling Paper Baselines from Dopant Effects in Metal-Oxide Band Gaps: A Machine-Learning Audit and Co:SnO₂ DFT Case Study**

Running one command regenerates every number, table input and figure of the paper from the dataset and the DFT total energies.

```
pip install -r requirements.txt
python run_all.py            # about 35–40 min on one CPU core
```

## Layout

```
doped-metal-oxide-bandgap-ml-dft/
├── run_all.py                     single entry point (runs the seven steps below, in order)
├── requirements.txt               tested package versions
├── LICENSE                         MIT
├── Supplementary_Information.pdf                         
├── data/
│   ├── Doped_Metal_Oxide_Bandgap_Dataset.xlsx   the dataset (sheets described below)
│   ├── feature_list.json          the 45 model features, in the order used by the scripts
│   └── dft/
│       ├── dft_total_energies.csv        final total energies of all cells (PBE, PBE+U)
│       ├── dft_reference_energies.csv    O2, β-Sn, Co references
│       ├── pdos_*.csv                    projected densities of states (final SCF, PBE)
│       └── quantum_espresso/             input and output files of the final calculations
├── src/
│   ├── paths.py                   all input/output locations
│   ├── ml_validation.py           random vs paper-grouped CV, bootstrap, out-of-fold SHAP
│   ├── ml_nested_baselines.py     nested-CV ridge, regularised trees, hierarchical baseline
│   ├── ml_within_paper.py         within-paper target
│   ├── stats_analysis.py          variance partition, pairs, sign statistics, mixed models
│   ├── shap_summary.py            SHAP group shares
│   ├── robustness_checks.py       paper-weighted shares, leave-one-paper-out, matched controls, mixed-phase exclusion (Table S5)
│   ├── error_metrics.py           MAE and RMSE of all models (Table S8)
│   ├── dft_energetics.py          Co in SnO2: relative energies, crossovers, association energy
│   └── make_figures.py            Figures 1–7
└── outputs/                       created by run_all.py
    ├── results/                   JSON summaries (arrays/ holds out-of-fold predictions and SHAP values)
    ├── tables/                    CSV tables (e.g. Table6_relative_energies_in_air.csv)
    ├── figures/                   Figure_1 … Figure_7 (PNG 600 dpi and PDF)
    └── run_log.txt
```

## Which script produces what

| Paper element | Script | Output |
|---|---|---|
| Table 1, 2; Fig. 1, 2; Tables S1, S5, S6 | `stats_analysis.py`, `robustness_checks.py` | `results/stats_results.json`, `stats2_results.json` |
| Table 3; Fig. 3; Table S3 | `ml_validation.py`, `ml_nested_baselines.py` | `results/ml_results.json`, `ml2_results.json` |
| Table S8 | `error_metrics.py` | `results/error_metrics.json` |
| Table S7 | `ml_within_paper.py` | `results/within_paper_results.json` |
| Fig. 4; Table S4 | `ml_validation.py`, `shap_summary.py` | `results/arrays/shap_*.npy`, `results/shap_summary2.json` |
| Table 4 | `stats_analysis.py` | `results/stats2_results.json`, `tables/within_paper_slopes_with_control.csv` |
| Fig. 5 | `make_figures.py` | dataset rows of the four SnO2:Co papers |
| Table 6, 7 (energies); Fig. 6 | `dft_energetics.py`, `make_figures.py` | `results/dft_results.json`, `tables/Table6_*.csv` |
| Fig. 7 | `make_figures.py` | `data/dft/pdos_*.csv` (aligned on the Sn 4d centroid) |

The DFT calculations themselves (Quantum ESPRESSO) are not rerun; their inputs, final outputs and total energies are provided and the analysis starts from the total energies.
Every total energy in `dft_total_energies.csv` equals the final `!` energy of the corresponding output file in `data/dft/quantum_espresso/`.

## Dataset (`data/Doped_Metal_Oxide_Bandgap_Dataset.xlsx`)

| Sheet | Content |
|---|---|
| `Experimental_Data` | 638 entries from 154 papers; the 16 entries flagged `Is_Duplicate_Row = 1` are excluded by all scripts (622 rows, 151 papers remain). Original columns are unchanged; added columns: own-baseline target, source type, imputation flags, provenance flags. |
| `Source_Papers_Table` | One row per paper: reference, host, dopants, synthesis, source type. |
| `Feature_Dictionary` | The 45 model features with meaning and group. |
| `Changelog` | What changed relative to the first release. |

Notes on columns: `Conc_1` is a molar ratio dopant : host cation (0.01 = 1 mol %); `Log_Conc` = ln(1 + c); `EN_difference` = dopant minus host electronegativity.
Columns from `GB_Predicted_DeltaEg` onward belong to an earlier study and are not used by any script.
Crystallite size and synthesis temperature are stored with their original gaps; the scripts impute them inside each cross-validation fold (`*_Imputed_*` columns are kept for provenance only).

## Environment

Python 3.10 or newer; minimum package versions are in `requirements.txt`. Fold assignments and random seeds are fixed, so repeated runs give the same numbers.
Tree-model scores can differ in the third decimal between scikit-learn versions.

## Licence and citation

Code and data: MIT licence (see `LICENSE`). If you use the dataset, please cite the paper and the Zenodo archive (DOI 10.5281/zenodo.20979244).
