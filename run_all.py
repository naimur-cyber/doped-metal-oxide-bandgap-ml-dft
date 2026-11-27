"""Regenerate every number, table input and figure of the manuscript.

    python run_all.py            # about 35-40 minutes on one CPU core

Inputs : data/Doped_Metal_Oxide_Bandgap_Dataset.xlsx, data/feature_list.json, data/dft/
Outputs: outputs/results/  (JSON summaries; arrays/ holds out-of-fold predictions and SHAP values)
         outputs/tables/   (CSV tables)
         outputs/figures/  (Figure_1 ... Figure_7, PNG and PDF)
         outputs/run_log.txt
"""
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("ml_validation.py",        "paper-grouped validation, bootstrap, out-of-fold SHAP"),
    ("ml_nested_baselines.py",  "nested-CV ridge and hierarchical baselines"),
    ("ml_within_paper.py",      "within-paper target"),
    ("stats_analysis.py",       "variance partition, pairs, sign statistics, mixed models"),
    ("shap_summary.py",         "SHAP group shares"),
    ("robustness_checks.py",    "paper-weighted shares, leave-one-paper-out, matched controls, mixed-phase exclusion"),
    ("error_metrics.py",        "MAE and RMSE of all models (Table S8)"),
    ("dft_energetics.py",       "Co in SnO2: relative energies, crossovers, association energy"),
    ("make_figures.py",         "Figures 1-7"),
]
(ROOT / "outputs").mkdir(exist_ok=True)
log = open(ROOT / "outputs" / "run_log.txt", "w")
t0 = time.time()
for script, what in STEPS:
    print(f">> {script}: {what}", flush=True); log.write(f">> {script}\n"); log.flush()
    r = subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT / "src")
    if r.returncode:
        sys.exit(f"{script} failed (exit code {r.returncode})")
print(f"done in {(time.time() - t0)/60:.1f} min; see outputs/", flush=True); log.write("done\n"); log.close()
