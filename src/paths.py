"""Central definition of input and output locations (all relative to the package root)."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATASET = Path(os.environ.get("DATASET", DATA / "Doped_Metal_Oxide_Bandgap_Dataset.xlsx"))
FEATURES = DATA / "feature_list.json"
DFT = DATA / "dft"
OUTPUTS = ROOT / "outputs"
RESULTS = OUTPUTS / "results"            # JSON summaries read by the figure and table scripts
ARRAYS = OUTPUTS / "results" / "arrays"  # out-of-fold predictions and SHAP arrays (.npy)
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
for _p in (RESULTS, ARRAYS, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)
RES, ARR, FIG, TAB = str(RESULTS), str(ARRAYS), str(FIGURES), str(TABLES)
