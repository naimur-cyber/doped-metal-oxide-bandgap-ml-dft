"""MAE and RMSE (eV) of every model on the same retained rows as Table 3, from the saved out-of-fold predictions (mean and SD over the four repetitions).
Output: outputs/results/error_metrics.json"""
import json, numpy as np, pandas as pd
from paths import DATASET, ARR, RES

d = pd.read_excel(DATASET, "Experimental_Data"); d = d[d.Is_Duplicate_Row == 0].reset_index(drop=True)
und = d[d.Conc_1 == 0].groupby(["Paper_ID", "Host"]).Band_Gap_eV.mean().rename("Eg0"); d = d.join(und, on=["Paper_ID", "Host"])
y_lit = (d.Band_Gap_eV - d.Undoped_Eg_lit).values
own = d[(d.Conc_1 > 0) & d.Eg0.notna()]; y_own = (own.Band_Gap_eV - own.Eg0).values   # the 400 referenceable doped rows, in dataset order
def load(n): return np.load(f"{ARR}/{n}.npy", allow_pickle=True).item()
out = {}
for key, files, y in (("lit_random", ["oofrep_lit_random"], y_lit), ("lit_grouped", ["oofrep_lit_grouped", "nestedrep_lit"], y_lit), ("own_grouped", ["oofrep_own_grouped", "nestedrep_own"], y_own)):
    out[key] = {}
    for f in files:
        for model, P in load(f).items():
            P = np.asarray(P); assert P.shape[1] == len(y), (key, model, P.shape, len(y))
            mae = [float(np.abs(y - p).mean()) for p in P]; rmse = [float(np.sqrt(((y - p)**2).mean())) for p in P]
            r2 = [float(1 - ((y - p)**2).sum()/((y - y.mean())**2).sum()) for p in P]
            out[key][model] = dict(mae=float(np.mean(mae)), mae_sd=float(np.std(mae, ddof=1)), rmse=float(np.mean(rmse)), rmse_sd=float(np.std(rmse, ddof=1)), r2=float(np.mean(r2)))
    print(key, {m: (round(v["r2"], 3), round(v["mae"], 3), round(v["rmse"], 3)) for m, v in out[key].items()})
json.dump(out, open(f"{RES}/error_metrics.json", "w"), indent=1)
