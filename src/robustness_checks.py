"""Robustness of the variance partition (Table S5): row-weighted vs paper-weighted shares, and leave-one-paper-out for two influential papers.
Paper 601 reports an undoped SnO2 gap of 2.60 eV (literature constant 3.60 eV); paper 511 lists ZnO:Co at Co:Zn ratios of 0.43-2.33 (Co-rich oxide, not dilute doping).
Output: outputs/results/robustness_results.json"""
import json, numpy as np, pandas as pd
from paths import DATASET, RES

d = pd.read_excel(DATASET, "Experimental_Data"); d = d[d.Is_Duplicate_Row == 0]
und = d[d.Conc_1 == 0].groupby(["Paper_ID", "Host"]).Band_Gap_eV.mean().rename("e0")
dop = d[d.Conc_1 > 0].join(und, on=["Paper_ID", "Host"]).dropna(subset=["e0"]).copy()
dop["lit"] = dop.Band_Gap_eV - dop.Undoped_Eg_lit; dop["own"] = dop.Band_Gap_eV - dop.e0; dop["off"] = dop.e0 - dop.Undoped_Eg_lit

def boot_ci(df, B=2000, seed=0):
    """95% paper-bootstrap interval of the variance removed by own-baseline referencing (resampling whole papers)"""
    rng = np.random.RandomState(seed); papers = df.Paper_ID.unique(); groups = {p: df[df.Paper_ID == p] for p in papers}; r = []
    for _ in range(B):
        s = pd.concat([groups[p] for p in rng.choice(papers, len(papers))]); r.append(1 - s.own.var(ddof=0)/s.lit.var(ddof=0))
    return [float(x) for x in np.percentile(r, [2.5, 97.5])]

def decompose(df, weights=None):
    w = np.ones(len(df)) if weights is None else np.asarray(weights, float); w = w / w.sum()
    m = lambda x: (w*x).sum(); v = lambda x: (w*(x - m(x))**2).sum()
    vl, vo, vr = v(df.lit), v(df.off), v(df.own); cov = (w*(df.off - m(df.off))*(df.own - m(df.own))).sum()
    return dict(rows=int(len(df)), papers=int(df.Paper_ID.nunique()), var_lit=float(vl), offset_share=float(vo/vl), response_share=float(vr/vl),
                two_cov_share=float(2*cov/vl), variance_removed=float(1 - vr/vl))

def referenced(frame, keys):
    """doped rows with the mean undoped gap of the same paper, host (and any extra matching keys)"""
    u = frame[frame.Conc_1 == 0].groupby(keys).Band_Gap_eV.mean().rename("e0"); x = frame[frame.Conc_1 > 0].join(u, on=keys).dropna(subset=["e0"]).copy()
    x["lit"] = x.Band_Gap_eV - x.Undoped_Eg_lit; x["own"] = x.Band_Gap_eV - x.e0; x["off"] = x.e0 - x.Undoped_Eg_lit; return x
d["T"] = d["Synthesis_Temp(C)"]

pw = 1/dop.groupby("Paper_ID").Paper_ID.transform("size").values
out = {"rows_weighted": decompose(dop), "paper_weighted": decompose(dop, pw),
       "without_paper_601": decompose(dop[dop.Paper_ID != 601]), "without_paper_511": decompose(dop[dop.Paper_ID != 511]),
       "without_both": decompose(dop[~dop.Paper_ID.isin([601, 511])])}
# share of test rows whose paper also contributes training rows in a random 80/20 split of the 622 rows (Section 3.3)
pid = d.Paper_ID.values; share = []
for s in range(2000):
    idx = np.random.RandomState(s).permutation(len(d)); te, tr = idx[:int(round(0.2*len(d)))], idx[int(round(0.2*len(d))):]
    share.append(float(np.isin(pid[te], pid[tr]).mean()))
out["random_80_20_paper_overlap"] = {"mean": float(np.mean(share)), "p2.5": float(np.percentile(share, 2.5)), "p97.5": float(np.percentile(share, 97.5)), "splits": 2000}
# stricter control matching and exclusion of rows flagged as mixed-phase (Methods 2.1, Table S5)
nm = dop[~dop.index.isin(d[d.Mixed_Phase == 1].index)]
out["without_mixed_phase_rows"] = decompose(nm)
strict = referenced(d.dropna(subset=["T"]), ["Paper_ID", "Host", "Synthesis_Method_grouped", "Phase_canonical", "T"])
out["matched_route_phase_temperature"] = decompose(strict)
for k in ("rows_weighted", "without_mixed_phase_rows", "matched_route_phase_temperature"):
    frame = {"rows_weighted": dop, "without_mixed_phase_rows": nm, "matched_route_phase_temperature": strict}[k]; out[k]["variance_removed_ci95"] = boot_ci(frame)
out["mixed_phase_flag"] = dict(rows=int(d.Mixed_Phase.sum()), papers=int(d[d.Mixed_Phase == 1].Paper_ID.nunique()), doped_rows=int(((d.Mixed_Phase == 1) & (d.Conc_1 > 0)).sum()))
# SnO2:Co spread among controlled studies with and without each study (Section 3.6)
co = dop[(dop.Host == "SnO2") & (dop.Dopant_1 == "Co")]; sp = {}
for lab, excl in (("all_three", []), ("without_602", [602]), ("without_601", [601])):
    g = co[~co.Paper_ID.isin(excl)].groupby("Paper_ID"); sp[lab] = dict(papers=[int(p) for p in g.groups], sd_literature=float(g.lit.mean().std()), sd_own=float(g.own.mean().std()))
out["sno2_co_spread"] = sp
json.dump(out, open(f"{RES}/robustness_results.json", "w"), indent=1)
for k, v in out.items(): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
