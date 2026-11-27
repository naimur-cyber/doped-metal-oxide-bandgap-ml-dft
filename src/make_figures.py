"""Draw Figures 1-7 of the manuscript from the dataset, outputs/results/*.json and data/dft/.
Output: outputs/figures/Figure_<n>.png (600 dpi) and .pdf.   Usage: python make_figures.py [1 2 ...]  (default: all)"""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d
from paths import DATASET, FEATURES, DFT, RES, ARR, FIG

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.9, "mathtext.default": "regular",
                     "figure.dpi": 150, "savefig.dpi": 600, "pdf.fonttype": 42})
HOST_COL = {"TiO2": "#1F77B4", "ZnO": "#2CA02C", "WO3": "#FF7F0E", "SnO2": "#9467BD", "In2O3": "#D62728", "CeO2": "#8C564B"}
BLUE, ORANGE, RED, GREY, GREEN, PURPLE, SAND, CYAN, MAUVE = "#4C72B0", "#DD8452", "#C44E52", "#7F7F7F", "#55A868", "#8172B2", "#CCB974", "#64B5CD", "#B07AA1"

def sub(h):                      # CeO2 -> CeO$_2$ for tick labels
    return "".join(f"$_{c}$" if c.isdigit() else c for c in h)

def panel(ax, letter):           # bold panel letter above the top-left corner of the axes (never collides with axis labels)
    ax.set_title(letter, loc="left", fontweight="bold", fontsize=11, pad=5)

def save(fig, n):
    fig.savefig(f"{FIG}/Figure_{n}.png"); fig.savefig(f"{FIG}/Figure_{n}.pdf"); plt.close(fig); print("Figure", n, "written")

def load():
    d = pd.read_excel(DATASET, "Experimental_Data")
    if "Is_Duplicate_Row" in d.columns: d = d[d.Is_Duplicate_Row == 0]
    return d.reset_index(drop=True)

# ------------------------------------------------------------------ Figure 1
def fig1():
    d = load(); R = json.load(open(f"{RES}/stats_results.json")); R2 = json.load(open(f"{RES}/stats2_results.json"))
    n_ref = int(((d.Conc_1 > 0) & d.Own_Undoped_Eg_eV.notna()).sum()) if "Own_Undoped_Eg_eV" in d.columns else None
    fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.6), gridspec_kw={"width_ratios": [1.55, 1]}, constrained_layout=True)
    und = d[d.Conc_1 == 0].groupby(["Paper_ID", "Host"]).Band_Gap_eV.mean().reset_index()
    order = ["CeO2", "In2O3", "SnO2", "TiO2", "WO3", "ZnO"]; rng = np.random.RandomState(3); a = ax[0]
    for i, h in enumerate(order):
        v = und[und.Host == h].Band_Gap_eV.values
        a.scatter(i + rng.uniform(-.22, .22, len(v)), v, s=14, color=HOST_COL[h], alpha=.8, lw=0)
        a.hlines(np.median(v), i - .33, i + .33, color="k", lw=1.8)
        a.scatter(i, d[d.Host == h].Undoped_Eg_lit.iloc[0], marker="D", s=44, facecolor="white", edgecolor="k", zorder=5, lw=1.3)
    a.set_xticks(range(6)); a.set_xticklabels([f"{sub(h)}\n(n = {int((und.Host == h).sum())})" for h in order])
    a.set_ylim(1.9, 4.9); a.set_ylabel("Tauc gap of the undoped sample (eV)")
    a.legend(handles=[Line2D([], [], marker="D", ls="", mfc="white", mec="k", mew=1.3, ms=6, label="single literature constant"),
                      Line2D([], [], color="k", lw=1.8, label="median per host")], loc="upper center", ncol=2, frameon=False,
             handlelength=1.4, columnspacing=1.2, borderaxespad=0.2)
    panel(a, "a")
    idn = R2["identity"]; v = idn["var_lit"]; dcm = R["decomp"]
    ho = idn["share_offset_host"]*v; la = idn["share_offset_within_host"]*v
    bp = dcm["own_frac_of_lit"]["paper"]*v; wp = dcm["own_frac_of_lit"]["within"]*v
    b = ax[1]; w = .62
    b.bar(0, v, color=GREY, width=w); b.bar(1, ho, color=BLUE, width=w); b.bar(1, la, bottom=ho, color="#9DB4DB", width=w)
    b.bar(2, bp, color=ORANGE, width=w); b.bar(2, wp, bottom=bp, color="#F2C19E", width=w)
    for x, y, t in [(0, v, v), (1, ho + la, ho + la), (2, bp + wp, bp + wp)]: b.text(x, y + .007, f"{t:.3f}", ha="center", va="bottom", fontsize=8.5)
    for x, y0, h_, c in [(1, 0, ho, "white"), (1, ho, la, "k"), (2, 0, bp, "k"), (2, bp, wp, "k")]:
        b.text(x, y0 + h_/2, f"{h_:.3f}", ha="center", va="center", color=c, fontsize=8)
    b.set_xticks([0, 1, 2]); b.set_xticklabels(["Literature-\nreferenced\nΔ$E_g^{lit}$", "Baseline\noffset", "Own-baseline\nresponse\nΔ$E_g^{own}$"], fontsize=8)
    b.set_ylabel(f"Variance on the {n_ref or 400} referenceable\nrows (eV$^2$)"); b.set_ylim(0, 0.44)
    b.legend(handles=[Patch(color=BLUE, label="host-level constant"), Patch(color="#9DB4DB", label="between papers, within host (baseline)"),
                      Patch(color=ORANGE, label="between papers (response)"), Patch(color="#F2C19E", label="within paper (response)")],
             loc="upper left", frameon=False, fontsize=7.2, handlelength=1.2, borderaxespad=0.2)
    panel(b, "b"); save(fig, 1)

# ------------------------------------------------------------------ Figure 2
PAIR_OFFSETS = {}   # filled by inspection: name -> (dx, dy) in points, ha
def fig2():
    R = json.load(open(f"{RES}/stats_results.json")); P = pd.DataFrame(R["pairs"])
    fig, ax = plt.subplots(figsize=(3.8, 3.6), constrained_layout=True)
    top = P.index < 8
    ax.plot([0, 1.1], [0, 1.1], "k--", lw=.8, zorder=1)
    ax.scatter(P.lit[~top], P.own[~top], s=30, color=GREY, lw=0, label="other 16 pairs", zorder=2)
    ax.scatter(P.lit[top], P.own[top], s=34, color=RED, lw=0, label="8 largest literature-target spreads", zorder=3)
    lab = {"SnO2:Co": (-4, 7, "right"), "CeO2:Gd": (-5, 6, "right"), "In2O3:Sn": (-6, 6, "right"), "WO3:V": (6, 3, "left"), "WO3:Al": (6, 2, "left"),
           "CeO2:Fe": (6, 4, "left"), "WO3:Bi": (-2, 6, "left"), "CeO2:Zn": (6, -5, "left")}
    for _, r in P[P.pair.isin(lab)].iterrows():
        dx, dy, ha = lab[r.pair]
        ax.annotate(sub(r.pair.replace(":", ":")), (r.lit, r.own), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, ha=ha)
    ax.set_xlabel("Inter-paper SD, literature-constant target (eV)"); ax.set_ylabel("Inter-paper SD, own-baseline target (eV)")
    ax.set_xlim(0, 1.1); ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, loc="upper left", fontsize=7.2, borderaxespad=0.2, handletextpad=0.3)
    save(fig, 2)

# ------------------------------------------------------------------ Figure 3
def fig3():
    d = load(); M = json.load(open(f"{RES}/ml_results.json")); N = json.load(open(f"{RES}/ml2_results.json"))
    n_lit = len(d); n_own = int(((d.Conc_1 > 0) & d.Own_Undoped_Eg_eV.notna()).sum())
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.9), gridspec_kw={"width_ratios": [1.45, 1]}, constrained_layout=True)
    def pt(a, x, v, c): a.errorbar(x, v["mean"], yerr=v["sd"], fmt="o", color=c, capsize=2.5, ms=5.5, lw=1.1)
    spec = [("ET", "Extra Trees", M["lit_grouped"]["ET"], BLUE), ("GB", "Gradient Boosting", M["lit_grouped"]["GB"], GREEN),
            ("ridge", "Ridge, tuned", N["lit"]["ridge"], PURPLE), ("rhr", "Ridge host + route, tuned", N["lit"]["ridge_hostroute"], SAND),
            ("rhd", "Ridge host + dopant, tuned", N["lit"]["ridge_hostdopant"], CYAN),
            ("host", "Host-mean predictor", M["lit_grouped"]["host"], RED), ("glob", "Global mean", M["lit_grouped"]["glob"], GREY)]
    a = ax[0]
    for j, (k, l, v, c) in enumerate(spec): pt(a, 1 + (j - 3)*0.11, v, c); a.plot([], [], "o", color=c, label=l)
    for j, (k, c) in enumerate([("ET", BLUE), ("GB", GREEN), ("host", RED), ("glob", GREY)]): pt(a, 0 + (j - 1.5)*0.11, M["lit_random"][k], c)
    a.axhline(0, color="k", lw=.7); a.set_xticks([0, 1]); a.set_xticklabels(["Random\nfolds", "Paper-grouped\nfolds"])
    a.set_xlim(-.45, 1.95); a.set_ylim(-0.1, 0.88); a.set_ylabel("Out-of-fold $\\mathit{R}^2$ (mean ± SD of 4 repeats)")
    a.legend(frameon=False, fontsize=7.2, loc="upper right", borderaxespad=0.2, handletextpad=0.2, labelspacing=0.35)
    a.set_title(f"Literature-referenced target ({n_lit} rows)", fontsize=8.8, pad=18); panel(a, "a")
    spec2 = [("Extra Trees", M["own_grouped"]["ET"], BLUE), ("Gradient Boosting", M["own_grouped"]["GB"], GREEN), ("Ridge, tuned", N["own"]["ridge"], PURPLE),
             ("Ridge host + route", N["own"]["ridge_hostroute"], SAND), ("Dopant-only model", M["own_grouped"]["ETdop"], MAUVE),
             ("Host mean", M["own_grouped"]["host"], RED), ("Global mean", M["own_grouped"]["glob"], GREY)]
    b = ax[1]
    for j, (l, v, c) in enumerate(spec2): pt(b, j, v, c)
    zero = M["own_zero_R2"]; b.axhline(0, color="k", lw=.7); b.axhline(zero, color="k", ls=":", lw=1)
    b.text(6.45, zero - 0.02, "predicting no shift", fontsize=7.2, ha="right", va="top")
    b.set_xticks(range(len(spec2))); b.set_xticklabels([s[0] for s in spec2], rotation=40, ha="right", rotation_mode="anchor", fontsize=7.6)
    b.set_xlim(-.5, 6.5); b.set_ylabel("Out-of-fold $\\mathit{R}^2$"); b.set_title(f"Own-baseline target ({n_own} rows)", fontsize=8.8, pad=18); panel(b, "b")
    save(fig, 3)

# ------------------------------------------------------------------ Figure 4
FEATNAME = {"Host_O_per_fu": "Host O atoms per f.u.", "Undoped_Eg_lit": "Host literature gap", "OHE_Synth_Co-Precipitation": "Co-precipitation (route)",
            "OHE_Synth_Spray-Pyrolysis": "Spray pyrolysis (route)", "FE_Conc_x_EN": "Concentration × EN difference", "Dopant_ionization_energy_eV": "Dopant ionisation energy",
            "Dopant_electronegativity": "Dopant electronegativity", "Synthesis_Temp(C)": "Synthesis temperature", "Ionic_radius_mismatch_rel": "Ionic-radius mismatch",
            "OHE_Synth_Hydrothermal": "Hydrothermal (route)", "Crystallite_Size_nm": "Crystallite size", "Conc_1": "Dopant concentration", "Log_Conc": "ln(1 + concentration)",
            "Host_eff_mass_e": "Host effective mass", "OHE_Synth_Sol-Gel": "Sol-gel (route)", "EN_difference": "Dopant–host EN difference",
            "Dopant_d_electrons": "Dopant d electrons", "Ionic_Potential_Diff": "Ionic-potential difference", "FE_Size_x_Conc": "Size × concentration"}
def beeswarm_y(x, height=0.42, nbins=70):
    q = np.round(nbins*(x - x.min())/(x.max() - x.min() + 1e-12)); order = np.argsort(q + np.random.RandomState(0).randn(len(x))*1e-6)
    y = np.zeros(len(x)); layer = 0; last = -1
    for i in order:
        if q[i] != last: layer = 0
        y[i] = np.ceil(layer/2)*((layer % 2)*2 - 1); layer += 1; last = q[i]
    return y*(height/np.max(np.abs(y) + 1e-12))
def fig4():
    FE = json.load(open(FEATURES)); S2 = json.load(open(f"{RES}/shap_summary2.json"))
    sh = {k: np.load(f"{ARR}/shap_{k}.npy") for k in ("grouped", "random")}; X = np.load(f"{ARR}/shapX_grouped.npy")
    G = ["Host / crystal phase", "Synthesis route and temperature", "Dopant intrinsic", "Dopant concentration", "Dopant–host mismatch", "Microstructure / phase purity"]
    SHORT = ["Host / phase", "Synthesis route\nand temperature", "Dopant intrinsic", "Concentration terms", "Dopant–host mismatch", "Microstructure"]
    share = {k: [S2["shares"][k][g]["share"] for g in G] for k in sh}
    imp = pd.Series(np.abs(sh["grouped"]).mean(0), index=FE).sort_values(ascending=False)
    top = list(imp.index[:10])[::-1]
    fig = plt.figure(figsize=(6.6, 7.4), constrained_layout=True); gs = fig.add_gridspec(2, 1, height_ratios=[1.85, 1])
    a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1])
    for yi, f in enumerate(top):
        j = FE.index(f); s = sh["grouped"][:, j]; v = X[:, j]; lo, hi = np.percentile(v, [5, 95])
        c = np.clip((v - lo)/(hi - lo + 1e-9), 0, 1) if hi > lo else (v > v.min()).astype(float)
        a.scatter(s, yi + beeswarm_y(s), c=c, cmap="coolwarm", s=6, lw=0, rasterized=True)
    a.set_yticks(range(len(top))); a.set_yticklabels([FEATNAME.get(f, f) for f in top]); a.axvline(0, color="k", lw=.7)
    a.set_ylim(-0.7, len(top) - 0.3); a.set_xlabel("SHAP value (eV), out-of-fold, paper-grouped folds")
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="coolwarm"), ax=a, ticks=[0, 1], fraction=0.035, pad=0.02, aspect=30)
    cb.ax.set_yticklabels(["low", "high"]); cb.set_label("Feature value", labelpad=-8); panel(a, "a")
    ys = np.arange(len(G)); w = .38
    b.barh(ys - w/2, share["grouped"], w, color=BLUE, label="paper-grouped folds"); b.barh(ys + w/2, share["random"], w, color=ORANGE, label="random folds")
    b.set_yticks(ys); b.set_yticklabels(SHORT); b.invert_yaxis(); b.set_xlabel("Share of total group importance (mean |summed SHAP|, %)")
    b.legend(frameon=False, loc="lower right", fontsize=7.5); panel(b, "b"); save(fig, 4)

# ------------------------------------------------------------------ Figure 5 (SnO2:Co experiments)
def fig5():
    d = load(); co = d[(d.Host == "SnO2") & (d.Dopant_1 == "Co")]
    names = {601: "Study A: SILAR, 400 °C", 602: "Study B: spray, 550 °C", 606: "Study C: co-precipitation, 500 °C", 608: "Study D: spray, 550 °C (no control)"}
    cl = {601: RED, 602: BLUE, 606: GREEN, 608: PURPLE}
    fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.5), constrained_layout=True)
    for p, g in co.groupby("Paper_ID"):
        g = g.sort_values("Conc_1"); gd = g[g.Conc_1 > 0]; z = g[g.Conc_1 == 0]; e0 = z.Band_Gap_eV.mean()
        ax[0].plot(gd.Conc_1*100, gd.Band_Gap_eV, "o-", color=cl[p], ms=4.5, lw=1.2, label=names[p])
        if len(z):
            ax[0].plot([0, gd.Conc_1.min()*100], [e0, gd.Band_Gap_eV.iloc[0]], "-", color=cl[p], lw=1.2)
            ax[0].scatter(0, e0, s=62, facecolor="white", edgecolor=cl[p], lw=1.6, zorder=5)
            ax[1].plot(np.r_[0, gd.Conc_1*100], np.r_[0, gd.Band_Gap_eV - e0], "o-", color=cl[p], ms=4.5, lw=1.2)
            ax[1].scatter(0, 0, s=62, facecolor="white", edgecolor=cl[p], lw=1.6, zorder=5)
    # Study D (Ribeiro et al.) has no undoped row in the dataset; its undoped gap (3.62 eV) is taken from the paper text
    D_UNDOPED = 3.62; gd_ = co[(co.Paper_ID == 608) & (co.Conc_1 > 0)]
    ax[1].scatter(gd_.Conc_1*100, gd_.Band_Gap_eV - D_UNDOPED, marker="D", s=34, facecolor="white", edgecolor=PURPLE, lw=1.5, zorder=6)
    ax[0].axhline(3.60, color="k", ls="--", lw=.8); ax[0].text(10.2, 3.64, "literature constant, 3.60 eV", fontsize=7.2, ha="right", va="bottom")
    ax[0].set_ylim(1.6, 4.3); ax[0].set_xlabel("Co content (mol %)"); ax[0].set_ylabel("Tauc gap (eV)"); panel(ax[0], "a")
    ax[1].axhline(0, color="k", lw=.8); ax[1].set_xlabel("Co content (mol %)"); ax[1].set_ylabel("Shift relative to own undoped sample (eV)"); ax[1].set_ylim(-0.9, 0.25); panel(ax[1], "b")
    h = [Line2D([], [], color=cl[p], marker="o", ms=4.5, lw=1.2, label=names[p]) for p in (601, 602, 606, 608)]
    h.append(Line2D([], [], ls="", marker="o", mfc="white", mec="k", mew=1.4, ms=7, label="undoped sample of the same study"))
    h.append(Line2D([], [], ls="", marker="D", mfc="white", mec=PURPLE, mew=1.5, ms=5.5, label="study D: shift from undoped value in paper text"))
    fig.legend(handles=h, loc="outside lower center", ncol=3, frameon=False, fontsize=7.4, columnspacing=1.2)
    save(fig, 5)

# ------------------------------------------------------------------ Figure 6 (energetics)
def fig6():
    D = json.load(open(f"{RES}/dft_results.json")); ic = D["intercepts_dmuO0"]
    x = np.linspace(-3.3, 0, 300); fig, ax = plt.subplots(figsize=(4.7, 4.1), constrained_layout=True)
    forms = {"Co$_i$": ("Co_i", 2, RED), "Co$_{Sn}$+V$_O$": ("Co_Sn+V_O", 1, BLUE)}
    for lab, (k, s, c) in forms.items():
        ax.plot(x, s*x + ic["PBE+U|fitted"][k], color=c, lw=2.0); ax.plot(x, s*x + ic["PBE+U|raw"][k], color=c, lw=1.6, ls=":")
    ax.axhline(0, color="k", lw=.8); ax.axhline(0.84, color=GREY, lw=.9, ls="--")
    ax.text(-2.93, 0.93, "0.84 eV: Co$_{Sn}$\nspin-state scale", fontsize=7, color="#555", va="bottom")
    lo, hi = D["air"]["1100"]["dmu_O"], D["air"]["500"]["dmu_O"]
    ax.axvspan(lo, hi, color="#F2C14E", alpha=.45, lw=0); ax.text((lo + hi)/2, 5.45, "air,\n500–1100 K", ha="center", va="top", fontsize=7.5)
    lim = D["sno2_to_sn_limit_dmuO"]["fitted"]; ax.axvline(lim, color="k", lw=.9, ls="-."); ax.text(lim + 0.05, 5.45, "SnO$_2$ → Sn\n(fitted)", fontsize=7, va="top")
    ax.set_xlim(-3.3, 0); ax.set_ylim(-1, 5.6); ax.set_xlabel("Oxygen chemical potential Δμ$_O$ (eV)"); ax.set_ylabel("Energy relative to Co$_{Sn}$ (eV)")
    h = [Line2D([], [], color=RED, lw=2), Line2D([], [], color=RED, lw=1.6, ls=":"), Line2D([], [], color=BLUE, lw=2), Line2D([], [], color=BLUE, lw=1.6, ls=":")]
    l = ["Co$_i$, fitted O reference", "Co$_i$, raw PBE O$_2$", "Co$_{Sn}$+V$_O$, fitted O reference", "Co$_{Sn}$+V$_O$, raw PBE O$_2$"]
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, fontsize=7.4)
    save(fig, 6)

# ------------------------------------------------------------------ Figure 7 (DOS)
VBM_REL_EF, CBM_REL_EF = -0.435, 0.259     # pristine Kohn-Sham levels around E_F (eV), from the final SCF summary of the pristine cell
def centroid_sn4d(df):
    E = df.E_minus_Ef.values; s = (df.Sn_d_up + df.Sn_d_dw).values; m = (E > -40) & (E < -10); Em, sm = E[m], s[m]
    pk = Em[np.argmax(sm)]; w = np.abs(Em - pk) < 3; return (Em[w]*sm[w]).sum()/sm[w].sum()
def fig7():
    cells = [("pristine", "Pristine SnO$_2$", 0.0), ("Co_Sn", "Co on Sn site", 1.0), ("Co_Sn+V_O", "Co on Sn site + V$_O$", 3.2), ("Co_i", "Co interstitial", 2.3)]
    dfs = {k: pd.read_csv(f"{DFT}/pdos_{k}.csv", comment="#") for k, _, _ in cells}
    c0 = centroid_sn4d(dfs["pristine"]); gap = CBM_REL_EF - VBM_REL_EF; align = {}
    fig, axs = plt.subplots(4, 1, figsize=(5.4, 7.6), sharex=True, constrained_layout=True)
    for i, ((k, name, mom), a) in enumerate(zip(cells, axs)):
        df = dfs[k]; shift = c0 - centroid_sn4d(df) - VBM_REL_EF       # energy axis: zero at the pristine VBM, Sn 4d levels aligned
        x = df.E_minus_Ef.values + shift; dx = np.median(np.diff(df.E_minus_Ef.values)); sg = 0.08/dx
        sm = lambda y: gaussian_filter1d(y, sg)
        up, dw = df.total_up.values, df.total_dw.values
        if k == "pristine": up, dw = up/2, up/2         # non-spin-polarised: columns hold both spins
        a.axvspan(0, gap, color="#E0E0E0", lw=0); a.fill_between(x, sm(up), color=GREY, lw=0); a.fill_between(x, -sm(dw), color=GREY, lw=0)
        if "Co_d_up" in df:
            a.fill_between(x, sm(df.Co_d_up.values), color="#D62728", lw=0); a.fill_between(x, -sm(df.Co_d_dw.values), color="#D62728", lw=0)
        if "O_p_up" in df:
            ou, od = df.O_p_up.values, df.O_p_dw.values
            if k == "pristine": ou, od = ou/2, ou/2
            a.plot(x, sm(ou), color="#1F4E9E", lw=0.9); a.plot(x, -sm(od), color="#1F4E9E", lw=0.9)
        ef = shift; align[k] = ef; a.axvline(ef, color="k", ls="--", lw=1)
        a.axhline(0, color="k", lw=.6); a.set_xlim(-3, 4); a.set_ylim(-55, 55)
        a.text(0.02, 0.9, f"{name}  (total moment {mom:g} μ$_B$)", transform=a.transAxes, fontsize=8, va="top")
        a.text(min(ef + 0.06, 3.9), 40, f"$E_F$ = {ef:.2f} eV", fontsize=7.2, ha="left" if ef < 3.2 else "right")
        a.set_ylabel("DOS (states/eV)\nspin up ↑ / down ↓", fontsize=8); panel(a, "abcd"[i])
    axs[-1].set_xlabel("Energy relative to the valence-band top of pristine SnO$_2$ (eV)")
    h = [Patch(color=GREY, label="total DOS"), Patch(color="#D62728", label="Co 3d"), Line2D([], [], color="#1F4E9E", lw=1.2, label="O 2p (all O atoms)"), Line2D([], [], color="k", ls="--", lw=1, label="Fermi level"),
         Patch(color="#E0E0E0", label=f"pristine PBE gap ({gap:.2f} eV)")]
    fig.legend(handles=h, loc="outside upper center", ncol=3, frameon=False, fontsize=7.4, columnspacing=1.0, handlelength=1.4)
    json.dump({k: float(v) for k, v in align.items()}, open(f"{RES}/dos_fermi_levels_aligned.json", "w"), indent=1)
    save(fig, 7)

ALL = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7}
if __name__ == "__main__":
    for n in (list(map(int, sys.argv[1:])) or list(ALL)): ALL[n]()
