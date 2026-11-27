"""Defect energetics of Co in SnO2 from the total energies in data/dft (neutral 2x2x2 supercells).

Reproduces: relative energies of Co_i and Co_Sn+V_O with respect to Co_Sn (Table 6), the oxygen chemical potential at which each
form becomes degenerate with Co_Sn, the equivalent O2 pressure at 800 K, the Co-V_O association energy, the formation energy of the
isolated neutral O vacancy and the PBE+U shifts (Table 7).  Output: outputs/results/dft_results.json, outputs/tables/Table6_*.csv
"""
import json, numpy as np, pandas as pd
from scipy.optimize import brentq
from paths import DFT, RES, TAB

RY = 13.605693123            # eV per Ry
KB = 8.617333262e-5          # eV/K
E = pd.read_csv(DFT / "dft_total_energies.csv").set_index("system")
R = pd.read_csv(DFT / "dft_reference_energies.csv").set_index("reference")
E_O2 = R.loc["O2", "E_Ry"] * RY
FIT_SHIFT = 0.533            # eV per O atom: reproduces the experimental SnO2 formation enthalpy (-5.99 eV) from the raw PBE value (-4.925 eV)

# NIST Shomate parameters for O2 (gas): 100-700 K and 700-2000 K; H(298)-H(0) = 8.683 kJ/mol
SHOMATE = {"low": (31.32234, -20.23531, 57.86644, -36.50624, -0.007374, -8.903471, 246.7945),
           "high": (30.03235, 8.772972, -3.988133, 0.788313, -0.741599, -11.32468, 236.1663)}

def dmu_O(T, p_atm=0.21):
    """Oxygen chemical potential relative to 1/2 E(O2) (eV per O atom) at temperature T (K) and O2 pressure p (atm)."""
    A, B, C, D, Ee, F, G = SHOMATE["low" if T < 700 else "high"]
    t = T / 1000
    dH = A*t + B*t**2/2 + C*t**3/3 + D*t**4/4 - Ee/t + F + 8.683
    S = (A*np.log(t) + B*t + C*t**2/2 + D*t**3/3 - Ee/(2*t**2) + G) / 1000
    return 0.5 * ((dH - T*S) / 96.485332 + KB*T*np.log(p_atm*1.01325))

def p_bar_at(T, target):
    return 10 ** brentq(lambda x: dmu_O(T, 10**x/1.01325) - target, -80, 5)

def energy(sys_, pbeu):
    return E.loc[sys_, "E_PBEU_Ry" if pbeu else "E_PBE_Ry"] * RY

def relative(pbeu, fitted, dm):
    """(E[Co_i] - E[Co_Sn], E[Co_Sn+V_O] - E[Co_Sn]) in eV at oxygen chemical potential dm."""
    mu_O = 0.5*E_O2 + dm + (FIT_SHIFT if fitted else 0.0)
    mu_Sn = energy("pristine", False)/16 - 2*mu_O        # Sn reservoir tied to SnO2
    co_i = energy("Co_i", pbeu) - energy("Co_Sn", pbeu) - mu_Sn      # one extra Sn atom in the Co_i cell
    cplx = energy("Co_Sn+V_O", pbeu) - energy("Co_Sn", pbeu) + mu_O  # one O atom fewer
    return co_i, cplx

out = {"air": {}, "crossover_dmuO": {}, "crossover_pressure_bar_800K": {}}
rows = []
for T in (500, 800, 1100):
    dm = dmu_O(T)
    out["air"][str(T)] = {"dmu_O": dm}
    for pbeu in (False, True):
        for fitted in (True, False):
            ci, cx = relative(pbeu, fitted, dm)
            key = f"{'PBE+U' if pbeu else 'PBE'}|{'fitted' if fitted else 'raw'}"
            out["air"][str(T)][key] = {"Co_i": ci, "Co_Sn+V_O": cx}
for pbeu in (False, True):
    for fitted in (True, False):
        c0, x0 = relative(pbeu, fitted, 0.0)          # intercepts; slopes are 2 (Co_i) and 1 (complex)
        key = f"{'PBE+U' if pbeu else 'PBE'}|{'fitted' if fitted else 'raw'}"
        out["crossover_dmuO"][key] = {"Co_i": -c0/2, "Co_Sn+V_O": -x0}
        out["crossover_pressure_bar_800K"][key] = {"Co_i": p_bar_at(800, -c0/2), "Co_Sn+V_O": p_bar_at(800, -x0)}
        out.setdefault("intercepts_dmuO0", {})[key] = {"Co_i": c0, "Co_Sn+V_O": x0}
# SnO2 -> Sn decomposition limit and ppm-level inert atmosphere
out["sno2_to_sn_limit_dmuO"] = {"fitted": -(5.99), "raw": None}
out["sno2_to_sn_limit_dmuO"] = {"fitted": float(-(-E.loc['pristine','E_PBE_Ry']*RY/16 + R.loc['beta-Sn','E_Ry']*RY/4 + 2*(0.5*E_O2 + FIT_SHIFT)) / 2 * -1)}
# formation enthalpy of SnO2 per formula unit, raw PBE
dHf = energy("pristine", False)/16 - R.loc["beta-Sn", "E_Ry"]*RY/4 - E_O2
out["dHf_SnO2_raw_PBE_eV"] = dHf
out["sno2_to_sn_limit_dmuO"] = {"raw": dHf/2, "fitted": (dHf - 2*FIT_SHIFT)/2}
out["ppm_O2_dmuO_800K"] = dmu_O(800, 1e-6)
out["six_decades_800K_eV"] = KB*800*np.log(10**6)/2
# association energy and isolated vacancy
for pbeu in (False, True):
    out.setdefault("association_energy_eV", {})["PBE+U" if pbeu else "PBE"] = (energy("Co_Sn+V_O", pbeu) + energy("pristine", False) - energy("Co_Sn", pbeu) - energy("V_O", False))
for T in (500, 800, 1100):
    for fitted in (True, False):
        mu_O = 0.5*E_O2 + dmu_O(T) + (FIT_SHIFT if fitted else 0.0)
        out.setdefault("E_f_VO_PBE_eV", {}).setdefault(str(T), {})["fitted" if fitted else "raw"] = energy("V_O", False) - energy("pristine", False) + mu_O
out["U_shift_eV"] = {s: energy(s, True) - energy(s, False) for s in ("Co_Sn", "Co_Sn+V_O", "Co_i")}
out["U_effect_relative_to_Co_Sn_eV"] = {s: (energy(s, True) - energy("Co_Sn", True)) - (energy(s, False) - energy("Co_Sn", False)) for s in ("Co_Sn+V_O", "Co_i")}
out["highspin_above_lowspin_eV"] = (E.loc["Co_Sn_highspin", "E_PBEU_Ry"] - E.loc["Co_Sn", "E_PBEU_Ry"]) * RY
json.dump(out, open(f"{RES}/dft_results.json", "w"), indent=1, default=float)

# Table 6 as CSV
lab = {"PBE|fitted": "PBE, fitted", "PBE|raw": "PBE, raw", "PBE+U|fitted": "PBE+U, fitted", "PBE+U|raw": "PBE+U, raw"}
for form in ("Co_i", "Co_Sn+V_O"):
    for pbeu in ("PBE", "PBE+U"):
        r = {"Competing form": form, "Functional": pbeu}
        for T in ("500", "800", "1100"):
            r[f"Air {T} K, fitted (eV)"] = round(out["air"][T][f"{pbeu}|fitted"][form], 2)
            r[f"Air {T} K, raw (eV)"] = round(out["air"][T][f"{pbeu}|raw"][form], 2)
        r["Crossover dmu_O, fitted (eV)"] = round(out["crossover_dmuO"][f"{pbeu}|fitted"][form], 2)
        r["Crossover dmu_O, raw (eV)"] = round(out["crossover_dmuO"][f"{pbeu}|raw"][form], 2)
        rows.append(r)
pd.DataFrame(rows).to_csv(f"{TAB}/Table6_relative_energies_in_air.csv", index=False)
print(json.dumps({k: out[k] for k in ("crossover_dmuO", "association_energy_eV", "U_shift_eV", "highspin_above_lowspin_eV", "sno2_to_sn_limit_dmuO", "ppm_O2_dmuO_800K")}, indent=1, default=float))
