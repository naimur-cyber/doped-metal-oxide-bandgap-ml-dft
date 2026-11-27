"""Group-summed SHAP shares (mean |sum of SHAP per group|) from the out-of-fold SHAP arrays written by ml_validation.py."""
import json, numpy as np, pandas as pd
from paths import FEATURES, RES, ARR
FE=json.load(open(FEATURES))
def grp(f):
    if f.startswith('OHE_Synth_') or f=='Synthesis_Temp(C)': return 'Synthesis route and temperature'
    if f in ('Undoped_Eg_lit','Host_O_per_fu','Host_electron_affinity_eV','Host_eff_mass_e','Ionic_Potential_Host') or f.startswith('OHE_Phase_'): return 'Host / crystal phase'
    if f in ('Conc_1','Log_Conc','Conc_squared') or f.startswith('FE_Conc') or f=='FE_Size_x_Conc': return 'Dopant concentration'
    if f in ('Crystallite_Size_nm','Mixed_Phase'): return 'Microstructure / phase purity'
    if f in ('Ionic_radius_mismatch_rel','EN_difference','Ionic_Potential_Diff','Ox_state_diff','FE_IonicPotential_Ratio'): return 'Dopant–host mismatch'
    return 'Dopant intrinsic'
G=pd.Series({f:grp(f) for f in FE}); out={}
for k in ['grouped','random']:
    S=np.load(f'{ARR}/shap_{k}.npy'); rows={}
    for g in G.unique():
        cols=[i for i,f in enumerate(FE) if G[f]==g]; rows[g]=float(np.abs(S[:,cols].sum(1)).mean())
    tot=sum(rows.values()); out[k]={g:dict(abs=v,share=100*v/tot) for g,v in rows.items()}
json.dump(dict(shares=out,counts=G.value_counts().to_dict(),groups=G.to_dict()),open(f'{RES}/shap_summary2.json','w'),indent=1)
print({g:(round(out['grouped'][g]['share'],1),round(out['random'][g]['share'],1)) for g in out['grouped']})
