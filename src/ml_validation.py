"""Paper-grouped validation, bootstrap over papers and out-of-fold SHAP.
Run: python ml_validation.py  (reads data/Doped_Metal_Oxide_Bandgap_Dataset.xlsx; writes outputs/results/)"""
import json, warnings, numpy as np, pandas as pd, shap
import os
from paths import DATASET, FEATURES, RES, ARR

warnings.filterwarnings('ignore')
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold
FEATS=json.load(open(FEATURES))
d=pd.read_excel(DATASET,'Experimental_Data')
if 'Is_Duplicate_Row' in d.columns: d=d[d.Is_Duplicate_Row==0]   # 16 duplicate rows (papers 18, 263, 217) are excluded
d=d.reset_index(drop=True)
# ---- undo the release-time imputation: values are re-imputed inside each training fold
d.loc[d.Crystallite_Size_Imputed==1,'Crystallite_Size_nm']=np.nan
d.loc[d.Synthesis_Temp_Imputed_v2=='IterativeImputer','Synthesis_Temp(C)']=np.nan
base=[f for f in FEATS if f!='FE_Size_x_Conc']
und=d[d.Conc_1==0].groupby(['Paper_ID','Host']).Band_Gap_eV.mean().rename('Eg0')
d=d.join(und,on=['Paper_ID','Host']); d['own']=d.Band_Gap_eV-d.Eg0
def prep(tr,te,cols):
    imp=IterativeImputer(max_iter=10,random_state=42)
    A=pd.DataFrame(imp.fit_transform(tr[base]),columns=base,index=tr.index)
    B=pd.DataFrame(imp.transform(te[base]),columns=base,index=te.index)
    for M in (A,B):
        M['Crystallite_Size_nm']=M['Crystallite_Size_nm'].clip(lower=1.0)
        M['FE_Size_x_Conc']=np.log(M['Crystallite_Size_nm'])*M['Log_Conc']
    return A[cols],B[cols]
ALL=FEATS
DOP=[f for f in FEATS if f.startswith('Dopant_') or f in ['Ionic_radius_mismatch_rel','Ox_state_diff','EN_difference','Ionic_Potential_Dopant','Ionic_Potential_Diff','FE_IonicPotential_Ratio','Has_d_electrons','Conc_1','Log_Conc','Conc_squared','FE_Conc_x_EN','FE_Conc_x_IonMismatch','FE_Conc_x_OxDiff']]
def models():
    return {'ET':ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1),
            'GB':GradientBoostingRegressor(n_estimators=300,learning_rate=0.05,max_depth=4,subsample=0.8,random_state=42)}
def folds(df,grouped,seed,k=5):
    rng=np.random.RandomState(seed)
    if grouped:
        g=df.Paper_ID.unique(); rng.shuffle(g); a={p:i%k for i,p in enumerate(g)}
        f=df.Paper_ID.map(a).values
    else:
        f=np.zeros(len(df),int); idx=rng.permutation(len(df))
        for i,j in enumerate(idx): f[j]=i%k
    return f
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def run(df,target,grouped,reps=4,spec=('ET','GB','ETdop')):
    y=df[target].values; oof={s:np.zeros((reps,len(df))) for s in list(spec)+['host','glob']}
    for r in range(reps):
        f=folds(df,grouped,r)
        for k in range(5):
            tr,te=df[f!=k],df[f==k]; ytr=tr[target]
            oof['glob'][r,f==k]=ytr.mean()
            hm=tr.groupby('Host')[target].mean(); oof['host'][r,f==k]=te.Host.map(hm).fillna(ytr.mean()).values
            for s in spec:
                cols=DOP if s=='ETdop' else ALL
                A,B=prep(tr,te,cols); m=models()['GB' if s=='GB' else 'ET']; m.fit(A,ytr); oof[s][r,f==k]=m.predict(B)
    return y,oof
res={}
def summarize(name,df,target,grouped):
    y,oof=run(df,target,grouped); out={}
    for s,v in oof.items():
        rr=[r2(y,v[i]) for i in range(v.shape[0])]; out[s]=dict(mean=float(np.mean(rr)),sd=float(np.std(rr,ddof=1)),reps=[float(x) for x in rr])
    res[name]=out; np.save(f'{ARR}/oofrep_{name}.npy',oof,allow_pickle=True)
    print(name,{s:round(o['mean'],3) for s,o in out.items()},flush=True)
    return y,oof
lit=d.copy()
own=d[(d.Conc_1>0)&d.Eg0.notna()].reset_index(drop=True)
sets={}
sets['lit_random']=summarize('lit_random',lit,'Delta_Bandgap',False)
sets['lit_grouped']=summarize('lit_grouped',lit,'Delta_Bandgap',True)
sets['own_grouped']=summarize('own_grouped',own,'own',True)
# own-target "predict zero" reference
yo=own.own.values; res['own_zero_R2']=float(1-(yo**2).sum()/((yo-yo.mean())**2).sum())
# ---- paired bootstrap over papers (repeat-averaged out-of-fold predictions)
def boot(df,y,oof,a,b,B=2000,seed=0):
    """Paired bootstrap over papers of the difference in R2 averaged over the repetitions (same quantity as the difference of the Table 3 means)."""
    rng=np.random.RandomState(seed); pap=df.Paper_ID.values; up=np.unique(pap); idx={p:np.where(pap==p)[0] for p in up}; R_=oof[a].shape[0]
    ds=[]
    for _ in range(B):
        s=np.concatenate([idx[p] for p in rng.choice(up,len(up))]); ds.append(np.mean([r2(y[s],oof[a][r][s])-r2(y[s],oof[b][r][s]) for r in range(R_)]))
    return [float(np.mean(ds)),float(np.percentile(ds,2.5)),float(np.percentile(ds,97.5))]
bs={}
for nm,df in [('lit_grouped',lit),('own_grouped',own)]:
    y,oof=sets[nm]
    for a in ['ET','GB','ETdop']:
        bs[f'{nm}:{a}-host']=boot(df,y,oof,a,'host'); bs[f'{nm}:{a}-glob']=boot(df,y,oof,a,'glob')
res['bootstrap']=bs; print(bs)
json.dump(res,open(f'{RES}/ml_results.json','w'),indent=1)
# ---- out-of-fold SHAP (GB), grouped vs random folds
def oof_shap(grouped,seed=0):
    f=folds(lit,grouped,seed); S=np.zeros((len(lit),len(ALL))); X=np.zeros_like(S)
    for k in range(5):
        tr,te=lit[f!=k],lit[f==k]; A,B=prep(tr,te,ALL); m=models()['GB']; m.fit(A,tr.Delta_Bandgap)
        S[f==k]=shap.TreeExplainer(m).shap_values(B); X[f==k]=B.values
    return S,X
for nm,g in [('grouped',True),('random',False)]:
    S,X=oof_shap(g); np.save(f'{ARR}/shap_{nm}.npy',S); np.save(f'{ARR}/shapX_{nm}.npy',X)
print('done')
