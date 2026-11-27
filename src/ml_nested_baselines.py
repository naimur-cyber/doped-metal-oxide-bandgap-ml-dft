"""Nested, paper-grouped tuning of simple/hierarchical baselines (run: python ml_nested_baselines.py; needs ml_validation.py in the same folder and out/oof_*_grouped.npy)."""
import json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'ml_validation.py')).read().split("res={}")[0])   # reuse data prep, prep(), folds(), r2()
def inner_folds(df,k=3,seed=0):
    rng=np.random.RandomState(seed); g=df.Paper_ID.unique(); rng.shuffle(g); a={p:i%k for i,p in enumerate(g)}; return df.Paper_ID.map(a).values
def fit_predict(kind,par,Atr,ytr,Ate,htr,hte,dtr,dte):
    if kind.startswith('ridge'):
        cols=SUB[kind]; Atr=Atr[cols]; Ate=Ate[cols]; sc=StandardScaler().fit(Atr); m=Ridge(alpha=par).fit(sc.transform(Atr),ytr); return m.predict(sc.transform(Ate))
    if kind=='ETreg':
        m=ExtraTreesRegressor(n_estimators=150,min_samples_leaf=par[0],max_features=par[1],random_state=0,n_jobs=-1).fit(Atr,ytr); return m.predict(Ate)
    if kind=='shrink':   # host mean + shrunken dopant-within-host effect
        hm=ytr.groupby(htr).mean(); res=ytr-htr.map(hm); key=htr+'|'+dtr; kt=key; g=res.groupby(kt).agg(['sum','count'])
        eff=g['sum']/(g['count']+par); ke=hte+'|'+dte
        return (hte.map(hm).fillna(ytr.mean())+ke.map(eff).fillna(0)).values
def G_(f):
    if f.startswith('OHE_Synth_') or f=='Synthesis_Temp(C)': return 'syn'
    if f in ('Undoped_Eg_lit','Host_O_per_fu','Host_electron_affinity_eV','Host_eff_mass_e','Ionic_Potential_Host') or f.startswith('OHE_Phase_'): return 'host'
    if f in ('Conc_1','Log_Conc','Conc_squared') or f.startswith('FE_Conc') or f=='FE_Size_x_Conc': return 'conc'
    if f in ('Crystallite_Size_nm','Mixed_Phase'): return 'micro'
    if f in ('Ionic_radius_mismatch_rel','EN_difference','Ionic_Potential_Diff','Ox_state_diff','FE_IonicPotential_Ratio'): return 'mis'
    return 'dop'
SUB={'ridge':ALL,'ridge_hostroute':[f for f in ALL if G_(f) in ('host','syn','micro')],'ridge_hostdopant':[f for f in ALL if G_(f) in ('host','dop','mis','conc')],'ridge_hostonly':[f for f in ALL if G_(f)=='host']}
grids={'ridge':[0.1,1,10,100,1000],'ridge_hostroute':[0.1,1,10,100,1000],'ridge_hostdopant':[0.1,1,10,100,1000],'ridge_hostonly':[0.1,1,10,100,1000],'ETreg':[(l,f) for l in (2,5,10,20) for f in (0.3,1.0)],'shrink':[0.5,2,8,32]}
def nested(df,target,reps=4):
    y=df[target].values; out={k:np.zeros((reps,len(df))) for k in grids}; chosen={k:[] for k in grids}
    for r in range(reps):
        f=folds(df,True,r)
        for k_ in range(5):
            tr,te=df[f!=k_],df[f==k_]; A,B=prep(tr,te,ALL); ytr=tr[target]; htr,hte=tr.Host.astype(str),te.Host.astype(str); dtr,dte=tr.Dopant_1.astype(str),te.Dopant_1.astype(str)
            fi=inner_folds(tr,3,r)
            for kind,grid in grids.items():
                sc=[]
                for par in grid:
                    p=np.zeros(len(tr))
                    for j in range(3):
                        a,b=fi!=j,fi==j
                        p[b]=fit_predict(kind,par,A[a],ytr[a],A[b],htr[a],htr[b],dtr[a],dtr[b])
                    sc.append(((ytr.values-p)**2).mean())
                best=grid[int(np.argmin(sc))]; chosen[kind].append(str(best))
                out[kind][r,f==k_]=fit_predict(kind,best,A,ytr,B,htr,hte,dtr,dte)
    return y,out,chosen
res={}
d['dopant']=d.Dopant_1.astype(str)
own=d[(d.Conc_1>0)&d.Eg0.notna()].reset_index(drop=True)
for nm,df,t in [('lit',d,'Delta_Bandgap'),('own',own,'own')]:
    y,o,ch=nested(df,t); res[nm]={k:dict(mean=float(np.mean([r2(y,v[i]) for i in range(4)])),sd=float(np.std([r2(y,v[i]) for i in range(4)],ddof=1)),chosen=pd.Series(ch[k]).value_counts().to_dict()) for k,v in o.items()}
    np.save(f'{ARR}/nestedrep_{nm}.npy',o,allow_pickle=True); print(nm,{k:round(v['mean'],3) for k,v in res[nm].items()},flush=True)
    # bootstrap vs host mean (host mean oof from ml_results run)
    bsl=np.load(f'{ARR}/oofrep_{"lit" if nm=="lit" else "own"}_grouped.npy',allow_pickle=True).item()
    rng=np.random.RandomState(0); pap=df.Paper_ID.values; up=np.unique(pap); idx={p:np.where(pap==p)[0] for p in up}; bs={}
    for k,v in o.items():
        ds=[]; dg=[]
        for _ in range(2000):
            s=np.concatenate([idx[p] for p in rng.choice(up,len(up))]); ds.append(np.mean([r2(y[s],v[r][s])-r2(y[s],bsl['host'][r][s]) for r in range(4)])); dg.append(np.mean([r2(y[s],v[r][s])-r2(y[s],bsl['glob'][r][s]) for r in range(4)]))
        bs[k]=dict(vs_host=[float(np.mean(ds)),float(np.percentile(ds,2.5)),float(np.percentile(ds,97.5))],vs_glob=[float(np.mean(dg)),float(np.percentile(dg,2.5)),float(np.percentile(dg,97.5))])
    res[nm]['bootstrap']=bs
# single-repetition bootstrap for the headline ensembles (repetition 0 only)
def single_rep():
    out={}
    for nm,df,t,key in [('lit',d,'Delta_Bandgap','lit_grouped'),('own',own,'own','own_grouped')]:
        y,oof=run(df,t,True,reps=1,spec=('ET','GB'))
        sb={k:v[0] for k,v in oof.items()}; rng=np.random.RandomState(1); pap=df.Paper_ID.values; up=np.unique(pap); idx={p:np.where(pap==p)[0] for p in up}; o={}
        for a in ['ET','GB']:
            ds=[];dg=[]
            for _ in range(2000):
                s=np.concatenate([idx[p] for p in rng.choice(up,len(up))]); ds.append(r2(y[s],sb[a][s])-r2(y[s],sb['host'][s])); dg.append(r2(y[s],sb[a][s])-r2(y[s],sb['glob'][s]))
            o[a]=dict(r2=float(r2(y,sb[a])),vs_host=[float(np.mean(ds)),float(np.percentile(ds,2.5)),float(np.percentile(ds,97.5))],vs_glob=[float(np.mean(dg)),float(np.percentile(dg,2.5)),float(np.percentile(dg,97.5))])
        o['host_r2']=float(r2(y,sb['host'])); out[nm]=o
    return out
res['single_rep']=single_rep()
json.dump(res,open(f'{RES}/ml2_results.json','w'),indent=1); print(json.dumps(res['single_rep'],indent=1))
