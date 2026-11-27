"""Within-paper test: can dopant descriptors predict the dopant-induced variation INSIDE a paper?
Target: band gap of each doped row minus the mean of the doped rows of the same paper and host (no baseline, no between-paper offset).
Groups with a single doped row are dropped. Models see dopant descriptors and concentration (also concentration centred within the group), no host/route/phase.
CV: paper-grouped (all rows of a paper held out) and dopant-grouped (all rows of a dopant held out), 5 folds x 4 repetitions.
Reference predictors: zero (no within-paper variation) and a global linear slope in the within-group-centred concentration."""
import os, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from paths import DATASET, FEATURES, RES
FEATS=json.load(open(FEATURES))
d=pd.read_excel(DATASET,'Experimental_Data')
if 'Is_Duplicate_Row' in d.columns: d=d[d.Is_Duplicate_Row==0]
x=d[d.Conc_1>0].reset_index(drop=True); x['grp']=x.Paper_ID.astype(str)+'|'+x.Host
n=x.groupby('grp').Conc_1.transform('size'); x=x[n>=2].reset_index(drop=True)
x['y']=x.Band_Gap_eV-x.groupby('grp').Band_Gap_eV.transform('mean')
x['cc']=x.Conc_1-x.groupby('grp').Conc_1.transform('mean'); x['clc']=x.Log_Conc-x.groupby('grp').Log_Conc.transform('mean')
DOP=[f for f in FEATS if f.startswith('Dopant_') or f in ['Ionic_radius_mismatch_rel','Ox_state_diff','EN_difference','Ionic_Potential_Dopant','Ionic_Potential_Diff','FE_IonicPotential_Ratio','Has_d_electrons','Conc_1','Log_Conc','Conc_squared','FE_Conc_x_EN','FE_Conc_x_IonMismatch','FE_Conc_x_OxDiff']]
COLS=DOP+['cc','clc']; X=x[COLS].fillna(x[COLS].median())
y=x.y.values; r2=lambda yy,p:1-((yy-p)**2).sum()/((yy-yy.mean())**2).sum()
def folds(keys,seed,k=5):
    rng=np.random.RandomState(seed); g=np.array(sorted(set(keys))); rng.shuffle(g); a={p:i%k for i,p in enumerate(g)}; return np.array([a[v] for v in keys])
def ridge_nested(Atr,ytr,Ate,keys):
    fi=folds(keys,0,3); best,bs=None,1e18
    for al in (1,10,100,1000):
        p=np.zeros(len(ytr))
        for j in range(3):
            a,b=fi!=j,fi==j; sc=StandardScaler().fit(Atr[a]); p[b]=Ridge(alpha=al).fit(sc.transform(Atr[a]),ytr[a]).predict(sc.transform(Atr[b]))
        e=((ytr-p)**2).mean()
        if e<bs: bs,best=e,al
    sc=StandardScaler().fit(Atr); return Ridge(alpha=best).fit(sc.transform(Atr),ytr).predict(sc.transform(Ate))
res={'n_rows':int(len(x)),'n_groups':int(x.grp.nunique()),'n_papers':int(x.Paper_ID.nunique()),'n_dopants':int(x.Dopant_1.nunique()),'sd_y':float(y.std()),'zero_R2':float(1-(y**2).sum()/((y-y.mean())**2).sum())}
for cvname,keycol in [('paper','Paper_ID'),('dopant','Dopant_1')]:
    keys=x[keycol].astype(str).values; P={k:np.zeros((4,len(x))) for k in ['zero','linconc','ridge','ET','ETdopant_only']}
    for r in range(4):
        f=folds(keys,r)
        for k in range(5):
            tr,te=f!=k,f==k; ytr=y[tr]
            P['zero'][r,te]=0.0
            sl=np.polyfit(x.cc.values[tr],ytr,1); P['linconc'][r,te]=np.polyval(sl,x.cc.values[te])
            A,B=X.values[tr],X.values[te]
            P['ridge'][r,te]=ridge_nested(A,ytr,B,keys[tr])
            P['ET'][r,te]=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=5,random_state=0,n_jobs=-1).fit(A,ytr).predict(B)
            nc=[c for c in COLS if c not in ('cc','clc','Conc_1','Log_Conc','Conc_squared') and not c.startswith('FE_Conc')]
            P['ETdopant_only'][r,te]=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=5,random_state=0,n_jobs=-1).fit(X[nc].values[tr],ytr).predict(X[nc].values[te])
    out={k:dict(mean=float(np.mean([r2(y,v[i]) for i in range(4)])),sd=float(np.std([r2(y,v[i]) for i in range(4)],ddof=1))) for k,v in P.items()}
    rng=np.random.RandomState(0); pap=x.Paper_ID.values; up=np.unique(pap); idx={p:np.where(pap==p)[0] for p in up}; bs={}
    for k in ['ridge','ET','ETdopant_only','linconc']:
        dz=[];dl=[]
        for _ in range(2000):
            s=np.concatenate([idx[p] for p in rng.choice(up,len(up))])
            dz.append(np.mean([r2(y[s],P[k][r][s])-r2(y[s],P['zero'][r][s]) for r in range(4)])); dl.append(np.mean([r2(y[s],P[k][r][s])-r2(y[s],P['linconc'][r][s]) for r in range(4)]))
        bs[k]=dict(vs_zero=[float(np.mean(dz)),float(np.percentile(dz,2.5)),float(np.percentile(dz,97.5))],vs_linconc=[float(np.mean(dl)),float(np.percentile(dl,2.5)),float(np.percentile(dl,97.5))])
    res[cvname]=dict(r2=out,bootstrap=bs); print(cvname,{k:round(v['mean'],3) for k,v in out.items()},flush=True)
json.dump(res,open(f'{RES}/within_paper_results.json','w'),indent=1); print({k:res[k] for k in ['n_rows','n_groups','n_papers','n_dopants','zero_R2']})
