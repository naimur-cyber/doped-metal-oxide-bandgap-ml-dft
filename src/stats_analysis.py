"""Part 1: host baselines, variance partition, pairs, SnO2:Co table.  Part 2: identity decomposition, crossed effects, covariates, slopes (tie rule), LMM, grey-literature sensitivity."""
import json, warnings, numpy as np, pandas as pd
import os
from paths import DATASET, RES, TAB

warnings.filterwarnings('ignore')
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
d=pd.read_excel(DATASET,'Experimental_Data')
if 'Is_Duplicate_Row' in d.columns: d=d[d.Is_Duplicate_Row==0].reset_index(drop=True)
d['Eg']=d.Band_Gap_eV; d['lit']=d.Delta_Bandgap
b=d[d.Conc_1==0].groupby(['Paper_ID','Host']).Eg.mean().rename('Eg0')
d=d.join(b,on=['Paper_ID','Host']); d['own']=d.Eg-d.Eg0
R={}
und=d[d.Conc_1==0]; dop=d[d.Conc_1>0]; ref=dop.dropna(subset=['Eg0']).copy()
R['counts']=dict(rows=len(d),papers=int(d.Paper_ID.nunique()),undoped=len(und),doped=len(dop),ref_rows=len(ref),ref_papers=int(ref.Paper_ID.nunique()),excl_rows=int(dop.Eg0.isna().sum()),excl_papers=int(dop[dop.Eg0.isna()].Paper_ID.nunique()),labs=int(und.groupby(['Paper_ID','Host']).ngroups))
# --- per-host table
h=[]
for host,g in und.groupby('Host'):
    lab=g.groupby('Paper_ID').Eg.mean()
    h.append(dict(Host=host,lit=float(g.Undoped_Eg_lit.iloc[0]),n_labs=len(lab),median=float(lab.median()),q1=float(lab.quantile(.25)),q3=float(lab.quantile(.75)),offset=float(lab.median()-g.Undoped_Eg_lit.iloc[0]),rows=int((d.Host==host).sum()),papers=int(d[d.Host==host].Paper_ID.nunique())))
R['hosts']=h
# --- three-way variance decomposition on the referenceable rows
tot=ref.lit.var()
ml=smf.mixedlm("lit ~ C(Host)",ref,groups=ref.Paper_ID).fit(reml=True); mo=smf.mixedlm("own ~ C(Host)",ref,groups=ref.Paper_ID).fit(reml=True)
bl,wl=ml.cov_re.iloc[0,0],ml.scale; bo,wo=mo.cov_re.iloc[0,0],mo.scale
host_var=tot-bl-wl
R['decomp']=dict(total_sd_lit=float(np.sqrt(tot)),total_sd_own=float(ref.own.std()),var_removed=float(1-ref.own.var()/tot),
  lit=dict(host=float(host_var/tot),paper=float(bl/tot),within=float(wl/tot)),own_frac_of_lit=dict(host=float(max(ref.own.var()-bo-wo,0)/tot),paper=float(bo/tot),within=float(wo/tot)),
  sd=dict(between_lit=float(np.sqrt(bl)),between_own=float(np.sqrt(bo)),within=float(np.sqrt(wl))),
  icc=dict(lit=float(bl/(bl+wl)),own=float(bo/(bo+wo))),
  host_eta2_lit=float(1-ref.groupby('Host').lit.transform(lambda s:s-s.mean()).pow(2).sum()/((ref.lit-ref.lit.mean())**2).sum()))
# host-median reference
med=und.groupby('Host').Eg.median(); ref['lit_med']=ref.Eg-ref.Host.map(med)
R['decomp']['var_removed_by_host_median']=float(1-ref.lit_med.var()/tot); R['decomp']['sd_hostmed']=float(ref.lit_med.std())
R['decomp']['var_removed_own_vs_hostmed']=float(1-ref.own.var()/ref.lit_med.var())
# --- pairs (doped rows only, same papers with control, both targets)
rows=[]
for (host,dopn),g in dop.groupby(['Host','Dopant_1']):
    gc=g.dropna(subset=['Eg0'])
    if gc.Paper_ID.nunique()<2: continue
    rows.append(dict(pair=f'{host}:{dopn}',n=int(gc.Paper_ID.nunique()),lit=float(gc.groupby('Paper_ID').lit.mean().std()),own=float(gc.groupby('Paper_ID').own.mean().std())))
P=pd.DataFrame(rows).sort_values('lit',ascending=False).reset_index(drop=True); P['ratio']=P.own/P.lit.where(P.lit>0.01)
R['pairs']=P.to_dict('records'); R['pairs_summary']=dict(n=len(P),median_lit=float(P.lit.median()),median_own=float(P.own.median()),worse=int((P.own>P.lit).sum()),wilcoxon_p=float(stats.wilcoxon(P.lit,P.own).pvalue),
   gt04_lit=int((P.lit>0.4).sum()),gt04_own=int((P.own>0.4).sum()))
rng=np.random.RandomState(1); diffs=[np.median((P.own-P.lit).values[rng.randint(0,len(P),len(P))]) for _ in range(5000)]
R['pairs_summary']['median_diff_ci']=[float(np.median(P.own-P.lit)),float(np.percentile(diffs,2.5)),float(np.percentile(diffs,97.5))]
# ratio for 8 largest vs the other 16 (regression to the mean illustration)
R['pairs_summary']['median_ratio_top8']=float(P.ratio[:8].median()); R['pairs_summary']['median_ratio_rest']=float(P.ratio[8:].median())
# --- SnO2:Co table
co=d[(d.Host=='SnO2')&(d.Dopant_1=='Co')]
T=[]
for p,g in co.groupby('Paper_ID'):
    gd=g[g.Conc_1>0]; e0=g.Eg0.dropna().iloc[0] if g.Eg0.notna().any() else np.nan
    T.append(dict(paper=int(p),n=len(gd),cmin=float(gd.Conc_1.min()),cmax=float(gd.Conc_1.max()),Eg0=float(e0) if e0==e0 else None,lit_mean=float(gd.lit.mean()),own_min=float(gd.own.min()) if e0==e0 else None,own_max=float(gd.own.max()) if e0==e0 else None,own_mean=float(gd.own.mean()) if e0==e0 else None,method=str(g.Synthesis_Method_grouped.iloc[0]),temp=float(g['Synthesis_Temp(C)'].iloc[0])))
R['sno2co']=T
c3=co[co.Conc_1>0].dropna(subset=['Eg0'])
R['sno2co_sd']=dict(lit_4papers=float(co[co.Conc_1>0].groupby('Paper_ID').lit.mean().std()),lit_3ctrl=float(c3.groupby('Paper_ID').lit.mean().std()),own_3ctrl=float(c3.groupby('Paper_ID').own.mean().std()))
x=c3[c3.Paper_ID!=c3.groupby('Paper_ID').own.mean().idxmin()]
R['sno2co_sd']['own_excl_lowest']=float(x.groupby('Paper_ID').own.mean().std())
for _p in R['pairs']:
    if _p['ratio']!=_p['ratio']: _p['ratio']=None   # undefined ratio (zero literature-target spread) -> null
json.dump(R,open(f'{RES}/stats_results.json','w'),indent=1,default=float)


# ======================= PART 2 =======================
import json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import statsmodels.formula.api as smf, statsmodels.api as sm
from scipy import stats
d=pd.read_excel(DATASET,'Experimental_Data')
if 'Is_Duplicate_Row' in d.columns: d=d[d.Is_Duplicate_Row==0].reset_index(drop=True)
GREY=sorted(d[d.Source_Type.isin(['SSRN preprint','arXiv preprint','thesis','conference paper'])].Paper_ID.unique().tolist()) if 'Source_Type' in d.columns else []   # non-journal sources, from the dataset's Source_Type column
d['Eg']=d.Band_Gap_eV; d['lit']=d.Delta_Bandgap
b=d[d.Conc_1==0].groupby(['Paper_ID','Host']).Eg.mean().rename('Eg0'); d=d.join(b,on=['Paper_ID','Host'])
d['own']=d.Eg-d.Eg0; d['offset']=d.Eg0-d.Undoped_Eg_lit
R={}
dop=d[d.Conc_1>0]; ref=dop.dropna(subset=['Eg0']).copy()
# paper accounting
R['papers']=dict(total=int(d.Paper_ID.nunique()),with_doped=int(dop.Paper_ID.nunique()),with_control_and_doped=int(ref.Paper_ID.nunique()),doped_no_control=int(dop[dop.Eg0.isna()].Paper_ID.nunique()),with_undoped=int(d[d.Conc_1==0].Paper_ID.nunique()),only_undoped=sorted(set(d.Paper_ID)-set(dop.Paper_ID)),undoped_zero_target=int((d[d.Conc_1==0].lit==0).sum()))
# identity decomposition: lit = offset + own  (doped rows with control)
v=ref.lit.var(); vo=ref.offset.var(); vw=ref.own.var(); cv=ref.offset.cov(ref.own)
ho=ref.groupby('Host').offset.transform('mean'); v_host=ho.var(); v_lab=(ref.offset-ho).var()
R['identity']=dict(var_lit=v,share_offset=vo/v,share_own=vw/v,share_2cov=2*cv/v,share_offset_host=v_host/v,share_offset_within_host=v_lab/v,corr_offset_own=float(ref.offset.corr(ref.own)))
# mixed models: host FE + paper RE (as before) and crossed paper + dopant RE with concentration
ref['dopant']=ref.Dopant_1.astype(str); ref['hd']=ref.Host+':'+ref.dopant; ref['one']=1
def cross(y,fe):
    m=smf.mixedlm(f"{y} ~ {fe}",ref,groups=ref['one'],re_formula='0',vc_formula={'paper':'0+C(Paper_ID)','dopant':'0+C(dopant)'}).fit(reml=True)
    vc=dict(zip(m.model.exog_vc.names,m.vcomp)); return dict(paper=float(vc['paper']),dopant=float(vc['dopant']),resid=float(m.scale))
for y in ['lit','own']:
    c=cross(y,'C(Host) + Conc_1'); tot=ref.lit.var(); R[f'crossed_{y}']={k:v_/tot for k,v_ in c.items()}; R[f'crossed_{y}_raw']=c
# covariates of the undoped baseline (one value per lab)
und=d[d.Conc_1==0].groupby(['Paper_ID','Host']).agg(Eg=('Eg','mean'),route=('Synthesis_Method_grouped','first'),T=('Synthesis_Temp(C)','mean'),size=('Crystallite_Size_nm_ORIGINAL','mean'),phase=('Phase_1','first')).reset_index()
und['lsize']=np.log(und['size']); 
def r2adj(f,df): m=smf.ols(f,df).fit(); return m.rsquared,m.rsquared_adj,len(df)
base=r2adj('Eg ~ C(Host)',und)
cov={}
for name,f,cols in [('route','Eg ~ C(Host) + C(route)',['route']),('temperature','Eg ~ C(Host) + T',['T']),('size','Eg ~ C(Host) + lsize',['lsize']),('phase','Eg ~ C(Host) + C(phase)',['phase'])]:
    df=und.dropna(subset=cols+['Eg']); b0=r2adj('Eg ~ C(Host)',df); r=r2adj(f,df)
    # permutation p for the covariate added to host
    rng=np.random.RandomState(0); obs=r[0]-b0[0]; cnt=0
    for _ in range(2000):
        dd=df.copy()
        for c in cols: dd[c]=dd.groupby('Host')[c].transform(lambda s:rng.permutation(s.values))
        cnt+= (smf.ols(f,dd).fit().rsquared-b0[0])>=obs
    cov[name]=dict(n=int(len(df)),r2_host=b0[0],r2_with=r[0],r2adj_host=b0[1],r2adj_with=r[1],perm_p=float((cnt+1)/2001))
R['baseline_covariates']=dict(host_only=dict(r2=base[0],r2adj=base[1],n=base[2]),added=cov)
# magnitude-aware slope model: random intercept+slope per series, fixed slope in eV per 10 mol%
ser=[]
for (p,h,dp),g in d.groupby(['Paper_ID','Host','Dopant_1']):
    if g.Conc_1.nunique()>=3: ser.append(g.assign(series=f'{p}|{h}|{dp}'))
S=pd.concat(ser); S['c10']=S.Conc_1*10
def lmm(df,label):
    try:
        m=smf.mixedlm("Eg ~ c10",df,groups=df['series'],re_formula='~c10').fit(reml=True,method='lbfgs')
        return dict(slope_per_10mol=float(m.params['c10']),ci=[float(x) for x in m.conf_int().loc['c10']],p=float(m.pvalues['c10']),n_series=int(df.series.nunique()),n_rows=len(df))
    except Exception as e: return dict(error=str(e))
R['lmm_slope']={'all':lmm(S,'all'),'ratio_le_0.3':lmm(S[S.groupby('series').Conc_1.transform('max')<=0.3],'le03'),'doped_only':lmm(S[S.Conc_1>0].groupby('series').filter(lambda g:g.Conc_1.nunique()>=3),'do')}
# robust magnitude summary: shift at the highest concentration relative to the paper's own control (series with control)
last=[]
for s_,g in S.groupby('series'):
    if (g.Conc_1==0).any(): gg=g.sort_values('Conc_1'); last.append((gg.Eg.iloc[-1]-gg.Eg.iloc[0],gg.Conc_1.iloc[-1]))
last=np.array(last); R['shift_at_max']=dict(n=len(last),median=float(np.median(last[:,0])),q1=float(np.percentile(last[:,0],25)),q3=float(np.percentile(last[:,0],75)),frac_neg=float((last[:,0]<0).mean()),median_conc_mol=float(np.median(last[:,1])*100))
# slope sign counts with explicit tie rule
def slopes(include_zero,df):
    out=[]
    for (p,h,dp),g in df.groupby(['Paper_ID','Host','Dopant_1']):
        g=g if include_zero else g[g.Conc_1>0]
        if g.Conc_1.nunique()>=3:
            sl=np.polyfit(g.Conc_1,g.Eg,1)[0]; out.append(dict(p=p,host=h,dop=dp,slope=0.0 if abs(sl)<1e-9 else sl,ox=g.Ox_state_diff.iloc[0],maxc=g.Conc_1.max()))
    return pd.DataFrame(out)
from statsmodels.stats.proportion import proportion_confint
def sign_summary(s):
    neg=int((s.slope<0).sum()); zero=int((s.slope==0).sum()); n=len(s); ci=proportion_confint(neg,n,method='wilson')
    pap=s.groupby('p').slope.sum(); pn=int((pap<0).sum()); pz=int((pap==0).sum()); np_=len(pap)
    a=s[s.ox<0]; dn=s[s.ox>0]; iso=s[s.ox==0]
    tab=[[int((a.slope<0).sum()),int((a.slope>=0).sum())],[int((dn.slope<0).sum()),int((dn.slope>=0).sum())]]
    sub=s[s.ox!=0].copy(); sub['acc']=sub.ox<0; sub['neg']=sub.slope<0; obs=sub[sub.acc].neg.mean()-sub[~sub.acc].neg.mean(); rg=np.random.RandomState(0); cnt=0
    for _ in range(10000):
        sh=sub.copy(); sh['acc']=sub.groupby('host').acc.transform(lambda v:rg.permutation(v.values)); cnt+=(sh[sh.acc].neg.mean()-sh[~sh.acc].neg.mean())>=obs
    return dict(n=n,neg=neg,zero=zero,frac=neg/n,ci=[float(ci[0]),float(ci[1])],p=float(stats.binomtest(neg,n,.5).pvalue),p_ties_dropped=float(stats.binomtest(neg,n-zero,.5).pvalue),
        paper_n=np_,paper_neg=pn,paper_zero=pz,paper_p=float(stats.binomtest(pn,np_,.5).pvalue),
        acc=[len(a),tab[0][0]],donor=[len(dn),tab[1][0]],iso=[len(iso),int((iso.slope<0).sum())],fisher_p=float(stats.fisher_exact(tab)[1]),perm_p=float((cnt+1)/10001),
        by_host={h_:[int(len(g)),int((g.slope<0).sum())] for h_,g in s.groupby('host')})
R['slopes']={}
for nm,inc in [('with_control',True),('doped_only',False)]:
    s=slopes(inc,d); R['slopes'][nm]=sign_summary(s)
    if nm=='with_control':
        R['slopes']['ratio_le_0.3']=sign_summary(s[s.maxc<=0.3]); s.to_csv(f'{TAB}/within_paper_slopes_with_control.csv',index=False)
# ---- grey-literature sensitivity: repeat headline statistics without preprints/theses/conference papers
dg=d[~d.Paper_ID.isin(GREY)]; rg_=dg[(dg.Conc_1>0)].dropna(subset=['Eg0'])
sens=dict(papers_removed=len(GREY),rows_removed=int(d.Paper_ID.isin(GREY).sum()),rows_left=len(dg),papers_left=int(dg.Paper_ID.nunique()),ref_rows=len(rg_),var_removed=float(1-rg_.own.var()/rg_.lit.var()),sd_lit=float(rg_.lit.std()),sd_own=float(rg_.own.std()))
mlg=smf.mixedlm("lit ~ C(Host)",rg_,groups=rg_.Paper_ID).fit(reml=True); mog=smf.mixedlm("own ~ C(Host)",rg_,groups=rg_.Paper_ID).fit(reml=True)
sens['between_lit']=float(np.sqrt(mlg.cov_re.iloc[0,0])); sens['between_own']=float(np.sqrt(mog.cov_re.iloc[0,0])); sens['within']=float(np.sqrt(mlg.scale))
sens['host_eta2_share']=float(1-(rg_.lit-rg_.lit.mean()).groupby(rg_.Host).transform(lambda s:s-s.mean()).pow(2).sum()/((rg_.lit-rg_.lit.mean())**2).sum())
sens['slopes']=sign_summary(slopes(True,dg)); R['grey_sensitivity']=sens; R['grey_ids']=GREY

# ===================== additional analyses (external review) =====================
def cross_df(df,y):
    df=df.copy(); df['one']=1
    m=smf.mixedlm(f"{y} ~ C(Host) + Conc_1",df,groups=df['one'],re_formula='0',vc_formula={'paper':'0+C(Paper_ID)','dopant':'0+C(dopant)'}).fit(reml=True)
    vc=dict(zip(m.model.exog_vc.names,m.vcomp)); return dict(paper=float(vc['paper']),dopant=float(vc['dopant']),resid=float(m.scale))
cl=R['crossed_lit_raw']; co_=R['crossed_own_raw']
R['dopant_identity']=dict(lit_var=cl['dopant'],lit_share_of_lit=cl['dopant']/ref.lit.var(),own_var=co_['dopant'],own_share_of_own=co_['dopant']/ref.own.var(),own_share_of_lit=co_['dopant']/ref.lit.var())
npap=ref.groupby('dopant').Paper_ID.nunique(); nhost=ref.groupby('dopant').Host.nunique()
single=npap[npap==1].index.tolist(); R['dopant_ident_counts']=dict(n_dopants=int(len(npap)),single_paper=int(len(single)),multi_host=int((nhost>=2).sum()),rows_single=int(ref.dopant.isin(single).sum()))
sub=ref[~ref.dopant.isin(single)]
cs_l=cross_df(sub,'lit'); cs_o=cross_df(sub,'own')
R['dopant_identity_no_singletons']=dict(n_rows=len(sub),lit=cs_l,own=cs_o,lit_share=cs_l['dopant']/sub.lit.var(),own_share_of_own=cs_o['dopant']/sub.own.var())
ra=ref[ref.Conc_1<=0.3]
R['no_alloy_rows']=dict(n_rows=len(ra),rows_removed=len(ref)-len(ra),var_removed=float(1-ra.own.var()/ra.lit.var()),sd_lit=float(ra.lit.std()),sd_own=float(ra.own.std()),share_offset=float(ra.offset.var()/ra.lit.var()),share_own=float(ra.own.var()/ra.lit.var()))
def series_se(df,include_zero,sig):
    out=[]
    for (p,h,dp),g in df.groupby(['Paper_ID','Host','Dopant_1']):
        g=g if include_zero else g[g.Conc_1>0]
        if g.Conc_1.nunique()>=3:
            c=g.Conc_1.values; sl=np.polyfit(c,g.Eg,1)[0]; sl=0.0 if abs(sl)<1e-9 else sl; se=sig/np.sqrt(((c-c.mean())**2).sum())
            out.append(dict(p=p,slope=sl,se=se,change=sl*(c.max()-c.min())))
    return pd.DataFrame(out)
rob={}
for sig in (0.05,0.10):
    s=series_se(d,True,sig); z=s.slope.abs()/s.se; flip=stats.norm.sf(z); rb=s[z>2]
    rob[f'sigma_{sig}']=dict(n=len(s),mean_flip_prob=float(flip.mean()),n_robust=int(len(rb)),robust_neg=int((rb.slope<0).sum()),robust_pos=int((rb.slope>0).sum()),robust_frac_neg=float((rb.slope<0).mean()),robust_p=float(stats.binomtest(int((rb.slope<0).sum()),len(rb),.5).pvalue))
s=series_se(d,True,0.05)
for thr in (0.05,0.10):
    big=s[s.change.abs()>thr]; rob[f'change_gt_{thr}']=dict(n=len(s),n_big=len(big),neg=int((big.change<0).sum()),pos=int((big.change>0).sum()),frac_neg=float((big.change<0).mean()),p=float(stats.binomtest(int((big.change<0).sum()),len(big),.5).pvalue))
R['sign_robustness']=rob
R['noise_cov']={str(sg):dict(two_cov=float(-2*sg**2),share_of_var_lit=float(-2*sg**2/ref.lit.var()),fraction_of_observed=float((-2*sg**2)/(2*ref.offset.cov(ref.own)))) for sg in (0.05,0.075,0.10)}

json.dump(R,open(f'{RES}/stats2_results.json','w'),indent=1,default=float)
