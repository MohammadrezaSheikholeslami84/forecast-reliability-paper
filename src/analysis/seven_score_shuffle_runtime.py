"""Missing seven-score/four-stage matched shuffles and covariance robustness.

Primary Direct Return H3 protocol only; previously accepted three cells reused.
"""
import time,os,hashlib
START=time.perf_counter();OUT.mkdir(exist_ok=True,parents=True)
MEASURE_NAMES=['ALEATORIC','EPISTEMIC','TOTAL','CALIBRATED_Q75','BOUNDARY_INSTABILITY','MEMBERSHIP_RISK','DOWNSIDE_OVERPRED_Q75']
CELLS=['SELECTION_ONLY','ALLOCATION_ONLY','BOTH','POST_ALLOCATION']
CONFIGS=[(m,c) for m in MEASURE_NAMES for c in CELLS]
ACCEPTED=[('EPISTEMIC','POST_ALLOCATION'),('TOTAL','BOTH'),('BOUNDARY_INSTABILITY','ALLOCATION_ONLY')]
N_PATHS=100;N_PLACEBO=99;BOOT=2000;BLOCK=20;SEED_RANDOMIZATION=20261112
COVS=['LedoitWolf','EWMA','OAS','Sample']
PREP=prepare_replay_inputs(PREFLIGHT,REF);project_cols=exact_project
def one(name,expected=None):
 ps=list(INPUT_ROOT.rglob(name))
 if expected:ps=[p for p in ps if sha_file(p)==expected]
 must(len(ps)==1,'Missing/ambiguous locked source '+name);return ps[0]
rp=one('R21_ALL_DATED_RETURNS.parquet','6232c2bd7c3b3cd4a49fff77275af085738c2e87d2caede6d803adc6b813024e')
wp=one('R21_ALL_STOCK_WEIGHTS.parquet','32082fa5a9aecba7f6b68b9ec944e997e132471cacb89061ad831b3cac654fb5')
pp=one('CONDITIONAL_PLACEBO_FULL_PATHS.npz','4cd2cdac40d5ab15f67e45189feea9c6829c7ca2aa863b66545dec6fb911e2e0')
with np.load(pp,allow_pickle=False) as f:accepted_g=f['gross'].copy();accepted_c=f['cost'].copy()
ret=pd.read_parquet(rp);ret=ret[ret.target.eq('DIRECT_RETURN')&ret.vix_policy.eq(1)]
w=pd.read_parquet(wp,filters=[('target','==','DIRECT_RETURN'),('vix_policy','==',1),('cell','in',CELLS)])
w['dt']=pd.to_datetime(w['dt']).dt.tz_localize(None)
actual={(pd.Timestamp(dt),int(seed),m,c):g.set_index('ticker') for (dt,seed,m,c),g in w.groupby(['dt','seed','measure','cell'])}
del w
clock=REF['clock'][['dt','phase','native_joint_regime']].drop_duplicates('dt').sort_values('dt').reset_index(drop=True);clock['dt']=pd.to_datetime(clock['dt']).dt.tz_localize(None)
must(len(clock)==1566,'Full clock required')
G=np.zeros((28,100,1566));C=np.zeros_like(G)
CG=np.zeros((4,28,1566));CC=np.zeros_like(CG)
CONTROL_G=np.zeros((4,7,1566));CONTROL_C=np.zeros_like(CONTROL_G)
for old,key in enumerate(ACCEPTED):
 ci=CONFIGS.index(key);G[ci]=accepted_g[old];C[ci]=accepted_c[old]
previous={};cov_previous={};control_previous={};rng=np.random.default_rng(SEED_RANDOMIZATION);parity=[];matching=[]
write_json(OUT/'OBSERVED_HARDWARE.json',{'cpu_count':os.cpu_count(),'gpu_requested':False})
def permutations(mu,vol):
 strata=(pd.Series(mu).rank(method='first').to_numpy()>10).astype(int)*2+(pd.Series(vol).rank(method='first').to_numpy()>10).astype(int)
 ix=np.tile(np.arange(20)[:,None],(1,100))
 for s in np.unique(strata):
  pos=np.flatnonzero(strata==s)
  for k in range(1,100):ix[pos,k]=rng.permutation(pos)
 must(np.all(strata[ix]==strata[:,None]),'Stratum crossed')
 must(all(np.array_equal(np.sort(ix[:,k]),np.arange(20)) for k in range(100)),'Not bijective')
 return ix
def turnover(store,key,ts,ww):
 old=store.get(key)
 if old is None:v=np.ones(ww.shape[1])
 else:
  v=sum(abs(ww[j]-old.get(t,np.zeros(ww.shape[1]))) for j,t in enumerate(ts))
  for t,val in old.items():
   if t not in ts:v+=abs(val)
 store[key]={t:ww[j].copy() for j,t in enumerate(ts)}
 return v
def policy_arrays(mu,uz,c0):
 alpha=mu[:,None]-BASE_RHO*max(float(np.median(abs(mu))),1e-4)*uz
 c1=np.zeros_like(alpha);chosen=np.argsort(-alpha,axis=0,kind='stable')[:SELECT_K];c1[chosen,np.arange(alpha.shape[1])[None,:]]=CAP
 mm=np.broadcast_to(mu[:,None],alpha.shape);cc=np.broadcast_to(c0[:,None],alpha.shape)
 return np.stack([mm,mm,alpha,alpha],axis=2),np.stack([cc,c1,cc,c1],axis=2)
for pos,row in clock.iterrows():
 dt=pd.Timestamp(row['dt']);phase=int(row['phase']);ts=PREP['pmap'][dt]
 covs={name:covariance_pit(PREP['close'],dt,ts,name)[0] for name in COVS}
 vol=PREP['close'].loc[PREP['close'].index<dt,ts].tail(21).pct_change(fill_method=None).iloc[1:].std(ddof=1).to_numpy()
 must(np.isfinite(vol).all(),'Past volatility missing');y=realized_h3(PREP['close'],PREP['op'],dt,ts)
 gamma=BASE_GAMMA*(HIGH_VIX_GAMMA_MULT if _vix_gate(PREP['vix_map'][dt],BASE_VIX)>0 else 1.)
 for seed in SEEDS:
  mu=PREP['pred_groups'][(dt,int(seed))].reindex(ts).mu_return.to_numpy(float)
  c0=np.zeros(20);c0[np.argsort(-mu,kind='stable')[:SELECT_K]]=CAP;ix=permutations(mu,vol)
  matching.append({'dt':dt,'seed':seed,'moved_fraction':float(np.mean(ix[:,1:]!=np.arange(20)[:,None]))})
  for mi,measure in enumerate(MEASURE_NAMES):
   first=actual[(dt,int(seed),measure,'SELECTION_ONLY')].reindex(ts)
   uz=first.reliability_z.to_numpy(float);a,cap4=policy_arrays(mu,uz[ix],c0)
   solved,_=solve_policy_bundles(a,covs['LedoitWolf'],gamma,cap4)
   # Reweight uses the same frozen no-reliability control, then projection.
   control=first.baseline_weight.to_numpy(float)
   proposed=control[:,None]*np.exp(np.clip(-BASE_RHO*uz[ix],-12,12));proposed/=proposed.sum(axis=0)
   reweighted=project_cols(proposed,c0)
   for cell,col in [('SELECTION_ONLY',1),('ALLOCATION_ONLY',2),('BOTH',3),('POST_ALLOCATION',None)]:
    ci=CONFIGS.index((measure,cell));saved=actual[(dt,int(seed),measure,cell)].reindex(ts)
    # Each stage's source control may differ only by numerical bundle context.
    if cell=='POST_ALLOCATION':
     ctrl=saved.baseline_weight.to_numpy(float);v=ctrl[:,None]*np.exp(np.clip(-BASE_RHO*uz[ix],-12,12));v/=v.sum(axis=0);ww=project_cols(v,c0)
    else:ww=solved[:,:,col].copy()
    err=float(abs(ww[:,0]-saved.weight.to_numpy(float)).max());must(err<=1e-4,'Original identity weight mismatch')
    must(np.max(abs(saved.realized_h3.to_numpy(float)-y))<5e-10,'Raw price parity')
    must(np.max(abs(uz-saved.reliability_z.to_numpy(float)))<1e-12,'Cross-stage score changed')
    parity.append({'dt':dt,'seed':seed,'measure':measure,'cell':cell,'max_weight_error':err})
    ww[:,0]=saved.weight.to_numpy(float)
    must(np.max(abs(ww.sum(axis=0)-1))<1e-6 and ww.min()>-1e-8 and ww.max()<CAP+1e-6,'Weights infeasible')
    if (measure,cell) not in ACCEPTED:
     turn=turnover(previous,(ci,int(seed),phase),ts,ww)
     G[ci,:,pos]+=y@ww/len(SEEDS);C[ci,:,pos]+=ONEWAY_BP/1e4*turn/len(SEEDS)
    # New covariance audit: actual policies only, not a second null search.
   for ki,name in enumerate(COVS):
    aa,cp=policy_arrays(mu,uz[:,None],c0)
    z=solved[:,0,:] if ki==0 else solve_masked_mvo(aa[:,0,:],covs[name],np.full(4,gamma),cp[:,0,:])
    # Preserve each score's own paired four-column control, including the
    # original finite-tolerance numerical stopping context.
    tc=turnover(control_previous,(ki,mi,int(seed),phase),ts,z[:,0,None]);CONTROL_G[ki,mi,pos]+=y@z[:,0]/len(SEEDS);CONTROL_C[ki,mi,pos]+=ONEWAY_BP/1e4*tc[0]/len(SEEDS)
    v=z[:,0]*np.exp(np.clip(-BASE_RHO*uz,-12,12));v/=v.sum();post=project_cols(v,c0)
    for cell,col in [('SELECTION_ONLY',1),('ALLOCATION_ONLY',2),('BOTH',3),('POST_ALLOCATION',None)]:
     ci=CONFIGS.index((measure,cell));ww=(post if col is None else z[:,col]).copy()
     if ki==0:ww=actual[(dt,int(seed),measure,cell)].reindex(ts).weight.to_numpy(float)
     turn=turnover(cov_previous,(ki,ci,int(seed),phase),ts,ww[:,None]);CG[ki,ci,pos]+=y@ww/len(SEEDS);CC[ki,ci,pos]+=ONEWAY_BP/1e4*turn[0]/len(SEEDS)
 if (pos+1)%50==0:
  pd.DataFrame(parity).to_csv(OUT/'ACTUAL_WEIGHT_PARITY_CHECKPOINT.csv',index=False)
  np.savez_compressed(OUT/'CHECKPOINT.npz',gross=G,cost=C,cov_gross=CG,cov_cost=CC,completed_dates=pos+1)
  write_json(OUT/'PROGRESS.json',{'dates':pos+1,'required':1566,'seconds':time.perf_counter()-START});print('Seven-score completion',pos+1,'/1566',flush=True)
for ci,(m,c) in enumerate(CONFIGS):
 exp=ret[ret.measure.eq(m)&ret.cell.eq(c)].groupby('dt')[['gross_h3','net_h3_turnover']].mean().reindex(clock['dt'])
 must(np.max(abs(G[ci,0]-exp.gross_h3.to_numpy()))<5e-10,'Actual gross path changed')
 must(np.max(abs(G[ci,0]-C[ci,0]-exp.net_h3_turnover.to_numpy()))<5e-10,'Actual cost path changed')
for old,key in enumerate(ACCEPTED):
 ci=CONFIGS.index(key);must(np.array_equal(G[ci],accepted_g[old]) and np.array_equal(C[ci],accepted_c[old]),'Accepted paths changed')
np.savez_compressed(OUT/'ALL_SEVEN_SHUFFLE_PATHS.npz',gross=G,cost=C)
np.savez_compressed(OUT/'ALL_SEVEN_COVARIANCE_PATHS.npz',gross=CG,cost=CC,control_gross=CONTROL_G,control_cost=CONTROL_C)
pd.DataFrame(parity).to_csv(OUT/'ACTUAL_WEIGHT_PARITY.csv.gz',index=False,compression='gzip');pd.DataFrame(matching).to_csv(OUT/'MATCHING_COVERAGE.csv',index=False)
REGS=['LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']
masks={'ALL':np.ones(1566,bool)};masks.update({s:clock.native_joint_regime.eq(s).to_numpy() for s in REGS});masks.update({f'YEAR_{year}':clock['dt'].dt.year.eq(year).to_numpy() for year in range(2019,2026)})
masks['COVID_20200220_20200324']=clock['dt'].between('2020-02-20','2020-03-24').to_numpy()
masks['PAPER_COVID_20200219_20200323']=clock['dt'].between('2020-02-19','2020-03-23').to_numpy();masks['PAPER_2022_SELLOFF_20220103_20221014']=clock['dt'].between('2022-01-03','2022-10-14').to_numpy()
vp=np.array([PREP['vix_map'][pd.Timestamp(dt)] for dt in clock['dt']]);masks['HIGH_VIX_BAND_080_095']=(vp>=.8)&(vp<.95);masks['EXTREME_VIX_GE_095']=vp>=.95
phase=clock.phase.to_numpy()
def metrics(x,mask,contiguous=True,phase_ids=None):
 xx=x[mask];ph=phase[mask] if phase_ids is None else phase_ids[mask];n=len(xx);k=max(1,int(np.ceil(.05*n)))
 means=xx.mean(axis=-1);variance=xx.var(axis=-1);sr=[];sortino=[];cum=[];dd=[];ann=[]
 for j in sorted(np.unique(ph)):
  a=xx[ph==j];sd=a.std(ddof=1);sr.append(np.sqrt(84)*a.mean()/max(sd,1e-15));down=np.sqrt(np.mean(np.minimum(a,0.)**2));sortino.append(np.sqrt(84)*a.mean()/down if down>0 else np.nan)
  wealth=np.r_[1.,np.cumprod(1+a)];cum.append(wealth[-1]-1);dd.append(np.min(wealth/np.maximum.accumulate(wealth)-1));ann.append(sd*np.sqrt(84))
 return {'n_dates':n,'mean_h3':means,'ce_gamma2':means-variance,'es5':np.sort(xx)[:k].mean(),'sharpe':np.mean(sr),'sortino':np.nanmean(sortino),'annualized_volatility':np.mean(ann),'cumulative_return':np.mean(cum) if contiguous else np.nan,'max_drawdown':min(dd) if contiguous else np.nan,'path_metric_status':'VALID' if contiguous else 'NOT_COMPARABLE_NONCONTIGUOUS_STATE'}
noncontig=set(REGS+['HIGH_VIX_BAND_080_095','EXTREME_VIX_GE_095'])
rows=[];comparisons=[]
for ci,(m,c) in enumerate(CONFIGS):
 for fee in ['FIXED_6BP','TURNOVER_3BP']:
  net=G[ci]-(.0006 if fee=='FIXED_6BP' else C[ci])
  for scope,mask in masks.items():
   must(mask.sum()>3,'Insufficient scope')
   vals=[metrics(path,mask,scope not in noncontig) for path in net]
   for k,v in enumerate(vals):rows.append(dict(measure=m,cell=c,fee=fee,scope=scope,permutation=k,**v))
   v=vals[0];record={'measure':m,'cell':c,'fee':fee,'scope':scope,'n_dates':int(mask.sum()),'n_shuffles':99,'sr_wins_of_99':int(sum(z['sharpe']<v['sharpe'] for z in vals[1:])),'path_metric_status':v['path_metric_status']}
   for key in ['sharpe','mean_h3','cumulative_return','ce_gamma2','es5','sortino','annualized_volatility','max_drawdown']:
    avg=float(np.mean([z[key] for z in vals[1:]]));record.update({key+'_actual':v[key],key+'_mean_shuffle':avg,'delta_'+key:v[key]-avg})
   comparisons.append(record)
pd.DataFrame(rows).to_csv(OUT/'ALL_SEVEN_SHUFFLE_FINANCIAL_METRICS.csv.gz',index=False,compression='gzip');pd.DataFrame(comparisons).to_csv(OUT/'ALL_SEVEN_ACTUAL_VS_SHUFFLE_COMPARISONS.csv',index=False)
covrows=[]
for ki,name in enumerate(COVS):
 for fee in ['FIXED_6BP','TURNOVER_3BP']:
  for scope,mask in masks.items():
   for ci,(m,c) in enumerate(CONFIGS):
    mi=MEASURE_NAMES.index(m);baseline=CONTROL_G[ki,mi]-(.0006 if fee=='FIXED_6BP' else CONTROL_C[ki,mi]);b=metrics(baseline,mask,scope not in noncontig)
    net=CG[ki,ci]-(.0006 if fee=='FIXED_6BP' else CC[ki,ci]);v=metrics(net,mask,scope not in noncontig);z={'covariance':name,'measure':m,'cell':c,'fee':fee,'scope':scope,**v}
    for key in ['sharpe','mean_h3','cumulative_return','ce_gamma2','es5','sortino','annualized_volatility','max_drawdown']:z[key+'_control']=b[key];z['delta_'+key]=v[key]-b[key]
    covrows.append(z)
pd.DataFrame(covrows).to_csv(OUT/'ALL_SEVEN_COVARIANCE_FINANCIAL_COMPARISONS.csv',index=False)
# Paired temporal inference for Sharpe and mean H3 return, all 28 policies.
tests=[];brng=np.random.default_rng(20261114)
for ci,(m,c) in enumerate(CONFIGS):
 for fee in ['FIXED_6BP','TURNOVER_3BP']:
  net=G[ci]-(.0006 if fee=='FIXED_6BP' else C[ci])
  for scope in ['ALL']+REGS:
   mask=masks[scope];vals=[metrics(path,mask,False) for path in net];point=np.array([vals[0]['sharpe']-np.mean([v['sharpe'] for v in vals[1:]]),vals[0]['mean_h3']-np.mean([v['mean_h3'] for v in vals[1:]])]);draw=[]
   for b in range(2000):
    starts=brng.integers(0,1566,79);ix=((starts[:,None]+np.arange(20))%1566).ravel()[:1566];ix=ix[mask[ix]]
    if len(ix)<10 or any(np.sum(phase[ix]==p)<2 for p in range(3)):continue
    k=int(brng.integers(1,100));a=net[0,ix];z=net[k,ix];sa=[];sz=[]
    for p in range(3):
     aa=a[phase[ix]==p];zz=z[phase[ix]==p];sa.append(np.sqrt(84)*aa.mean()/max(aa.std(ddof=1),1e-15));sz.append(np.sqrt(84)*zz.mean()/max(zz.std(ddof=1),1e-15))
    draw.append([np.mean(sa)-np.mean(sz),a.mean()-z.mean()])
   draw=np.array(draw)
   for j,key in enumerate(['SHARPE','MEAN_H3']):tests.append({'measure':m,'cell':c,'fee':fee,'scope':scope,'metric':key,'estimate':point[j],'ci_low':np.quantile(draw[:,j],.025),'ci_high':np.quantile(draw[:,j],.975),'p':(1+np.sum(abs(draw[:,j]-point[j])>=abs(point[j])))/(1+len(draw)),'valid_bootstrap_replicates':len(draw)})
tests=pd.DataFrame(tests);tests['p_holm']=np.nan
from statsmodels.stats.multitest import multipletests
for key,idx in tests.groupby('metric').groups.items():tests.loc[idx,'p_holm']=multipletests(tests.loc[idx,'p'],method='holm')[1]
tests.to_csv(OUT/'ALL_SEVEN_SHARPE_RETURN_TEMPORAL_INFERENCE.csv',index=False)
must(len(rows)==28*100*len(masks)*2,'Financial coverage');must(len(tests)==28*2*5*2,'Inference coverage')
write_json(OUT/'COMPLETENESS.json',{'status':'COMPLETE_PENDING_INDEPENDENT_VALIDATION','target':'DIRECT_RETURN','dates':1566,'seeds':list(SEEDS),'measures':MEASURE_NAMES,'stages':CELLS,'n_shuffles':99,'financial_rows':len(rows),'comparisons':len(comparisons),'covariance_rows':len(covrows),'inference_rows':len(tests),'reused_accepted_configs':ACCEPTED,'accepted_paths_bitwise_reuse':True,'max_weight_parity_error':max(v['max_weight_error'] for v in parity),'weight_tolerance_unchanged':1e-4,'scope_names':list(masks),'covariance_estimators':COVS,'costs':['FIXED_6BP','TURNOVER_3BP'],'elapsed_seconds':time.perf_counter()-START,'publication_gate':'CLOSED_PENDING_VALIDATION','confirmatory':False,'limitations':'Primary Direct Return only; matching approximate; descriptive comparisons in additional windows; no new model training; noncontiguous state cumulative returns are NOT_COMPARABLE.'})
print('COMPLETE: seven-score shuffle / covariance atlas',flush=True)
