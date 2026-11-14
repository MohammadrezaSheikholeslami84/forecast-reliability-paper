"""Restricted, prespecified conditional-score randomization experiment.

Reuses predictions and frozen actual paths; randomized scores alone are new.
"""
import time,os,hashlib
from scipy.stats import norm
import matplotlib.pyplot as plt
BEGIN=time.perf_counter()
N_PLACEBO=99;N_PATHS=N_PLACEBO+1;BOOT=2000;BLOCK=20
SEED_RANDOMIZATION=20261112
CONFIGS=[('EPISTEMIC','POST_ALLOCATION'),('TOTAL','BOTH'),('BOUNDARY_INSTABILITY','ALLOCATION_ONLY')]
PREP=prepare_replay_inputs(PREFLIGHT,REF)
project_cols=exact_project
def unique_content(name,expected=None):
 paths=sorted(INPUT_ROOT.rglob(name))
 if expected:paths=[p for p in paths if sha_file(p)==expected]
 must(len(paths)==1,'Exact source missing/ambiguous: '+name)
 return paths[0]
rp=unique_content('R21_ALL_DATED_RETURNS.parquet','6232c2bd7c3b3cd4a49fff77275af085738c2e87d2caede6d803adc6b813024e')
wp=unique_content('R21_ALL_STOCK_WEIGHTS.parquet')
source=pd.read_parquet(rp)
source=source[source.target.eq('DIRECT_RETURN')&source.vix_policy.eq(1)]
weights=pd.read_parquet(wp,filters=[('target','==','DIRECT_RETURN'),('vix_policy','==',1),('measure','in',[c[0] for c in CONFIGS]),('cell','in',[c[1] for c in CONFIGS])])
weights=weights[[any(m==a and c==b for a,b in CONFIGS) for m,c in zip(weights.measure,weights.cell)]]
weights['dt']=pd.to_datetime(weights.dt).dt.tz_localize(None)
actual={(pd.Timestamp(dt),int(seed),measure,cell):g.set_index('ticker') for (dt,seed,measure,cell),g in weights.groupby(['dt','seed','measure','cell'])}
clock=REF['clock'][['dt','phase','native_joint_regime']].drop_duplicates('dt').sort_values('dt').reset_index(drop=True)
clock['dt']=pd.to_datetime(clock.dt).dt.tz_localize(None)
must(len(clock)==1566,'Complete 1566-date clock required')
G=np.zeros((len(CONFIGS),N_PATHS,len(clock)));C=np.zeros_like(G);AS=np.zeros_like(G)
previous={};matching=[];parity=[];batch_diagnostics=[];rng=np.random.default_rng(SEED_RANDOMIZATION)
write_json(OUT/'OBSERVED_HARDWARE.json',{'cpu_count':os.cpu_count(),'affinity_cpu_count':len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,'gpu_requested':False})

def matched_permutations(mu,vol,rng):
 # Prespecified 2 x 2 bins. These provide approximate matching, not exact
 # conditional independence given continuous forecast/volatility values.
 strata=(pd.Series(mu).rank(method='first').to_numpy()>10).astype(int)*2+(pd.Series(vol).rank(method='first').to_numpy()>10).astype(int)
 ix=np.tile(np.arange(20)[:,None],(1,N_PATHS))
 for group in np.unique(strata):
  positions=np.flatnonzero(strata==group)
  for k in range(1,N_PATHS):ix[positions,k]=rng.permutation(positions)
 must(np.all(strata[ix]==strata[:,None]),'Permutation crossed matching stratum')
 must(all(np.array_equal(np.sort(ix[:,k]),np.arange(20)) for k in range(N_PATHS)),'Permutation not bijective')
 return ix,strata

for pos,r in clock.iterrows():
 dt=pd.Timestamp(r['dt']);tickers=PREP['pmap'][dt]
 cov,_=covariance_pit(PREP['close'],dt,tickers,'LedoitWolf')
 past=PREP['close'].loc[PREP['close'].index<dt,tickers].tail(21).pct_change(fill_method=None).iloc[1:]
 vol=past.std(ddof=1).to_numpy();must(np.isfinite(vol).all(),'Past-only volatility missing')
 y=realized_h3(PREP['close'],PREP['op'],dt,tickers)
 gate=bool(_vix_gate(PREP['vix_map'][dt],BASE_VIX)>0)
 gamma=BASE_GAMMA*(HIGH_VIX_GAMMA_MULT if gate else 1.)
 for seed in SEEDS:
  pred=PREP['pred_groups'][(dt,int(seed))].reindex(tickers);mu=pred.mu_return.to_numpy(float)
  must(np.isfinite(mu).all(),'Forecast missing')
  ix,strata=matched_permutations(mu,vol,rng)
  matching.append({'dt':dt,'seed':seed,'singleton_stocks':int(sum(np.sum(strata==s)==1 for s in np.unique(strata))),'mean_moved_fraction':float(np.mean(ix[:,1:]!=np.arange(20)[:,None]))})
  for ci,(measure,cell) in enumerate(CONFIGS):
   saved=actual[(dt,int(seed),measure,cell)].reindex(tickers)
   must(len(saved)==20 and saved.weight.notna().all(),'Missing frozen actual weights')
   must(np.max(abs(saved.realized_h3.to_numpy(float)-y))<5e-10,'Raw-price parity failure')
   u=saved.reliability_z.to_numpy(float);u=u[ix]
   scale=BASE_RHO*max(float(np.median(np.abs(mu))),1e-4)
   chosen=np.argsort(-mu,kind='stable')[:SELECT_K];c0=np.zeros(20);c0[chosen]=CAP
   if cell=='POST_ALLOCATION':
    control=saved.baseline_weight.to_numpy(float)
    proposed=control[:,None]*np.exp(np.clip(-BASE_RHO*u,-12,12));proposed/=proposed.sum(axis=0)
    result=project_cols(proposed,c0)
   else:
    alpha=mu[:,None]-scale*u
    if cell=='BOTH':
     chosen=np.argsort(-alpha,axis=0,kind='stable')[:SELECT_K];caps=np.zeros_like(alpha)
     caps[chosen,np.arange(N_PATHS)[None,:]]=CAP
    else:caps=np.broadcast_to(c0[:,None],alpha.shape).copy()
    # Original accepted computation jointly solved CONTROL, SELECTION,
    # ALLOCATION, BOTH. Its max-residual stopping check couples those four
    # columns. Preserve that same four-column bundle for EVERY permutation.
    c1=np.zeros_like(alpha)
    selected=np.argsort(-alpha,axis=0,kind='stable')[:SELECT_K]
    c1[selected,np.arange(N_PATHS)[None,:]]=CAP
    mm=np.broadcast_to(mu[:,None],alpha.shape)
    cc=np.broadcast_to(c0[:,None],alpha.shape)
    aa=np.stack([mm,mm,alpha,alpha],axis=2)
    cap4=np.stack([cc,c1,cc,c1],axis=2)
    all_policies,stops=solve_policy_bundles(aa,cov,gamma,cap4)
    result=all_policies[:,:,3 if cell=='BOTH' else 2]
    # Exact-original solver is an independent identity check, not a relaxed
    # tolerance or substitution of saved weights for a failed replay.
    original=solve_masked_mvo(aa[:,0,:],cov,np.full(4,gamma),cap4[:,0,:])
    bundle_error=float(np.max(abs(all_policies[:,0,:]-original)))
    must(bundle_error<1e-10,'Bundle solver differs from original four-column solver')
    if 750<=pos<800:
     previous_batch=solve_masked_mvo(alpha,cov,np.full(N_PATHS,gamma),caps)
     old_error=float(np.max(abs(previous_batch[:,0]-saved.weight.to_numpy(float))))
     batch_diagnostics.append({'dt':dt,'seed':seed,'measure':measure,'cell':cell,'old_100_column_identity_weight_error':old_error,'original_four_column_weight_error':float(np.max(abs(original[:,3 if cell=='BOTH' else 2]-saved.weight.to_numpy(float)))),'new_bundle_vs_original_max_error':bundle_error,'identity_bundle_stop_iteration':int(stops[0])})
   err=float(np.max(abs(result[:,0]-saved.weight.to_numpy(float))))
   if err>1e-4:
    write_json(OUT/'EXACT_PARITY_FAILURE.json',{'date':str(dt),'seed':int(seed),'measure':measure,'cell':cell,'max_weight_error':err,'tolerance':1e-4,'completed_dates':int(pos)})
   must(err<=1e-4,'Actual policy replay weight discrepancy exceeds frozen tolerance')
   parity.append({'dt':dt,'seed':seed,'measure':measure,'cell':cell,'max_weight_error':err})
   # Keep the already accepted actual path byte-for-value; parity above checks
   # the frozen policy formula. Only columns 1..99 are newly evaluated.
   result[:,0]=saved.weight.to_numpy(float)
   must(abs(result.sum(axis=0)-1).max()<1e-6 and result.min()>-1e-8 and result.max()<CAP+1e-6,'Weight feasibility')
   key=(ci,int(seed),int(r.phase));old=previous.get(key)
   if old is None:turn=np.ones(N_PATHS)
   else:
    turn=np.sum([abs(result[j]-old.get(t,np.zeros(N_PATHS))) for j,t in enumerate(tickers)],axis=0)
    for t,v in old.items():
     if t not in tickers:turn+=abs(v)
   previous[key]={t:result[j].copy() for j,t in enumerate(tickers)}
   gross=y@result;cost=ONEWAY_BP/1e4*turn
   G[ci,:,pos]+=gross/len(SEEDS);C[ci,:,pos]+=cost/len(SEEDS)
   AS[ci,:,pos]+=.5*abs(result-saved.baseline_weight.to_numpy(float)[:,None]).sum(axis=0)/len(SEEDS)
 if (pos+1)%50==0:
  np.savez_compressed(OUT/'PLACEBO_CHECKPOINT.npz',gross=G,cost=C,active_share=AS,completed_dates=pos+1)
  write_json(OUT/'PROGRESS.json',{'completed_dates':pos+1,'required_dates':1566,'elapsed_seconds':time.perf_counter()-BEGIN})
  pd.DataFrame(batch_diagnostics).to_csv(OUT/'BATCH_STOPPING_DIAGNOSIS.csv',index=False)
  pd.DataFrame(parity).to_csv(OUT/'ACTUAL_POLICY_FORMULA_PARITY_CHECKPOINT.csv',index=False)
  print('Conditional placebo:',pos+1,'/1566; seconds',round(time.perf_counter()-BEGIN),flush=True)

np.savez_compressed(OUT/'CONDITIONAL_PLACEBO_FULL_PATHS.npz',gross=G,cost=C,active_share=AS)
for ci,(measure,cell) in enumerate(CONFIGS):
 expected=source[source.measure.eq(measure)&source.cell.eq(cell)].groupby('dt')[['gross_h3','net_h3_turnover']].mean().reindex(clock.dt)
 must(expected.notna().all().all(),'Incomplete accepted actual source')
 must(np.max(abs(G[ci,0]-expected.gross_h3.to_numpy()))<5e-10,'Accepted actual gross path changed')
 must(np.max(abs(G[ci,0]-C[ci,0]-expected.net_h3_turnover.to_numpy()))<5e-10,'Accepted actual turnover path changed')
pd.DataFrame(matching).to_csv(OUT/'MATCHING_COVERAGE.csv',index=False)
pd.DataFrame(parity).to_csv(OUT/'ACTUAL_POLICY_FORMULA_PARITY.csv',index=False)
pd.DataFrame(batch_diagnostics).to_csv(OUT/'BATCH_STOPPING_DIAGNOSIS.csv',index=False)
REGIMES=['LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']
scope_masks={'ALL':np.ones(len(clock),bool)}
scope_masks.update({x:clock.native_joint_regime.eq(x).to_numpy() for x in REGIMES})
scope_masks.update({f'YEAR_{y}':clock.dt.dt.year.eq(y).to_numpy() for y in range(2019,2026)})
scope_masks['COVID_20200220_20200324']=clock.dt.between('2020-02-20','2020-03-24').to_numpy()
def economic(x):
 n=x.shape[-1];return np.column_stack([x.mean(axis=-1),x.mean(axis=-1)-x.var(axis=-1),np.sort(x,axis=-1)[:,:max(1,int(np.ceil(.05*n)))].mean(axis=-1)])
summary=[];effects=[]
for ci,(measure,cell) in enumerate(CONFIGS):
 for fee in ['FIXED_6BP','TURNOVER_3BP']:
  x=G[ci]-(.0006 if fee=='FIXED_6BP' else C[ci])
  for scope,mask in scope_masks.items():
   vals=economic(x[:,mask])
   for k,v in enumerate(vals):summary.append({'measure':measure,'cell':cell,'fee':fee,'scope':scope,'permutation':k,'n_dates':int(mask.sum()),'mean_h3':v[0],'ce_gamma2':v[1],'es5':v[2]})
   for j,metric in enumerate(['MEAN_H3','CE','ES5']):
    point=vals[0,j]-vals[1:,j].mean()
    effects.append({'measure':measure,'cell':cell,'fee':fee,'scope':scope,'metric':metric,'actual':vals[0,j],'placebo_mean':vals[1:,j].mean(),'actual_minus_placebo':point,'placebo_mc_se':vals[1:,j].std(ddof=1)/np.sqrt(N_PLACEBO),'permutation_p_upper':(1+int((vals[1:,j]>=vals[0,j]).sum()))/N_PATHS})
pd.DataFrame(summary).to_csv(OUT/'ALL_ACTUAL_AND_PLACEBO_FINANCIAL_RESULTS.csv',index=False)
effect=pd.DataFrame(effects);effect.to_csv(OUT/'CONDITIONAL_RANDOMIZATION_EFFECTS.csv',index=False)
# Temporal paired bootstrap with a resampled null path per draw, retaining
# both calendar dependence and variation among randomized-score paths.
tests=[];brng=np.random.default_rng(20261113)
for ci,(measure,cell) in enumerate(CONFIGS):
 for fee in ['FIXED_6BP','TURNOVER_3BP']:
  x=G[ci]-(.0006 if fee=='FIXED_6BP' else C[ci]);a=x[0]
  for scope in ['ALL']+REGIMES:
   mask=scope_masks[scope];n=len(a);vv=economic(x[:,mask]);point=vv[0]-vv[1:].mean(axis=0);draw=[]
   for _ in range(BOOT):
    st=brng.integers(0,n,int(np.ceil(n/BLOCK)));ix=((st[:,None]+np.arange(BLOCK))%n).ravel()[:n];ix=ix[mask[ix]]
    if len(ix)>=10:
     k=int(brng.integers(1,N_PATHS));draw.append(economic(a[ix][None,:])[0]-economic(x[k,ix][None,:])[0])
   v=np.array(draw)
   for j,metric in enumerate(['MEAN_H3','CE','ES5']):tests.append({'measure':measure,'cell':cell,'fee':fee,'scope':scope,'metric':metric,'estimate':point[j],'ci_low':float(np.quantile(v[:,j],.025)),'ci_high':float(np.quantile(v[:,j],.975)),'p':float((1+(abs(v[:,j]-point[j])>=abs(point[j])).sum())/(1+len(v))),'valid_bootstrap_replicates':len(v)})
tests=pd.DataFrame(tests);tests['p_holm']=np.nan
for metric,idx in tests.groupby('metric').groups.items():
 p=tests.loc[idx,'p'].to_numpy();order=np.argsort(p);adj=np.empty(len(p));run=0.
 for rank,k in enumerate(order):run=max(run,(len(p)-rank)*p[k]);adj[k]=min(1.,run)
 tests.loc[idx,'p_holm']=adj
tests.to_csv(OUT/'PAIRED_TEMPORAL_BOOTSTRAP_HOLM.csv',index=False)
must(len(summary)==3*100*13*2,'Incomplete permutation/scope/fee table')
status={'status':'COMPLETE_PENDING_INDEPENDENT_VALIDATION','target':'DIRECT_RETURN','configs':CONFIGS,'dates':len(clock),'seeds':list(SEEDS),'placebos_per_config':N_PLACEBO,'matching':'date/seed-specific predicted-return median x past-20-session volatility median','matching_is_approximate':True,'regime_tests':'full calendar block resampling before state mask','bootstrap':BOOT,'block':BLOCK,'randomization_seed':SEED_RANDOMIZATION,'summary_rows':len(summary),'elapsed_seconds':time.perf_counter()-BEGIN,'max_actual_weight_parity_error':max(p['max_weight_error'] for p in parity),'ret_source_sha256':sha_file(rp),'weight_source_sha256':sha_file(wp),'publication_gate':'CLOSED_PENDING_INDEPENDENT_VALIDATION','confirmatory':False,'interpretation':'Conditional score reassignment diagnostic on previously inspected 2019-2025 data; not a causal market experiment. Randomization p resolution is 0.01; bootstrap family is adjusted separately per metric across both fees and all three configs/five scopes.'}
write_json(OUT/'SPECIFICITY_COMPLETENESS.json',status);print(json.dumps(status,indent=2),flush=True)
