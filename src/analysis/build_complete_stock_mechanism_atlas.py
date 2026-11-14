"""Read-only extension of saved R21 ledgers. No optimizer/model is executed.

Nonlinear portfolio metrics belong to whole paths, not additive stock pieces.
The factorial decomposition is an algebraic mechanism, not causal identification.
"""
from pathlib import Path
import os,io,json,zipfile,hashlib,time
import numpy as np
import pandas as pd

START=time.perf_counter()
DEFAULT=Path(__file__).resolve().parent/'ALL_RESEARCH_RESULTS_20261111/18_COMPLETE_STOCK_MECHANISM_ATLAS'
OUT=Path(os.environ.get('ATLAS_OUTPUT',str(DEFAULT)));OUT.mkdir(parents=True,exist_ok=True)
ZIP=Path(os.environ.get('RESULTS_ZIP',r'/workspace/Downloads/results (89).zip'))
PREFIX='AI4TS27_R21_RELIABILITY_COMPLETION/'
LOCKS={'R21_ALL_STOCK_WEIGHTS.parquet':'32082fa5a9aecba7f6b68b9ec944e997e132471cacb89061ad831b3cac654fb5','R21_ALL_DATED_RETURNS.parquet':'6232c2bd7c3b3cd4a49fff77275af085738c2e87d2caede6d803adc6b813024e'}
def raw_input(name):
 if ZIP.exists():
  with zipfile.ZipFile(ZIP) as z:b=z.read(PREFIX+name)
 else:
  ps=list(Path('/kaggle/input').rglob(name));assert len(ps)==1,(name,len(ps));b=ps[0].read_bytes()
 assert hashlib.sha256(b).hexdigest()==LOCKS[name],name
 return b

ret=pd.read_parquet(io.BytesIO(raw_input('R21_ALL_DATED_RETURNS.parquet')))
ret['dt']=pd.to_datetime(ret.dt).dt.tz_localize(None)
clock=ret[['dt','phase','regime']].drop_duplicates().sort_values('dt').reset_index(drop=True)
assert len(clock)==1566 and not clock.dt.duplicated().any()
DATES=clock.dt.to_numpy();PH=clock.phase.to_numpy()
MEAS=['ALEATORIC','EPISTEMIC','TOTAL','CALIBRATED_Q75','BOUNDARY_INSTABILITY','MEMBERSHIP_RISK','DOWNSIDE_OVERPRED_Q75']
STAGES=['CONTROL','SELECTION_ONLY','ALLOCATION_ONLY','BOTH','POST_ALLOCATION']
REGS=['LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']
SEEDS=[84210,84211,84212]
masks={'ALL':np.ones(len(clock),bool)}
for y in range(2019,2026):masks[f'YEAR_{y}']=clock.dt.dt.year.eq(y).to_numpy()
masks['COVID_20200220_20200324']=clock.dt.between('2020-02-20','2020-03-24').to_numpy()
for state in REGS+['WARMUP_UNCLASSIFIED']:masks[state]=clock.regime.eq(state).to_numpy()
for y in range(2019,2026):
 for state in REGS+['WARMUP_UNCLASSIFIED']:masks[f'YEAR_{y}__{state}']=(clock.dt.dt.year.eq(y)&clock.regime.eq(state)).to_numpy()
for name,lo,hi in [('PAPER_COVID_20200219_20200323','2020-02-19','2020-03-23'),('PAPER_2022_SELLOFF_20220103_20221014','2022-01-03','2022-10-14')]:masks[name]=clock.dt.between(lo,hi).to_numpy()
NONCONTIG={s for s in masks if any(x in s for x in REGS+['WARMUP_UNCLASSIFIED'])}
scope_rows=[dict(scope=s,n_dates=int(m.sum()),start=str(clock.dt[m].min()) if m.any() else '',end=str(clock.dt[m].max()) if m.any() else '',path_status='NO_OBSERVATIONS' if not m.any() else 'NOT_COMPARABLE_NONCONTIGUOUS_STATE' if s in NONCONTIG else 'VALID') for s,m in masks.items()]
pd.DataFrame(scope_rows).to_csv(OUT/'SCOPE_COVERAGE.csv',index=False)
REASONS={
 'SELECTION_ONLY':'Reliability changes candidate screening; surviving weights also reflect constrained reoptimization. A zero final weight does not identify eligibility by itself.',
 'ALLOCATION_ONLY':'Reliability changes optimizer scores; covariance, budget and caps couple all stock weights. Exact marginal optimizer causes require additional input/KKT evidence.',
 'BOTH':'Joint screening and allocation; total change = selection-only change + allocation-only change + factorial interaction.',
 'POST_ALLOCATION':'Reliability exponentially tilts control weights followed by capped-simplex projection; normalization and the cap redistribute capital.'}
(OUT/'MECHANISM_REASON_LEGEND.json').write_text(json.dumps({'policy_mechanics':REASONS,'stock_specific_eligibility':'NOT_RECORDED_IN_THIS_WEIGHT_LEDGER','optimizer_shadow_prices':'NOT_RECORDED','causal_claim':False,'counterfactual_is_frozen_matched_policy_not_future_selection':True},indent=2))

def metrics(v,mask,contiguous):
 x=v[mask];ph=PH[mask];n=len(x)
 fields=['mean_h3','ce_gamma2','es5','var5','volatility','annualized_volatility','phase_average_annualized_volatility','sharpe','sortino','cumulative_return','annualized_phase_return','max_drawdown']
 d=dict.fromkeys(fields,np.nan);d.update(n_dates=n,n_phase0=int(sum(ph==0)),n_phase1=int(sum(ph==1)),n_phase2=int(sum(ph==2)))
 if not n:d.update(metric_status='NO_OBSERVATIONS',path_status='NO_OBSERVATIONS');return d
 mu=x.mean();var=x.var(ddof=0);k=max(1,int(np.ceil(n*.05)));d.update(mean_h3=mu,ce_gamma2=mu-var,es5=np.sort(x)[:k].mean(),var5=np.quantile(x,.05),volatility=x.std(ddof=1) if n>1 else np.nan,annualized_volatility=x.std(ddof=1)*np.sqrt(84) if n>1 else np.nan)
 sr=[];so=[];av=[];cu=[];dd=[];ar=[];adequate=all(sum(ph==p)>=2 for p in range(3))
 for p in range(3):
  a=x[ph==p]
  if len(a)<2:continue
  sd=a.std(ddof=1);down=np.sqrt(np.mean(np.minimum(a,0)**2));sr.append(np.sqrt(84)*a.mean()/sd if sd>0 else np.nan);so.append(np.sqrt(84)*a.mean()/down if down>0 else np.nan);av.append(sd*np.sqrt(84))
  wealth=np.r_[1.,np.cumprod(1+a)];cu.append(wealth[-1]-1);dd.append((wealth/np.maximum.accumulate(wealth)-1).min());ar.append(wealth[-1]**(84/len(a))-1)
 if adequate:d.update(sharpe=np.mean(sr),sortino=np.nanmean(so),phase_average_annualized_volatility=np.mean(av))
 if adequate and contiguous:d.update(cumulative_return=np.mean(cu),max_drawdown=min(dd),annualized_phase_return=np.mean(ar))
 d.update(metric_status='VALID' if adequate else 'INSUFFICIENT_PHASE_OBSERVATIONS',path_status=('VALID' if contiguous else 'NOT_COMPARABLE_NONCONTIGUOUS_STATE') if adequate else 'INSUFFICIENT_PHASE_OBSERVATIONS')
 return d

fin=[];category_frames=[];named_counts=[];max_error=0.;max_delta_error=0.;max_factor_error=0.;observed_weights=0;wide_rows=0;path_group_rows=[]
raw=raw_input('R21_ALL_STOCK_WEIGHTS.parquet')
for target in ['DIRECT_RETURN','DIRECT_RANK']:
 for gate in [0,1]:
  block=f'{target}_VIX{gate}'
  w=pd.read_parquet(io.BytesIO(raw),filters=[('target','==',target),('vix_policy','==',gate)])
  w['dt']=pd.to_datetime(w.dt).dt.tz_localize(None)
  keys=['dt','seed','fold_id','phase','regime','measure','ticker']
  assert len(w)==3288600 and not w.duplicated(keys+['cell']).any()
  assert set(w.seed)==set(SEEDS) and set(w.measure)==set(MEAS) and set(w.cell)==set(STAGES)
  observed_weights+=len(w)
  max_delta_error=max(max_delta_error,float(abs(w.weight-w.baseline_weight-w.delta_weight).max()))
  assert max_delta_error<1e-12
  wide=w.set_index(keys+['cell']).weight.unstack('cell').reindex(columns=STAGES)
  assert not wide.isna().any().any() and len(wide)==657720
  meta=w[w.cell.eq('CONTROL')].set_index(keys)[['realized_h3','reliability_z']]
  wide=wide.join(meta).reset_index();wide['target']=target;wide['vix_policy']=gate
  wide['uncertainty_percentile_in_candidate_set']=wide.groupby(['dt','seed','measure']).reliability_z.rank(method='average',pct=True)
  wide['selection_weight_component']=wide.SELECTION_ONLY-wide.CONTROL
  wide['allocation_weight_component']=wide.ALLOCATION_ONLY-wide.CONTROL
  wide['joint_weight_interaction']=wide.BOTH-wide.SELECTION_ONLY-wide.ALLOCATION_ONLY+wide.CONTROL
  wide['reweight_weight_component']=wide.POST_ALLOCATION-wide.CONTROL
  for name in ['selection_weight_component','allocation_weight_component','joint_weight_interaction','reweight_weight_component']:wide[name+'_pnl']=wide[name]*wide.realized_h3
  err=abs(wide.selection_weight_component+wide.allocation_weight_component+wide.joint_weight_interaction-(wide.BOTH-wide.CONTROL)).max();max_factor_error=max(max_factor_error,float(err));assert err<1e-12
  wide.to_parquet(OUT/f'STOCK_DATE_FACTORIAL_{block}.parquet',index=False,compression='zstd');wide_rows+=len(wide)
  # Reconcile all dated portfolio returns from weights, not from a category summary.
  w['gross_stock_pnl']=w.weight*w.realized_h3;w['matched_stock_pnl']=w.delta_weight*w.realized_h3
  group=['measure','cell','dt','seed'];observed=w.groupby(group).gross_stock_pnl.sum()
  rr=ret[ret.target.eq(target)&ret.vix_policy.eq(gate)].copy();expected=rr.set_index(group).gross_h3
  assert observed.index.sort_values().equals(expected.index.sort_values())
  err=float(abs(observed.reindex(expected.index)-expected).max());max_error=max(max_error,err);assert err<5e-10
  base=rr[rr.cell.eq('CONTROL')].set_index(['measure','dt','seed']).gross_h3
  observed_delta=w.groupby(group).matched_stock_pnl.sum()
  expected_delta=expected-np.array([base.loc[(m,dt,seed)] for m,c,dt,seed in expected.index])
  err=float(abs(observed_delta.reindex(expected_delta.index)-expected_delta).max());max_error=max(max_error,err);assert err<5e-10
  pp=OUT/f'NAMED_STOCK_BY_YEAR_REGIME_{block}.csv.gz'
  dated=w[~w.cell.eq('CONTROL')].copy();dated['absolute_weight_change']=abs(dated.delta_weight);dated['positive_stock_contribution']=dated.matched_stock_pnl>0;dated['weight_up']=dated.delta_weight>1e-12;dated['weight_down']=dated.delta_weight< -1e-12
  # Signed interaction and all category contributions use every seed-date in the denominator.
  named_parts=[];cats=[]
  for scope,mask in masks.items():
   if not mask.any():continue
   dates=clock.dt[mask];q=dated[dated.dt.isin(dates)];denom=len(dates)*3
   gg=q.groupby(['measure','cell','classification','ticker'],observed=True).agg(sum_gross_contribution=('matched_stock_pnl','sum'),sum_signed_weight_change=('delta_weight','sum'),sum_absolute_weight_change=('absolute_weight_change','sum'),observed_candidate_seed_dates=('ticker','size'),weight_up_seed_dates=('weight_up','sum'),weight_down_seed_dates=('weight_down','sum')).reset_index()
   gg['scope']=scope;gg['target']=target;gg['vix_policy']=gate;gg['full_calendar_seed_dates']=denom;gg['mean_matched_stock_pnl_bp']=gg.sum_gross_contribution/denom*10000;gg['mean_weight_change_pp']=gg.sum_signed_weight_change/denom*100;gg['mean_absolute_weight_change_pp']=gg.sum_absolute_weight_change/denom*100
   named_parts.append(gg)
   cc=q.groupby(['measure','cell','classification'],observed=True).matched_stock_pnl.sum().reset_index();cc['scope']=scope;cc['target']=target;cc['vix_policy']=gate;cc['n_dates']=len(dates);cc['n_seed_dates']=denom;cc['mean_additive_gross_pnl_bp']=cc.matched_stock_pnl/denom*10000;cats.append(cc)
  named=pd.concat(named_parts,ignore_index=True);named.to_csv(pp,index=False,compression='gzip');named_counts.append(len(named));category_frames.append(pd.concat(cats,ignore_index=True))
  # Complete financial paths, both fees; each seed plus the seed-average policy.
  for (measure,cell),g in rr.groupby(['measure','cell']):
   for fee in ['net_h3_fixed6bp','net_h3_turnover']:
    pv=g.pivot(index='dt',columns='seed',values=fee).reindex(clock.dt)
    assert pv.shape==(1566,3) and not pv.isna().any().any()
    for seed in SEEDS+['SEED_MEAN']:
     v=pv.mean(axis=1).to_numpy() if seed=='SEED_MEAN' else pv[seed].to_numpy()
     for scope,mask in masks.items():fin.append(dict(target=target,vix_policy=gate,measure=measure,cell=cell,seed=str(seed),cost_protocol=fee,scope=scope,**metrics(v,mask,scope not in NONCONTIG)))
  # Retain all dated whole-policy diagnostics with names and dates unchanged.
  rr.to_parquet(OUT/f'DATED_PORTFOLIO_DIAGNOSTICS_{block}.parquet',index=False,compression='zstd')
  del w,wide,dated,named,named_parts
  print('Completed saved-ledger drill-down',block,flush=True)

f=pd.DataFrame(fin);metric_cols=['mean_h3','ce_gamma2','es5','var5','volatility','annualized_volatility','phase_average_annualized_volatility','sharpe','sortino','cumulative_return','annualized_phase_return','max_drawdown']
join=['target','vix_policy','measure','seed','cost_protocol','scope'];b=f[f.cell.eq('CONTROL')][join+metric_cols].rename(columns={k:k+'_control' for k in metric_cols})
f=f.merge(b,on=join,how='left',validate='many_to_one')
for col in metric_cols:f['delta_'+col]=f[col]-f[col+'_control']
assert len(f)==2*2*7*5*4*2*len(masks)
f.to_csv(OUT/'ALL_POLICY_FINANCIAL_METRICS_BY_YEAR_REGIME.csv.gz',index=False,compression='gzip')
pd.concat(category_frames,ignore_index=True).to_csv(OUT/'ALL_CATEGORY_GROSS_PNL_BY_YEAR_REGIME.csv.gz',index=False,compression='gzip')
validation={'status':'PASS_SAVED_LEDGER_ACCOUNTING_AND_PATH_REPLAY','new_research':False,'no_training_or_optimization':True,'locked_sources':LOCKS,'targets':['DIRECT_RETURN','DIRECT_RANK'],'vix_modes':[0,1],'reliability_definitions':MEAS,'stages':STAGES,'dates':1566,'seeds':SEEDS,'source_weight_rows_expected':13154400,'source_weight_rows_observed':observed_weights,'stock_factorial_rows':wide_rows,'named_stock_scope_rows':sum(named_counts),'financial_scope_rows_expected':2*2*7*5*4*2*len(masks),'financial_scope_rows_observed':len(f),'scope_count':len(masks),'max_weight_delta_identity_error':max_delta_error,'max_stock_to_saved_portfolio_path_error':max_error,'max_factorial_identity_error':max_factor_error,'source_weight_threshold_unchanged':1e-4,'mechanism_zero_threshold':1e-12,'zero_contributions_in_denominator':True,'risk_metrics_additive_across_stocks':False,'exact_stock_optimizer_cause_available':False,'limitations':['Final position removal is not proof of candidate exclusion.','Covariance/KKT and exact prediction-score changes are not recovered from final weights.','Stock PnL components are gross and additive; cost and nonlinear risk metrics apply to whole portfolio paths.','Cumulative return and drawdown are not investable for noncontiguous states.','No causal superiority or new holdout claim.'],'elapsed_seconds':time.perf_counter()-START}
assert observed_weights==13154400 and wide_rows==2630880
(OUT/'COMPLETENESS_AND_RECONCILIATION.json').write_text(json.dumps(validation,indent=2))
print(json.dumps(validation,indent=2),flush=True)
