"""Exact ex-post compound-wealth accounting plus stock-contribution tail risk.

The policy-prefix/control-suffix convention reconciles terminal wealth. It is
an accounting convention, not a causal or deployable per-stock intervention.
"""
from pathlib import Path
import json,os,time
import numpy as np,pandas as pd
START=time.perf_counter()
ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('ATLAS_OUTPUT',str(ROOT/'ALL_RESEARCH_RESULTS_20261111/18_COMPLETE_STOCK_MECHANISM_ATLAS')))
assert json.loads((OUT/'COMPLETENESS_AND_RECONCILIATION.json').read_text())['status']=='PASS_SAVED_LEDGER_ACCOUNTING_AND_PATH_REPLAY'
SCOPES=pd.read_csv(OUT/'SCOPE_COVERAGE.csv');STAGES=['SELECTION_ONLY','ALLOCATION_ONLY','BOTH','POST_ALLOCATION']
wealth_rows=[];risk_rows=[];checks=[]
for target in ['DIRECT_RETURN','DIRECT_RANK']:
 for gate in [0,1]:
  block=f'{target}_VIX{gate}';w=pd.read_parquet(OUT/f'STOCK_DATE_FACTORIAL_{block}.parquet');w['dt']=pd.to_datetime(w.dt)
  r=pd.read_parquet(OUT/f'DATED_PORTFOLIO_DIAGNOSTICS_{block}.parquet');r['dt']=pd.to_datetime(r.dt)
  clock=r[['dt','phase','regime']].drop_duplicates().sort_values('dt').reset_index(drop=True);assert len(clock)==1566
  masks={}
  for row in SCOPES.itertuples():
   if row.scope=='ALL':mask=np.ones(1566,bool)
   elif row.scope.startswith('YEAR_'):
    mask=clock.dt.dt.year.eq(int(row.scope[5:9])).to_numpy()
    if '__' in row.scope:mask = mask & clock.regime.eq(row.scope.split('__',1)[1]).to_numpy()
   elif row.scope in set(clock.regime):mask=clock.regime.eq(row.scope).to_numpy()
   elif row.scope=='COVID_20200220_20200324':mask=clock.dt.between('2020-02-20','2020-03-24').to_numpy()
   elif row.scope=='PAPER_COVID_20200219_20200323':mask=clock.dt.between('2020-02-19','2020-03-23').to_numpy()
   elif row.scope=='PAPER_2022_SELLOFF_20220103_20221014':mask=clock.dt.between('2022-01-03','2022-10-14').to_numpy()
   else:mask=clock.regime.eq(row.scope).to_numpy()
   assert int(mask.sum())==row.n_dates
   masks[row.scope]=mask
  phases=clock.phase.to_numpy()
  for measure,g in w.groupby('measure',sort=False):
   rr=r[r.measure==measure].groupby(['dt','cell'])[['gross_h3','net_h3_fixed6bp','net_h3_turnover']].mean()
   for cell in STAGES:
    q=g[['dt','ticker','realized_h3','CONTROL',cell]].copy();q['component']=(q[cell]-q.CONTROL)*q.realized_h3
    # SUM/3 explicitly retains zero contribution when a stock is absent for a seed.
    mat=q.groupby(['dt','ticker']).component.sum().unstack('ticker').reindex(clock.dt).fillna(0)/3
    a=mat.to_numpy();names=list(mat.columns)
    bp=rr.xs(cell,level='cell').reindex(clock.dt);bc=rr.xs('CONTROL',level='cell').reindex(clock.dt)
    assert np.max(abs(a.sum(axis=1)-(bp.gross_h3-bc.gross_h3).to_numpy()))<5e-10
    for scope,mask in masks.items():
     n=int(mask.sum())
     if n==0:continue
     x=a[mask];mu=x.mean(axis=0);k=max(1,int(np.ceil(n*.05)));sd=x.std(axis=0,ddof=1) if n>1 else np.full(len(names),np.nan);es=np.partition(x,k-1,axis=0)[:k].mean(axis=0);var=np.quantile(x,.05,axis=0)
     for j,ticker in enumerate(names):risk_rows.append(dict(target=target,vix_policy=gate,measure=measure,cell=cell,scope=scope,ticker=ticker,n_dates=n,mean_matched_gross_h3_bp=mu[j]*1e4,component_sd_bp=sd[j]*1e4,component_es5_bp=es[j]*1e4,component_var5_bp=var[j]*1e4,interpretation='Seed-mean gross stock contribution, zero on all absent dates; not standalone stock return or additive portfolio risk'))
     scope_status=SCOPES.set_index('scope').loc[scope,'path_status']
     if scope_status!='VALID' or any(np.sum(mask&(phases==p))<2 for p in range(3)):continue
     for fee in ['net_h3_fixed6bp','net_h3_turnover']:
      policy=bp[fee].to_numpy();control=bc[fee].to_numpy();total=np.zeros(len(names));fee_effect=0.;expected=0.
      for phase in range(3):
       ids=np.flatnonzero(mask&(phases==phase));rp=policy[ids];rc=control[ids]
       prefix=np.r_[1.,np.cumprod(1+rp)[:-1]]
       suffix=np.r_[np.cumprod((1+rc)[::-1])[::-1][1:],1.]
       factor=prefix*suffix
       total+=(a[ids]*factor[:,None]).sum(axis=0)/3
       fee_delta=rp-rc-a[ids].sum(axis=1)
       fee_effect+=float(np.dot(fee_delta,factor))/3
       expected+=(np.prod(1+rp)-np.prod(1+rc))/3
      observed=total.sum()+fee_effect;error=abs(observed-expected);assert error<1e-10
      checks.append(dict(target=target,vix_policy=gate,measure=measure,cell=cell,scope=scope,cost_protocol=fee,stock_contribution_pp=total.sum()*100,fee_and_roundoff_contribution_pp=fee_effect*100,actual_minus_control_cumulative_pp=expected*100,reconciliation_error=error))
      for ticker,value in zip(names,total):wealth_rows.append(dict(target=target,vix_policy=gate,measure=measure,cell=cell,scope=scope,cost_protocol=fee,ticker=ticker,terminal_wealth_contribution_pp=value*100,attribution_convention='POLICY_PREFIX_CONTROL_SUFFIX_EX_POST',initial_capital_units=1,causal_interpretation=False))
  print('Exact wealth and stock-risk attribution',block,flush=True)
pd.DataFrame(risk_rows).to_csv(OUT/'STOCK_CONTRIBUTION_RISK_ALL_YEAR_REGIMES.csv.gz',index=False,compression='gzip')
pd.DataFrame(wealth_rows).to_csv(OUT/'STOCK_TERMINAL_WEALTH_ATTRIBUTION_ALL_YEARS.csv.gz',index=False,compression='gzip')
c=pd.DataFrame(checks);c.to_csv(OUT/'TERMINAL_WEALTH_RECONCILIATION.csv',index=False)
report={'status':'PASS_EXACT_EX_POST_WEALTH_ACCOUNTING','stock_risk_rows':len(risk_rows),'stock_terminal_wealth_rows':len(wealth_rows),'portfolio_cost_window_reconciliations':len(c),'max_terminal_wealth_error':float(c.reconciliation_error.max()),'convention':'Policy prefix, control suffix; each H3 phase independently compounded then equal-weight averaged','fees_reported_separately':True,'stock_risk_additive':False,'noncontiguous_wealth_attributions':'NOT_COMPARABLE_NOT_GENERATED; coverage remains explicit','no_training_optimization_or_new_prediction':True,'elapsed_seconds':time.perf_counter()-START}
(OUT/'WEALTH_AND_RISK_RECONCILIATION.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
