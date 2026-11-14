"""Unify accepted financial paths, weight diagnostics and all three PnL cohorts.

Read-only accounting. No scientific policy, model, sample or tolerance changes.
"""
from pathlib import Path
import time,zipfile,io,json,hashlib
import numpy as np,pandas as pd
START=time.perf_counter();ROOT=Path(__file__).resolve().parent
BASE=ROOT/'ALL_RESEARCH_RESULTS_20261111/18_COMPLETE_STOCK_MECHANISM_ATLAS'
OUT=ROOT/'ALL_RESEARCH_RESULTS_20261111/19_INTEGRATED_THREE_AXIS_ATLAS';OUT.mkdir(exist_ok=True)
F=pd.read_csv(BASE/'ALL_POLICY_FINANCIAL_METRICS_BY_YEAR_REGIME.csv.gz');F['seed']=F.seed.astype(str)
SC=pd.read_csv(BASE/'SCOPE_COVERAGE.csv')
REGS=['LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']
CATS=['REMOVED','PROMOTED','RETAINED','UNSELECTED'];DIAG=['active_share','turnover_l1','hhi','effective_holdings','selection_overlap','replacement_count','uncertainty_exposure','cap_binding_count','allocation_sensitivity']
ZIP=Path(r'/workspace/Downloads/results (89).zip')
with zipfile.ZipFile(ZIP) as z:raw=z.read('AI4TS27_R21_RELIABILITY_COMPLETION/R21_ALL_STOCK_WEIGHTS.parquet')
assert hashlib.sha256(raw).hexdigest()=='32082fa5a9aecba7f6b68b9ec944e997e132471cacb89061ad831b3cac654fb5'
rows=[];summaries=[];checks=[];event_count=0;unselected_residual_max=0.
for target in ['DIRECT_RETURN','DIRECT_RANK']:
 for gate in [0,1]:
  block=f'{target}_VIX{gate}'
  rr=pd.read_parquet(BASE/f'DATED_PORTFOLIO_DIAGNOSTICS_{block}.parquet');rr['dt']=pd.to_datetime(rr.dt)
  clock=rr[['dt','phase','regime']].drop_duplicates().sort_values('dt').reset_index(drop=True);assert len(clock)==1566
  masks={}
  for a in SC.itertuples():
   if a.scope=='ALL':m=np.ones(1566,bool)
   elif a.scope.startswith('YEAR_'):
    m=clock.dt.dt.year.eq(int(a.scope[5:9])).to_numpy()
    if '__' in a.scope:m=m & clock.regime.eq(a.scope.split('__',1)[1]).to_numpy()
   elif a.scope=='COVID_20200220_20200324':m=clock.dt.between('2020-02-20','2020-03-24').to_numpy()
   elif a.scope=='PAPER_COVID_20200219_20200323':m=clock.dt.between('2020-02-19','2020-03-23').to_numpy()
   elif a.scope=='PAPER_2022_SELLOFF_20220103_20221014':m=clock.dt.between('2022-01-03','2022-10-14').to_numpy()
   else:m=clock.regime.eq(a.scope).to_numpy()
   assert m.sum()==a.n_dates;masks[a.scope]=m
  w=pd.read_parquet(io.BytesIO(raw),filters=[('target','==',target),('vix_policy','==',gate),('cell','!=','CONTROL')]);w['dt']=pd.to_datetime(w.dt)
  assert len(w)==2630880
  w['p_stock']=w.weight*w.realized_h3;w['c_stock']=w.baseline_weight*w.realized_h3;w['d_stock']=w.delta_weight*w.realized_h3
  w['calendar_year']=w.dt.dt.year
  # This is a same-date policy/control position status, not a previous-sleeve exit.
  roles=w.classification.astype(str).to_numpy(copy=True)
  retained=w.classification.eq('RETAINED').to_numpy()
  roles[retained&(w.delta_weight.to_numpy()>1e-12)]='RETAINED_INCREASE'
  roles[retained&(w.delta_weight.to_numpy()< -1e-12)]='RETAINED_REDUCTION'
  roles[retained&(abs(w.delta_weight.to_numpy())<=1e-12)]='RETAINED_UNCHANGED'
  w['position_action']=roles;w['market_return_squared']=w.realized_h3**2;w['market_positive']=w.realized_h3>0
  subset=w[~w.classification.eq('UNSELECTED')].copy()
  group=['calendar_year','regime','measure','cell','position_action','ticker']
  for seed in [84210,84211,84212,'POOLED_SEEDS']:
   q=subset if seed=='POOLED_SEEDS' else subset[subset.seed.eq(seed)]
   g=q.groupby(group,observed=True).agg(n_action_observations=('dt','size'),mean_subsequent_stock_h3=('realized_h3','mean'),stock_return_sum=('realized_h3','sum'),stock_return_square_sum=('market_return_squared','sum'),positive_stock_observations=('market_positive','sum'),mean_policy_weight=('weight','mean'),mean_control_weight=('baseline_weight','mean'),mean_delta_weight=('delta_weight','mean'),gross_contribution_sum=('d_stock','sum'),mean_reliability_z=('reliability_z','mean')).reset_index()
   # Include all calendar dates in economic attribution, even when no action occurs.
   counts=clock.assign(calendar_year=clock.dt.dt.year).groupby(['calendar_year','regime']).size()
   g['n_calendar_dates']=[int(counts.loc[(y,r)]) for y,r in zip(g.calendar_year,g.regime)]
   den=g.n_calendar_dates*(3 if seed=='POOLED_SEEDS' else 1)
   g['mean_gross_contribution_all_calendar_bp']=g.gross_contribution_sum/den*1e4
   g['action_frequency']=g.n_action_observations/den
   g['stock_return_positive_frequency']=g.positive_stock_observations/g.n_action_observations
   n=g.n_action_observations;g['stock_h3_sd_conditional']=np.sqrt(np.maximum((g.stock_return_square_sum-g.stock_return_sum**2/n)/(n-1),0)).where(n>1)
   g['conditional_stock_return_status']=np.where(n>1,'VALID','ONE_ACTION_OBSERVATION_SD_NOT_ESTIMABLE');g['target']=target;g['vix_policy']=gate;g['seed']=str(seed);summaries.append(g)
  events=subset[subset.classification.isin(['REMOVED','PROMOTED'])].copy()
  wide=pd.read_parquet(BASE/f'STOCK_DATE_FACTORIAL_{block}.parquet',columns=['dt','seed','measure','ticker','selection_weight_component','allocation_weight_component','joint_weight_interaction','reweight_weight_component','uncertainty_percentile_in_candidate_set'])
  events=events.merge(wide,on=['dt','seed','measure','ticker'],validate='many_to_one')
  events['mechanism_status']='OBSERVED_MATCHED_POLICY_CHANGE; NOT_CAUSAL; NOT_PREVIOUS_SLEEVE_EXIT'
  events.to_parquet(OUT/f'ALL_REMOVED_ADDED_DATED_EVENTS_{block}.parquet',index=False,compression='zstd');event_count+=len(events)
  del subset,events,wide
  agg=w.groupby(['measure','cell','dt','seed','classification'],observed=True)[['p_stock','c_stock','d_stock']].sum()
  assert set(agg.index.get_level_values('classification')).issubset(set(CATS+['UNSELECTED']))
  if 'UNSELECTED' in agg.index.get_level_values('classification'):unselected_residual_max=max(unselected_residual_max,float(agg.xs('UNSELECTED',level='classification').abs().max().max()))
  del w
  for (measure,cell),actual in rr[~rr.cell.eq('CONTROL')].groupby(['measure','cell']):
   control=rr[rr.measure.eq(measure)&rr.cell.eq('CONTROL')]
   for seed in [84210,84211,84212,'SEED_MEAN']:
    a=actual if seed=='SEED_MEAN' else actual[actual.seed.eq(seed)];b=control if seed=='SEED_MEAN' else control[control.seed.eq(seed)]
    a=a.groupby('dt').mean(numeric_only=True).reindex(clock.dt);b=b.groupby('dt').mean(numeric_only=True).reindex(clock.dt)
    aa=agg.xs((measure,cell),level=['measure','cell'])
    if seed!='SEED_MEAN':aa=aa.xs(seed,level='seed')
    else:aa=aa.groupby(['dt','classification']).sum()/3
    pc=aa['p_stock'].unstack('classification').reindex(index=clock.dt,columns=CATS).fillna(0).to_numpy()
    cc=aa['c_stock'].unstack('classification').reindex(index=clock.dt,columns=CATS).fillna(0).to_numpy()
    assert np.max(abs(pc.sum(axis=1)-a.gross_h3.to_numpy()))<5e-10
    assert np.max(abs(cc.sum(axis=1)-b.gross_h3.to_numpy()))<5e-10
    for fee in ['net_h3_fixed6bp','net_h3_turnover']:
     p=a[fee].to_numpy();c=b[fee].to_numpy();fee_p=p-a.gross_h3.to_numpy();fee_c=c-b.gross_h3.to_numpy()
     for scope,mask in masks.items():
      n=int(mask.sum());z=dict(target=target,vix_policy=gate,measure=measure,cell=cell,seed=str(seed),cost_protocol=fee,scope=scope)
      if n==0:
       z['cohort_status']='NO_OBSERVATIONS';rows.append(z);continue
      for name in DIAG:z[name]=float(a.loc[mask,name].mean());z[name+'_control']=float(b.loc[mask,name].mean());z['delta_'+name]=z[name]-z[name+'_control']
      x=pc[mask];y=cc[mask];d=x-y;pn=p[mask];cn=c[mask];s=pn+cn;cov=((d-d.mean(axis=0))*(s-s.mean())[:,None]).mean(axis=0)
      k=max(1,int(np.ceil(n*.05)));tp=np.argsort(pn,kind='stable')[:k];tc=np.argsort(cn,kind='stable')[:k]
      for j,cat in enumerate(CATS):
       z[cat+'_gross_mean_h3_contribution']=float(d[:,j].mean())
       z[cat+'_variance_change_contribution']=float(cov[j])
       z[cat+'_ce_change_contribution']=float(d[:,j].mean()-cov[j])
       z[cat+'_es5_tail_outcome_change_contribution']=float(x[tp,j].mean()-y[tc,j].mean())
      fd=fee_p[mask]-fee_c[mask];fv=float(((fd-fd.mean())*(s-s.mean())).mean())
      z['fee_mean_h3_contribution']=float(fd.mean());z['fee_ce_change_contribution']=float(fd.mean()-fv)
      z['fee_es5_tail_outcome_change_contribution']=float(fee_p[mask][tp].mean()-fee_c[mask][tc].mean())
      ce_expected=(pn.mean()-pn.var())-(cn.mean()-cn.var());ce_observed=sum(z[q+'_ce_change_contribution'] for q in CATS)+z['fee_ce_change_contribution']
      es_expected=pn[tp].mean()-cn[tc].mean();es_observed=sum(z[q+'_es5_tail_outcome_change_contribution'] for q in CATS)+z['fee_es5_tail_outcome_change_contribution']
      mean_error=abs(d.sum(axis=1).mean()+fd.mean()-(pn.mean()-cn.mean()))
      error=max(abs(ce_expected-ce_observed),abs(es_expected-es_observed),mean_error);assert error<5e-10
      checks.append(error);z['cohort_status']='PASS_EX_POST_ACCOUNTING';rows.append(z)
  print('Unified economic/position atlas',block,flush=True)

R=pd.DataFrame(rows);keys=['target','vix_policy','measure','cell','seed','cost_protocol','scope'];assert not R.duplicated(keys).any()
P=F[~F.cell.eq('CONTROL')].merge(R,on=keys,how='left',validate='one_to_one');assert len(P)==45696 and P.cohort_status.notna().all()
P['comparison']='MATCHED_SAME_FORECAST_STAGE_CONTROL';P['causal_interpretation']=False;P['horizon_sessions']=3;P['eligible_K']=15;P['weight_cap']=.1;P['covariance_estimator']='LedoitWolf';P['evaluation_CE_gamma']=2
P.to_csv(OUT/'MASTER_RELIABILITY_PLACEMENT_REGIME_ECONOMIC_ATLAS.csv.gz',index=False,compression='gzip')
primary=P[(P.target=='DIRECT_RETURN')&(P.vix_policy==1)&P.seed.eq('SEED_MEAN')&(P.cost_protocol=='net_h3_fixed6bp')&P.scope.isin(REGS)]
assert len(primary)==112;primary.to_csv(OUT/'PRIMARY_ALL_SEVEN_FOUR_PLACEMENTS_FOUR_REGIMES.csv',index=False)
N=pd.concat(summaries,ignore_index=True);N.to_csv(OUT/'ALL_STOCK_ACTIONS_EVERY_YEAR_REGIME_DEFINITION_PLACEMENT.csv.gz',index=False,compression='gzip')
report={'status':'PASS_COMPLETE_UNIFIED_SAVED_OUTPUT_ATLAS','all_policy_rows':len(P),'primary_three_axis_cells':len(primary),'required_primary_cells':7*4*4,'stock_action_summary_rows':len(N),'all_dated_removed_added_event_rows':event_count,'unselected_saved_numerical_residual_max':unselected_residual_max,'three_primary_pnl_cohorts_plus_explicit_numerical_residual':True,'cohort_reconciliations':len(checks),'max_mean_ce_es_accounting_error':float(max(checks)),'policy_conditions_unchanged':True,'new_training_or_optimization':False,'seed_summaries':'Individual three seeds and seed-average portfolios; stock-action pooled seeds are descriptive, not independent repetitions','definitions':7,'placements':4,'regimes':REGS,'costs':['fixed6bp','oneway3bp_turnover'],'scope_count':51,'important_limits':['Removal/addition means relative to same-date matched control, not an exit from the previous H3 sleeve.','Subsequent stock returns are saved H3 returns on action dates, not annual buy-and-hold stock returns.','Variance and CE component effects use symmetric covariance accounting; ES5 uses respective realized policy/control tail membership.','These ex-post component identities do not establish causal optimizer or stock effects.','New year/state cells are descriptive and inherit no unperformed significance tests.'],'elapsed_seconds':time.perf_counter()-START}
(OUT/'COMPLETENESS_AND_ECONOMIC_CHANNEL_RECONCILIATION.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
