# Kaggle Notebook 11: Forecast target x reliability model x decision mechanism.
# Uses Notebook10 saved output as Kaggle Add Input; does not re-fit any U on OOS.
import os,json,math,warnings
from pathlib import Path
import numpy as np,pandas as pd

A=load_inputs(strict=True)
E=ResearchEngine(A,strict=True)
OUT=output_dir('11_FORECAST_RELIABILITY_DECISION_CUBE')
AUD,ORIGINAL_RET,LOCKED_SR=E.reference_gate(n_sample=10,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
OFFICIAL_OURS_SR=phase_sharpe(E.reference_returns())
save(AUD,OUT,'00_FROZEN_MVO_FIDELITY.csv')
save(ORIGINAL_RET,OUT,'00_FROZEN_OURS_RETURNS.csv')

REL10_ROOTS=[Path(x.strip()) for x in os.getenv('RA_CUBE_REL10_ROOTS','').split(',') if x.strip()]
if not REL10_ROOTS:
    roots=list(Path('/kaggle/input').rglob('RA_10_RELIABILITY_PREDICTION_BENCHMARK/RA10_CONFIG.json')) if Path('/kaggle/input').exists() else []
    REL10_ROOTS=[p.parent for p in roots]
    if len(REL10_ROOTS)!=1:
        raise FileNotFoundError('Attach exactly one completed Notebook10 Save Version or set RA_CUBE_REL10_ROOTS explicitly')
require_official_upstream_h3(REL10_ROOTS,'11')
source=infer_research_sources(REL10_ROOTS)
forecast_sel=os.getenv('RA_CUBE_FORECASTS','RANK_H1_ORIGINAL,RANK_TO_RETURN_H1,RANK_TO_RETURN_H3').strip()
FORECASTS=sorted(source) if forecast_sel.upper()=='ALL' else [s.strip() for s in forecast_sel.split(',') if s.strip()]
if set(FORECASTS)-set(source):raise AssertionError('Selected forecast source not in Notebook10: '+str(set(FORECASTS)-set(source)))
FOLDS=[int(s) for s in os.getenv('RA_CUBE_FOLDS',','.join(map(str,range(26)))).split(',') if s.strip()]
assert FOLDS and len(set(FOLDS))==len(FOLDS) and set(FOLDS).issubset(set(range(26)))
for f in FORECASTS:
    if set(FOLDS)-set(source[f]):raise AssertionError('Missing Notebook10 fold shards '+f+' '+str(set(FOLDS)-set(source[f])))
MODEL_REQ=os.getenv('RA_CUBE_RELIABILITY_MODELS','ALL').strip()
MODELS_REQ=None if MODEL_REQ.upper()=='ALL' else [m.strip() for m in MODEL_REQ.split(',') if m.strip()]
if MODELS_REQ is not None and set(MODELS_REQ)-set(REL_MODELS):
    raise AssertionError('Unknown model in RA_CUBE_RELIABILITY_MODELS')
PROTO=os.getenv('RA_CUBE_LAMBDA_PROTOCOLS','FROZEN,VAL_TUNED').upper().split(',')
PROTO=[x.strip() for x in PROTO if x.strip()]
if set(PROTO)-{'FROZEN','VAL_TUNED'}:raise AssertionError('Lambda protocol must be FROZEN or VAL_TUNED')
TUNE_GRID=[float(s) for s in os.getenv('RA_CUBE_VAL_LAMBDA_GRID','0.25,0.5,1,2,4').split(',')]
SEL_STRENGTH=float(os.getenv('RA_CUBE_SEL_STRENGTH','0.25'))
ALLOC_STRENGTH=float(os.getenv('RA_CUBE_ALLOC_STRENGTH','1.0'))
DROP_FRAC=float(os.getenv('RA_CUBE_DROP_FRAC','0.25'))
assert 0< DROP_FRAC<.5 and SEL_STRENGTH>=0 and ALLOC_STRENGTH>=0
ALLOW_ORACLE=os.getenv('RA_CUBE_INCLUDE_ORACLE','0')=='1'
SHUFFLES=int(os.getenv('RA_CUBE_SHUFFLE_REPS','1'))
assert 1<=SHUFFLES<=99
REBUILD=os.getenv('RA_CUBE_REBUILD','0')=='1'
METHODS_REQ=[x.strip() for x in os.getenv('RA_CUBE_METHODS','').split(',') if x.strip()]
if METHODS_REQ and 'VIX_SCORE' not in METHODS_REQ:
    raise AssertionError('RA_CUBE_METHODS must include VIX_SCORE to retain a same-forecast matched baseline')
BOOT=int(os.getenv('RA_CUBE_BOOT_REPS','3000'))
assert BOOT>=500
PRE_REGISTERED=['PRE_LUS__VIX','PRE_LUS__OURS','CURRENT_OURS','ALLOC_ETCIL_MULTIPLICATIVE',
  'POST_MVO_FILTER_REOPT','POST_MVO_FILTER_PROJECT','ALLOC_RETURN_ERROR_MAGNITUDE',
  'ALLOC_DOWNSIDE_PROBABILITY']

CONFIG={'forecast_targets':FORECASTS,'folds':FOLDS,'reliability_models':MODEL_REQ,
  'protocols':PROTO,'lambda_validation_grid':TUNE_GRID,'selector_strength':SEL_STRENGTH,
  'allocator_strength':ALLOC_STRENGTH,'excluded_fraction':DROP_FRAC,'shuffles':SHUFFLES,
  'oracle':ALLOW_ORACLE,'methods_filter':METHODS_REQ,'research_oos':'exploratory 2019-2025',
  'strict_reference_sharpe':FROZEN_SHARPE,'official_reference_sharpe':float(OFFICIAL_OURS_SR),'input_roots':[str(x) for x in REL10_ROOTS]}
cube_config_path=OUT/'CUBE11_CONFIG.json'
common_cube_keys=['forecast_targets','reliability_models','protocols','lambda_validation_grid',
        'selector_strength','allocator_strength','excluded_fraction','shuffles','methods_filter','oracle']
if cube_config_path.exists() and not REBUILD:
    old=json.loads(cube_config_path.read_text())
    for key in common_cube_keys:
        if old.get(key)!=CONFIG.get(key):
            raise AssertionError('Notebook11 experimental configuration changed. Set RA_CUBE_REBUILD=1 or new output root: '+key)
resume_roots=[x.strip() for x in os.getenv('RA_CUBE_RESUME_ROOTS','').split(',') if x.strip()]
if resume_roots and not REBUILD:
    n=resume_saved_kaggle_shards(OUT,resume_roots,'CUBE11_CONFIG.json',CONFIG,
       compare_keys=common_cube_keys,prefixes=['CUBE11__','LAM11__'])
    print('Reused Notebook11 saved shard files:',n)
atomic_json(CONFIG,cube_config_path)
print('RANK/RETURN x RELIABILITY x DECISION CUBE START',len(FORECASTS),'forecasters')

registry=[];missing_arms=[];lambda_records=[];original_resolve_diagnostics=[]
CALENDAR_LOOKUP=A.calendar.set_index('dt')
# Lambda tuning is one VIX-only selector per forecast/fold. We do not tune each
# reliability+mechanism combination on OOS. Selected lambda is matched within
# a forecast family and all downstream policies.
for forecast_id in FORECASTS:
 for fid in FOLDS:
    input_file=source[forecast_id][fid]
    x=pd.read_parquet(input_file)
    if set(x.forecast_id)!={forecast_id}:raise AssertionError('Forecast ID/source collision')
    test=x[x.split.eq('test')]
    available_models=sorted(test.model.unique())
    requested=available_models if MODELS_REQ is None else MODELS_REQ
    for mdl in requested:
        if mdl not in available_models:
            missing_arms.append({'forecast_id':forecast_id,'fold_id':fid,'reliability_model':mdl,
              'status':'NOT_AVAILABLE_IN_NOTEBOOK10','source':str(input_file)})
    selected=[m for m in requested if m in available_models]
    if not selected:raise AssertionError('No Reliability model for '+forecast_id)
    refmdl='ORIGINAL_U_PERCENTILE' if 'ORIGINAL_U_PERCENTILE' in available_models else available_models[0]
    val=x[(x.split.eq('select'))&(x.model.eq(refmdl))].copy()
    if len(val)<200 or val.dt.nunique()<25:raise AssertionError('No selection validation predictions '+forecast_id)
    tuned_file=OUT/f'LAM11__{forecast_id}__F{fid:02d}.csv'
    if 'VAL_TUNED' in PROTO:
        if tuned_file.exists() and not REBUILD:
            tune=pd.read_csv(tuned_file)
            if set(tune.lambda_multiplier)!=set(TUNE_GRID):raise AssertionError('Selected lambda grid changed, set REBUILD')
            selected_lambda=float(tune.loc[tune.validation_sharpe.idxmax(),'lambda_multiplier'])
        else:
            selected_lambda,tune=validation_lambda_multiplier(E,val,fid,forecast_id,TUNE_GRID)
            save(tune,OUT,tuned_file.name)
        lambda_records.append({'forecast_id':forecast_id,'fold_id':fid,
            'chosen_lambda_multiplier':selected_lambda,
            'validation_max_sharpe':float(tune.validation_sharpe.max()),
            'n_select_dates':int(tune.n_select_dates.max())})
    else:selected_lambda=1.
    by_model={m:g.sort_values(['dt','ticker']) for m,g in test.groupby('model')}
    datecache={}   # same per-date per-forecaster, shared across U models only as a faithful control
    for mdl in selected:
      g=by_model[mdl]
      expected=len(A.oos[A.oos.fold_id.eq(fid)])
      if len(g)!=expected or g.dt.nunique()!=len(A.calendar[A.calendar.fold_id.eq(fid)]) or g.duplicated(['dt','ticker']).any():
          raise AssertionError(f'Source is not complete for fold {fid}, {forecast_id}/{mdl}: {len(g)}')
      unit=g.forecast_unit.iloc[0]
      if len(set(g.forecast_unit))!=1:raise AssertionError('Inconsistent forecast unit')
      mechanisms=cube_mechanisms(mdl,unit,ALLOW_ORACLE)
      if SHUFFLES>1:
          mechanisms=[p for p in mechanisms if p[0]!='ALLOC_CONDITIONAL_SHUFFLE']+[
              (f'ALLOC_CONDITIONAL_SHUFFLE_REP{rep:03d}','SCORE','CONDITIONAL_SHUFFLE')
              for rep in range(SHUFFLES)]
      if METHODS_REQ:
          unknown=set(METHODS_REQ)-set(z[0] for z in mechanisms)
          if unknown:missing_arms.extend({'forecast_id':forecast_id,'fold_id':fid,
               'reliability_model':mdl,'method':z,'status':'INAPPLICABLE_OR_UNREGISTERED'} for z in sorted(unknown))
          mechanisms=[p for p in mechanisms if p[0] in METHODS_REQ]
      if not mechanisms:raise AssertionError('No applicable cube mechanism')
      grouped={pd.Timestamp(dt):t.copy() for dt,t in g.groupby('dt',sort=True)}
      for protocol in PROTO:
        mult=1. if protocol=='FROZEN' else selected_lambda
        tagprefix=f'CUBE11__{forecast_id}__{mdl}__{protocol}__F{fid:02d}'
        wfile=OUT/(tagprefix+'__WEIGHTS.parquet')
        rfile=OUT/(tagprefix+'__RETURNS.csv')
        if wfile.exists() and rfile.exists() and not REBUILD:
            old=pd.read_csv(rfile)
            exp={p[0] for p in mechanisms}
            if set(old.mechanism)!=exp:raise AssertionError('Cache methods changed, set RA_CUBE_REBUILD=1')
            if old.groupby('mechanism').dt.nunique().min()!=len(set(grouped)&E.h3_archive_dates):raise AssertionError('Incomplete cached executed periods')
            registry.append({'forecast_id':forecast_id,'reliability_model':mdl,'fold_id':fid,'protocol':protocol,
               'n_methods':len(exp),'n_days':len(grouped),'status':'CACHED_COMPLETE'})
            continue
        weight_rows=[];ret_rows=[]
        for dt,day in grouped.items():
            fid_dec=int(CALENDAR_LOOKUP.loc[dt,'fold_id'])
            if fid_dec!=fid:raise AssertionError('Cube OOS fold/date mismatch')
            baseline_key=(forecast_id,fid,protocol,dt)
            if baseline_key not in datecache:
                bw,bc,bdiag=decision_weights(E,day,forecast_id,mdl,('VIX_SCORE','SCORE','VIX'),lambda_multiplier=mult,
                    sel_strength=SEL_STRENGTH,alloc_strength=ALLOC_STRENGTH,post_fraction=DROP_FRAC)
                datecache[baseline_key]=(bw,bc,bdiag)
            benchmark_w,_,_=datecache[baseline_key]
            orig_names=set(A.pools[(fid,dt)])
            # Use the frozen original uncertainty on the original Top-20, not
            # the tested Reliability model: states stay matched across cube axes.
            frozen_u=E.day_oos[dt].loc[sorted(orig_names),'deep_u_pct'].to_numpy(float)
            predecision_burden=float(np.mean(frozen_u>.75))
            for policy in mechanisms:
                name=policy[0]
                if name=='VIX_SCORE':
                    weights,ctx,diag=datecache[baseline_key]
                else:
                    rep=int(name.rsplit('REP',1)[-1]) if 'CONDITIONAL_SHUFFLE_REP' in name else 0
                    weights,ctx,diag=decision_weights(E,day,forecast_id,mdl,policy,lambda_multiplier=mult,
                       sel_strength=SEL_STRENGTH,alloc_strength=ALLOC_STRENGTH,
                       post_fraction=DROP_FRAC,shuffle_rep=rep)
                if (forecast_id=='RANK_H1_ORIGINAL' and mdl=='ORIGINAL_U_PERCENTILE'
                    and protocol=='FROZEN' and name=='CURRENT_OURS'):
                    archived=E.ref_day[dt]
                    if (archived[archived>1e-12].index.difference(weights.index).size or
                        abs(float(archived.sum())-1.0)>5e-5):
                        raise AssertionError('Archived original Top-20/budget does not match chosen universe '+str(dt))
                    frozen=archived.reindex(weights.index).fillna(0.)
                    mismatch=float(np.max(np.abs(frozen.to_numpy(float)-weights.to_numpy(float))))
                    original_resolve_diagnostics.append({'dt':dt,'fold_id':fid,
                        'max_resolve_weight_error':mismatch,
                        'recomputed_match':bool(mismatch<=1e-4),
                        'weight_source':'original_archived_weights',
                        'status':'ARCHIVAL_BASELINE; RE-SOLVE NOT ASSUMED EXACT'})
                    # For this ONE original control arm, replay stored historical
                    # weights. Novel alternatives still use independently computed
                    # weights; none are represented as a reproduced paper portfolio.
                    weights=frozen.copy()
                gross,net,entry,exit_=stockdate_h3_return(E,dt,weights,cost_bp=6.)
                overlap=len(set(ctx.tickers)&orig_names)/max(1,len(orig_names))
                joined=pd.concat([weights.rename('new'),benchmark_w.rename('old')],axis=1).fillna(0.)
                active=float(.5*np.abs(joined['new']-joined['old']).sum())
                hhi=float(np.square(weights.to_numpy(float)).sum())
                if dt in E.h3_archive_dates:
                    ret_rows.append({'dt':dt,'fold_id':fid,'phase':int(CALENDAR_LOOKUP.loc[dt,'phase']),
                    'forecast_id':forecast_id,'reliability_model':mdl,'protocol':protocol,'mechanism':name,
                    'gross':gross,'net':net,'entry_date':entry,'exit_date':exit_,
                    'active_share_vs_vix':active,'top20_overlap_original':overlap,
                    'actual_stress_gate':diag['actual_stress_gate'],
                    'uncertainty_burden_after_selection':diag['uncertainty_burden'],
                    'uncertainty_burden_frozen_pool':predecision_burden,
                    'n_cap':diag['n_cap'],'n_selected':diag['n_selected'],'n_removed':diag['n_removed'],
                    'n_removed_pre':diag['n_removed_pre'],'n_removed_post':diag['n_removed_post'],
                    'hhi':hhi,'effective_n':1/hhi,'lambda_effective':diag['lambda_effective'],
                    'gate_effective':diag['gate_effective'],'alpha_sd':diag['alpha_sd'],
                    'penalty_scale':diag['penalty_scale'],
                    'research_oracle_nontradable':name.startswith('ORACLE_')})
                weight_rows.extend({'dt':dt,'fold_id':fid,'forecast_id':forecast_id,
                    'reliability_model':mdl,'protocol':protocol,'mechanism':name,
                    'ticker':ticker,'weight':float(v)} for ticker,v in weights.items())
        rr=pd.DataFrame(ret_rows)
        for name,t in rr.groupby('mechanism'):
            if len(t)!=len(set(grouped)&E.h3_archive_dates) or t.dt.nunique()!=len(set(grouped)&E.h3_archive_dates):raise AssertionError('Partial executed H3 date axis '+name)
        ww=pd.DataFrame(weight_rows)
        if (ww.groupby(['mechanism','dt']).weight.sum()-1).abs().max()>2e-5:
            raise AssertionError('Invalid allocation constraint before exporting cube')
        # Within-phase target turnover is a rotation PROXY, not actual executed
        # trade turnover. Fold starts are missing prior-period state by design.
        rots=[]
        for name,wpart in ww.groupby('mechanism'):
            wide=wpart.pivot(index='dt',columns='ticker',values='weight').fillna(0.).sort_index()
            wide.index=pd.to_datetime(wide.index)
            rowphase=CALENDAR_LOOKUP.reindex(wide.index).phase.astype(int)
            for ph in range(3):
                ix=np.flatnonzero(rowphase.to_numpy()==ph)
                for j in range(1,len(ix)):
                    cur=wide.iloc[ix[j]].to_numpy(float)
                    prev=wide.iloc[ix[j-1]].to_numpy(float)
                    rots.append({'dt':wide.index[ix[j]],'mechanism':name,
                                 'target_rotation_proxy_same_phase':float(.5*np.abs(cur-prev).sum())})
        if rots:
            rr=rr.merge(pd.DataFrame(rots),on=['dt','mechanism'],how='left',validate='one_to_one')
        else:rr['target_rotation_proxy_same_phase']=np.nan
        save(ww,OUT,wfile.name);save(rr,OUT,rfile.name)
        registry.append({'forecast_id':forecast_id,'reliability_model':mdl,'fold_id':fid,'protocol':protocol,
               'n_methods':rr.mechanism.nunique(),'n_days':len(grouped),'status':'COMPUTED_COMPLETE'})
        print('COMPLETE',fid,forecast_id,mdl,protocol,'strategies',len(mechanisms),'days',len(grouped))
        # Bound the cross-sectional covariance cache in a large all-model grid.
        if len(E.cov_cache)>int(os.getenv('RA_CUBE_COV_CACHE_MAX','25000')):
            E.cov_cache.clear()

save(pd.DataFrame(registry),OUT,'CUBE11_FOLD_REGISTRY.csv')
if lambda_records:save(pd.DataFrame(lambda_records),OUT,'CUBE11_VALIDATION_LAMBDA_SELECTION.csv')
if missing_arms:save(pd.DataFrame(missing_arms),OUT,'CUBE11_UNAVAILABLE_COMBINATIONS.csv')

# ONLY now, after each combination has all 26 fold files, compute full-OOS
# matched 3-phase returns, risk metrics, state comparisons, and paired CI.
complete=[];factorial=[];sensitivity=[];byyear=[];costs=[];state_rows=[];state_ci=[]
reg=pd.DataFrame(registry)
all_dates=set(E.archived_h3.dt)  # original executed H3 periods, not all 1584 signals
for (forecast_id,mdl,protocol),group in reg.groupby(['forecast_id','reliability_model','protocol']):
    if set(group.fold_id)!=set(range(26)):
        print('PARTIAL: NO FULL OOS CLAIM',forecast_id,mdl,protocol);continue
    paths=[OUT/f'CUBE11__{forecast_id}__{mdl}__{protocol}__F{fid:02d}__RETURNS.csv' for fid in range(26)]
    if not all(f.is_file() for f in paths):raise AssertionError('Registry says full but missing period files')
    z=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    z['dt']=norm(z.dt)
    if set(z.dt)!=all_dates:raise AssertionError('Matched executed H3 date index differs from original archived ledger')
    for method,rows in z.groupby('mechanism'):
        if len(rows)!=len(E.archived_h3) or rows.duplicated('dt').any():raise AssertionError('Missing original full executed H3 periods')
    stats_rows=cube_date_metrics(E,z,forecast_id,mdl,protocol)
    baseline=stats_rows[stats_rows.mechanism.eq('VIX_SCORE')]
    if len(baseline)!=1:raise AssertionError('Matched VIX-only base absent')
    base_sr=float(baseline.sharpe.iloc[0]);base_return=z[z.mechanism.eq('VIX_SCORE')].sort_values('dt')
    ref=baseline.iloc[0]
    for _,m in stats_rows.iterrows():
        d=m.to_dict();d['matched_vix_sharpe']=base_sr;d['delta_sr_vs_matched_vix']=float(m.sharpe-base_sr)
        for measure in ['sortino_mean_phase','maxdd_worst_phase','annual_mean_return_phase',
           'cvar5_h3_return','es5_h3_return','ce_gamma2_period','ce_gamma5_period',
           'calmar_mean_phase','cagr_mean_phase','mean_active_share_vs_vix',
           'mean_target_rotation_proxy']:
            if measure in m.index and measure in ref.index and pd.notna(m[measure]) and pd.notna(ref[measure]):
                d['delta_'+measure+'_vs_matched_vix']=float(m[measure]-ref[measure])
        d['delta_sr_vs_frozen_original_ours']=float(m.sharpe-OFFICIAL_OURS_SR)
        d['primary_claim_eligible']=not m.nontradable_oracle and str(m.mechanism) in PRE_REGISTERED
        complete.append(d)
    # Stream long history per combination instead of retaining potentially
    # millions of strategy/date rows in Python memory.
    save(z,OUT,f'FULL11__{forecast_id}__{mdl}__{protocol}.parquet')
    z['year']=z.dt.dt.year
    z['fixed_stress_high']=z.actual_stress_gate>0
    z['fixed_burden_high']=z.uncertainty_burden_frozen_pool>.30
    z['joint_state']=(z.fixed_stress_high.map({True:'HIGH',False:'LOW'})+'STRESS_'+
                      z.fixed_burden_high.map({True:'HIGH',False:'LOW'})+'BURDEN')
    for (policy,year),part in z.groupby(['mechanism','year']):
        if len(part)<30:continue
        met=metrics_return(part.net,part.phase)
        byyear.append({'forecast_id':forecast_id,'reliability_model':mdl,'protocol':protocol,
          'mechanism':policy,'year':int(year),'n':len(part),'sharpe':met['sharpe'],
          'mean_h3_return':met['mean_h3_return'],'maxdd_worst_phase':met['maxdd_worst_phase']})
    for (policy,state),part in z.groupby(['mechanism','joint_state']):
        met=metrics_return(part.net,part.phase)
        state_rows.append({'forecast_id':forecast_id,'reliability_model':mdl,'protocol':protocol,
          'mechanism':policy,'joint_state':state,'n':len(part),
          'sharpe':met['sharpe'],'mean_h3_return':met.get('mean_h3_return',np.nan),
          'sortino':met.get('sortino_mean_phase',np.nan),
          'maxdd_worst_phase':met.get('maxdd_worst_phase',np.nan)})
    # Fixed full-liquidation cost sweep, not actual order-level turnover.
    for policy,part in z.groupby('mechanism'):
        for bp in [0,3,6,12,25,50]:
            pay=part.gross.to_numpy(float)-bp/10000
            met=metrics_return(pay,part.phase.to_numpy(int),bp)
            costs.append({'forecast_id':forecast_id,'reliability_model':mdl,'protocol':protocol,
              'mechanism':policy,'cost_bp_roundtrip':bp,'sharpe':met['sharpe'],
              'mean_h3':met['mean_h3_return'],'ce_gamma2_period':met['ce_gamma2_period']})
    need={'VIX_SCORE','CURRENT_OURS','PRE_LUS__VIX','PRE_LUS__OURS'}
    if need.issubset(set(z.mechanism)):
        wide=z.pivot(index='dt',columns='mechanism',values='net').sort_index()
        a=wide['VIX_SCORE'];b=wide['CURRENT_OURS'];c=wide['PRE_LUS__VIX'];d=wide['PRE_LUS__OURS']
        for label,diff in [('selection_only',c-a),('allocation_only',b-a),('both_vs_baseline',d-a),
                           ('selection_x_allocation_interaction',(d-c)-(b-a))]:
            factorial.append({'forecast_id':forecast_id,'reliability_model':mdl,'protocol':protocol,
                 'contrast':label,'n_dates':len(diff),'mean_h3_net_difference':float(diff.mean()),
                 'annualized_mean_h3_difference':float(diff.mean()*84),
                 'note':'Paired mean-return difference; noncausal, Sharpe nonadditive'})
    # Pair by date, not pooled or rounded point estimates.
    chosen=[m for m in PRE_REGISTERED if m in set(z.mechanism)]
    # Multiplicity set is explicitly selected BEFORE seeing these OOS performance values.
    for mech in chosen:
        if not (mdl in ['ORIGINAL_U_PERCENTILE','LINEAR_WITH_U_Q75','HGB_WITH_U_Q75',
                        'HISTORICAL_TICKER_Q75','H3_LOSS_HGB']):continue
        if not (forecast_id in ['RANK_H1_ORIGINAL','RANK_TO_RETURN_H1','RANK_TO_RETURN_H3'] or forecast_id.startswith('DIRECT_')):continue
        g=z[z.mechanism.eq(mech)].sort_values('dt')
        bs=paired_three_phase_bootstrap(g.net,base_return.net,g.phase,
            reps=BOOT,block=24,seed=84210+sum(map(ord,forecast_id+mdl+mech+protocol)))
        sensitivity.append({'forecast_id':forecast_id,'reliability_model':mdl,'protocol':protocol,
                          'mechanism':mech,**bs})
        if mech in ['CURRENT_OURS','PRE_LUS__VIX','PRE_LUS__OURS','POST_MVO_FILTER_REOPT']:
            one=g[['dt','phase','net','joint_state']].rename(columns={'net':'METHOD','joint_state':'STATE'})
            two=base_return[['dt','net']].rename(columns={'net':'VIX'})
            aligned=one.merge(two,on='dt',how='inner',validate='one_to_one')
            if len(aligned)!=len(E.archived_h3):raise AssertionError('Incomplete state inference matched archival periods')
            tests=state_bootstrap(aligned,'METHOD','VIX','STATE',
                         replicates=int(os.getenv('RA_CUBE_STATE_BOOT_REPS','1000')),
                         blocks=(24,),seed=84210+sum(map(ord,forecast_id+mdl+mech+protocol)),min_obs=30)
            if len(tests):
                tests['forecast_id']=forecast_id;tests['reliability_model']=mdl
                tests['protocol']=protocol;tests['mechanism']=mech
                state_ci.extend(tests.to_dict('records'))

if complete:
    final=pd.DataFrame(complete)
    save(final,OUT,'CUBE11_COMPLETE_3D_ECONOMIC_TABLE.csv')
    save(pd.DataFrame(factorial),OUT,'CUBE11_FACTORIAL_SELECTION_ALLOCATION.csv')
    if sensitivity:
        ci=pd.DataFrame(sensitivity)
        # Exploratory percentile CIs do not imply corrected hypothesis-test p-values.
        ci['mean_return_family_holm_p']=np.nan
        for (fid,prot),ids in ci.groupby(['forecast_id','protocol']).groups.items():
            ii=list(ids)
            ci.loc[ii,'mean_return_family_holm_p']=holm_adjust(ci.loc[ii,'exploratory_centered_null_p_mean'].to_numpy(float))
        save(ci,OUT,'CUBE11_PRE_REGISTERED_PAIRED_BLOCK_CI.csv')
    if state_ci:save(pd.DataFrame(state_ci),OUT,'CUBE11_STATE_PAIRED_BLOCK_CI.csv')
    save(pd.DataFrame(byyear),OUT,'CUBE11_YEARLY_ECONOMIC_METRICS.csv')
    save(pd.DataFrame(state_rows),OUT,'CUBE11_STRESS_BURDEN_METRICS.csv')
    save(pd.DataFrame(costs),OUT,'CUBE11_STATIC_COST_SENSITIVITY.csv')
    print('FULL cube rows',len(final),'forecasters',final.forecast_id.nunique(),
          'reliability models',final.reliability_model.nunique(),'mechanisms',final.mechanism.nunique())
    print(final.sort_values('delta_sr_vs_matched_vix',ascending=False)[
        ['forecast_id','reliability_model','protocol','mechanism','sharpe','matched_vix_sharpe','delta_sr_vs_matched_vix']].head(25).to_string(index=False))
    # A descriptive heatmap for a subset, with no hand-chosen colors.
    import matplotlib.pyplot as plt
    view=final[(final.forecast_id.eq('RANK_TO_RETURN_H3'))&(final.protocol.eq('FROZEN'))&
       final.mechanism.isin(PRE_REGISTERED)]
    if len(view):
        piv=view.pivot(index='reliability_model',columns='mechanism',values='delta_sr_vs_matched_vix')
        fig,ax=plt.subplots(figsize=(max(10,len(piv.columns)*1.1),max(6,len(piv.index)*.42)))
        im=ax.imshow(piv.to_numpy(float),aspect='auto')
        ax.set_xticks(range(len(piv.columns)),piv.columns,rotation=80,ha='right',fontsize=8)
        ax.set_yticks(range(len(piv.index)),piv.index,fontsize=7)
        ax.set_title('Exploratory H3 return-mapped forecast: Sharpe delta vs matched VIX-only')
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(OUT/'CUBE11_RELIABILITY_BY_DECISION_HEATMAP.png',dpi=180);plt.close(fig)

atomic_json({'full_oos_combinations':len(complete),'total_fold_model_protocol_entries':len(reg),
  'unavailable_combinations':len(missing_arms),
  'is_confirmatory':False,'reason':'OOS 2019-2025 previously explored multiple times',
  'inference_method':'date-aligned phase-aware paired calendar block bootstrap; primary family predeclared',
  'not_order_level_costs':'gross - 6bp per full liquidation, not actual realized turnover'},
  OUT/'CUBE11_COMPLETENESS_AND_CAVEATS.json')
print('Notebook11 output:',OUT)

# Full-history original-arm optimizer discrepancy audit (archival control only).
if original_resolve_diagnostics:
    diag11=pd.DataFrame(original_resolve_diagnostics)
    save(diag11,OUT,'ORIGINAL_ARM_MVO_RESOLVE_DIAGNOSTIC.csv')
    print('Original archived arm: solve mismatches >1e-4:',int((~diag11.recomputed_match).sum()),
          'out of',len(diag11),'rows; archived weights used only for original control')
