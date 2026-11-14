# Notebook 16 - matched-return-unit H3 overprediction vs realized loss vs abs forecast error.
# Economic forecasts/calibration trained with matured labels strictly before test,
# no future leakage, evaluation from official XNYS/EODHD H3 execution ledger.
import os,json,warnings
from pathlib import Path
import numpy as np,pandas as pd

A=load_inputs(strict=True)
E=ResearchEngine(A,strict=True)
OUT=output_dir('16_H3_ECONOMIC_UNIT_DOWNSIDE')
E.reference_gate(n_sample=int(os.getenv('RA16_FIDELITY_DATES','12')),atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
OFFICIAL_OURS_SR=phase_sharpe(E.reference_returns())
roots=[Path(s.strip()) for s in os.getenv('RA16_REL10_ROOTS','').split(',') if s.strip()]
if not roots and Path('/kaggle/input').exists():
    hit=sorted(Path('/kaggle/input').rglob('RA10_CONFIG.json'))
    if len(hit)==1:roots=[hit[0].parent]
    elif len(hit)>1:raise AssertionError('Multiple Notebook10 versions, set RA16_REL10_ROOTS')
if not roots:raise FileNotFoundError('Attach completed Notebook10 Save Version or set RA16_REL10_ROOTS')
require_official_upstream_h3(roots,'16')
sources=infer_research_sources(roots)
forecast='RANK_TO_RETURN_H3'
if forecast not in sources:raise FileNotFoundError('Notebook10 missing RANK_TO_RETURN_H3 calibrated forecasts')
required_models={'HGB_WITH_U_Q75','EPISTEMIC_PROXY'}
cap=.10
kappa=float(os.getenv('RA16_FIXED_KAPPA','0.75'))
if not 0<=kappa<=3:raise ValueError('Pre-fixed haircut strength not plausible; do not fit it on OOS')
folds=[int(s) for s in os.getenv('RA16_FOLDS',','.join(map(str,range(26)))).split(',')]
if len(folds)!=len(set(folds)) or not folds or not set(folds).issubset(set(range(26))):raise AssertionError('Invalid fold list')
methods=['NO_U_VIX','ABS_RETURN_ERROR_Q75','OVERPRED_FORECAST_ERROR_Q75','NEGATIVE_RETURN_TAIL_Q75',
         'EPISTEMIC_RANK_PERCENTILE']
records=[];performance=[];qual=[];audit=[];weights=[]
# When true, export a full Definition x Placement cube for Notebook13.
# Each model uses EXACTLY the same Q75 unit, fixed kappa and execution prices.
PLACEMENT_CUBE=os.getenv('RA16_INCLUDE_PLACEMENT_CUBE','1')=='1'
cube_records=[]
CUBE_MODELS={'H3_ABS_ERROR_Q75':'u_value','H3_OVERPRED_ERROR_Q75':'overpred_q75',
             'H3_REALIZED_LOSS_Q75':'negative_return_q75'}
CUBE_PLACEMENTS=('VIX_SCORE','MAG_SELECT_ONLY','MAG_ALLOC_ONLY','MAG_BOTH','MAG_POST_REOPT')

def value_based_top20(day,dt,u_col,strength):
    """Price/clock-independent return-unit selector. The optimizer's history
    completeness filter is identical across all U models; no outcome enters."""
    z=day[['ticker','mu',u_col]].copy()
    z['_key']=z.mu.to_numpy(float)-strength*z[u_col].to_numpy(float)
    z=z.sort_values(['_key','ticker'],ascending=[False,True],kind='stable')
    names=[]
    for t in z.ticker:
        if t not in E.a.hist.columns:continue
        if int(E.a.hist.loc[E.a.hist.index<dt,t].tail(126).notna().sum())<20:continue
        names.append(t)
        if len(names)==20:break
    if len(names)<10:raise AssertionError('U-value selection left fewer than 10 valid assets')
    return names

for fid in folds:
    if fid not in sources[forecast]:raise FileNotFoundError(f'Notebook10 lacks fold {fid} for {forecast}')
    raw=original_forecast_fold(A,E,fid)
    family=make_rank_forecast_bundle(raw,fid)
    f,_=family[forecast]
    f=f.copy();f['score']=f.mu.to_numpy(float);f['score_abs']=np.abs(f.score)
    chunks,chrono=fold_blocks_for_forecast(f)
    # TWO different economic downside targets, SAME Q75, SAME chronological blocks,
    # SAME features and learner, and same correction protocol.
    over,over_meta=fit_h3_overprediction_quantile(chunks,REL_FEATURES_U,seed=84210+fid,
                                                    quantile=.75,target='overprediction')
    loss,loss_meta=fit_h3_overprediction_quantile(chunks,REL_FEATURES_U,seed=84210+fid,
                                                    quantile=.75,target='realized_loss')
    over_t=over['test'];loss_t=loss['test']
    for name,g,info in [('OVERPRED',over_t,over_meta),('NEG_RETURN',loss_t,loss_meta)]:
        diff=g.target_realized.to_numpy(float)-g.u_pred_q75.to_numpy(float)
        quality={'fold_id':fid,'target':name,'n_stockdates':len(g),'coverage':float(np.mean(diff<=0)),
             'pinball':float(np.mean(np.maximum(.75*diff,-.25*diff))),
             'mae':float(np.mean(np.abs(diff))),'q75_offset':float(info['q75_offset']),
             'fit_n':info['fit_n'],'adjust_n':info['adjust_n']}
        qual.append(quality)
        audit.append({'fold_id':fid,'target':name,'map_fit_end':chrono['map_fit_end'],
            'error_fit_end':chrono['error_fit_end'],'adjust_end':chrono['adjust_end'],
            'select_start':chrono['select_start'],'test_start':chrono['test_start'],
            'fit_labels_matured_last':info['fit_matured_last'],
            'adjust_labels_matured_last':info['adjust_matured_last'],
            'test_q75_coverage_descriptive':float(np.mean(g.target_realized<=g.u_pred_q75))})
    rel=pd.read_parquet(sources[forecast][fid]);rel=rel[rel.split.eq('test')].copy()
    rel['dt']=pd.to_datetime(rel.dt).dt.normalize()
    if not required_models.issubset(set(rel.model)):
        raise AssertionError(f'Notebook10 fold {fid} lacks required models {required_models-set(rel.model)}; '
                             'rerun Notebook10 with HGB_WITH_U_Q75,EPISTEMIC_PROXY')
    original=rel[rel.model.eq('HGB_WITH_U_Q75')].copy()
    epi=rel[rel.model.eq('EPISTEMIC_PROXY')][['dt','ticker','u_pct']].rename(columns={'u_pct':'epistemic_percentile'})
    original=original.merge(epi,on=['dt','ticker'],how='left',validate='one_to_one')
    original=original.merge(over_t[['dt','ticker','u_pred_q75']].rename(columns={'u_pred_q75':'overpred_q75'}),
        on=['dt','ticker'],validate='one_to_one')
    original=original.merge(loss_t[['dt','ticker','u_pred_q75']].rename(columns={'u_pred_q75':'negative_return_q75'}),
        on=['dt','ticker'],validate='one_to_one')
    exp=len(A.oos[A.oos.fold_id.eq(fid)])
    if len(original)!=exp or original.duplicated(['dt','ticker']).any():
        raise AssertionError(f'Notebook16 incomplete matched OOS fold {fid}: {len(original)} vs {exp}')
    if original[['u_value','overpred_q75','negative_return_q75','mu','epistemic_percentile']].isna().any().any():
        raise AssertionError('Return-unit reliability prediction missing')
    joined_mu=original[['dt','ticker','mu']].merge(over_t[['dt','ticker','mu']],
        on=['dt','ticker'],validate='one_to_one',suffixes=('_notebook10','_reconstructed'))
    if len(joined_mu)!=len(original) or not np.allclose(joined_mu.mu_notebook10,joined_mu.mu_reconstructed,
                                                        atol=1e-6,rtol=0):
        raise AssertionError('Notebook10 forecast mu is not identical to independently reconstructed H3 return mapper')
    # This fold's test data are prediction-only for economic decision policies.
    # The realized outcome fields are not touched until matched P&L reconstruction.
    for dt,day in original.groupby('dt',sort=True):
        names=select_candidates_from_day(E,day,'SCORE',forecast,n=20)
        ctx,selected=cube_context(E,day,names)
        alpha=selected.mu.to_numpy(float)-float(selected.mu.mean())
        M=interval_gate(ctx.vix_pct,.8)
        lam=BASE_LAMBDA*(1+float(ctx.prm['vix_gamma'])*M)
        aligned=day.set_index('ticker').loc[ctx.tickers]
        abs_u=aligned.u_value.to_numpy(float)
        over_u=aligned.overpred_q75.to_numpy(float)
        loss_u=aligned.negative_return_q75.to_numpy(float)
        epistemic_pct=aligned.epistemic_percentile.to_numpy(float)
        if min(abs_u.min(),over_u.min(),loss_u.min())<-1e-10:raise AssertionError('Negative Q75 signal')
        scale=max(1e-7,float(np.std(alpha)))
        alphas={'NO_U_VIX':alpha,
            'ABS_RETURN_ERROR_Q75':alpha-kappa*M*abs_u,
            'OVERPRED_FORECAST_ERROR_Q75':alpha-kappa*M*over_u,
            'NEGATIVE_RETURN_TAIL_Q75':alpha-kappa*M*loss_u,
            # Rank-source epistemic uncertainty is NOT in return units;
            # this explicit percentile control must NOT be mislabeled magnitude.
            'EPISTEMIC_RANK_PERCENTILE':alpha-kappa*M*scale*penalty(epistemic_pct,.75)}
        for method,altered in alphas.items():
            w=E.solver.solve(altered,ctx.C,lam,cap=cap)
            if abs(w.sum()-1)>1e-4 or w.max()>.1001 or w.min()<-1e-5:
                raise AssertionError('Unfeasible economic MVO weights')
            weights.extend({'dt':dt,'fold_id':fid,'method':method,'ticker':ticker,'weight':float(v)}
                           for ticker,v in zip(ctx.tickers,w))
            if dt not in E.h3_archive_dates:continue
            gross,net,entry,exit_=stockdate_h3_return(E,dt,pd.Series(w,index=ctx.tickers),cost_bp=6.)
            records.append({'dt':dt,'fold_id':fid,'phase':int(A.calendar.set_index('dt').loc[dt,'phase']),
                'forecast_id':forecast,'method':method,'gross':gross,'net':net,'entry_date':entry,'exit_date':exit_,
                'kappa_fixed':kappa,'actual_vix_gate':M,'n_cap':int(np.count_nonzero(w>=cap-1e-5)),
                'mean_u_return_units':float(np.mean(aligned.u_value))})
        if PLACEMENT_CUBE:
            # With the same return forecast, baseline selection is Score-only.
            # Selection uses alpha-kappa*U (return units) across all eligible stocks;
            # MVO uses alpha-kappa*VIX_gate*U with SAME lambda, SAME cap, and
            # covariance freshly estimated for the selected universe.
            frozen_pool=set(A.pools[(fid,pd.Timestamp(dt))])
            burden=float(np.mean(E.day_oos[pd.Timestamp(dt)].loc[sorted(frozen_pool),'deep_u_pct'].to_numpy(float)>.75))
            ctx_score,rr_score=cube_context(E,day,names)
            for umodel,u_col in CUBE_MODELS.items():
                def solve_on(ctxx,u_source,apply_u):
                    xx=day.set_index('ticker').loc[ctxx.tickers]
                    aa=xx.mu.to_numpy(float)-float(xx.mu.mean())
                    uu=xx[u_source].to_numpy(float)
                    return E.solver.solve(aa-(kappa*M*uu if apply_u else 0.),ctxx.C,lam,cap=cap)
                select_u=value_based_top20(day,dt,u_col,kappa)
                ctx_u=E.context(dt,selection_names=select_u)
                solutions={
                    'VIX_SCORE':(ctx_score,solve_on(ctx_score,u_col,False)),
                    'MAG_SELECT_ONLY':(ctx_u,solve_on(ctx_u,u_col,False)),
                    'MAG_ALLOC_ONLY':(ctx_score,solve_on(ctx_score,u_col,True)),
                    'MAG_BOTH':(ctx_u,solve_on(ctx_u,u_col,True))}
                # Post-MVO: exclude top quartile U among the SAME baseline Top20,
                # solve MVO again over the remaining assets with the same lambda.
                known=day.set_index('ticker').loc[ctx_score.tickers]
                high=known[u_col].to_numpy(float) > np.quantile(known[u_col].to_numpy(float),.75)
                keep_names=[t for t,h in zip(ctx_score.tickers,high) if not h]
                if len(keep_names)*cap<1-1e-8:raise AssertionError('Post-filter makes 10% cap infeasible')
                ctx_post=E.context(dt,selection_names=keep_names)
                solutions['MAG_POST_REOPT']=(ctx_post,solve_on(ctx_post,u_col,False))
                for arm,(ct,ww) in solutions.items():
                    if (ww.min()<-2e-5 or ww.max()>cap+2e-5 or abs(ww.sum()-1)>2e-5):
                        raise AssertionError('Bad Q75 placement portfolio: '+str((dt,umodel,arm)))
                    if dt not in E.h3_archive_dates:continue
                    gross16,net16,entry16,exit16=stockdate_h3_return(E,dt,pd.Series(ww,index=ct.tickers),cost_bp=6.)
                    cube_records.append({'dt':dt,'fold_id':fid,'phase':int(A.calendar.set_index('dt').loc[dt,'phase']),
                        'forecast_id':forecast,'reliability_model':umodel,'protocol':'FROZEN',
                        'mechanism':arm,'gross':gross16,'net':net16,
                        'entry_date':entry16,'exit_date':exit16,
                        'actual_stress_gate':M,'uncertainty_burden_frozen_pool':burden,
                        'n_cap':int(np.count_nonzero(ww>=cap-1e-5)),
                        'n_selected':len(ct.tickers),'fixed_kappa':kappa})
    # Single-fold shards for inspection and resumption: only full 26-fold produces headline.
    partial=pd.DataFrame([r for r in records if r['fold_id']==fid])
    save(partial,OUT,f'REL16__H3__F{fid:02d}__RETURNS.csv')
    print('Notebook16 fold completed',fid,'days',partial.dt.nunique(),'models',len(methods))

r=pd.DataFrame(records);w=pd.DataFrame(weights)
save(r,OUT,'REL16_ALL_COMPUTED_H3_RETURNS.parquet')
save(w,OUT,'REL16_ALL_COMPUTED_WEIGHTS.parquet')
save(pd.DataFrame(qual),OUT,'REL16_PREDICTIVE_QUALITY_Q75.csv')
save(pd.DataFrame(audit),OUT,'REL16_LABEL_MATURITY_AND_FIT_AUDIT.csv')
if PLACEMENT_CUBE:
    cube=pd.DataFrame(cube_records)
    if cube.empty:raise AssertionError('Placement cube enabled but empty')
    save(cube,OUT,'REL16_PLACEMENT_CUBE_COMPUTED.parquet')
    if set(folds)==set(range(26)):
        for mdl,g in cube.groupby('reliability_model'):
            if set(g.dt)!=set(E.h3_archive_dates) or set(g.mechanism)!=set(CUBE_PLACEMENTS):
                raise AssertionError('U-Q75 placement cube incomplete: '+mdl)
            if g.duplicated(['dt','mechanism']).any() or len(g)!=len(E.h3_archive_dates)*len(CUBE_PLACEMENTS):
                raise AssertionError('U-Q75 placement cube method/date mismatch: '+mdl)
            save(g,OUT,f'FULL11__{forecast}__{mdl}__FROZEN.parquet')
        cube_metrics=[]
        for (mdl,arm),g in cube.groupby(['reliability_model','mechanism']):
            res16=metrics_return(g.net,g.phase)
            cube_metrics.append({'reliability_model':mdl,'mechanism':arm,**res16})
        save(pd.DataFrame(cube_metrics),OUT,'REL16_Q75_DEFINITION_BY_PLACEMENT_ECONOMICS.csv')
        print('FULL26 definition-by-placement Cube16 exported for Notebook13',len(cube),'method-date rows')
if set(folds)==set(range(26)):
    if set(r.dt)!=set(E.h3_archive_dates):raise AssertionError('Failed exact original H3 execution calendar')
    if r.groupby('method').dt.nunique().min()!=len(E.h3_archive_dates) or r.duplicated(['dt','method']).any():
        raise AssertionError('Incomplete method-date economic periods')
    main=[];ci=[]
    base=r[r.method.eq('NO_U_VIX')].sort_values('dt')
    for name,q in r.groupby('method'):
        q=q.sort_values('dt')
        met=metrics_return(q.net,q.phase)
        main.append({'method':name,**met,'delta_sharpe_vs_official_original_weights':met['sharpe']-OFFICIAL_OURS_SR,
                     'delta_sharpe_vs_own_VIX':met['sharpe']-metrics_return(base.net,base.phase)['sharpe']})
        if name!='NO_U_VIX':
            bs=paired_three_phase_bootstrap(q.net,base.net,q.phase,
                 reps=int(os.getenv('RA16_BOOT_REPS','2000')),block=24,seed=84210+sum(map(ord,name)))
            ci.append({'method':name,**bs})
    save(pd.DataFrame(main),OUT,'REL16_FULL26_ECONOMIC_METRICS.csv')
    save(pd.DataFrame(ci),OUT,'REL16_PAIRED_BOOTSTRAP_VS_MATCHED_VIX.csv')
else:
    warnings.warn('INCOMPLETE FOLDS: only fold shards and diagnostics exported, no full-history metric',RuntimeWarning)
atomic_json({'target_definitions':{
   'ABS_RETURN_ERROR_Q75':'Q75 of abs(realized H3 return - forecast mean), model from Notebook10',
   'OVERPRED_FORECAST_ERROR_Q75':'Q75 of max(forecast H3 return - realized H3 return,0), time-purged fit',
   'NEGATIVE_RETURN_TAIL_Q75':'Q75 of max(-realized H3 return,0), time-purged fit',
   'EPISTEMIC_RANK_PERCENTILE':'Rank-domain epistemic proxy converted to percentile and scaled by cross-sectional alpha SD',
   'NO_U_VIX':'Same return forecast, candidates, C, VIX lambda, without U'},
   'completed_folds':folds,'input_forecast':forecast,'fixed_kappa':kappa,
   'fit_is_point_in_time':True,'economic_ledger':'exact paper next-open through third-close H3 ledger; gross minus 6bp',
   'comparison_q75_equal':True,'placement_cube_enabled':PLACEMENT_CUBE,
   'placement_cube_full26':bool(PLACEMENT_CUBE and set(folds)==set(range(26))),'is_confirmatory':False,
   'note':'H3 forecast labels future_ret_3d; economic PnL from paper price ledger; avoid treating these as interchangeable'},
   OUT/'REL16_MANIFEST.json')
print('Notebook16 complete',len(folds),'folds, result',OUT)
