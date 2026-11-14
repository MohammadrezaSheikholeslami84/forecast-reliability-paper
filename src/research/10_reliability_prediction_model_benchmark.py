# Kaggle Notebook 10: reliability-target model families + posterior risk diagnostics.
# The two research helper sources are injected above this source when building the .ipynb.
import os, math, json, warnings
from pathlib import Path
import numpy as np, pandas as pd

A=load_inputs(strict=True)
E=ResearchEngine(A,strict=True)
OUT=output_dir('10_RELIABILITY_PREDICTION_BENCHMARK')
FIT_GATE,RET_GATE,SR_GATE=E.reference_gate(n_sample=10,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
save(FIT_GATE,OUT,'00_LOCKED_FIDELITY.csv')
print('REPRODUCED FROZEN SHARPE',SR_GATE)

FOLDS=[int(x) for x in os.getenv('RA_REL_FOLDS',','.join(map(str,range(26)))).split(',') if x.strip()]
assert FOLDS and len(FOLDS)==len(set(FOLDS)) and set(FOLDS).issubset(set(range(26)))
ALLMODELS=list(REL_MODELS)
selected=os.getenv('RA_REL_MODELS','').strip()
if selected:
    wanted=[s.strip() for s in selected.split(',') if s.strip()]
    if set(wanted)-set(REL_MODELS):raise AssertionError('Unknown reliability models '+str(set(wanted)-set(REL_MODELS)))
    ALLMODELS=wanted
DIRECT_ROOTS=[s.strip() for s in os.getenv('RA_REL_DIRECT_ROOTS','').split(',') if s.strip()]
DIRECT_MODES=[s.strip() for s in os.getenv('RA_REL_DIRECT_MODES','').split(',') if s.strip()]
DIRECT_SEEDS=[int(s.strip()) for s in os.getenv('RA_REL_DIRECT_SEEDS','84210').split(',') if s.strip()]
ENABLE_ENSEMBLE=os.getenv('RA_REL_ENABLE_INDEPENDENT_ENSEMBLE','1')=='1'
REBUILD=os.getenv('RA_REL_REBUILD','0')=='1'
PROVENANCE={'research':'IAFM-26 extended Reliability Prediction Benchmark','n_folds_total':26,
            'requested_folds':FOLDS,'models':ALLMODELS,'direct_roots':DIRECT_ROOTS,
            'direct_modes':DIRECT_MODES,'direct_seeds':DIRECT_SEEDS,
            'calibration':'chronological map_fit / error_fit / adjust / select / OOS, labels matured before next boundary',
            'original_reference_sr':FROZEN_SHARPE,'test_use':'evaluate only; previously repeatedly inspected OOS',
            'synthetic_results':False}
config_path=OUT/'RA10_CONFIG.json'
if config_path.exists() and not REBUILD:
    old=json.loads(config_path.read_text())
    for key in ['models','direct_modes','direct_seeds']:
        if old.get(key)!=PROVENANCE.get(key):
            raise AssertionError('Notebook10 model configuration changed; set RA_REL_REBUILD=1 or use new output directory: '+key)
resume_roots=[x.strip() for x in os.getenv('RA_REL_RESUME_ROOTS','').split(',') if x.strip()]
if resume_roots and not REBUILD:
    imported=resume_saved_kaggle_shards(OUT,resume_roots,'RA10_CONFIG.json',PROVENANCE,
       compare_keys=['models','direct_modes','direct_seeds','calibration'],
       prefixes=['REL10__','MET10__','CURVE10__','AUD10__'])
    print('Reused manifest-matched Notebook10 shard files:',imported)
atomic_json(PROVENANCE,config_path)

# Optional 06 outputs: adding a previously Saved Version preserves all model outputs.
if DIRECT_ROOTS:
    require_official_upstream_h3(DIRECT_ROOTS,'10 direct forecasters')
    available=direct_sources(DIRECT_ROOTS,FOLDS)
    if DIRECT_MODES:
        modes=set(DIRECT_MODES)
        missing=[(m,s) for m in DIRECT_MODES for s in DIRECT_SEEDS if (m,s) not in available]
        if missing:raise AssertionError('Requested GPU modes missing full selected folds '+str(missing))
        available={k:v for k,v in available.items() if k[0] in modes and k[1] in DIRECT_SEEDS}
    print('Existing direct forecasters:',sorted(available))
else:available={}

# Saved full fold shards are read/verified rather than silently refitted.
registry=[]
for fid in FOLDS:
    base=original_forecast_fold(A,E,fid)
    sources=make_rank_forecast_bundle(base,fid)
    if available:
        for (mode,seed),files in sorted(available.items()):
            sources['DIRECT_'+mode+'_S'+str(seed)]=(direct_frame_for_fold(A,fid,mode,seed,files[fid]),
                                                      {'upstream':'Notebook06','mode':mode,'seed':seed})
        if ENABLE_ENSEMBLE:
            by_mode={m:sorted(s for mm,s in available if mm==m) for m,_ in available}
            for mode,seeds in sorted(by_mode.items()):
                if len(seeds)<2:continue
                items=[sources['DIRECT_'+mode+'_S'+str(seed)][0] for seed in seeds]
                ensemble=ensemble_direct_frames(items,mode,seeds)
                sources[ensemble.forecast_id.iloc[0]]=(ensemble,
                    {'upstream':'Notebook06 independent seed ensemble','mode':mode,'seeds':seeds})
    for forecast_id,(fore,src_meta) in sorted(sources.items()):
        fn=OUT/f'REL10__{forecast_id}__F{fid:02d}.parquet'
        statsfile=OUT/f'MET10__{forecast_id}__F{fid:02d}.csv'
        auditfile=OUT/f'AUD10__{forecast_id}__F{fid:02d}.json'
        if fn.exists() and statsfile.exists() and auditfile.exists() and not REBUILD:
            inspect=pd.read_parquet(fn,columns=['dt','ticker','model','split','forecast_id'])
            expected_models=set(ALLMODELS)
            if 'STUDENT' not in forecast_id:expected_models.discard('STUDENT_T4_Q75')
            if 'native_u' not in fore or fore.native_u.isna().all():expected_models.discard('DIRECT_NATIVE_Q75')
            if set(inspect.model)!=expected_models:raise AssertionError('Cached fitted model family differs; use RA_REL_REBUILD=1')
            if set(inspect.forecast_id)!={forecast_id}:raise AssertionError('Cached source changed '+fn.name)
            if inspect[inspect.split.eq('test')].model.nunique()<1:raise AssertionError('Empty cached predictions')
            registry.append({'fid':fid,'forecast_id':forecast_id,'cached':True,'models':int(inspect.model.nunique()),
                'n_test_stockdate':int(inspect[inspect.split.eq('test')].groupby('model').size().min())})
            continue
        forecast_records=[];audit=[];metric_rows=[];curve_records=[]
        fore=fore.copy()
        fore['score']=fore.raw_score.astype(float) if fore.forecast_unit.iloc[0]=='rank' else fore.mu.astype(float)
        fore['score_abs']=fore.score.abs()
        block,audit_chrono=fold_blocks_for_forecast(fore)
        qdf=fore[fore.split.eq('test')]
        topmap={pd.Timestamp(dt):set(A.pools[(fid,pd.Timestamp(dt))])
                for dt in qdf.dt.unique()}
        topkeys={(dt,t) for dt,names in topmap.items() for t in names}
        for model in ALLMODELS:
            kind,tau,goal=REL_MODELS[model]
            # Student-t is a distributional assumption, only appropriate for Student head.
            if model=='STUDENT_T4_Q75' and 'STUDENT' not in forecast_id:continue
            if model=='DIRECT_NATIVE_Q75' and ('native_u' not in fore or fore.native_u.isna().all()):continue
            local={k:v.copy() for k,v in block.items() if k in ['error_fit','adjust','select','test']}
            if goal!='ABS_FORECAST_ERROR':
                # H3 labels for a model trained on H1 Rank/Return have to have
                # matured before subsequent fitting/adjust/selection boundaries.
                adj_start=pd.Timestamp(local['adjust'].dt.min())
                sel_start=pd.Timestamp(local['select'].dt.min())
                test_start=pd.Timestamp(local['test'].dt.min())
                local['error_fit']=local['error_fit'][local['error_fit'].future_exit_date_3d<adj_start].copy()
                local['adjust']=local['adjust'][local['adjust'].future_exit_date_3d<sel_start].copy()
                local['select']=local['select'][local['select'].future_exit_date_3d<test_start].copy()
                if min(len(local[s]) for s in ['error_fit','adjust','select'])<70:
                    raise AssertionError('H3 label maturity removes too much calibration data '+forecast_id)
            if kind=='native':
                preds={s:local[s].copy() for s in ['select','test']}
                for s,g in preds.items():
                    g['u_value']=g.native_u.astype(float)
                    g['u_pct']=g.groupby('dt').u_value.rank(pct=True,method='average')
                inf={'model':model,'kind':kind,'goal':goal,'quantile':tau,
                     'n_fit':len(local['error_fit']),'n_adjust':len(local['adjust']),
                     'adjustment':np.nan,'note':'Native q75 from GPU Notebook06, no OOS fitting'}
            else:
                preds,inf=model_predict_many(model,local,fore.forecast_unit.iloc[0])
            # Label-aware comparison rows; future-return fields are retained
            # ONLY for evaluation and NEVER used as current-time decision features.
            for split,g in preds.items():
                g=g.copy()
                g['forecast_id']=forecast_id
                g['model']=model;g['goal']=goal;g['quantile']=tau
                g['score']=g.mu
                g['score_abs']=np.abs(g.score)
                g['is_original_top20']=pd.MultiIndex.from_frame(g[['dt','ticker']]).isin(topkeys) if split=='test' else False
                g['seed']=int(forecast_id.rsplit('_S',1)[1].split('_')[0]) if '_S' in forecast_id and forecast_id.startswith('DIRECT_') else -1
                required=['dt','ticker','fold_id','split','forecast_id','forecast_target','forecast_unit','mu','model','goal','quantile','u_value','u_pct','actual_error','future_ret','future_ret_3d','vix_pct','vol20','score_abs','is_original_top20','original_u_pct','sigma_a','sigma_e','sigma_t','future_exit_date_3d','seed']
                g=g[required].copy()
                forecast_records.append(g)
                if split=='test':
                    for flag in [False,True]:
                        sub=g[g.is_original_top20] if flag else g
                        if len(sub):
                            m=summarize_risk_model(sub,False)
                            metric_rows.append({'fold_id':fid,'forecast_id':forecast_id,'model':model,
                                'top20_only':flag,**m})
                            cv=curve_by_coverage(sub)
                            cv['fold_id']=fid;cv['forecast_id']=forecast_id;cv['model']=model;cv['top20_only']=flag
                            curve_records.append(cv)
            audit.append({**inf,'fold_id':fid,'forecast_id':forecast_id,
                          'calibration_end':str(local['adjust'].dt.max()),
                          'first_oos_dt':str(local['test'].dt.min()),
                          'source':src_meta if src_meta else 'original frozen deep rank'})
        pred=pd.concat(forecast_records,ignore_index=True)
        require(pred,['dt','ticker','fold_id','split','forecast_id','model','u_value','u_pct'],'RA10 forecast result')
        test=pred[pred.split.eq('test')]
        expected=len(A.oos[A.oos.fold_id.eq(fid)])
        for name,g in test.groupby('model'):
            if len(g)!=expected or g.duplicated(['dt','ticker']).any():
                raise AssertionError(f'Incomplete full-universe OOS {forecast_id}/{fid}/{name}: {len(g)} != {expected}')
        save(pred,OUT,fn.name)
        save(pd.DataFrame(metric_rows),OUT,statsfile.name)
        save(pd.concat(curve_records,ignore_index=True),OUT,f'CURVE10__{forecast_id}__F{fid:02d}.csv')
        atomic_json({'forecast_id':forecast_id,'fold':fid,'chronology':audit_chrono,'models':audit,
                   'source_details':src_meta},auditfile)
        registry.append({'fid':fid,'forecast_id':forecast_id,'cached':False,'models':int(pred.model.nunique()),
              'n_test_stockdate':expected})
        print('COMPLETE fold',fid,forecast_id, 'models',pred.model.nunique(), 'stock/dates',expected)

registry=pd.DataFrame(registry)
save(registry,OUT,'RA10_FOLD_REGISTRY.csv')
# FULL-OOS metrics only when all 26 folds are in this exact root, or after
# an explicit merge of previously sharded notebook Save Versions.
full=[]
for forecast_id in registry.forecast_id.unique():
    files=[OUT/f'REL10__{forecast_id}__F{fid:02d}.parquet' for fid in range(26)]
    if not all(f.is_file() for f in files):
        print('SHARD ONLY (NO FULL-OOS SUMMARY)',forecast_id,'missing',sum(not f.is_file() for f in files));continue
    all_df=pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
    audit_cube_input(all_df,forecast_id,STOCK_DATES_EXPECT)
    for model,g in all_df[all_df.split.eq('test')].groupby('model'):
        for flag in [False,True]:
            sub=g[g.is_original_top20] if flag else g
            sm=summarize_risk_model(sub)
            full.append({'forecast_id':forecast_id,'model':model,'top20_only':flag,**sm})
    print('FULL OOS COMPLETE',forecast_id,'models',all_df.model.nunique())
if full:
    summary=pd.DataFrame(full)
    save(summary,OUT,'RA10_FULL_OOS_PREDICTIVE_METRICS.csv')
    # ALL models get the same full OOS coverage curve; the leading selective
    # risk integral AURC is not interchangeable with 75pct quantile coverage.
    riskcurves=[];auditloss=[]
    BOOT=int(os.getenv('RA_REL_ERROR_BOOT_REPS','3000'))
    for forecast_id in sorted(summary.forecast_id.unique()):
        paths=[OUT/f'REL10__{forecast_id}__F{fid:02d}.parquet' for fid in range(26)]
        oos=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
        oos=oos[oos.split.eq('test')]
        for name,g in oos.groupby('model'):
            for flag in [False,True]:
                sub=g[g.is_original_top20] if flag else g
                if len(sub)==0:continue
                cv=curve_by_coverage(sub)
                cv['forecast_id']=forecast_id;cv['model']=name;cv['top20_only']=flag
                riskcurves.append(cv)
        for challenger,control in [('HGB_WITH_U_Q75','HGB_NO_U_Q75'),
                    ('LINEAR_WITH_U_Q75','LINEAR_NO_U_Q75'),
                    ('HGB_WITH_U_Q75','HISTORICAL_TICKER_Q75')]:
            if not set([challenger,control]).issubset(set(oos.model)):continue
            for flag in [False,True]:
                auditloss.append(paired_error_model_bootstrap(oos,challenger,control,
                   top20=flag,reps=BOOT,block=24,
                   seed=84210+sum(map(ord,forecast_id+challenger+control))+int(flag)))
    if riskcurves:
        save(pd.concat(riskcurves,ignore_index=True),OUT,'RA10_FULL_OOS_RISK_COVERAGE.csv')
    if auditloss:
        tests=pd.DataFrame(auditloss)
        tests['holm_exploratory_p']=holm_adjust(tests.exploratory_centered_null_p.to_numpy(float))
        save(tests,OUT,'RA10_PAIRED_INCREMENTAL_U_BOOTSTRAP.csv')
    # Rank by predictive quality ONLY within matched target/metric family.
    print(summary[summary.model.isin(['LINEAR_WITH_U_Q75','HGB_WITH_U_Q75','HISTORICAL_TICKER_Q75',
      'H3_LOSS_HGB','H3_DOWNSIDE_Q90'])][['forecast_id','model','top20_only','spearman_daily_mean','pinball','coverage','brier','roc_auc']].to_string(index=False) if 'brier' in summary else summary.head().to_string(index=False))

atomic_json({'complete_forecasts':sorted({v['forecast_id'] for v in full}),
  'requested_folds':FOLDS,'n_forecast_arms':len(registry.forecast_id.unique()),
  'n_models_registered':len(ALLMODELS),'interpretation':'historical repeatedly used OOS; not confirmatory'},
  OUT/'RA10_COMPLETENESS.json')
print('Notebook10 output:',OUT)
