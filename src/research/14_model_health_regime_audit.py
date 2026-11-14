# Notebook 14 - PIT model-health regimes: distinguish market stress from model failure.
import os,json, warnings
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score

A=load_inputs(strict=True)
E=ResearchEngine(A,strict=True)
OUT=output_dir('14_PIT_MODEL_HEALTH_REGIMES')
fd,ref,baseline=E.reference_gate(n_sample=int(os.getenv('RA14_FIDELITY_DATES','20')),atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
save(fd,OUT,'00_ORIGINAL_WEIGHT_FIDELITY.csv')

# The label is *next-session realized* rank IC for original frozen forecast.
# This label is never used for a decision until its actual H1 exit has passed.
panel_exit=A.panel[['dt','ticker','future_exit_date']].copy()
check=A.oos[['dt','ticker','deep_score','future_ret']].merge(
    panel_exit,on=['dt','ticker'],how='left',validate='one_to_one')
check['future_exit_date']=pd.to_datetime(check.future_exit_date).dt.normalize()
events=[]
for dt,g in check.groupby('dt',sort=True):
    usable=g.dropna(subset=['deep_score','future_ret','future_exit_date'])
    ic=safe_rank_ic(usable.deep_score,usable.future_ret)
    if not np.isfinite(ic):continue
    mat=pd.Timestamp(usable.future_exit_date.max())
    if mat<=pd.Timestamp(dt):
        raise AssertionError('H1 RankIC maturity not strictly after signal date')
    events.append({'dt':pd.Timestamp(dt),'label_matured_at':mat,'rank_ic':ic,
                   'n_stocks':len(usable),'fold_id':int(A.calendar.set_index('dt').loc[dt,'fold_id'])})
events=pd.DataFrame(events)
if len(events)<1450:raise AssertionError('Insufficient original OOS rank IC events')
health=past_only_health(events,A.calendar.dt,
    halflife=int(os.getenv('RA14_HEALTH_HALFLIFE','30')),
    min_history=int(os.getenv('RA14_HEALTH_MIN_HISTORY','20')))
health=health.merge(A.calendar[['dt','fold_id','vix_pct','gate']],on='dt',validate='one_to_one')
health['market_stress_state']=np.where(health.vix_pct>.8,'HIGH_VIX','LOW_VIX')
health['health_market_joint_state']=health.market_stress_state+'__'+health.model_health_state
health['model_health_binary_active']=(health.model_health_state!='UNHEALTHY').astype(int)
health['vix_only_binary_active']=(health.vix_pct<=.8).astype(int)
# Unknown health is not classified. A live policy is ACTIVE during warm-up rather
# than retrospectively labeling early dates as healthy.
health=health.merge(events[['dt','rank_ic','label_matured_at']],on='dt',how='left',validate='one_to_one')
valid=health.model_health_state.ne('UNKNOWN') & health.rank_ic.notna()
if valid.sum()<200:raise AssertionError('Too few matured decisions for health evaluation')
true=(health.loc[valid,'rank_ic']>0).astype(int)
auc_health=float(roc_auc_score(true,health.loc[valid,'model_health_ewm_ic'])) if true.nunique()==2 else np.nan
auc_vix=float(roc_auc_score(true,-health.loc[valid,'vix_pct'])) if true.nunique()==2 else np.nan
suff=health.loc[valid].copy()
metrics=pd.DataFrame([
 {'metric':'rankic_good_day_auroc','model_health':auc_health,'vix_only':auc_vix,'n':len(suff)},
 {'metric':'active_days_fraction','model_health':float(suff.model_health_binary_active.mean()),
  'vix_only':float(suff.vix_only_binary_active.mean()),'n':len(suff)},
 {'metric':'precision_good_day_given_active',
  'model_health':float((suff.loc[suff.model_health_binary_active.eq(1),'rank_ic']>0).mean()),
  'vix_only':float((suff.loc[suff.vix_only_binary_active.eq(1),'rank_ic']>0).mean()),'n':len(suff)}
])
save(events,OUT,'HEALTH14_MATURED_ORIGINAL_RANKIC_EVENTS.csv')
save(health,OUT,'HEALTH14_PIT_DAILY_REGIMES.csv')
save(metrics,OUT,'HEALTH14_GATE_CLASSIFICATION.csv')
# Test negative controls: health at any dt must rely strictly on labels matured<dt.
nonempty=health[health.available_rankic_events.gt(0) & health.last_matured_label_date.notna()]
assert (nonempty.last_matured_label_date<nonempty.dt).all()

# Optional economic comparison from Notebook11 full H3 price-execution ledger.
# The no-gate equity strategy is distinct from a gate which holds CASH when off.
roots=[Path(x.strip()) for x in os.getenv('RA14_CUBE11_ROOTS','').split(',') if x.strip()]
if not roots and Path('/kaggle/input').exists():
    p=sorted(Path('/kaggle/input').rglob('CUBE11_COMPLETENESS_AND_CAVEATS.json'))
    if len(p)==1:roots=[p[0].parent]
    elif len(p)>1:
        raise AssertionError('Multiple Notebook11 Saved Versions: set RA14_CUBE11_ROOTS explicitly')
if roots:
    require_official_upstream_h3(roots,'14')
    library=find_cube_shards(roots)
    forecasts=set(x.strip() for x in os.getenv('RA14_FORECASTS','RANK_H1_ORIGINAL,RANK_TO_RETURN_H3').split(','))
    models=set(x.strip() for x in os.getenv('RA14_MODELS','ORIGINAL_U_PERCENTILE,EPISTEMIC_PROXY,HGB_WITH_U_Q75,H3_LOSS_HGB').split(','))
    protocol=os.getenv('RA14_PROTOCOL','FROZEN').strip().upper()
    arms=set(x.strip() for x in os.getenv('RA14_ARMS','VIX_SCORE,CURRENT_OURS,PRE_LUS__VIX,PRE_LUS__OURS').split(','))
    selected=[(k,v) for k,v in library.items() if k[0] in forecasts and k[1] in models and k[2]==protocol]
    if not selected:raise AssertionError('Notebook11 root found, but no specified completed full-H3 combinations')
    rows=[];cond=[];trades=[]
    for (forecast,model,proto),p in selected:
        z=full_cube_validation(pd.read_parquet(p),E.h3_archive_dates)
        z=z[z.mechanism.isin(arms)].copy()
        if z.empty:continue
        z=z.merge(health[['dt','model_health_state','market_stress_state','health_market_joint_state',
            'model_health_binary_active','vix_only_binary_active']],on='dt',validate='many_to_one')
        if z.model_health_state.isna().any():raise AssertionError('Health missing on original H3 signal date')
        for arm,group in z.groupby('mechanism'):
            group=group.sort_values('dt').copy()
            options={'UNGATED':np.ones(len(group),dtype=bool),
                     'MODEL_HEALTH_GATE':group.model_health_binary_active.astype(bool).to_numpy(),
                     'VIX_BINARY_GATE':group.vix_only_binary_active.astype(bool).to_numpy()}
            for gatename,active in options.items():
                # Counterfactual: no trade, cash return 0, no 6bp fee on abstain days.
                rr=np.where(active,group.net.to_numpy(float),0.)
                gross=np.where(active,group.gross.to_numpy(float),0.)
                from_return=metrics_return(rr,group.phase.to_numpy())
                rows.append({'forecast_id':forecast,'reliability_model':model,'protocol':proto,
                    'mechanism':arm,'gate_policy':gatename,'n_dates':len(group),
                    'trade_fraction':float(active.mean()),'mean_h3_net':float(rr.mean()),
                    'sharpe_h3_phase_proxy':from_return.get('sharpe',np.nan),
                    'mean_gross':float(gross.mean())})
                trades.extend({'dt':dt,'phase':ph,'forecast_id':forecast,'reliability_model':model,
                      'protocol':proto,'mechanism':arm,'gate_policy':gatename,'net':float(n),
                      'gross':float(g),'active':bool(a),
                      'health_market_joint_state':state}
                       for dt,ph,n,g,a,state in zip(group.dt,group.phase,rr,gross,active,group.health_market_joint_state))
            for state,q in group.groupby('health_market_joint_state'):
                if 'UNKNOWN' in state:continue
                conf=metrics_return(q.net,q.phase)
                cond.append({'forecast_id':forecast,'reliability_model':model,'protocol':proto,
                     'mechanism':arm,'regime':state,'n_h3':len(q),'mean_h3_net':float(q.net.mean()),
                     'conditional_phase_sharpe_descriptive':conf.get('sharpe',np.nan)})
    if not rows:raise AssertionError('Selected Cube11 arms not present')
    save(pd.DataFrame(rows),OUT,'HEALTH14_COUNTERFACTUAL_GATE_POLICY_METRICS.csv')
    save(pd.DataFrame(cond),OUT,'HEALTH14_REGIME_CONDITIONAL_PORTFOLIO.csv')
    save(pd.DataFrame(trades),OUT,'HEALTH14_GATE_POLICY_H3_RETURNS.parquet')
    print('Gate policy economic study complete',len(rows),'rows; descriptive only, no live cash NAV')
else:
    warnings.warn('Notebook11 Saved Version not attached. PIT health calendars and AUROC are complete; '
                  'economic portfolio comparisons skipped. Attach Notebook11 output and rerun.',RuntimeWarning)

atomic_json({'purpose':'PIT-safe lagged model-health versus market VIX stress',
    'n_oos_signal_dates':len(health),'n_matured_rankic_events':len(events),
    'min_event_count':int(os.getenv('RA14_HEALTH_MIN_HISTORY','20')),
    'health_uses_future':False,'economic_counterfactual':'when no trade, cash return=0; no fee; not executed NAV',
    'reference_original_h3_sharpe':baseline,'is_confirmatory':False,
    'caveat':'Same 2019-2025 historical OOS used repeatedly; confirm on a fresh holdout.'},
    OUT/'HEALTH14_MANIFEST.json')
print('14 DONE',OUT,'AUC model-health',auc_health,'AUC VIX',auc_vix)
