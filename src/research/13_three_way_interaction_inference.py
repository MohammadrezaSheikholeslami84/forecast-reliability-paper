# Notebook 13 - Direct tests of Reliability Definition x Regime x Decision Placement.
# Run after Notebook11, optionally Notebook14 for model-health regimes.
import os,json,warnings
from pathlib import Path
import numpy as np,pandas as pd

OUT=output_dir('13_THREE_WAY_INTERACTIONS')
roots=[Path(x.strip()) for x in os.getenv('RA13_CUBE11_ROOTS','').split(',') if x.strip()]
if not roots and Path('/kaggle/input').exists():
    p=sorted(Path('/kaggle/input').rglob('CUBE11_COMPLETENESS_AND_CAVEATS.json'))
    if len(p)==1:roots=[p[0].parent]
    elif len(p)>1:raise AssertionError('Ambiguous Notebook11 Saved Versions; set RA13_CUBE11_ROOTS')
if not roots:raise FileNotFoundError('Attach Notebook11 Saved Version or set RA13_CUBE11_ROOTS')
require_official_upstream_h3(roots,'13')
atomic_json({'protocol':OFFICIAL_H3_PROTOCOL,'from_cube_roots':[str(r) for r in roots],
             'evaluation_only':True},OUT/'H3_OFFICIAL_PROTOCOL.json')
library=find_cube_shards(roots)
if not library:raise FileNotFoundError('No FULL11__<forecast>__<model>__<protocol>.parquet files found')
forecasts=set(x.strip() for x in os.getenv('RA13_FORECASTS','RANK_H1_ORIGINAL,RANK_TO_RETURN_H3').split(','))
protocols=set(x.strip() for x in os.getenv('RA13_PROTOCOLS','FROZEN').split(','))
# Primary, defined BEFORE looking at these output performances (BUT old OOS is exploratory).
pairs=[tuple(x.strip().split(':')) for x in os.getenv('RA13_U_PAIRS',
    'EPISTEMIC_PROXY:HGB_WITH_U_Q75,HISTORICAL_TICKER_Q75:HGB_WITH_U_Q75,ORIGINAL_U_PERCENTILE:HGB_WITH_U_Q75').split(',') if x.strip()]
placements=[tuple(x.strip().split(':')) for x in os.getenv('RA13_PLACEMENT_PAIRS',
    'CURRENT_OURS:PRE_LUS__VIX,PRE_LUS__OURS:PRE_LUS__VIX,POST_MVO_FILTER_REOPT:CURRENT_OURS').split(',') if x.strip()]
assert pairs and placements and all(len(x)==2 for x in pairs+placements)
reps=int(os.getenv('RA13_BOOT_REPS','2000'));block=int(os.getenv('RA13_BOOT_BLOCK','24'))
min_obs=int(os.getenv('RA13_MIN_STATE_N','35'))
allow_health=os.getenv('RA13_REQUIRE_HEALTH','1')=='1'
health_path=os.getenv('RA13_HEALTH14_CSV','').strip()
if not health_path and Path('/kaggle/input').exists():
    found=sorted(Path('/kaggle/input').rglob('HEALTH14_PIT_DAILY_REGIMES.csv'))
    if len(found)==1:health_path=str(found[0])
    elif len(found)>1:raise AssertionError('Ambiguous Notebook14 health calendar; set RA13_HEALTH14_CSV')
if health_path:
    health=pd.read_csv(health_path,parse_dates=['dt'])
    if health.dt.duplicated().any() or not {'model_health_state','model_health_ewm_ic','dt'}.issubset(health):
        raise AssertionError('Invalid Model Health14 output')
else:
    health=None
    if allow_health:raise FileNotFoundError('Attach completed Notebook14 Saved Version for Model Health x regime inference; '
                                             'or set RA13_REQUIRE_HEALTH=0 for VIX/Burden only')
    warnings.warn('No Model Health14: only market-stress and fixed reliability-burden interactions will run.',RuntimeWarning)

records=[];skipped=[];state_descriptive=[]
cache={}
def get_full(key):
    if key not in cache:
        data=full_cube_validation(pd.read_parquet(library[key]))
        if set(data['protocol'])!={key[2]} or set(data['reliability_model'])!={key[1]}:
            raise AssertionError('Full11 filename metadata mismatch')
        cache[key]=data
    return cache[key]

for forecast in sorted(forecasts):
 for protocol in sorted(protocols):
  for model_a,model_b in pairs:
   key_a=(forecast,model_a,protocol);key_b=(forecast,model_b,protocol)
   if key_a not in library or key_b not in library:
       skipped.append({'forecast_id':forecast,'protocol':protocol,'U_A':model_a,'U_B':model_b,
                       'status':'MISSING_FULL26_FOLD_CUBE11','missing':str([k for k in [key_a,key_b] if k not in library])})
       continue
   a=get_full(key_a);b=get_full(key_b)
   for p1,p0 in placements:
    try:tab=make_interaction_panel(a,b,p1,p0)
    except ValueError as err:
        skipped.append({'forecast_id':forecast,'protocol':protocol,'U_A':model_a,'U_B':model_b,
                        'placement_1':p1,'placement_0':p0,'status':'MISSING_OR_INAPPLICABLE_POLICY',
                        'missing':str(err)})
        continue
    state_a=a.drop_duplicates('dt').set_index('dt').reindex(tab.dt)
    state_b=b.drop_duplicates('dt').set_index('dt').reindex(tab.dt)
    fields=['actual_stress_gate','uncertainty_burden_frozen_pool']
    if not set(fields).issubset(state_a) or not set(fields).issubset(state_b):
        raise AssertionError('Cube11 does not contain fixed regime descriptors')
    for col in fields:
        if not np.allclose(state_a[col],state_b[col],atol=1e-8,rtol=0):
            raise AssertionError('Regimes differ by U model, invalid conditional comparison')
    tab['vix_stress_high']=state_a.actual_stress_gate.to_numpy(float)>0
    tab['frozen_u_burden_high']=state_a.uncertainty_burden_frozen_pool.to_numpy(float)>.30
    if health is not None:
        tab=tab.merge(health[['dt','model_health_state']],on='dt',validate='one_to_one')
        if tab.model_health_state.isna().any():raise AssertionError('Health14 missing full executed H3 period')
        tab['model_unhealthy']=tab.model_health_state.eq('UNHEALTHY')
    regimes={'VIX_HIGH_VS_LOW':('vix_stress_high',np.ones(len(tab),bool)),
             'FROZEN_U_BURDEN_HIGH_VS_LOW':('frozen_u_burden_high',np.ones(len(tab),bool))}
    if health is not None:
        regimes['MODEL_UNHEALTHY_VS_HEALTHY']=('model_unhealthy',tab.model_health_state.ne('UNKNOWN').to_numpy())
        # Additional joint test: within high-VIX dates, does model health moderate the placement effect?
        regimes['MODEL_HEALTH_WITHIN_HIGH_VIX']=('model_unhealthy',tab.vix_stress_high.to_numpy() &
            tab.model_health_state.ne('UNKNOWN').to_numpy())
    for regime,(col,valid) in regimes.items():
        sub=tab.loc[valid].sort_values('dt').reset_index(drop=True)
        high=sub[col].to_numpy(bool)
        effect=sub.interaction_return.to_numpy(float)
        result=block_ci_interaction(effect,high,reps=reps,block=block,
            seed=84210+sum(map(ord,forecast+protocol+model_a+model_b+p1+p0+regime)),
            min_per_state=min_obs)
        records.append({'forecast_id':forecast,'protocol':protocol,'U_A':model_a,'U_B':model_b,
           'placement_1':p1,'placement_0':p0,'regime':regime,
           'contrast':'[A:P1-P0]-[B:P1-P0] HIGH minus LOW',
           'mean_interaction_high':float(effect[high].mean()) if high.any() else np.nan,
           'mean_interaction_low':float(effect[~high].mean()) if (~high).any() else np.nan,
           'units':'net H3 return per executed period, not Sharpe difference',**result})
        for label,mask in [('HIGH',high),('LOW',~high)]:
            if mask.sum()==0:continue
            g=sub.loc[mask]
            state_descriptive.append({'forecast_id':forecast,'protocol':protocol,'U_A':model_a,
              'U_B':model_b,'placement_1':p1,'placement_0':p0,'regime':regime,'state':label,
              'n_periods':len(g),'mean_return_interaction':float(g.interaction_return.mean()),
              'mean_U_A_placement_1':float(g.A_policy_1.mean()),
              'mean_U_A_placement_0':float(g.A_policy_0.mean()),
              'mean_U_B_placement_1':float(g.B_policy_1.mean()),
              'mean_U_B_placement_0':float(g.B_policy_0.mean())})
    # Diagnostic paired observations for direct manuscript figure reproduction.
    if os.getenv('RA13_EXPORT_PAIRED','0')=='1':
        save(tab,OUT,f'PAIRED13__{forecast}__{model_a}__{model_b}__{p1}__{p0}.parquet')
if not records:
    save(pd.DataFrame(skipped),OUT,'INTER13_SKIPPED_COMBINATIONS.csv')
    raise RuntimeError('No complete U-model pairs and Decision arms in attached Notebook11 output. '
                       'Run all required Notebook10 and 11 folds before calling Notebook13.')
res=pd.DataFrame(records)
res['p_holm_exploratory']=np.nan
ok=res.status.eq('EXPLORATORY_BOOTSTRAP') & res.p_centered.notna()
if ok.any():
    res.loc[ok,'p_holm_exploratory']=adjusted_holm(res.loc[ok,'p_centered'].to_numpy(float))
res['reject_05_holm_exploratory']=res.p_holm_exploratory.lt(.05).fillna(False)
save(res,OUT,'INTER13_DIRECT_THREE_WAY_INTERACTION_TESTS.csv')
save(pd.DataFrame(state_descriptive),OUT,'INTER13_PAIRED_STATE_DESCRIPTIVE.csv')
save(pd.DataFrame(skipped),OUT,'INTER13_SKIPPED_COMBINATIONS.csv')
atomic_json({'root_names':[str(x) for x in roots],'health_source':health_path or None,
  'n_computed':len(res),'n_inferentially_eligible':int(ok.sum()),'n_unavailable':len(skipped),
  'method':'paired mean H3 net return 3-way difference-in-differences; circular moving-block bootstrap on original chronological dates; centered-bootstrap approximate p; Holm across full family',
  'not_sharpe_interaction':True,'predeclared_in_code_but_not_independent_holdout':True,
  'is_confirmatory':False,'requires_independent_future_holdout':True},OUT/'INTER13_MANIFEST.json')
print('Notebook13 complete',len(res),'tested contrasts; Holm-adjusted',int(ok.sum()),'valid rows')
print(res[['forecast_id','U_A','U_B','placement_1','placement_0','regime','effect','ci_low','ci_high','p_holm_exploratory','status']].to_string(index=False,max_rows=35))
