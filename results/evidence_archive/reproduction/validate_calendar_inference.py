"""Independent pandas/NumPy point-estimate and coverage validation."""
from pathlib import Path
import json,hashlib,importlib.util
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('calendar_runtime',O/'calendar_paired_inference.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
q=pd.read_parquet(r.ARCHIVE/'compact_paths/PRIMARY_DATE_SEED_MEAN_RETURNS.parquet');q.dt=pd.to_datetime(q.dt)
clock=pd.read_csv(r.ARCHIVE/'compact_paths/OFFICIAL_CLOCK_PHASE_AND_STATES.csv',parse_dates=['dt']);q=q.merge(clock[['dt','phase']],on='dt',validate='many_to_one')
saved=r.OUT if (r.OUT/'CALENDAR_PRIMARY_672_MATCHED_COMPARISONS.csv').exists() else r.ARCHIVE
result=pd.read_csv(saved/'CALENDAR_PRIMARY_672_MATCHED_COMPARISONS.csv');allrows=pd.read_csv(saved/'CALENDAR_ALL_INTERVALS_AND_BLOCK_SENSITIVITY.csv')
assert len(result)==672 and len(allrows)==2016
assert not result.duplicated(['window','measure','stage','metric']).any()
assert allrows.groupby(['window','block_dates']).size().eq(224).all()
assert set(result.metric)==set(r.METRICS)

def independent(z):
    v=z.sort_values('dt').net_h3_fixed6bp.to_numpy();d={'mean_h3':v.mean()*1e4,'ce_gamma2':(v.mean()-np.var(v))*1e4,'es5':np.sort(v)[:int(np.ceil(len(v)*.05))].mean()*1e4}
    sleeves=[]
    for _,a in z.sort_values('dt').groupby('phase'):
        v=a.net_h3_fixed6bp.to_numpy();wealth=np.r_[1.,np.cumprod(1+v)]
        sleeves.append([np.sqrt(84)*v.mean()/v.std(ddof=1),np.sqrt(84)*v.mean()/np.sqrt(np.minimum(v,0).dot(np.minimum(v,0))/len(v)),v.std(ddof=1)*np.sqrt(84)*100,(wealth[-1]-1)*100,np.min(wealth/np.maximum.accumulate(wealth)-1)*100])
    d.update(zip(r.METRICS[3:],np.mean(sleeves,axis=0)));return d

errors=[]
for window,z in result.groupby('window'):
    mask=q.dt.dt.year.eq(2020) if window=='YEAR_2020' else q.dt.dt.year.eq(2022) if window=='YEAR_2022' else q.dt.between('2020-02-20','2020-03-24')
    data=q[mask];stats={ids:independent(g) for ids,g in data.groupby(['measure','cell'])}
    for row in z.itertuples():
        p=stats[(row.measure,row.stage)][row.metric];c=stats[(row.measure,'CONTROL')][row.metric]
        errors.extend([abs(p-row.policy_level),abs(c-row.control_level),abs(p-c-row.difference)])
assert max(errors)<1e-9,max(errors)
valid=allrows.p_adjusted_all_three_windows.notna()
assert np.allclose(allrows.loc[valid,'p_adjusted_all_three_windows'],np.minimum(1,3*allrows.loc[valid,'p_rw_within_window']))
assert (allrows.loc[valid,'p_rw_within_window']+1e-12>=allrows.loc[valid,'p_pointwise']).all()
assert (allrows.reject_global_05==(allrows.p_adjusted_all_three_windows<.05)).all()
assert not result[result.metric.isin(['mean_h3','ce_gamma2','sharpe','sortino','cumulative_return','max_drawdown'])].reject_global_05.any()
assert not result[result.window.eq('YEAR_2020')].reject_global_05.any()
assert result[result.window.eq('YEAR_2022')].reject_global_05.sum()==14
assert ((allrows[~valid].window=='COVID_20200220_20200324')&(allrows[~valid].metric=='sortino')&(allrows[~valid].block_dates==6)).all()
frozen_path=O.parent/'supervisor_revision_20261118/research_audit/FROZEN_VALIDATED_RESULTS.json'
frozen=json.loads(frozen_path.read_text()) if frozen_path.exists() else {'artifacts':[]}
for a in frozen['artifacts']:assert hashlib.sha256(Path(a['path']).read_bytes()).hexdigest()==a['sha256']
# Independent comparison against the original (unoptimized) RW implementation.
s=importlib.util.spec_from_file_location('old_runtime',r.ARCHIVE/'reproduction/primary_inference_runtime.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
rng=np.random.default_rng(945);theta=np.array([.2,-.3,.2,.01]);draws=rng.normal(theta,[.1,.1,.1,.3],size=(2000,4));draws[:,2]=draws[:,0]
a=r.rw(theta,draws);b=old.rw_adjust(theta,draws)
assert all(np.allclose(a[i],b[i]) for i in range(3))
status={'status':'PASS_INDEPENDENT_CALENDAR_VALIDATION','point_estimates_checked':672,'maximum_absolute_level_or_contrast_error':max(errors),'complete_primary_rows':len(result),'complete_sensitivity_rows':len(allrows),'frozen_scientific_artifacts_unchanged':len(frozen['artifacts']) if frozen['artifacts'] else 'LOCAL_HISTORICAL_MANIFEST_NOT_AVAILABLE_IN_THIS_DISTRIBUTION','rw_suffix_algorithm_parity':'PASS against accepted primary runtime on synthetic correlated/equivalent endpoints','primary_2022_rejections':14,'short_covid_sortino_nonestimable_sensitivity_rows':int(sum(~valid)),'not_confirmatory':True}
(r.OUT/'INDEPENDENT_CALENDAR_VALIDATION.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2))
