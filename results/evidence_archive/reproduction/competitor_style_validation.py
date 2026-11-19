"""Feasible competitor-style validation from already saved primary artifacts."""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import io,json,zipfile,hashlib,time
import numpy as np,pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from arch.bootstrap import SPA
import calendar_paired_inference as primary

O=Path(__file__).resolve().parent;OUT=Path(os.environ.get('COMPETITOR_VALIDATION_OUTPUT_DIRECTORY',str(O/'competitor_style_validation')));OUT.mkdir(exist_ok=True,parents=True)
SCOPES=['ALL','LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']

def hac(v,mask,lag):
    valid=mask&np.isfinite(v);n=int(sum(valid));T=len(v)
    assert n>=50
    mean=float(v[valid].mean());psi=np.zeros(T);psi[valid]=(v[valid]-mean)/(n/T)
    lrv=float(psi@psi/T)
    for l in range(1,lag+1):lrv+=2*(1-l/(lag+1))*float(psi[l:]@psi[:-l]/T)
    assert lrv>0
    se=float(np.sqrt(lrv/T));z=mean/se
    return dict(estimate=mean,n_dates=n,hac_se=se,hac_z=z,normal95_low=mean-norm.ppf(.975)*se,normal95_high=mean+norm.ppf(.975)*se,p_two_sided=float(2*norm.sf(abs(z))))

def main():
    start=time.perf_counter();x,dates,phase,pol,ctl,hashes=primary.source_panel();D=x[:,pol]-x[:,ctl]
    ids=[(m,c) for m in primary.MEASURES for c in primary.STAGES]
    active=D.std(axis=0)>0;assert np.all(D[:,~active]==0)
    pd.DataFrame([dict(measure=m,stage=c,mean_difference_h3_bp=D[:,j].mean()*1e4,active_in_studentization=bool(active[j]),status='TESTED_IN_STRATEGY_SET' if active[j] else 'REGISTERED_EXACT_ZERO_STRUCTURAL_NULL') for j,(m,c) in enumerate(ids)]).to_csv(OUT/'SPA_ALL_28_REGISTERED_PATHS.csv',index=False)
    spa=[]
    for block in [20,6,12]:
        test=SPA(np.zeros(len(D)),-D[:,active],block_size=block,reps=9999,bootstrap='circular',studentize=True,nested=False,seed=20263119+block)
        test.compute();p=test.pvalues
        spa.append(dict(block_dates=block,replications=9999,registered_paths=28,nonzero_studentized_paths=int(active.sum()),consistent_p=float(p['consistent']),lower_p=float(p['lower']),upper_p=float(p['upper']),null='No registered policy has a positive expected net H3 return differential versus matched control',not_DSR=True))
        print('SPA block',block,'consistent p',float(p['consistent']),flush=True)
    pd.DataFrame(spa).to_csv(OUT/'PRIMARY_28_STRATEGY_SPA.csv',index=False)
    candidates=[Path(os.environ['ERROR_SCORE_INPUT_PATH'])] if 'ERROR_SCORE_INPUT_PATH' in os.environ else [O/'validation_inputs/R21_DIRECT_RETURN_ERROR_SCORE_LEDGER.parquet',O.parent.parent/'validation_inputs/R21_DIRECT_RETURN_ERROR_SCORE_LEDGER.parquet']
    error_file=next((p for p in candidates if p.exists()),None)
    if error_file is None:raise FileNotFoundError('Attach the verified Direct Return error ledger; see ERROR_VALIDATION_INPUTS.zip')
    raw=error_file.read_bytes()
    q=pd.read_parquet(io.BytesIO(raw));q=q[q.target.eq('DIRECT_RETURN')].copy();q.dt=pd.to_datetime(q.dt)
    assert len(q)==657720 and q.groupby(['dt','seed','measure']).size().eq(20).all()
    assert np.isfinite(q[['score','abs_error']].to_numpy()).all()
    groups=['dt','seed','measure'];g=q.groupby(groups)
    ur=g.score.rank(method='average');er=g.abs_error.rank(method='average')
    uc=ur-ur.groupby([q[k] for k in groups]).transform('mean');ec=er-er.groupby([q[k] for k in groups]).transform('mean')
    q['ue']=uc*ec;q['uu']=uc*uc;q['ee']=ec*ec
    cov=q.groupby(groups)[['ue','uu','ee']].sum();cov['rho']=cov.ue/np.sqrt(cov.uu*cov.ee)
    corr=cov['rho'].groupby(['dt','measure']).mean().unstack('measure').reindex(dates)
    valid_seeds=cov['rho'].notna().groupby(['dt','measure']).sum().unstack('measure').reindex(dates)
    q=q.sort_values(groups+['score','ticker'],kind='stable');q['position']=q.groupby(groups).cumcount()
    base=q.groupby(groups).abs_error.mean();coverage={}
    for n in [5,10,15]:
        selected=q[q.position<n].groupby(groups).abs_error.mean()
        coverage[n]=(selected-base).groupby(['dt','measure']).mean().unstack('measure').reindex(dates)*1e4
    states=q[['dt','regime']].drop_duplicates().set_index('dt').loc[dates,'regime']
    assert states.value_counts().reindex(SCOPES[1:]).tolist()==[683,479,109,255]
    rows=[];daily=[]
    for m in primary.MEASURES:
        for j,dt in enumerate(dates):
            daily.append(dict(dt=str(dt.date()),measure=m,regime=states.iloc[j],mean_seed_spearman=float(corr[m].iloc[j]),valid_seed_correlations=int(valid_seeds[m].iloc[j]),delta_mae_25_bp=float(coverage[5][m].iloc[j]),delta_mae_50_bp=float(coverage[10][m].iloc[j]),delta_mae_75_bp=float(coverage[15][m].iloc[j])))
    for lag in [20,6,12]:
        current=[]
        for scope in SCOPES:
            mask=np.ones(len(dates),bool) if scope=='ALL' else (states.to_numpy()==scope)
            for m in primary.MEASURES:
                for metric,v in [('spearman',corr[m].to_numpy())]+[(f'mae_retention_{n*5}_minus_random_bp',coverage[n][m].to_numpy()) for n in [5,10,15]]:
                    d=hac(v,mask,lag);direction=d['estimate']>0 if metric=='spearman' else d['estimate']<0
                    directional=float(norm.sf(d['hac_z'])) if metric=='spearman' else float(norm.cdf(d['hac_z']))
                    current.append(dict(scope=scope,measure=m,diagnostic=metric,lag_dates=lag,**d,p_directional=directional,expected_direction=bool(direction),serial_unit='DATE_SEED_AVERAGE_WITH_ORIGINAL_GAPS'))
        assert len(current)==140
        adjusted=multipletests([r['p_two_sided'] for r in current],method='holm')[1]
        for r,p in zip(current,adjusted):r.update(p_holm_140=float(p),reject_05=bool(p<.05))
        rows.extend(current)
    result=pd.DataFrame(rows);result.to_csv(OUT/'SEVEN_SCORE_HAC_RISK_COVERAGE_420_ROWS.csv',index=False)
    result[result.lag_dates.eq(20)].to_csv(OUT/'SEVEN_SCORE_HAC_PRIMARY_140.csv',index=False)
    pd.DataFrame(daily).to_csv(OUT/'DATE_LEVEL_ERROR_DIAGNOSTICS_10962.csv',index=False)
    status=dict(status='PASS_COMPUTATION_VALIDATION_PENDING',source_hashes=hashes,error_ledger_sha256=hashlib.sha256(raw).hexdigest(),direct_return_rows=len(q),daily_diagnostic_rows=len(daily),registered_SPA_paths=28,studentized_SPA_paths=int(active.sum()),diagnostic_primary_endpoints=140,diagnostic_sensitivity_rows=420,HAC_primary_lag=20,undefined_seed_correlations=int(cov.rho.isna().sum()),not_DSR=True,not_new_holdout=True,elapsed_seconds=time.perf_counter()-start)
    (OUT/'COMPETITOR_STYLE_VALIDATION_STATUS.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(json.dumps(status,indent=2),flush=True)

if __name__=='__main__':main()
