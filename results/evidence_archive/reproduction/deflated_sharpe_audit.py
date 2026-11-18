"""Bailey--Lopez de Prado DSR audit for the recorded 5,846-configuration search.

No model training, portfolio optimization, network calls, or substitute Delta-SR
bootstrap. Historical evidence gates are separate from formula unit tests.
"""
from pathlib import Path
import json,hashlib,math
import numpy as np
import pandas as pd
from scipy.stats import norm,skew,kurtosis

NOMINAL_SEARCH_COUNT=5846
MEASURES=['ALEATORIC','EPISTEMIC','TOTAL','CALIBRATED_Q75','MEMBERSHIP_RISK','BOUNDARY_INSTABILITY','DOWNSIDE_OVERPRED_Q75']
CELLS=['CONTROL','SELECTION_ONLY','ALLOCATION_ONLY','POST_ALLOCATION','BOTH']
NO_HAIRCUT='The historical research included a search over 5,846 configurations; reported Sharpe ratios are not deflated for that search, and no selection-bias haircut has been applied.'
REFERENCE='https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf'

def expected_null_max_sharpe(n_independent,trial_sharpe_std):
    """Extreme-value approximation, zero-skill null, all SRs in period units."""
    n=float(n_independent);sd=float(trial_sharpe_std)
    if not np.isfinite(n) or n<1 or not np.isfinite(sd) or sd<0:
        raise ValueError('Invalid independent-trial count or cross-trial SR dispersion')
    if n==1:return 0.0
    euler=float(np.euler_gamma)
    return float(sd*((1-euler)*norm.ppf(1-1/n)+euler*norm.ppf(1-1/(n*math.e))))

def psr(sr,sr_benchmark,n_observations,return_skewness,return_kurtosis):
    """Conventional non-Normal PSR; kurtosis is Pearson, not excess kurtosis."""
    n=int(n_observations);sr=float(sr)
    if n<4:raise ValueError('Insufficient observations')
    den=1-float(return_skewness)*sr+(float(return_kurtosis)-1)*sr*sr/4
    if not np.isfinite(den) or den<=0:raise ValueError('Invalid PSR variance approximation')
    return float(norm.cdf((sr-float(sr_benchmark))*math.sqrt(n-1)/math.sqrt(den)))

def dsr_from_returns(returns,trial_sharpes,n_independent):
    r=np.asarray(returns,float);s=np.asarray(trial_sharpes,float)
    if r.ndim!=1 or len(r)<30 or not np.isfinite(r).all():raise ValueError('Invalid selected return path')
    if s.ndim!=1 or len(s)<2 or not np.isfinite(s).all():raise ValueError('Missing valid trial SR distribution')
    sd=float(r.std(ddof=1));trial_sd=float(s.std(ddof=1))
    if sd<=1e-15 or trial_sd<=1e-15:raise ValueError('Degenerate return or trial-Sharpe dispersion')
    sr=float(r.mean()/sd);g3=float(skew(r,bias=False));g4=float(kurtosis(r,fisher=False,bias=False))
    benchmark=expected_null_max_sharpe(n_independent,trial_sd)
    return dict(sharpe_period=sr,sharpe_annualized_84=sr*math.sqrt(84),n_observations=len(r),skewness=g3,pearson_kurtosis=g4,trial_sharpe_std_period=trial_sd,independent_trials_assumed=float(n_independent),expected_null_max_sharpe_period=benchmark,expected_null_max_sharpe_annualized_84=benchmark*math.sqrt(84),deflated_sharpe_probability=psr(sr,benchmark,len(r),g3,g4),PSR_against_zero=psr(sr,0,len(r),g3,g4))

def self_tests():
    assert abs(psr(0,0,1000,0,3)-.5)<1e-14
    assert expected_null_max_sharpe(1,.1)==0
    assert expected_null_max_sharpe(5846,.1)>expected_null_max_sharpe(100,.1)>0
    assert psr(.2,.1,500,0,3)>psr(.1,.1,500,0,3)
    return {'status':'PASS_FORMULA_SELF_TESTS_ONLY','empirical_DSR_claim':False}

def find_one(roots,name,required=True):
    found=[]
    for root in roots:
        if Path(root).is_dir():
            found.extend(p for p in Path(root).rglob(name) if 'TEMPLATES_NOT_REAL_DATA' not in p.parts)
    found=list(dict.fromkeys(p.resolve() for p in found))
    if not found:
        if required:raise FileNotFoundError(name)
        return None
    hashes={hashlib.sha256(p.read_bytes()).hexdigest() for p in found}
    if len(hashes)>1:raise ValueError('Ambiguous different input versions: '+name)
    return found[0]

def run_audit(roots,out,expected_hashes=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tests=self_tests();(out/'FORMULA_SELF_TESTS.json').write_text(json.dumps(tests,indent=2))
    names=['PRIMARY_DATE_SEED_MEAN_RETURNS.parquet','OFFICIAL_CLOCK_PHASE_AND_STATES.csv','PRIMARY_HEADLINE_COVARIANCE_SENSITIVITY.csv']
    files={n:find_one(roots,n) for n in names}
    for n,p in files.items():
        if expected_hashes and n in expected_hashes and hashlib.sha256(p.read_bytes()).hexdigest()!=expected_hashes[n]:raise ValueError('Source hash mismatch: '+n)
    paths=pd.read_parquet(files[names[0]]);clock=pd.read_csv(files[names[1]])
    paths['dt']=pd.to_datetime(paths.dt);clock['dt']=pd.to_datetime(clock.dt)
    assert len(paths)==54810 and clock.dt.nunique()==1566 and len(clock)==1566
    assert not paths.duplicated(['dt','measure','cell']).any()
    panel=paths.merge(clock[['dt','phase']],on='dt',how='left',validate='many_to_one')
    assert panel.phase.notna().all() and set(panel.measure)==set(MEASURES)
    assert panel.groupby(['measure','cell']).size().eq(1566).all()
    moments=[]
    for (m,c,phase),z in panel.groupby(['measure','cell','phase']):
        z=z.sort_values('dt');r=z.net_h3_fixed6bp.to_numpy(float);sr=float(r.mean()/r.std(ddof=1))
        moments.append(dict(measure=m,cell=c,phase=int(phase),first_date=str(z.dt.min().date()),last_date=str(z.dt.max().date()),n_observations=len(r),sharpe_period=sr,sharpe_annualized_84=sr*math.sqrt(84),skewness=float(skew(r,bias=False)),pearson_kurtosis=float(kurtosis(r,fisher=False,bias=False)),role='DESCRIPTIVE_MOMENTS_NOT_DEFLATED_SHARPE'))
    moments=pd.DataFrame(moments);assert len(moments)==105
    moments.to_csv(out/'OBSERVED_FROZEN_PATH_MOMENTS_105.csv',index=False)
    # Independent parity with previously accepted Sharpe differences.
    known=pd.read_csv(files[names[2]])
    for measure,cell in [('EPISTEMIC','POST_ALLOCATION'),('TOTAL','BOTH')]:
        avg=moments[moments.measure.eq(measure)].groupby('cell').sharpe_annualized_84.mean()
        expected=float(known[known.scope.eq('ALL')&known.covariance.eq('LedoitWolf')&known.measure.eq(measure)&known.cell.eq(cell)].delta_sharpe.iloc[0])
        assert abs(float(avg[cell]-avg['CONTROL'])-expected)<1e-10
    trial_file=find_one(roots,'DSR_HISTORICAL_TRIAL_LEDGER.csv',False)
    trace_file=find_one(roots,'DSR_SELECTED_STRATEGY_TRACE.json',False)
    gaps=[]
    if trial_file is None:gaps.append('MISSING_SOURCE: Comparable per-configuration Sharpe estimates for the 5,846 historical trials; six group averages do not identify variance across trials.')
    if trace_file is None:gaps.append('MISSING_SOURCE: Historical selection record linking the selected portfolio/forecaster and exact return convention to that search.')
    base={'supervisor_requirement':'Deflated Sharpe for the frozen forecaster given 5,846 searched configurations, or explicit no-haircut statement','nominal_historical_configurations':NOMINAL_SEARCH_COUNT,'formula_reference':REFERENCE,'validated_phase_moment_rows':len(moments),'saved_primary_sharpe_parity':'PASS_2_HEADLINE_COMPARISONS','no_training':True,'no_optimizer_run':True,'not_a_Delta_Sharpe_bootstrap':True,'primary_CE_ES5_p_values_not_reused':True}
    if gaps:
        base.update(status='NOT_ESTIMABLE_MISSING_HISTORICAL_INPUTS',missing_inputs=gaps,empirical_DSR_computed=False,publication_gate='NO_DSR_CLAIM; retain the supervisor-permitted no-haircut disclosure')
        pd.DataFrame([{'status':base['status'],'nominal_trials':5846,'DSR':'NOT_ESTIMABLE','reason':' | '.join(gaps)}]).to_csv(out/'DSR_RESULT_STATUS.csv',index=False)
        (out/'MANUSCRIPT_NO_HAIRCUT_STATEMENT.txt').write_text(NO_HAIRCUT)
    else:
        trials=pd.read_csv(trial_file);trace=json.loads(trace_file.read_text())
        required={'configuration_id','phase','sharpe_period','horizon_sessions','periods_per_year','first_date','last_date','n_observations','source_sha256'}
        if not required.issubset(trials):raise ValueError('Incomplete trial ledger schema')
        if trials.duplicated(['configuration_id','phase']).any():raise ValueError('Duplicate trial/phase entries')
        if trials.configuration_id.nunique()!=5846 or len(trials)!=5846*3:raise ValueError('The complete 5846-trial, three-phase ledger is required')
        if not trials.horizon_sessions.eq(3).all() or not trials.periods_per_year.eq(84).all():raise ValueError('NOT_COMPARABLE: H1/rank search summaries cannot be silently pooled with H3 phase Sharpe')
        if not trials.source_sha256.astype(str).str.fullmatch('[0-9a-f]{64}').all():raise ValueError('Missing trial-source identities')
        required_trace=['configuration_id','measure','cell','frozen_forecaster_source_sha256','historical_selection_record_sha256','n_independent','independent_trial_count_basis']
        if any(k not in trace for k in required_trace):raise ValueError('Missing selection/count provenance')
        if trace['independent_trial_count_basis'] not in ['ASSUMED_NOMINAL_INDEPENDENCE','RECOVERED_DEPENDENCE_ANALYSIS']:raise ValueError('Independent-trial basis must be explicit')
        n_eff=float(trace['n_independent'])
        if not 1<=n_eff<=5846:raise ValueError('Invalid independent-trial count')
        if trace['independent_trial_count_basis']=='ASSUMED_NOMINAL_INDEPENDENCE' and n_eff!=5846:raise ValueError('Nominal-independence case must use N=5846')
        if trace['independent_trial_count_basis']=='RECOVERED_DEPENDENCE_ANALYSIS':
            proof=find_one(roots,'DSR_DEPENDENCE_ANALYSIS.json')
            if hashlib.sha256(proof.read_bytes()).hexdigest()!=trace.get('dependence_analysis_sha256'):raise ValueError('Missing or inconsistent dependence-analysis source')
            dep=json.loads(proof.read_text())
            if abs(float(dep['n_independent'])-n_eff)>1e-10 or dep.get('trial_ledger_sha256')!=hashlib.sha256(trial_file.read_bytes()).hexdigest():raise ValueError('Independent-trial estimate does not bind to this ledger')
        record=find_one(roots,'DSR_HISTORICAL_SELECTION_RECORD.txt')
        if hashlib.sha256(record.read_bytes()).hexdigest()!=trace['historical_selection_record_sha256']:raise ValueError('Historical selection record hash mismatch')
        if trace['frozen_forecaster_source_sha256']!='3c409206d7a0afa39e1212f0656de398474b060555f90272c5c1f739ebe123d9':raise ValueError('Frozen forecaster source mismatch')
        if trace['measure'] not in MEASURES or trace['cell'] not in CELLS:raise ValueError('Unknown selected policy; never select the largest observed Sharpe automatically')
        rows=[]
        for phase in [0,1,2]:
            z=panel[panel.measure.eq(trace['measure'])&panel.cell.eq(trace['cell'])&panel.phase.eq(phase)].sort_values('dt')
            t=trials[trials.phase.eq(phase)];selected=t[t.configuration_id.eq(trace['configuration_id'])]
            if len(selected)!=1:raise ValueError('Selected strategy is absent from complete trial ledger')
            for key,val in [('first_date',str(z.dt.min().date())),('last_date',str(z.dt.max().date()))]:
                if not pd.to_datetime(t[key]).dt.strftime('%Y-%m-%d').eq(val).all():raise ValueError('NOT_COMPARABLE: historical trials use different calendars')
            if not t.n_observations.eq(len(z)).all():raise ValueError('Trial/selected sample lengths differ')
            sr=z.net_h3_fixed6bp.mean()/z.net_h3_fixed6bp.std(ddof=1)
            if abs(float(selected.sharpe_period.iloc[0])-sr)>1e-10:raise ValueError('Selected trial statistic fails return-path parity')
            row=dsr_from_returns(z.net_h3_fixed6bp,t.sharpe_period,n_eff)
            row.update(phase=phase,configuration_id=trace['configuration_id'],trial_count_basis=trace['independent_trial_count_basis'],interpretation='CONVENTIONAL_DSR_CONDITIONAL_ON_STATED_TRIAL_MODEL; not a fresh holdout or CE/ES5 discovery')
            rows.append(row)
        pd.DataFrame(rows).to_csv(out/'DEFLATED_SHARPE_BY_ORIGINAL_PHASE.csv',index=False)
        base.update(status='CALCULATED_CONDITIONAL_DSR_REQUIRES_PROVENANCE_REVIEW',empirical_DSR_computed=True,independent_trial_basis=trace['independent_trial_count_basis'],publication_gate='HUMAN_REVIEW_REQUIRED: verify historical selection link and independence/dependence assumptions; do not average three phase probabilities')
    base['source_hashes']={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in files.items()}
    (out/'DSR_AUDIT_STATUS.json').write_text(json.dumps(base,indent=2))
    return base
