"""Exploratory paired calendar inference on locked, seed-averaged H3 paths.

No training, optimization, downloads or source mutations. See the dated
CALENDAR_EXECUTION_JUSTIFICATION.md for the pre-execution comparison family.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,hashlib,time,importlib.util
import numpy as np
import pandas as pd
from numba import njit

ROOT=Path(__file__).resolve().parent
ARCHIVE=Path(os.environ.get('CALENDAR_EVIDENCE_ARCHIVE',str(ROOT.parent if (ROOT.parent/'compact_paths').exists() else ROOT.parents[1]/'outputs/anonymous_research_release_20261114/paper_repository/results/evidence_archive')))
OUT=Path(os.environ.get('CALENDAR_OUTPUT_DIRECTORY',str(ROOT/'calendar_inference')));OUT.mkdir(exist_ok=True,parents=True)
MEASURES=['ALEATORIC','EPISTEMIC','TOTAL','CALIBRATED_Q75','MEMBERSHIP_RISK','BOUNDARY_INSTABILITY','DOWNSIDE_OVERPRED_Q75']
STAGES=['SELECTION_ONLY','ALLOCATION_ONLY','POST_ALLOCATION','BOTH']
METRICS=['mean_h3','ce_gamma2','es5','sharpe','sortino','annualized_volatility','cumulative_return','max_drawdown']
SCALES=np.array([1e4,1e4,1e4,1.,1.,100.,100.,100.])
REPS=9999

@njit
def levels(x,phase,index):
    n=len(index);out=np.zeros((8,x.shape[1]))
    for j in range(x.shape[1]):
        a=x[index,j];mean=a.mean();variance=((a-mean)**2).mean()
        out[0,j]=mean;out[1,j]=mean-variance
        k=max(1,int(np.ceil(.05*n)));out[2,j]=np.sort(a)[:k].mean()
        for ph in range(3):
            count=0;sm=0.;sq=0.;down=0.;wealth=1.;peak=1.;dd=0.
            for t in range(n):
                ix=index[t]
                if phase[ix]!=ph:continue
                r=x[ix,j];count+=1;sm+=r;sq+=r*r
                if r<0:down+=r*r
                wealth*=1+r;peak=max(peak,wealth);dd=min(dd,wealth/peak-1)
            if count<2:raise ValueError('Degenerate phase')
            mu=sm/count;sd=np.sqrt(max(0.,(sq-count*mu*mu)/(count-1)))
            if sd<1e-12:raise ValueError('Zero volatility')
            out[3,j]+=np.sqrt(84)*mu/sd/3
            # A zero target; RMS negatives over all observations, not just losses.
            if down<=1e-24:out[4,j]=np.nan
            else:out[4,j]+=np.sqrt(84)*mu/np.sqrt(down/count)/3
            out[5,j]+=np.sqrt(84)*sd/3
            out[6,j]+=(wealth-1)/3;out[7,j]+=dd/3
    return out

@njit
def calculate_draws(x,phase,indices,pol,ctl):
    out=np.empty((len(indices),224))
    for b in range(len(indices)):
        v=levels(x,phase,indices[b]);k=0
        for metric in range(8):
            for j in range(28):
                out[b,k]=(v[metric,pol[j]]-v[metric,ctl[j]])*SCALES[metric];k+=1
    return out

def rw(theta,draws):
    valid=np.isfinite(draws).all(axis=0)&np.isfinite(theta)
    if not valid.all():
        se=np.full(len(theta),np.nan);p=se.copy();raw=se.copy()
        se[valid],p[valid],raw[valid]=rw(theta[valid],draws[:,valid])
        return se,p,raw
    se=draws.std(axis=0,ddof=1);active=se>1e-12
    assert not np.any((~active)&(abs(theta)>1e-8))
    observed=np.zeros(len(theta));observed[active]=abs(theta[active]/se[active])
    centered=np.zeros_like(draws);centered[:,active]=abs((draws[:,active]-theta[active])/se[active])
    order=np.argsort(-observed,kind='stable')
    # Suffix maxima avoid repeatedly taking a full matrix maximum.
    maxima=np.maximum.accumulate(centered[:,order[::-1]],axis=1)[:,::-1]
    p=np.ones(len(theta));raw=np.ones(len(theta));running=0.
    for k,j in enumerate(order):
        if active[j]:
            raw[j]=(1+np.count_nonzero(centered[:,j]>=observed[j]))/(len(draws)+1)
            z=(1+np.count_nonzero(maxima[:,k]>=observed[j]))/(len(draws)+1)
            running=max(running,z);p[j]=running
    return se,p,raw

def source_panel():
    files=[ARCHIVE/'compact_paths'/n for n in ['PRIMARY_DATE_SEED_MEAN_RETURNS.parquet','OFFICIAL_CLOCK_PHASE_AND_STATES.csv']]
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert hashes=={'PRIMARY_DATE_SEED_MEAN_RETURNS.parquet':'ddcc15e4ecfa5cc4c948fc9ca4576f5ac30099bd82aafdc811a38b5351688a75','OFFICIAL_CLOCK_PHASE_AND_STATES.csv':'a98e5b4acaf3f3ea03d32cd05b361cb8a8e1cd0ee43e2dab90e2f43d2da27190'},'Locked input hash mismatch'
    q=pd.read_parquet(files[0]);clock=pd.read_csv(files[1]);q.dt=pd.to_datetime(q.dt);clock.dt=pd.to_datetime(clock.dt)
    assert len(q)==54810 and len(clock)==1566 and not q.duplicated(['dt','measure','cell']).any()
    cols=[(m,c) for m in MEASURES for c in ['CONTROL']+STAGES]
    panel=q.pivot(index='dt',columns=['measure','cell'],values='net_h3_fixed6bp').reindex(columns=pd.MultiIndex.from_tuples(cols)).sort_index()
    phase=clock.set_index('dt').loc[panel.index,'phase'].to_numpy(np.int64)
    x=np.ascontiguousarray(panel.to_numpy(float));assert np.isfinite(x).all() and (x>-1).all()
    pol=np.array([cols.index((m,c)) for m in MEASURES for c in STAGES]);ctl=np.array([cols.index((m,'CONTROL')) for m in MEASURES for c in STAGES])
    return x,panel.index,phase,pol,ctl,hashes

def main():
    start=time.perf_counter();x,dates,phase,pol,ctl,hashes=source_panel()
    # Independent anchor checks before any new resampling.
    full=levels(x,phase,np.arange(len(x)))
    known_file=ROOT/'scientific_results/PRIMARY_HEADLINE_COVARIANCE_SENSITIVITY.csv'
    known=pd.read_csv(known_file if known_file.exists() else ARCHIVE/'PRIMARY_HEADLINE_COVARIANCE_SENSITIVITY.csv')
    for m,c in [('EPISTEMIC','POST_ALLOCATION'),('TOTAL','BOTH')]:
        j=[(a,b) for a in MEASURES for b in STAGES].index((m,c))
        z=known[known.scope.eq('ALL')&known.covariance.eq('LedoitWolf')&known.measure.eq(m)&known.cell.eq(c)].iloc[0]
        assert abs((full[3,pol[j]]-full[3,ctl[j]])-z.delta_sharpe)<1e-10
        assert abs((full[1,pol[j]]-full[1,ctl[j]])-z.delta_ce_gamma2)<1e-12
    windows=[('YEAR_2020',dates.year==2020),('YEAR_2022',dates.year==2022),('COVID_20200220_20200324',(dates>=pd.Timestamp('2020-02-20'))&(dates<=pd.Timestamp('2020-03-24')))]
    records=[];levelrows=[]
    for wi,(name,mask) in enumerate(windows):
        xx=np.ascontiguousarray(x[mask]);ph=np.ascontiguousarray(phase[mask]);n=len(xx)
        if wi==2:assert n==24
        point=levels(xx,ph,np.arange(n));theta=np.concatenate([(point[k,pol]-point[k,ctl])*SCALES[k] for k in range(8)])
        for k,metric in enumerate(METRICS):
            for j,(m,c) in enumerate((m,c) for m in MEASURES for c in STAGES):
                levelrows.append(dict(window=name,measure=m,stage=c,metric=metric,policy_level=float(point[k,pol[j]]*SCALES[k]),control_level=float(point[k,ctl[j]]*SCALES[k]),difference=float(theta[k*28+j]),n_dates=n,n_phase_0=int(sum(ph==0)),n_phase_1=int(sum(ph==1)),n_phase_2=int(sum(ph==2))))
        for block in [20,6,12]:
            rng=np.random.default_rng(20261119+wi*100+block);draws=np.empty((REPS,224))
            for begin in range(0,REPS,128):
                b=min(128,REPS-begin);starts=rng.integers(0,n,size=(b,int(np.ceil(n/block))))
                ix=np.ascontiguousarray(((starts[:,:,None]+np.arange(block)[None,None,:])%n).reshape(b,-1)[:,:n])
                draws[begin:begin+b]=calculate_draws(xx,ph,ix,pol,ctl)
            assert not np.isinf(draws).any()
            se,p,raw=rw(theta,draws);quantiles=np.quantile(draws,[.025,.975],axis=0)
            for j,z in enumerate(levelrows[-224:]):
                g=min(1.,3*p[j]) if np.isfinite(p[j]) else np.nan;positive=z['difference']<0 if z['metric']=='annualized_volatility' else z['difference']>0
                records.append(dict(z,block_dates=block,replications=REPS,bootstrap_seed=20261119+wi*100+block,bootstrap_se=float(se[j]),basic95_low=float(2*theta[j]-quantiles[1,j]),basic95_high=float(2*theta[j]-quantiles[0,j]),p_pointwise=float(raw[j]),p_rw_within_window=float(p[j]),p_adjusted_all_three_windows=float(g),reject_global_05=bool(g<.05),direction='BENEFIT' if positive else 'HARM',inference_status='ESTIMATED_EXPLORATORY' if np.isfinite(g) else 'NOT_ESTIMABLE_ZERO_DOWNSIDE_IN_BOOTSTRAP',family_within_window=224,family_windows=3,exploratory=True,short_window=bool(n<60)))
            print(name,'block',block,'n',n,'global rejects',sum(r['reject_global_05'] for r in records[-224:]),flush=True)
    result=pd.DataFrame(records);assert len(result)==2016
    result.to_csv(OUT/'CALENDAR_ALL_INTERVALS_AND_BLOCK_SENSITIVITY.csv',index=False)
    primary=result[result.block_dates.eq(20)].copy();assert len(primary)==672
    primary.to_csv(OUT/'CALENDAR_PRIMARY_672_MATCHED_COMPARISONS.csv',index=False)
    pd.DataFrame(levelrows).to_csv(OUT/'CALENDAR_ALL_POLICY_CONTROL_LEVELS.csv',index=False)
    support=[]
    for ids,z in result.groupby(['window','measure','stage','metric'],sort=False):
        row=dict(zip(['window','measure','stage','metric'],ids));row.update(all_three_block_lengths_reject=bool(z.reject_global_05.all()),all_three_signs_agree=bool(z.direction.nunique()==1),primary_p=float(z.loc[z.block_dates.eq(20),'p_adjusted_all_three_windows'].iloc[0]))
        support.append(row)
    pd.DataFrame(support).to_csv(OUT/'CALENDAR_BLOCK_FRAGILITY_AUDIT.csv',index=False)
    status=dict(status='PASS_NUMERICAL_COMPUTATION_EXPLORATORY',source_sha256=hashes,source_anchor_parity='PASS: full-window CE and phase Sharpe for two headline policies',n_primary_contrasts=672,n_sensitivity_rows=2016,correction='224-endpoint two-sided Romano-Wolf within each window; Bonferroni across 3 windows',bootstrap='9999 paired circular fixed-window blocks; entire 35-path vector and phase labels',primary_block=20,sensitivity_blocks=[6,12],not_new_holdout=True,short_covid_warning='24 dates / eight H3 outcomes per sleeve; bootstrap tails and ratios have limited effective information',primary_rejections=primary[primary.reject_global_05].to_dict('records'),elapsed_seconds=time.perf_counter()-start)
    (OUT/'CALENDAR_INFERENCE_STATUS.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in status.items() if k!='primary_rejections'},indent=2),flush=True)

if __name__=='__main__':main()
