"""Additional economic endpoints; immutable CE/ES5 and calendar inference stay separate."""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,time
import numpy as np,pandas as pd
from numba import njit
import calendar_paired_inference as source

O=Path(__file__).resolve().parent;OUT=Path(os.environ.get('EXTRA_ECONOMIC_OUTPUT_DIRECTORY',str(O/'additional_economic_inference')));OUT.mkdir(exist_ok=True,parents=True)
SCOPES=['ALL','LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']
METRICS=['mean_h3','sharpe','sortino','annualized_volatility','cumulative_return','max_drawdown']
SCALE=np.array([1e4,1.,1.,100.,100.,100.])

@njit
def evaluate(x,phase,index,path_metrics):
    out=np.full((6,x.shape[1]),np.nan);n=len(index)
    if n==0:return out
    for j in range(x.shape[1]):
        out[0,j]=x[index,j].mean();sr=0.;so=0.;vol=0.;growth=0.;dd=0.
        for ph in range(3):
            count=0;sm=0.;sq=0.;down=0.;wealth=1.;peak=1.;worst=0.
            for t in index:
                if phase[t]!=ph:continue
                r=x[t,j];count+=1;sm+=r;sq+=r*r
                if r<0:down+=r*r
                if path_metrics:
                    wealth*=1+r;peak=max(peak,wealth);worst=min(worst,wealth/peak-1)
            if count<2:
                sr=np.nan;so=np.nan;vol=np.nan;continue
            mean=sm/count;sd=np.sqrt(max(0.,(sq-count*mean*mean)/(count-1)))
            if sd>1e-12:sr+=np.sqrt(84)*mean/sd/3
            else:sr=np.nan
            if down>1e-24:so+=np.sqrt(84)*mean/np.sqrt(down/count)/3
            else:so=np.nan
            vol+=np.sqrt(84)*sd/3;growth+=(wealth-1)/3;dd+=worst/3
        out[1,j]=sr;out[2,j]=so;out[3,j]=vol
        if path_metrics:out[4,j]=growth;out[5,j]=dd
    return out

@njit
def bootstrap(x,phase,regime,indices,pol,ctl):
    out=np.empty((len(indices),616));minimum=np.full(5,len(x))
    for b in range(len(indices)):
        offset=0
        for state in range(5):
            ix=indices[b] if state==0 else indices[b][regime[indices[b]]==state]
            minimum[state]=min(minimum[state],len(ix));v=evaluate(x,phase,ix,state==0)
            for k in range(6 if state==0 else 4):
                for j in range(28):
                    out[b,offset]=(v[k,pol[j]]-v[k,ctl[j]])*SCALE[k];offset+=1
    return out,minimum

def main():
    start=time.perf_counter();x,dates,phase,pol,ctl,hashes=source.source_panel()
    clock=pd.read_csv(source.ARCHIVE/'compact_paths/OFFICIAL_CLOCK_PHASE_AND_STATES.csv',parse_dates=['dt']).set_index('dt').loc[dates]
    # The native phase-clock CSV also contains an older burden definition.
    # Reuse only its phase assignment; primary inference states come from the
    # locked primary return panel, exactly as in the accepted CE/ES5 audit.
    states=pd.read_parquet(source.ARCHIVE/'compact_paths/PRIMARY_DATE_SEED_MEAN_RETURNS.parquet')[['dt','regime']].drop_duplicates()
    states.dt=pd.to_datetime(states.dt);states=states.set_index('dt').loc[dates,'regime']
    assert len(states)==1566
    regime=np.array([SCOPES.index(s) if s in SCOPES else -1 for s in states],np.int64)
    assert [sum(regime==i) for i in range(1,5)]==[683,479,109,255]
    T=len(x);allrows=[];meta=[];theta=[];levels=[]
    for si,name in enumerate(SCOPES):
        ix=np.arange(T) if si==0 else np.flatnonzero(regime==si)
        point=evaluate(x,phase,ix,si==0)
        for k,metric in enumerate(METRICS):
            for j,(m,c) in enumerate((m,c) for m in source.MEASURES for c in source.STAGES):
                valid=si==0 or k<4
                row=dict(scope=name,measure=m,stage=c,metric=metric,n_dates=len(ix),policy_level=float(point[k,pol[j]]*SCALE[k]) if valid else np.nan,control_level=float(point[k,ctl[j]]*SCALE[k]) if valid else np.nan,difference=float((point[k,pol[j]]-point[k,ctl[j]])*SCALE[k]) if valid else np.nan,comparison_status='ELIGIBLE_EXPLORATORY' if valid else 'NOT_COMPARABLE_NONCONTIGUOUS_STATE_PATH',interpretation='WHOLE_PATH_THREE_H3_SLEEVES' if si==0 else 'CONDITIONAL_DISTRIBUTION_NOT_INVESTABLE_PATH')
                levels.append(row)
                if valid:meta.append(row);theta.append(row['difference'])
    theta=np.array(theta);assert len(theta)==616 and len(levels)==840 and np.isfinite(theta).all()
    # Independent agreement with accepted full-window Sharpe and mean anchors.
    known_file=O/'scientific_results/PRIMARY_HEADLINE_COVARIANCE_SENSITIVITY.csv'
    known=pd.read_csv(known_file if known_file.exists() else source.ARCHIVE/'PRIMARY_HEADLINE_COVARIANCE_SENSITIVITY.csv')
    for m,c in [('EPISTEMIC','POST_ALLOCATION'),('TOTAL','BOTH')]:
        z=known[known.scope.eq('ALL')&known.covariance.eq('LedoitWolf')&known.measure.eq(m)&known.cell.eq(c)].iloc[0]
        for metric,expected in [('sharpe',z.delta_sharpe),('mean_h3',z.delta_mean_h3*1e4)]:
            v=next(t['difference'] for t in meta if (t['scope'],t['measure'],t['stage'],t['metric'])==('ALL',m,c,metric));assert abs(v-expected)<1e-9
    for block in [20,6,12]:
        rng=np.random.default_rng(20262119+block);draws=np.empty((9999,616));minimum=np.full(5,T)
        for begin in range(0,9999,96):
            n=min(96,9999-begin);starts=rng.integers(0,T,size=(n,int(np.ceil(T/block))))
            ix=np.ascontiguousarray(((starts[:,:,None]+np.arange(block)[None,None,:])%T).reshape(n,-1)[:,:T])
            d,mins=bootstrap(x,phase,regime,ix,pol,ctl);draws[begin:begin+n]=d;minimum=np.minimum(minimum,mins)
        se,p,raw=source.rw(theta,draws);qs=np.quantile(draws,[.025,.975],axis=0)
        for j,z in enumerate(meta):
            benefit=z['difference']<0 if z['metric']=='annualized_volatility' else z['difference']>0
            allrows.append(dict(z,block_dates=block,replications=9999,bootstrap_seed=20262119+block,basic95_low=float(2*theta[j]-qs[1,j]),basic95_high=float(2*theta[j]-qs[0,j]),bootstrap_se=float(se[j]),p_pointwise=float(raw[j]),p_rw_616=float(p[j]),reject_05=bool(p[j]<.05),direction='BENEFIT' if benefit else 'HARM',family_size=616,inference_status='ESTIMATED_EXPLORATORY' if np.isfinite(p[j]) else 'NOT_ESTIMABLE_BOOTSTRAP_RATIO'))
        print('Block',block,'rejections',sum(r['reject_05'] for r in allrows[-616:]),'min state counts',minimum.tolist(),flush=True)
    result=pd.DataFrame(allrows);result.to_csv(OUT/'ADDITIONAL_ECONOMIC_1848_INTERVALS_AND_SENSITIVITY.csv',index=False)
    primary=result[result.block_dates.eq(20)];primary.to_csv(OUT/'ADDITIONAL_ECONOMIC_616_PRIMARY_INTERVALS.csv',index=False)
    pd.DataFrame(levels).to_csv(OUT/'ADDITIONAL_ECONOMIC_840_COVERAGE_AND_LEVELS.csv',index=False)
    stable=[]
    for ids,z in result.groupby(['scope','measure','stage','metric'],sort=False):
        stable.append(dict(zip(['scope','measure','stage','metric'],ids),all_blocks_reject=bool(z.reject_05.all()),same_direction=bool(z.direction.nunique()==1),primary_p=float(z.loc[z.block_dates.eq(20),'p_rw_616'].iloc[0]),difference=float(z.difference.iloc[0]),direction=z.direction.iloc[0]))
    pd.DataFrame(stable).to_csv(OUT/'ADDITIONAL_ECONOMIC_BLOCK_STABILITY.csv',index=False)
    status=dict(status='PASS_NUMERICAL_EXPLORATORY_INFERENCE',source_sha256=hashes,eligible_primary=616,explicit_not_comparable=224,registered_level_rows=840,sensitivity_interval_rows=1848,original_CE_ES5_family_unchanged=True,calendar_family_unchanged=True,separate_exploratory_family_not_study_wide_FWER=True,no_retraining=True,elapsed_seconds=time.perf_counter()-start,primary_rejections=primary[primary.reject_05].to_dict('records'))
    (OUT/'ADDITIONAL_ECONOMIC_STATUS.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print('DONE',len(primary),'eligible contrasts in',round(status['elapsed_seconds'],1),'seconds',flush=True)

if __name__=='__main__':main()
