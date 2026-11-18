"""Primary-design paired date-block inference. No fitting or portfolio re-optimization."""
from pathlib import Path
import os,json,time,hashlib,itertools,math
import numpy as np
import pandas as pd
from numba import njit

MEASURES=['ALEATORIC','EPISTEMIC','TOTAL','CALIBRATED_Q75','MEMBERSHIP_RISK','BOUNDARY_INSTABILITY','DOWNSIDE_OVERPRED_Q75']
CELLS=['CONTROL','SELECTION_ONLY','ALLOCATION_ONLY','POST_ALLOCATION','BOTH']
SCOPES=['ALL','LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']

@njit
def weighted_es5(counts,values,order,denom):
    out=np.empty((counts.shape[0],values.shape[1]),np.float64)
    for b in range(counts.shape[0]):
        wanted=max(1,int(math.ceil(.05*denom[b])))
        for j in range(values.shape[1]):
            left=wanted;total=0.
            for k in range(order.shape[0]):
                i=order[k,j];take=min(left,counts[b,i])
                total+=take*values[i,j];left-=take
                if left==0:break
            if left!=0:raise ValueError('Tail count failed')
            out[b,j]=total/wanted
    return out

def metric_matrix(counts,x,mask,order):
    c=counts*mask[None,:];n=c.sum(axis=1)
    if np.any(n==0):raise ValueError('Empty resampled state; inference gate closed')
    mean=(c@x)/n[:,None];variance=(c@(x*x))/n[:,None]-mean*mean
    return mean-variance,weighted_es5(counts,x,order,n),mean,variance,n

def rw_adjust(theta,draws):
    se=draws.std(axis=0,ddof=1);active=se>1e-10
    if np.any((~active)&(abs(theta)>1e-8)):raise ValueError('Degenerate nonzero endpoint')
    obs=np.zeros(len(theta));obs[active]=abs(theta[active]/se[active])
    star=np.zeros_like(draws);star[:,active]=abs((draws[:,active]-theta[active])/se[active])
    order=np.argsort(-obs,kind='stable');p=np.ones(len(theta));unadj=np.ones(len(theta));running=0.
    for k,j in enumerate(order):
        if active[j]:
            unadj[j]=(1+np.count_nonzero(star[:,j]>=obs[j]))/(len(draws)+1)
            raw=(1+np.count_nonzero(star[:,order[k:]].max(axis=1)>=obs[j]))/(len(draws)+1)
            running=max(running,raw);p[j]=min(1.,running)
    critical=float(np.quantile(star.max(axis=1),.95,method='higher'))
    return se,p,unadj,critical

def construct_panel(ret):
    q=ret[ret.target.eq('DIRECT_RETURN')&ret.vix_policy.eq(1)].copy()
    counts=q.groupby(['dt','measure','cell']).seed.nunique()
    assert counts.eq(3).all() and len(counts)==1566*35
    clock=q[['dt','phase','regime','fold_id']].drop_duplicates().sort_values('dt')
    assert len(clock)==1566 and clock.dt.nunique()==1566
    g=q.groupby(['dt','measure','cell']).net_h3_fixed6bp.mean().unstack(['measure','cell'])
    cols=[(m,c) for m in MEASURES for c in CELLS]
    g=g.reindex(index=clock.dt,columns=pd.MultiIndex.from_tuples(cols))
    x=np.ascontiguousarray(g.to_numpy(float));assert np.isfinite(x).all()
    policy=np.array([cols.index((m,c)) for m in MEASURES for c in CELLS[1:]])
    control=np.array([cols.index((m,'CONTROL')) for m in MEASURES for c in CELLS[1:]])
    return x,clock,policy,control

def run_primary(ret,out,reps=9999,block=20,seed=20261118):
    start=time.perf_counter();out=Path(out);out.mkdir(exist_ok=True,parents=True)
    x,clock,pol,ctl=construct_panel(ret);T=len(x)
    masks=[np.ones(T,np.int32)]+[(clock.regime.to_numpy()==s).astype(np.int32) for s in SCOPES[1:]]
    assert [int(m.sum()) for m in masks]==[1566,683,479,109,255]
    orders=[np.ascontiguousarray(np.flatnonzero(m)[np.argsort(x[m.astype(bool)],axis=0)],dtype=np.int32) for m in masks]
    point=[];metadata=[];gamma=[]
    for scope,mask,order in zip(SCOPES,masks,orders):
        ce,es,mean,var,n=metric_matrix(np.ones((1,T),np.int32),x,mask,order)
        for metric,v in [('ce_gamma2',ce),('es5',es)]:
            for j,(m,c) in enumerate((m,c) for m in MEASURES for c in CELLS[1:]):
                point.append((v[0,pol[j]]-v[0,ctl[j]])*1e4)
                metadata.append({'scope':scope,'measure':m,'cell':c,'metric':metric,'n_dates':int(n[0])})
        for j,(m,c) in enumerate((m,c) for m in MEASURES for c in CELLS[1:]):
            gamma.append({'scope':scope,'measure':m,'cell':c,'n_dates':int(n[0]),'delta_mean_bp':(mean[0,pol[j]]-mean[0,ctl[j]])*1e4,'delta_variance_bp':(var[0,pol[j]]-var[0,ctl[j]])*1e4,'delta_ce_gamma2_bp':(ce[0,pol[j]]-ce[0,ctl[j]])*1e4,'delta_ce_gamma10_bp':((mean[0,pol[j]]-5*var[0,pol[j]])-(mean[0,ctl[j]]-5*var[0,ctl[j]]))*1e4})
    theta=np.array(point);assert len(theta)==280
    # Source parity is a prerequisite, not merely an API completion status.
    def check(m,c,s,metric,expected):
        j=next(i for i,r in enumerate(metadata) if (r['measure'],r['cell'],r['scope'],r['metric'])==(m,c,s,metric))
        assert abs(theta[j]-expected)<1e-8,(metadata[j],theta[j],expected)
    check('EPISTEMIC','POST_ALLOCATION','ALL','ce_gamma2',.6075336490001665)
    check('TOTAL','BOTH','ALL','ce_gamma2',-2.188828324642886)
    check('TOTAL','BOTH','HIGH_VIX_HIGH_BURDEN','es5',60.75372865534223)
    rng=np.random.default_rng(seed);draws=np.empty((reps,280));min_counts=np.full(5,T)
    for begin in range(0,reps,128):
        b=min(128,reps-begin);starts=rng.integers(0,T,size=(b,int(np.ceil(T/block))))
        ix=((starts[:,:,None]+np.arange(block)[None,None,:])%T).reshape(b,-1)[:,:T]
        counts=np.zeros((b,T),np.int32)
        for i in range(b):counts[i]=np.bincount(ix[i],minlength=T)
        offset=0
        for si,(mask,order) in enumerate(zip(masks,orders)):
            ce,es,mean,var,n=metric_matrix(counts,x,mask,order);min_counts[si]=min(min_counts[si],int(n.min()))
            for v in [ce,es]:draws[begin:begin+b,offset:offset+28]=(v[:,pol]-v[:,ctl])*1e4;offset+=28
        if begin%1024==0:print('Primary paired blocks',begin+b,'/',reps,flush=True)
    se,p,p_raw,crit=rw_adjust(theta,draws);qs=np.quantile(draws,[.025,.975],axis=0)
    rows=[]
    for j,r in enumerate(metadata):
        rows.append(dict(r,estimate_bp=float(theta[j]),bootstrap_se_bp=float(se[j]),basic95_low_bp=float(2*theta[j]-qs[1,j]),basic95_high_bp=float(2*theta[j]-qs[0,j]),simultaneous95_low_bp=float(theta[j]-crit*se[j]),simultaneous95_high_bp=float(theta[j]+crit*se[j]),p_centered_two_sided=float(p_raw[j]),p_romano_wolf_two_sided=float(p[j]),rw_reject_05=bool(p[j]<.05),family_size=280,replications=reps,block_dates=block,bootstrap_seed=seed))
    result=pd.DataFrame(rows);result.to_csv(out/'PRIMARY_RW_ALL_INTERVALS.csv',index=False)
    result[result.scope.ne('ALL')&result.metric.eq('ce_gamma2')].to_csv(out/'FIGURE2_112_MARKERS.csv',index=False)
    pd.DataFrame(gamma).to_csv(out/'PRIMARY_CE_GAMMA10_SENSITIVITY.csv',index=False)
    np.savez_compressed(out/'BOOTSTRAP_DRAWS_KEEP_ON_KAGGLE.npz',theta=theta,draws=draws)
    status={'status':'PASS_PRIMARY_NUMERICAL_INFERENCE','contrasts':280,'family':'all 140 policy/scope contrasts x CE/ES5; two sided; duplicate labels retained','resampled_unit':'entire dated vector, including state labels; seeds averaged first','bootstrap':'circular 20-date blocks, 9999 requested draws','studentization':'fixed consistent bootstrap standard-error scale; centered max-t stepdown','intervals':'pointwise basic; simultaneous single-step max-t; neither mislabeled stepdown-inverted intervals','rejections':result[result.rw_reject_05][['scope','measure','cell','metric','estimate_bp','p_romano_wolf_two_sided']].to_dict('records'),'minimum_state_resample_counts':dict(zip(SCOPES,map(int,min_counts))),'elapsed_seconds':time.perf_counter()-start,'not_new_holdout':True,'global_publication_gate':'NOT_RESOLVED_BY_THIS_INFERENCE_ALONE'}
    (out/'PRIMARY_INFERENCE_STATUS.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2),flush=True)
    return result

def weight_audit(path,out):
    cols=['dt','seed','target','vix_policy','measure','cell','ticker','weight']
    w=pd.read_parquet(path,columns=cols,filters=[('target','==','DIRECT_RETURN'),('vix_policy','==',1)])
    assert len(w)==1566*3*7*5*20
    name=w.groupby('ticker').dt.agg(['min','max']).reset_index();name.columns=['ticker','first_observed_candidate_date_NOT_LISTING_DATE','last_observed_candidate_date'];name.to_csv(out/'OBSERVED_CANDIDATE_NAMES_NOT_IPO_DATES.csv',index=False)
    assert len(name)==75  # exact observed primary-candidate union; not a claimed IPO universe
    positive=w.assign(positive=w.weight.gt(1e-10)).groupby(['dt','seed','measure','cell']).positive.sum()
    assert positive.min()>=10
    pairs=[];all_stage_matrices=[]
    for cell in CELLS[1:]:
        a=w[w.cell.eq(cell)].pivot(index=['dt','seed','ticker'],columns='measure',values='weight').reindex(columns=MEASURES)
        assert a.shape==(93960,7) and a.notna().all().all();v=a.to_numpy();all_stage_matrices.append(v)
        for i,j in itertools.combinations(range(7),2):pairs.append({'cell':cell,'measure_a':MEASURES[i],'measure_b':MEASURES[j],'max_absolute_weight_difference':float(abs(v[:,i]-v[:,j]).max()),'numerically_equal_at_1e_12':bool(np.max(abs(v[:,i]-v[:,j]))<=1e-12)})
    groups=[]
    for i,m in enumerate(MEASURES):
        g=next((g for g in groups if all(np.max(abs(v[:,i]-v[:,MEASURES.index(g[0])]))<=1e-12 for v in all_stage_matrices)),None)
        if g is None:groups.append([m])
        else:g.append(m)
    pd.DataFrame(pairs).to_csv(out/'ALL_SEVEN_SCORE_WEIGHT_EQUIVALENCE.csv',index=False)
    status={'status':'PASS_WEIGHT_AUDIT','score_groups_across_all_four_placements':groups,'number_distinct_numerical_weight_groups':len(groups),'numerical_threshold':1e-12,'minimum_positive_weights_observed':int(positive.min()),'eligibility_geometry':'Two size-15 subsets of the same 20 candidates differ by at most five entrants; this does not bound changes of positive-weight support to five.','cap_geometry':'Nonnegative unit-sum weights capped at 0.10 require at least 10 positive positions.','survivorship':'First observed candidate date is not an IPO/listing date; do not use it to pretend a survivorship rerun.'}
    (out/'WEIGHT_GEOMETRY_AND_EQUIVALENCE.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2),flush=True)

def main():
    spec=PRESPEC
    root=Path('/kaggle/input');out=Path('/kaggle/working/S31_PRIMARY_INFERENCE');out.mkdir(exist_ok=True)
    found={}
    for name,sha in spec['source_sha256'].items():
        matches=list(root.rglob(name));matches=[p for p in matches if hashlib.sha256(p.read_bytes()).hexdigest()==sha]
        if not matches:raise RuntimeError('Exact locked source missing: '+name)
        found[name]=matches[0]
    (out/'PRESPEC_PRIMARY_INFERENCE.json').write_text(json.dumps(spec,indent=2))
    ret=pd.read_parquet(found['R21_ALL_DATED_RETURNS.parquet'])
    run_primary(ret,out,spec['bootstrap']['replications'],spec['bootstrap']['block_length_dates'],spec['bootstrap']['seed'])
    weight_audit(found['R21_ALL_STOCK_WEIGHTS.parquet'],out)
    (out/'SEARCH_SELECTION_DISCLOSURE.txt').write_text('The historical research included a search over 5,846 configurations; the exact selection map to this frozen forecaster is not independently established. Reported Sharpe ratios are not deflated for that search; no selection-bias haircut has been applied. The count alone does not identify the effective independent trial count or trial-Sharpe distribution required for an honest deflated Sharpe estimate.')
    compact=[p for p in out.iterdir() if p.suffix in ['.json','.csv','.txt']]
    assert sum(p.stat().st_size for p in compact)<=10485760
    (out/'COMPACT_DOWNLOAD_MANIFEST.json').write_text(json.dumps([{'name':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in compact],indent=2))
    print('PRIMARY AUDIT COMPLETE; survivorship and model provenance are separate gates.',flush=True)
