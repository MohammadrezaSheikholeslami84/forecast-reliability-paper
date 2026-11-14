"""Real-input, matched-workload benchmark. No production shard commits."""
import os,time,json,hashlib,cProfile,pstats,io
from pathlib import Path
import numpy as np
import pandas as pd
from ra_core import *
from ra_cube_core import *
from ra_deep_performance import *

TOLERANCES={'input_bits':'exact','weights_atol':1e-6,'weights_rtol':1e-5,
            'objective_atol':1e-10,'objective_rtol':1e-7,'returns_atol':1e-8,'returns_rtol':1e-6,'sharpe_atol':1e-5}
CASES=[('RANK_H1_ORIGINAL',0),('RANK_TO_RETURN_H1',12),('RANK_TO_RETURN_H3',25)]

class ProblemMonitor:
    def __init__(self):self.constructions=0;self.construction_seconds=0.;self.solves=[];self.cholesky_calls=0;self.cholesky_seconds=0.
    def __enter__(self):
        import cvxpy as cp
        self.cp=cp;self.old_init=cp.Problem.__init__;self.old_solve=cp.Problem.solve;self.old_chol=np.linalg.cholesky;outer=self
        def init(prob,*a,**kw):
            t=time.perf_counter()
            try:return outer.old_init(prob,*a,**kw)
            finally:outer.constructions+=1;outer.construction_seconds+=time.perf_counter()-t
        def solve(prob,*a,**kw):
            t=time.perf_counter()
            try:return outer.old_solve(prob,*a,**kw)
            finally:
                stats=prob.solver_stats
                outer.solves.append({'wall_seconds':time.perf_counter()-t,'solver':None if stats is None else stats.solver_name,
                    'backend_seconds':None if stats is None else stats.solve_time,'status':prob.status,'iterations':None if stats is None else stats.num_iters})
        def chol(*a,**kw):
            t=time.perf_counter()
            try:return outer.old_chol(*a,**kw)
            finally:outer.cholesky_calls+=1;outer.cholesky_seconds+=time.perf_counter()-t
        cp.Problem.__init__=init;cp.Problem.solve=solve;np.linalg.cholesky=chol
        return self
    def __exit__(self,*a):self.cp.Problem.__init__=self.old_init;self.cp.Problem.solve=self.old_solve;np.linalg.cholesky=self.old_chol

class RequestTrace:
    def __init__(self,delegate):self.delegate=delegate;self.rows=[];self.inputs={};self.scope=None;self.mechanism=None
    def bind(self,dt,tickers,fold=None):
        self.scope=(str(pd.Timestamp(dt)),tuple(tickers),fold)
        if hasattr(self.delegate,'bind'):self.delegate.bind(dt,tickers,fold)
    def set_mechanism(self,m):
        self.mechanism=m
        if hasattr(self.delegate,'set_mechanism'):self.delegate.set_mechanism(m)
    def solve(self,alpha,C,lam=10.,cap=.1,tail=None,robust=0.,scale=.01,M=0.,warm=True):
        a=np.asarray(alpha,dtype=np.float64);cov=np.asarray(C,dtype=np.float64)
        d=np.zeros(len(a)) if tail is None else np.asarray(tail,dtype=np.float64)
        r=np.maximum(0,float(robust)*float(scale)*float(M)*d)
        if not all(np.isfinite(x).all() for x in (a,cov,d)):raise AssertionError('Nonfinite benchmark solve')
        h=hashlib.sha256()
        for v in (a,cov,r,np.array([lam,cap,warm],dtype=np.float64)):h.update(v.shape.__repr__().encode());h.update(v.tobytes())
        digest=h.hexdigest()
        if digest not in self.inputs:self.inputs[digest]=(a.copy(),cov.copy(),r.copy(),np.array([lam,cap,float(warm)]))
        t=time.perf_counter();z=self.delegate.solve(alpha,C,lam,cap,tail,robust,scale,M,warm)
        objective=float(a@z-float(lam)*z@cov@z-np.linalg.norm(r*z))
        self.rows.append({'input_hash':digest,'scope':repr(self.scope),'mechanism':self.mechanism,'n':len(a),
            'alpha_hash':hashlib.sha256(a.tobytes()).hexdigest(),'covariance_hash':hashlib.sha256(cov.tobytes()).hexdigest(),
            'objective':objective,'budget_violation':float(abs(z.sum()-1)),'cap_violation':max(0.,float(z.max()-cap)),
            'wall_seconds':time.perf_counter()-t,'weights':z.tolist(),'warm_start':warm})
        return z
    def __getattr__(self,name):return getattr(self.delegate,name)

def rss():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    except ImportError:
        import psutil
        m=psutil.Process().memory_info();return getattr(m,'peak_wset',m.rss)

def run_real_mode(mode,out,*,quick=False,protocols=('FROZEN','VAL_TUNED')):
    import ra_cube_core as cube
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    os.environ['RA_OUTPUT_ROOT']=str(out/'reference_audits')
    import psutil
    process=psutil.Process();io_start=process.io_counters();cpu_start=process.cpu_times()
    started=time.perf_counter();A=load_inputs(strict=True);E=ResearchEngine(A,strict=True)
    engine_originals={name:getattr(E,name) for name in ('context','cov')}
    E.reference_gate(n_sample=10,atol=1e-4);E.activate_official_h3(out)
    startup=time.perf_counter()-started
    frozen=E.frozen[E.frozen.method.eq('deep__lcb_vixlambda_robust')][['dt','ticker','weight']]
    ref=E.evaluate_weights(frozen,'FROZEN_OFFICIAL')
    # h3_excluded belongs to the separate legacy ledger. Inspect the official
    # calendar audit, and independently reconstruct its 18 cross-year exclusions.
    from automation.pipeline.protocol import h3_clock
    official_clock,official_excluded=h3_clock(A.calendar.dt)
    assert len(ref)==1566 and len(A.calendar)==1584 and len(official_clock)==1566 and len(official_excluded)==18
    assert E.official_h3_audit['excluded_cross_year_signal_dates']==18
    ref.to_csv(out/'FROZEN_OFFICIAL_RETURNS.csv',index=False)
    os.environ['RA_CUBE_OPTIMIZE']='0' if mode=='ORIGINAL' else '1'
    restore=install_decision_sessions(cube.__dict__) if mode=='DEEP' else lambda:None
    source=infer_research_sources([Path(os.environ['RA_CUBE_REL10_ROOTS'])])
    timings=[];allweights=[];allreturns=[];allrequests=[];allaudit=[];allruntime=[];lambdas=[];policy_timings=[]
    total_selection_hits=0;total_alignment_hits=0
    for forecast,fid in CASES:
        load_start=time.perf_counter();x=hydrate_notebook10_rank_score(pd.read_parquet(source[forecast][fid]),A,forecast,fid)
        model_names=['HGB_WITH_U_Q75','H3_LOSS_HGB']
        if forecast=='RANK_H1_ORIGINAL':model_names+=['ORIGINAL_U_PERCENTILE']
        tests=x[x.split.eq('test') & x.model.isin(model_names)].copy()
        assert set(tests.model)==set(model_names)
        input_load_seconds=time.perf_counter()-load_start
        refmodel='ORIGINAL_U_PERCENTILE' if 'ORIGINAL_U_PERCENTILE' in set(x.model) else sorted(x.model.unique())[0]
        val=x[x.split.eq('select') & x.model.eq(refmodel)].copy()
        E.solver=PortfolioSolver();tune_start=time.perf_counter()
        chosen,tune=validation_lambda_multiplier(E,val,fid,forecast,(.25,.5,1.,2.,4.)) if not quick and 'VAL_TUNED' in protocols else (1.,pd.DataFrame())
        tuning_seconds=time.perf_counter()-tune_start
        if not quick:tune.to_csv(out/f'LAMBDA_{forecast}_F{fid:02}.csv',index=False)
        lambdas.append({'forecast_id':forecast,'fold_id':fid,'chosen_lambda':chosen,'wall_seconds':tuning_seconds,'quick_diagnostic_fixed_lambda':quick})
        E.contexts={};E.cov_cache={}
        for attr in ('_cube_context_lru','_cube_historical_eligible','_cube_h3_fast_lookup','_cube_h3_clock_lookup','_deep_session'):
            if hasattr(E,attr):delattr(E,attr)
        actual=ReusePreparedSolver() if mode=='DEEP' else PortfolioSolver()
        delegate=actual if mode=='ORIGINAL' else ExactObjectiveSolverCache(actual,capacity=15000)
        trace=RequestTrace(delegate);E.solver=trace
        for name,fn in engine_originals.items():setattr(E,name,fn)
        profiler=CubeRuntimeProfiler().instrument_engine(E,covariance_capacity=4000)
        timed_originals={name:getattr(cube,name) for name in ('select_candidates_from_day','cube_context','safe_decision_scale')}
        for name,fn in timed_originals.items():
            def wrapped(*args,_fn=fn,_name=name,**kwargs):return profiler.timed(_name,_fn,*args,**kwargs)
            setattr(cube,name,wrapped)
        for pass_name in ('COLD','WARM'):
            datecache={}
            for mdl in model_names:
                g=tests[tests.model.eq(mdl)].sort_values(['dt','ticker'])
                if quick:
                    dateinfo=A.calendar[A.calendar.fold_id.eq(fid)];normal=list(dateinfo[dateinfo.vix_pct.le(.8)].dt);high=list(dateinfo[dateinfo.vix_pct.gt(.8)].dt)
                    dates=sorted(set(normal[:3]+normal[-1:]+high[:3]+high[-1:]))
                    g=g[g.dt.isin(dates)]
                expected=set(A.oos[A.oos.fold_id.eq(fid)][['dt','ticker']].itertuples(index=False,name=None))
                if not quick:assert set(g[['dt','ticker']].itertuples(index=False,name=None))==expected
                policies=cube.cube_mechanisms(mdl,g.forecast_unit.iloc[0],oracle=True)
                for protocol,mult in [(p,1. if p=='FROZEN' else chosen) for p in protocols]:
                    tag=f'{mode}__{pass_name}__{forecast}__{mdl}__{protocol}__F{fid:02}'
                    profiler.set_shard(tag);start=time.perf_counter();request_before=len(trace.rows)
                    wstart=len(allweights);rstart=len(allreturns)
                    hit_before=getattr(delegate,'hits',0);miss_before=getattr(delegate,'misses',0)
                    with ProblemMonitor() as monitor:
                        for dt,day in g.groupby('dt',sort=True):
                            dt=pd.Timestamp(dt)
                            if mode=='DEEP':day=begin_decision_day(E,day)
                            snapshot=day.copy(deep=True)
                            baseline_key=(protocol,dt)
                            baseline_seconds=0.;baseline_solves=0;baseline_constructions=0
                            if baseline_key not in datecache:
                                trace.set_mechanism('VIX_SCORE');baseline_calls_before=len(monitor.solves);baseline_construct_before=monitor.constructions
                                baseline_start=time.perf_counter();datecache[baseline_key]=cube.decision_weights(E,day,forecast,mdl,('VIX_SCORE','SCORE','VIX'),lambda_multiplier=mult,skip_unused_diagnostic_baseline=mode!='ORIGINAL');baseline_seconds=time.perf_counter()-baseline_start
                                baseline_solves=len(monitor.solves)-baseline_calls_before;baseline_constructions=monitor.constructions-baseline_construct_before
                            for policy in policies:
                                policy_start=time.perf_counter();solver_before=len(monitor.solves);construction_before=monitor.constructions
                                trace.set_mechanism(policy[0])
                                weights,ctx,diag=datecache[baseline_key] if policy[0]=='VIX_SCORE' else cube.decision_weights(E,day,forecast,mdl,policy,lambda_multiplier=mult,skip_unused_diagnostic_baseline=mode!='ORIGINAL')
                                if forecast=='RANK_H1_ORIGINAL' and mdl=='ORIGINAL_U_PERCENTILE' and protocol=='FROZEN' and policy[0]=='CURRENT_OURS':weights,_=cube.validated_original_archived_weights(E,dt,weights)
                                decision_seconds=time.perf_counter()-policy_start+(baseline_seconds if policy[0]=='VIX_SCORE' else 0.)
                                pnl=cube.stockdate_h3_return if mode=='ORIGINAL' else cube.cube_cached_stockdate_h3_return
                                pnl_start=time.perf_counter()
                                gross,net,entry,exit_=profiler.timed('h3',pnl,E,dt,weights,cost_bp=6.)
                                pnl_seconds=time.perf_counter()-pnl_start
                                key={'mode':mode,'pass':pass_name,'forecast':forecast,'fold':fid,'model':mdl,'protocol':protocol,'dt':dt,'phase':ctx.phase,'mechanism':policy[0]}
                                allreturns.append({**key,'gross':gross,'net':net,'entry':entry,'exit':exit_,'selected_names':'|'.join(ctx.tickers)})
                                allweights.extend({**key,'ticker':ticker,'weight':float(w)} for ticker,w in weights.items())
                                policy_timings.append({**key,'decision_seconds':decision_seconds,'h3_seconds':pnl_seconds,
                                    'policy_inclusive_seconds':time.perf_counter()-policy_start+(baseline_seconds if policy[0]=='VIX_SCORE' else 0.),
                                    'solver_calls':len(monitor.solves)-solver_before+(baseline_solves if policy[0]=='VIX_SCORE' else 0),'problem_constructions':monitor.constructions-construction_before+(baseline_constructions if policy[0]=='VIX_SCORE' else 0),
                                    'shared_baseline_creation_seconds':baseline_seconds if policy[0]=='VIX_SCORE' else 0.})
                            assert day.equals(snapshot),'Decision session mutated its source snapshot'
                            if mode=='DEEP':total_selection_hits+=E._deep_session.selection_hits;total_alignment_hits+=E._deep_session.alignment_hits
                    checkpoint_start=time.perf_counter()
                    checkpoint=out/'diagnostic_checkpoints';checkpoint.mkdir(exist_ok=True)
                    save(pd.DataFrame(allweights[wstart:]),checkpoint,tag+'__WEIGHTS.parquet')
                    save(pd.DataFrame(allreturns[rstart:]),checkpoint,tag+'__RETURNS.csv')
                    atomic_json({'kind':'ENGINEERING_DIAGNOSTIC_ONLY','primary_production_commit':False,'scope':tag,
                        'tolerances':TOLERANCES},checkpoint/(tag+'__DIAGNOSTIC.json'))
                    checkpoint_seconds=time.perf_counter()-checkpoint_start
                    seconds=time.perf_counter()-start
                    timings.append({'mode':mode,'pass':pass_name,'forecast':forecast,'fold':fid,'model':mdl,'protocol':protocol,'shard_wall_seconds':seconds,
                        'problem_constructions':monitor.constructions,'construction_seconds':monitor.construction_seconds,'solver_calls':len(monitor.solves),
                        'clarabel_calls':sum(r['solver']=='CLARABEL' for r in monitor.solves),'solver_interface_seconds':sum(r['wall_seconds'] for r in monitor.solves),
                        'solver_backend_seconds':sum(r['backend_seconds'] or 0 for r in monitor.solves),'cholesky_calls':monitor.cholesky_calls,'cholesky_seconds':monitor.cholesky_seconds,
                        'cache_hits':getattr(delegate,'hits',0)-hit_before,'cache_misses':getattr(delegate,'misses',0)-miss_before,'cache_evictions':getattr(delegate,'evictions',0),
                        'checkpoint_seconds':checkpoint_seconds,'requests':len(trace.rows)-request_before,'peak_ram_bytes':rss(),'input_load_seconds':input_load_seconds,'n_signal_dates':g.dt.nunique(),'applicable_mechanisms':len(policies)})
                    allaudit.extend({'shard':tag,**r} for r in monitor.solves)
                    allruntime.extend(profiler.snapshot())
                    allrequests.extend({'shard':tag,**r} for r in trace.rows[request_before:]);trace.rows=[]
                    print(tag,round(seconds,4),'seconds; actual solver calls',len(monitor.solves),flush=True)
                    if hasattr(actual,'audit'):actual.audit=[]
        for name,fn in timed_originals.items():setattr(cube,name,fn)
        arrays={h+'_'+kind:value for h,values in trace.inputs.items() for kind,value in zip(('alpha','cov','r','scalars'),values)}
        np.savez_compressed(out/f'INPUT_VALUES_{forecast}_F{fid:02}.npz',**arrays)
        pd.DataFrame(timings).to_csv(out/'TIMINGS.csv',index=False)
        pd.DataFrame(allaudit).to_csv(out/'SOLVER_CALL_AUDIT.csv',index=False)
    restore()
    serialization_start=time.perf_counter()
    pd.DataFrame(allweights).to_parquet(out/'WEIGHTS.parquet',index=False);pd.DataFrame(allreturns).to_csv(out/'RETURNS.csv',index=False)
    (out/'REQUESTS.json').write_text(json.dumps(allrequests),encoding='utf-8')
    pd.DataFrame(allruntime).to_csv(out/'RUNTIME.csv',index=False);pd.DataFrame(lambdas).to_csv(out/'LAMBDA_SELECTION.csv',index=False)
    pd.DataFrame(policy_timings).to_csv(out/'POLICY_TIMINGS.csv',index=False)
    io_end=process.io_counters();cpu_end=process.cpu_times()
    payload={'mode':mode,'startup_seconds':startup,'peak_ram_bytes':rss(),'serialization_seconds':time.perf_counter()-serialization_start,
        'wall_seconds':time.perf_counter()-started,'selection_hits':total_selection_hits,'alignment_hits':total_alignment_hits,
        'synthetic':False,'quick':quick,'protocols':list(protocols),'production_shards_committed':0,'tolerances':TOLERANCES,
        'io_counters':{k:getattr(io_end,k)-getattr(io_start,k) for k in ('read_count','write_count','read_bytes','write_bytes')},
        'cpu_user_seconds':cpu_end.user-cpu_start.user,'cpu_system_seconds':cpu_end.system-cpu_start.system,
        'official_frozen_sharpe':metrics_return(ref.net,ref.phase)['sharpe']}
    (out/'RUN.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    return payload
