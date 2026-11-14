"""Isolated candidate engineering changes; no altered objective or tolerances.

Problem structures were ALREADY DPP in the baseline. This implementation only
avoids repeated exact factorization/unchanged parameter assignment and repeated
selection/alignment inside an explicitly frozen one-date decision session.
"""
import time
from collections import OrderedDict
import numpy as np
from ra_core import PortfolioSolver

class ReusePreparedSolver(PortfolioSolver):
    def __init__(self,capacity=512):
        super().__init__();self.factors=OrderedDict();self.capacity=capacity
        self.last={};self.audit=[];self.factor_hits=0;self.parameter_updates=0

    def solve(self,alpha,C,lam=10.,cap=.1,tail=None,robust=0.,scale=.01,M=0.,warm=True):
        started=time.perf_counter();a=np.asarray(alpha,float);cov=np.asarray(C,float);n=len(a)
        d=np.zeros(n) if tail is None else np.asarray(tail,float)
        if a.ndim!=1 or cov.shape!=(n,n) or d.shape!=(n,) or not all(np.isfinite(v).all() for v in (a,cov,d)):
            raise AssertionError('Nonfinite/invalid optimizer input')
        if not np.isfinite([lam,cap,robust,scale,M]).all() or lam<0:raise AssertionError('Invalid optimizer scalars')
        if n*cap<1-1e-8:raise AssertionError('Infeasible cap and candidate count')
        cp=self.cp;created=n not in self.cache;construction_start=time.perf_counter()
        if created:
            w=cp.Variable(n);qa=cp.Parameter(n);LL=cp.Parameter((n,n));r=cp.Parameter(n,nonneg=True);upper=cp.Parameter(nonneg=True)
            prob=cp.Problem(cp.Maximize(qa@w-cp.sum_squares(LL@w)-cp.norm(cp.multiply(r,w),2)),[cp.sum(w)==1,w>=0,w<=upper])
            assert prob.is_dpp(),'CVXPY parameterized solver not DPP'
            self.cache[n]=(w,qa,LL,r,upper,prob)
        construction_seconds=time.perf_counter()-construction_start
        w,qa,LL,r,upper,prob=self.cache[n]
        key=(n,cov.tobytes());factor_start=time.perf_counter()
        L=self.factors.get(key)
        if L is None:
            try:L=np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:L=np.linalg.cholesky(cov+1e-9*np.eye(n))
            self.factors[key]=L
            if len(self.factors)>self.capacity:self.factors.popitem(last=False)
        else:self.factor_hits+=1;self.factors.move_to_end(key)
        # Same operation order and same DPP model as the original implementation.
        values=(a,np.sqrt(float(lam))*L.T,np.maximum(0,float(robust)*float(scale)*float(M)*d),float(cap))
        prior=self.last.get(n)
        for i,(param,value) in enumerate(zip((qa,LL,r,upper),values)):
            if prior is None or not np.array_equal(prior[i],value):param.value=value;self.parameter_updates+=1
        self.last[n]=tuple(np.array(v,copy=True) for v in values)
        preparation_seconds=time.perf_counter()-factor_start
        solve_start=time.perf_counter();fallback=False
        try:prob.solve(solver=cp.CLARABEL,warm_start=warm,verbose=False)
        except Exception:fallback=True;prob.solve(solver=cp.SCS,warm_start=warm,verbose=False)
        solve_seconds=time.perf_counter()-solve_start
        if prob.status not in ('optimal','optimal_inaccurate') or w.value is None:raise RuntimeError('MVO solver '+str(prob.status))
        z=np.maximum(np.asarray(w.value,float).ravel(),0);z/=z.sum()
        if abs(z.sum()-1)>1e-6 or z.max()>cap+2e-5:raise AssertionError('MVO constraints violated')
        self.audit.append({'n':n,'construction':int(created),'construction_seconds':construction_seconds,'preparation_seconds':preparation_seconds,
            'solve_seconds':solve_seconds,'backend_solve_seconds':prob.solver_stats.solve_time,'solver_status':prob.status,
            'solver_name':prob.solver_stats.solver_name,'fallback':fallback,'iterations':prob.solver_stats.num_iters,
            'wall_seconds':time.perf_counter()-started,'budget_violation':abs(z.sum()-1),'cap_violation':max(0.,float(z.max()-cap)),
            'objective':float(a@z-float(lam)*z@cov@z-np.linalg.norm(values[2]*z))})
        return z

class FrozenDecisionSession:
    """One private immutable-by-contract snapshot per model/date/protocol.

    No cross-date or cross-model memoization. Caller passes the returned snapshot
    to all policies and starts a new session before processing another date.
    """
    def __init__(self,E,day):
        self.engine=E;self.day=day.copy(deep=True);self.selection={};self.alignment={}
        self.selection_hits=0;self.alignment_hits=0

def begin_decision_day(E,day):
    E._deep_session=FrozenDecisionSession(E,day)
    return E._deep_session.day

def install_decision_sessions(namespace):
    """Return restoration callback; benchmark modes never share mutated globals."""
    select=namespace['select_candidates_from_day'];context=namespace['cube_context']
    def selected(E,day,kind,forecast_id,strength=.25,n=20,filter_fraction=.25):
        session=getattr(E,'_deep_session',None)
        if session is None or day is not session.day:return select(E,day,kind,forecast_id,strength,n,filter_fraction)
        key=(kind,forecast_id,float(strength),n,float(filter_fraction))
        if key not in session.selection:session.selection[key]=tuple(select(E,day,kind,forecast_id,strength,n,filter_fraction))
        else:session.selection_hits+=1
        return list(session.selection[key])
    def aligned(E,day,names):
        session=getattr(E,'_deep_session',None)
        if session is None or day is not session.day:return context(E,day,names)
        key=tuple(names)
        if key not in session.alignment:session.alignment[key]=context(E,day,names)
        else:session.alignment_hits+=1
        ctx,rel=session.alignment[key]
        if hasattr(E.solver,'bind'):E.solver.bind(ctx.dt,ctx.tickers,ctx.fid)
        return ctx,rel.copy(deep=True)
    namespace['select_candidates_from_day']=selected;namespace['cube_context']=aligned
    def restore():namespace['select_candidates_from_day']=select;namespace['cube_context']=context
    return restore
