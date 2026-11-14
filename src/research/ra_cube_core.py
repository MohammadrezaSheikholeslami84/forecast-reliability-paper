"""Forecast x Reliability x Decision research-cube utilities.

The reference optimizer is the exact frozen paper objective from ra_core.py.
All policy changes preserve matched H3 dates, costs, covariance and cap unless
explicitly tagged. Every strategy is diagnostic/exploratory on 2019-2025 OOS.
"""
from __future__ import annotations
from ra_core import *
from ra_reliability_core import *
import os, math, json, hashlib
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

CUBE_BASE_MECH=(
    ('VIX_SCORE','SCORE','VIX'),
    ('CURRENT_OURS','SCORE','OURS'),
    ('PRE_LUS__VIX','LUS','VIX'),
    ('PRE_LUS__OURS','LUS','OURS'),
    ('PRE_LCB__VIX','LCB','VIX'),
    ('PRE_LCB__OURS','LCB','OURS'),
    ('PRE_UAR__VIX','UAR','VIX'),
    ('PRE_UAR__OURS','UAR','OURS'),
    ('PRE_OPTIMISTIC__VIX','OPTIMISTIC','VIX'),
    ('ALLOC_HAIRCUT_ONLY','SCORE','HAIRCUT_ONLY'),
    ('ALLOC_ROBUST_ONLY','SCORE','ROBUST_ONLY'),
    ('ALLOC_ETCIL_MULTIPLICATIVE','SCORE','ETCIL_MULT'),
    ('ALLOC_VOLATILITY_PROXY','SCORE','VOL_PROXY'),
    ('ALLOC_CONSTANT_SHRINK','SCORE','CONSTANT_SHRINK'),
    ('ALLOC_LIU_OPTIMISTIC','SCORE','LIU_OPTIMISTIC'),
    ('POST_MVO_FILTER_REOPT','SCORE','POST_REOPT'),
    ('POST_MVO_FILTER_PROJECT','SCORE','POST_PROJECT'),
    ('GATE_ALWAYS_RELIABILITY','SCORE','GATE_ALWAYS'),
    ('GATE_HIGH_BURDEN','SCORE','GATE_BURDEN'),
    ('GATE_JOINT_STRESS_BURDEN','SCORE','GATE_JOINT'),
    ('ALLOC_DOWNSIDE_PROBABILITY','SCORE','DOWNSIDE_PROB'),
    ('ALLOC_RETURN_ERROR_MAGNITUDE','SCORE','RETURN_MAG'),
    ('ALLOC_RANK_ERROR_MAGNITUDE','SCORE','RANK_MAG'),
    ('ALLOC_CONDITIONAL_SHUFFLE','SCORE','CONDITIONAL_SHUFFLE'),
)


def cube_mechanisms(model,forecast_unit,oracle=False):
    # All Notebook10 labels must be explicitly registered. Never silently
    # interpret conditional loss severity as unconditional loss probability.
    if model not in REL_MODELS:
        raise AssertionError('Unregistered Notebook10 reliability model: '+repr(model))
    _kind, quantile, goal = REL_MODELS[model]
    if goal not in REL_TARGETS:
        raise AssertionError('Unregistered Notebook10 reliability target: '+repr(goal))
    if forecast_unit not in ('rank','return'):
        raise AssertionError('Unknown forecast unit: '+repr(forecast_unit))
    if goal=='H3_OVERPREDICTION_ERROR' and forecast_unit!='return':
        raise AssertionError('H3 overprediction magnitude requires a return-unit forecaster')
    allowed=[]
    for tag,sel,alloc in CUBE_BASE_MECH:
        # A return-magnitude policy is meaningful for quantiles of ABS error
        # and one-sided OVERPREDICTION error, but not for conditional-on-loss
        # severity (which is not an unconditional expectation).
        if alloc=='RETURN_MAG' and not (forecast_unit=='return' and
            goal in ('ABS_FORECAST_ERROR','H3_OVERPREDICTION_ERROR') and quantile is not None):
            continue
        if alloc=='RANK_MAG' and not (forecast_unit=='rank' and
            goal=='ABS_FORECAST_ERROR' and quantile is not None):
            continue
        if alloc=='DOWNSIDE_PROB' and goal!='H3_LOSS_PROBABILITY':
            continue
        allowed.append((tag,sel,alloc))
    if oracle:
        allowed.append(('ORACLE_H3_NONTRADEABLE','SCORE','ORACLE'))
    return allowed


def safe_decision_scale(day,ctx):
    """Correct linear-alpha units. Frozen rank uses calibration return scale."""
    if day.forecast_unit.iloc[0]=='rank':return float(ctx.scale)
    z=day.mu.to_numpy(float)
    s=float(np.std(z))
    if not np.isfinite(s) or s<=0:raise AssertionError('Expected-return forecast has zero dispersion')
    return max(s,1e-7)




# --- Exact-objective optimizations for the full decision cube ---
# Repeated *identical* CVXPY inputs can be reused. Keys encode the entire
# effective objective, not merely the model, policy name, or date.
from collections import OrderedDict

class ExactObjectiveSolverCache:
    """Finite LRU memoization of exactly identical portfolio objectives.

    This is a numerical optimization, not an approximation or a modification of
    the portfolio objective. Returned arrays are copies; errors are never cached.
    Warm-start iteration may cause tiny differences in independent re-solves.
    """
    def __init__(self, actual_solver, capacity=15000):
        self.actual=actual_solver
        self.capacity=int(capacity)
        self.cache=OrderedDict()
        self.hits=0
        self.misses=0
        self.evictions=0
        self.scope=None
        self.profile={}
        self.job='UNSCOPED'
        self.mechanism='UNKNOWN'
        self.solve_seconds=0.
    def bind(self,dt,tickers,fold=None):
        self.scope=(str(pd.Timestamp(dt)),tuple(tickers),fold)
    def set_job(self,job):
        self.job=job;self.profile={}
    def set_mechanism(self,name):self.mechanism=name
    def drain_profile(self):
        rows=[{'shard':self.job,'date':k[0],'mechanism':k[1],**v} for k,v in self.profile.items()]
        self.profile={};return rows
    def solve(self, alpha, C, lam=10., cap=.1, tail=None, robust=0., scale=.01, M=0., warm=True):
        import time
        started=time.perf_counter()
        a=np.ascontiguousarray(np.asarray(alpha,dtype=np.float64))
        cov=np.ascontiguousarray(np.asarray(C,dtype=np.float64))
        if tail is None:
            d=np.zeros(len(a),dtype=np.float64)
        else:
            d=np.asarray(tail,dtype=np.float64)
        # Match PortfolioSolver.solve: the SOCP's actual coefficient is r,
        # not (tail, robust, scale, M) separately. Identical r => same objective.
        r=np.ascontiguousarray(np.maximum(0.,float(robust)*float(scale)*float(M)*d))
        if a.ndim!=1 or cov.shape!=(len(a),len(a)) or np.asarray(d).shape!=a.shape or not all(np.isfinite(v).all() for v in (a,cov,d)):
            raise AssertionError('Nonfinite/invalid optimizer input before cache lookup')
        if not np.isfinite([lam,cap,robust,scale,M]).all():raise AssertionError('Nonfinite optimizer scalars')
        key=(self.scope,len(a),a.tobytes(),cov.tobytes(),float(lam),float(cap),r.tobytes(),bool(warm))
        prof=self.profile.setdefault(((self.scope or ('UNKNOWN',))[0],self.mechanism),{'calls':0,'hits':0,'solves':0,'seconds':0.})
        prof['calls']+=1
        found=self.cache.get(key)
        if found is not None:
            self.hits+=1
            prof['hits']+=1
            prof['seconds']+=time.perf_counter()-started
            self.cache.move_to_end(key)
            return found.copy()
        # Delegate all feasibility checks and solve-failure behavior unmodified.
        result=self.actual.solve(alpha,C,lam,cap,tail,robust,scale,M,warm)
        self.misses+=1
        prof['solves']+=1
        prof['seconds']+=time.perf_counter()-started
        self.solve_seconds+=time.perf_counter()-started
        v=np.array(result,dtype=float,copy=True)
        if self.capacity>0:
            self.cache[key]=v
            if len(self.cache)>self.capacity:
                self.cache.popitem(last=False)
                self.evictions+=1
        return v.copy()
    def __getattr__(self,name):
        return getattr(self.actual,name)
    def stats(self):
        total=self.hits+self.misses
        return dict(calls=total,solves=self.misses,cache_hits=self.hits,
                    hit_rate=(self.hits/total if total else 0.),evictions=self.evictions,
                    entries=len(self.cache))


def cube_cached_stockdate_h3_return(E,dt,weights,cost_bp=6.):
    """Same official H3 ledger math, without a pandas merge per strategy.

    Only supported price/clock data are cached. We NEVER cache or infer a
    forward outcome in a way that could enter the decision optimization.
    """
    dt=pd.Timestamp(dt)
    if dt not in E.h3_archive_dates:
        return np.nan,np.nan,pd.NaT,pd.NaT
    if abs(weights.sum()-1)>5e-5 or weights.min()<-1e-7 or weights.max()>.1+2e-5:
        raise AssertionError('Invalid solved capital budget/cap')
    if not hasattr(E,'_cube_h3_fast_lookup'):
        E._cube_h3_fast_lookup={}
        clock=E.h3_clock.set_index('dt')
        if clock.index.has_duplicates:
            raise AssertionError('Duplicate official H3 signal clock dates')
        E._cube_h3_clock_lookup=clock[['entry_date','exit_date']]
    if dt not in E._cube_h3_fast_lookup:
        px=E.h3_by_date[dt]
        if px.ticker.duplicated().any():
            raise AssertionError('Duplicate H3 ticker/price data: '+str(dt))
        idx=pd.Index(px.ticker)
        E._cube_h3_fast_lookup[dt]=(idx,
            px.price_valid.fillna(False).to_numpy(dtype=bool),
            px.asset_return.to_numpy(dtype=float))
    tickers,valid_px,returns_px=E._cube_h3_fast_lookup[dt]
    selected=weights[weights>1e-12]
    loc=tickers.get_indexer(selected.index)
    valid=(loc>=0)
    valid[valid]=valid_px[loc[valid]]
    ww=selected.to_numpy(dtype=float)
    coverage=float(ww[valid].sum()/ww.sum())
    if coverage<.98:
        raise RuntimeError(f'Original H3 >=98% execution price coverage FAIL {dt.date()}: {coverage}')
    gross=float(np.dot(ww[valid],returns_px[loc[valid]])/ww[valid].sum())
    c=E._cube_h3_clock_lookup.loc[dt]
    return gross,gross-cost_bp/10000.,pd.Timestamp(c.entry_date),pd.Timestamp(c.exit_date)


def cube_validate_fast_pnl(E,samples=35,atol=1e-13):
    """Check independent reference implementation against cached ledger."""
    dates=sorted(E.h3_archive_dates)
    if not dates:raise AssertionError('No official H3 dates')
    pos=np.unique(np.linspace(0,len(dates)-1,min(samples,len(dates))).astype(int))
    for j in pos:
        dt=dates[j]
        w=E.ref_day[dt]
        a=stockdate_h3_return(E,dt,w,cost_bp=6.)
        b=cube_cached_stockdate_h3_return(E,dt,w,cost_bp=6.)
        if not (abs(a[0]-b[0])<=atol and abs(a[1]-b[1])<=atol and
                a[2]==b[2] and a[3]==b[3]):
            raise AssertionError(f'Fast H3 ledger disagrees with unmodified reference on {dt}: {a} != {b}')
    print('[CUBE11 FAST H3] reference parity OK on',len(pos),'archived-weight dates',flush=True)


def select_candidates_from_day(E,day,kind,forecast_id,strength=.25,n=20,filter_fraction=.25):
    dt=pd.Timestamp(day.dt.iloc[0]);p=day.sort_values('ticker',kind='stable').copy()
    if len(p)<20:raise AssertionError('Fewer than 20 eligible forecast stock names')
    forecast_kind=p.forecast_unit.iloc[0]
    score=p.mu.to_numpy(float) if forecast_kind=='return' else p.rank_score.to_numpy(float)
    u=p.u_pct.to_numpy(float)
    if not np.isfinite(score).all() or not np.isfinite(u).all():raise AssertionError('Selection predicts NaN')
    sd=max(float(np.std(score)),1e-8)
    if kind=='SCORE':
        # Only the paper's original RANK baseline uses *the original frozen*
        # candidate pool; otherwise a new return target selects its own Top20.
        if forecast_id=='RANK_H1_ORIGINAL':
            fid=int(p.fold_id.iloc[0]);return list(E.a.pools[(fid,dt)])
        criterion=score
    elif kind=='LUS':
        cutoff=np.quantile(u,1-filter_fraction)
        criterion=np.where(u<=cutoff,score,-np.inf)
    elif kind=='LCB':
        criterion=score-strength*sd*u if forecast_kind=='return' else score-strength*u
    elif kind=='UAR':
        criterion=(score-score.min()+1e-6)/(.10+u)
    elif kind=='OPTIMISTIC':
        criterion=score+strength*(sd if forecast_kind=='return' else 1)*u
    else:raise KeyError(kind)
    cand=p.assign(_criterion=criterion).sort_values(['_criterion','ticker'],ascending=[False,True],kind='stable')
    # The trailing-history condition depends on date/ticker, never on U/model.
    # Its exact same-day mask is shareable across all reliability policies.
    caching=os.getenv('RA_CUBE_OPTIMIZE','1')=='1'
    if caching:
        if not hasattr(E,'_cube_historical_eligible'):
            E._cube_historical_eligible={}
        if dt not in E._cube_historical_eligible:
            counts=E.a.hist.loc[E.a.hist.index<dt].tail(126).notna().sum(axis=0)
            E._cube_historical_eligible[dt]=set(counts.index[counts>=20])
        eligible=E._cube_historical_eligible[dt]
    valid=[]
    for t,s in zip(cand.ticker,cand._criterion):
        if not np.isfinite(s):continue
        if caching:
            if t not in eligible:continue
        else:
            if t not in E.a.hist.columns:continue
            if E.a.hist.loc[E.a.hist.index<dt,t].tail(126).notna().sum()<20:continue
        valid.append(t)
        if len(valid)>=n:break
    if len(valid)<10:raise AssertionError('Candidate selection infeasible with 10pct cap')
    return valid


def permute_within_score_vol(day,u,rep=0):
    """Matched conditional identity placebo using only point-in-time covariates."""
    mu=day.mu.to_numpy(float);vol=day.vol20.to_numpy(float)
    uu=np.asarray(u,float).copy()
    scorebin=pd.Series(np.abs(mu)).rank(method='first').to_numpy()
    volbin=pd.Series(vol).rank(method='first').to_numpy()
    sb=np.where(scorebin<=len(day)/2,0,1)
    vb=np.where(volbin<=len(day)/2,0,1)
    rng=np.random.default_rng(84210+int(pd.Timestamp(day.dt.iloc[0]).strftime('%Y%m%d'))+int(rep)*104729)
    moved=0
    for group in range(4):
        ix=np.flatnonzero((sb*2+vb)==group)
        if len(ix)>=2:
            old=uu[ix].copy();uu[ix]=rng.permutation(uu[ix]);moved+=int(np.sum(old!=uu[ix]))
    return uu,moved/max(1,len(uu))


def cube_context(E,day,selected):
    dt=pd.Timestamp(day.dt.iloc[0]);fid=int(day.fold_id.iloc[0])
    if set(selected)==set(E.a.pools[(fid,dt)]) and len(selected)==len(E.a.pools[(fid,dt)]):
        ctx=E.context(dt)
    else:
        if os.getenv('RA_CUBE_OPTIMIZE','1')!='1':
            ctx=E.context(dt,selection_names=selected)
        else:
            if not hasattr(E,'_cube_context_lru'):
                E._cube_context_lru=OrderedDict()
            key=(dt,tuple(selected))
            ctx=E._cube_context_lru.get(key)
            if ctx is None:
                ctx=E.context(dt,selection_names=selected)
                E._cube_context_lru[key]=ctx
                max_ctx=int(os.getenv('RA_CUBE_CONTEXT_CACHE_MAX','1500'))
                if len(E._cube_context_lru)>max_ctx:
                    E._cube_context_lru.popitem(last=False)
            else:
                E._cube_context_lru.move_to_end(key)
    if hasattr(E.solver,'bind'):E.solver.bind(dt,ctx.tickers,fid)
    rel=day.set_index('ticker').reindex(ctx.tickers)
    if rel[['mu','u_value','u_pct','rank_score','future_ret_3d']].isna().any().any():
        raise AssertionError('Selected cube candidates missing forecast or outcome')
    return ctx,rel


def decision_weights(E,day,forecast_id,model,policy,lambda_multiplier=1.,
                     sel_strength=.25,alloc_strength=1.,post_fraction=.25,shuffle_rep=0,
                     skip_unused_diagnostic_baseline=False):
    """One complete date. No realized return is used in selection/optimizer,
    except in ORACLE_H3_NONTRADEABLE explicitly labeled post-hoc.
    """
    tag,sel,alloc=policy
    if hasattr(E.solver,'set_mechanism'):E.solver.set_mechanism(tag)
    names=select_candidates_from_day(E,day,sel,forecast_id,strength=sel_strength,filter_fraction=post_fraction)
    n_removed_pre=int(np.sum(day.u_pct.to_numpy(float)>np.quantile(day.u_pct.to_numpy(float),1-post_fraction))) if sel=='LUS' else 0
    ctx,rel=cube_context(E,day,names)
    original_mode=rel.forecast_unit.iloc[0]=='rank'
    alpha=(ctx.canonical() if original_mode else rel.mu.to_numpy(float)-rel.mu.to_numpy(float).mean())
    u=np.asarray(rel.u_pct,float)
    if not np.isfinite(u).all():raise AssertionError('Cube U missing on selected names')
    M=interval_gate(ctx.vix_pct,.8)
    lam=BASE_LAMBDA*(1+float(ctx.prm['vix_gamma'])*M)*lambda_multiplier
    scale=safe_decision_scale(rel,ctx)
    kappa=float(ctx.prm['lcb_kappa'])*alloc_strength
    robust=float(ctx.prm['robust_kappa'])*alloc_strength
    d=penalty(u,.75)
    alpha_mod=alpha.copy()
    rt=np.zeros_like(d);rstrength=0.;applied_M=M
    if alloc=='VIX':pass
    elif alloc=='OURS':
        alpha_mod-=kappa*scale*M*d;rt=d;rstrength=robust
    elif alloc=='HAIRCUT_ONLY':alpha_mod-=kappa*scale*M*d
    elif alloc=='ROBUST_ONLY':rt=d;rstrength=robust
    elif alloc=='ETCIL_MULT':
        # Scalar multiplicative reduction of positive predicted means.
        alpha_mod=alpha-kappa*M*np.maximum(alpha,0)*u
    elif alloc=='VOL_PROXY':
        vol_u=pd.Series(rel.vol20.to_numpy(float)).rank(pct=True,method='average').to_numpy(float)
        dd=penalty(vol_u,.75);alpha_mod-=kappa*scale*M*dd;rt=dd;rstrength=robust
    elif alloc=='CONSTANT_SHRINK':
        # Adding a common scalar to all alpha cannot change a fully invested MVO.
        alpha_mod=alpha*(1-.25*M)
    elif alloc=='LIU_OPTIMISTIC':
        alpha_mod=alpha+kappa*scale*M*u
    elif alloc=='RETURN_MAG':
        # Quantile of absolute or one-sided overprediction error, both in
        # expected-return units. Conditional loss severity is NOT admitted.
        mag=rel.u_value.to_numpy(float)
        if original_mode:raise AssertionError('Return magnitude penalization requires return forecast')
        if REL_MODELS[model][2] not in ('ABS_FORECAST_ERROR','H3_OVERPREDICTION_ERROR'):
            raise AssertionError('Return magnitude policy needs an error magnitude')
        if not np.isfinite(mag).all() or (mag<0).any():
            raise AssertionError('Return magnitude must be finite and nonnegative')
        alpha_mod-=kappa*M*mag
        rt=mag;rstrength=robust
        scale=1.
    elif alloc=='RANK_MAG':
        if not original_mode:raise AssertionError('Rank magnitude policy requires rank-domain U')
        mm=rel.u_value.to_numpy(float)
        positive=np.median(mm[mm>0]) if (mm>0).any() else np.nan
        if not np.isfinite(positive) or positive<=0:raise AssertionError('Rank magnitude scale invalid')
        # Retain severity beyond the same-day median, not only uncertainty rank.
        dd=np.clip(np.maximum(0,mm/positive-1),0,5)
        alpha_mod-=kappa*ctx.scale*M*dd
        rt=dd;rstrength=robust
    elif alloc=='DOWNSIDE_PROB':
        if REL_MODELS[model][2]!='H3_LOSS_PROBABILITY':raise AssertionError('Downside policy expects calibrated probability')
        alpha_mod-=kappa*scale*M*rel.u_value.to_numpy(float)
    elif alloc in ('GATE_ALWAYS','GATE_BURDEN','GATE_JOINT'):
        burden=float(np.mean(u>.75))
        if alloc=='GATE_ALWAYS':applied_M=1.0
        elif alloc=='GATE_BURDEN':applied_M=1.0 if burden>.30 else 0.
        else:applied_M=M if burden>.30 else 0.
        # Keep VIX lambda risk aversion intact: only change U application gate.
        alpha_mod-=kappa*scale*applied_M*d
        rt=d;rstrength=robust
    elif alloc=='CONDITIONAL_SHUFFLE':
        shuffled,_=permute_within_score_vol(rel,u,rep=shuffle_rep)
        dd=penalty(shuffled,.75)
        alpha_mod-=kappa*scale*M*dd;rt=dd;rstrength=robust
    elif alloc=='ORACLE':
        # Future return H3 used deliberately; cannot be traded; NOT a bound.
        err=(np.abs(rel.future_ret_3d.to_numpy(float)-alpha) if not original_mode else rel.actual_error.to_numpy(float))
        hindsight=pd.Series(err).rank(pct=True,method='average').to_numpy(float)
        dd=penalty(hindsight,.75)
        alpha_mod-=kappa*scale*M*dd;rt=dd;rstrength=robust
    elif alloc in ('POST_REOPT','POST_PROJECT'):
        w0=E.solver.solve(alpha,ctx.C,lam,cap=.1)
        drop_cutoff=float(np.quantile(u,1-post_fraction))
        keep=u<=drop_cutoff
        if keep.sum()<10:raise AssertionError('Post-MVO filter infeasible with cap=.10')
        if alloc=='POST_PROJECT':
            w=post_mvo_capped_projection(w0,keep,.1)
        else:
            w=np.zeros(len(alpha),float)
            if hasattr(E.solver,'bind'):E.solver.bind(ctx.dt,[t for t,k in zip(ctx.tickers,keep) if k],ctx.fid)
            w[keep]=E.solver.solve(alpha[keep],ctx.C[np.ix_(keep,keep)],lam,cap=.1)
        return pd.Series(w,index=ctx.tickers),ctx,dict(
            selected_names='|'.join(ctx.tickers),n_selected=len(ctx.tickers),n_removed=int((~keep).sum()),
            n_removed_pre=n_removed_pre,n_removed_post=int((~keep).sum()),
            actual_stress_gate=M,uncertainty_burden=float(np.mean(u>.75)),
            lambda_effective=lam,gate_effective=M,alpha_sd=float(np.std(alpha)),
            penalty_scale=0.,n_cap=int(np.count_nonzero(w>.1-1e-5)),
            active_weight_change_vs_vix=float(.5*np.sum(np.abs(w-w0))))
    else:raise KeyError('Unrecognized decision mechanism '+tag)
    weights=E.solver.solve(alpha_mod,ctx.C,lam,cap=.10,tail=rt,robust=rstrength,scale=scale,M=applied_M)
    # The main cube computes active_share_vs_vix against its shared same-forecast
    # VIX baseline after the call. Re-solving this extra diagnostic baseline for
    # every mechanism is therefore redundant. Keep the old API behavior when
    # skip_unused_diagnostic_baseline is False for other callers.
    baseline=(None if skip_unused_diagnostic_baseline else
              E.solver.solve(alpha,ctx.C,lam,cap=.10))
    diag_active=(float('nan') if baseline is None else
                 float(.5*np.sum(np.abs(weights-baseline))))
    return pd.Series(weights,index=ctx.tickers),ctx,dict(
        selected_names='|'.join(ctx.tickers),n_selected=len(ctx.tickers),n_removed=n_removed_pre,
        n_removed_pre=n_removed_pre,n_removed_post=0,
        actual_stress_gate=M,uncertainty_burden=float(np.mean(u>.75)),
        lambda_effective=lam,gate_effective=applied_M,alpha_sd=float(np.std(alpha)),
        penalty_scale=scale,n_cap=int(np.count_nonzero(weights>.1-1e-5)),
        active_weight_change_vs_vix=diag_active)


def validated_original_archived_weights(E, dt, resolved_weights, *, atol=1e-4):
    """Replay original archived portfolio, audit optimizer re-solve separately.

    An accepted ARCHIVAL provenance permits *archived-weight replay*, not a
    claim that the optimizer was reproduced. It never permits extrapolating
    weights, renormalizing a bad portfolio, or changing execution prices.
    """
    dt=pd.Timestamp(dt)
    if E.h3_protocol != OFFICIAL_H3_PROTOCOL:
        raise AssertionError('The original full-OOS control requires verified official H3 execution')
    provenance=getattr(E,'fidelity_provenance',{})
    reconciled=provenance.get('rebuilt_h3_max_gross_error',float('inf'))
    if not np.isfinite(reconciled) or reconciled>1e-6:
        raise AssertionError('The original archival H3 price/date/return ledger was not reconciled')
    official=getattr(E,'official_h3_audit',{})
    if official.get('missing_economic_grid_rows',-1)!=0:
        raise AssertionError('Official H3 price grid has not passed complete coverage audit')
    # The source contains 1,584 signal dates, but only 1,566 are executable
    # under official H3. Audit weights on both; economic returns only on 1,566.
    if dt not in set(pd.to_datetime(E.calendar.dt)):
        raise AssertionError('Original control date is outside the verified signal calendar: '+str(dt))
    if dt not in E.ref_day:
        raise AssertionError('Archived original weights missing on '+str(dt))
    archived=E.ref_day[dt].copy().astype(float)
    resolved=resolved_weights.copy().astype(float)
    if (not archived.index.is_unique or not resolved.index.is_unique
            or archived.empty or not np.isfinite(archived.to_numpy()).all()
            or not np.isfinite(resolved.to_numpy()).all()):
        raise AssertionError('Invalid/duplicate archived or resolved weight vectors on '+str(dt))
    # Preserve the native archived ticker support. Never drop an archived stock
    # just because the current optimizer produced a different candidate set.
    if (abs(float(archived.sum())-1)>5e-5 or archived.min()<-1e-7
            or archived.max()>.1+2e-5):
        raise AssertionError('Invalid frozen portfolio budget or cap on '+str(dt))
    union=archived.index.union(resolved.index)
    raw_diff=(archived.reindex(union).fillna(0.)-resolved.reindex(union).fillna(0.)).abs()
    err=float(raw_diff.max())
    mode=provenance.get('mode')
    if mode not in ('archival','recomputed'):
        raise AssertionError('Invalid/absent archival optimizer audit mode: '+repr(mode))
    if mode=='recomputed' and err>atol:
        raise AssertionError(f'Recomputed original portfolio failed strict fidelity on {dt}: {err}; STOP')
    record={'dt':dt,'max_weight_error':err,
        'active_share_error':float(raw_diff.sum()/2),
        'archived_weight_count':int(len(archived)),
        'resolved_weight_count':int(len(resolved)),
        'archived_positive_count':int((archived>1e-12).sum()),
        'resolved_positive_count':int((resolved>1e-12).sum()),
        'official_economic_date':bool(dt in E.h3_archive_dates),
        'archived_budget':float(archived.sum()),
        'resolved_budget':float(resolved.sum()),
        'optimizer_reproduced_at_tol':bool(err<=atol),
        'used_for_economic_control':'original_archived_weights',
        'novel_MVO_arms_status':'EXPLORATORY'}
    return archived,record


def original_cached_shard_matches_archive(E, weight_file, dates, atol=1e-9):
    """Reject only a stale original-control shard, not the entire cube cache."""
    saved=pd.read_parquet(weight_file)
    original=saved[saved.mechanism.eq('CURRENT_OURS')]
    expected=set(pd.Timestamp(t) for t in dates)
    if set(pd.to_datetime(original.dt))!=expected:
        return False
    for dt,g in original.groupby('dt'):
        dt=pd.Timestamp(dt)
        actual=g.set_index('ticker').weight.astype(float)
        frozen=E.ref_day.get(dt)
        if frozen is None or actual.index.has_duplicates:
            return False
        ix=actual.index.union(frozen.index)
        diff=(actual.reindex(ix).fillna(0.)-frozen.reindex(ix).fillna(0.)).abs()
        if not np.isfinite(diff.to_numpy()).all() or float(diff.max())>atol:
            return False
    return True


def stockdate_h3_return(E,dt,weights,cost_bp=6.):
    """Exact original price-side H=3 ledger; never use future_ret_3d as PnL."""
    dt=pd.Timestamp(dt)
    if dt not in E.h3_archive_dates:
        # This signal was not executed in the original strict-common H3 ledger.
        return np.nan,np.nan,pd.NaT,pd.NaT
    if abs(weights.sum()-1)>5e-5 or weights.min()<-1e-7 or weights.max()>.1+2e-5:
        raise AssertionError('Invalid solved capital budget/cap')
    px=E.h3_by_date[dt]
    selected=weights[weights>1e-12].rename('weight').rename_axis('ticker').reset_index()
    merged=selected.merge(px[['ticker','price_valid','asset_return']],on='ticker',how='left',validate='one_to_one')
    valid=merged.price_valid.fillna(False).astype(bool)
    coverage=float(merged.loc[valid,'weight'].abs().sum()/merged.weight.abs().sum())
    if coverage<.98:
        raise RuntimeError(f'Original H3 >=98% execution price coverage FAIL {dt.date()}: {coverage}')
    good=merged.loc[valid]
    gross=float(np.dot(good.weight,good.asset_return)/good.weight.sum())
    c=E.h3_clock.set_index('dt').loc[dt]
    return gross,gross-cost_bp/10000.,pd.Timestamp(c.entry_date),pd.Timestamp(c.exit_date)


def cube_date_metrics(E,results,forecast_id,model,protocol):
    """Result rows must use one method/date and match all original dates."""
    for tag,g in results.groupby('mechanism'):
        if g.dt.nunique()!=len(E.h3_archive_dates) or g.duplicated('dt').any():
            raise AssertionError(f'Incomplete result {forecast_id}/{model}/{protocol}/{tag}')
    rows=[]
    for tag,g in results.groupby('mechanism'):
        g=g.sort_values('dt')
        m=metrics_return(g.net,g.phase)
        m.update(economic_extended_metrics(g.net,g.phase))
        rows.append({'forecast_id':forecast_id,'reliability_model':model,'protocol':protocol,'mechanism':tag,
           **m,'mean_active_share_vs_vix':float(g.active_share_vs_vix.mean()),
           'mean_n_cap':float(g.n_cap.mean()),'mean_n_selected':float(g.n_selected.mean()),
           'mean_n_removed':float(g.n_removed.mean()),'mean_overlap_original_top20':float(g.top20_overlap_original.mean()),
           'nontradable_oracle':tag.startswith('ORACLE_')})
    return pd.DataFrame(rows)


def hydrate_notebook10_rank_score(shard, A, forecast_id, fold_id):
    """Recover a decision-time rank predictor omitted from REL10 export.

    Notebook 10's REL10 shard deliberately exports mu but not rank_score.
    For the original rank forecast, use the *same* frozen rank observations
    used when Notebook 10 constructed its select and test inputs:
      SELECT = percentile rank of A.val.score_rank within each date;
      TEST   = A.oos.deep_score (do not re-rank or substitute raw mu).
    For return-unit forecasts, the rank is ancillary and derived from the
    return predictions of each (model, split, date); financial selection/MVO
    still consumes the untouched mu values in return units.
    No realized future label is used by this adapter.
    """
    z = shard.copy()
    need = {'dt', 'ticker', 'split', 'model', 'mu', 'forecast_unit'}
    missing = sorted(need - set(z.columns))
    if missing:
        raise AssertionError('Notebook10 decision input missing: ' + str(missing))
    z['dt'] = pd.to_datetime(z['dt']).dt.normalize()
    z['ticker'] = z['ticker'].astype(str).str.strip().str.upper()
    if z[['dt', 'ticker', 'split', 'model']].isna().any().any():
        raise AssertionError('Notebook10 shard has missing decision keys')
    units = set(z['forecast_unit'].dropna().unique())
    if len(units) != 1 or not units.issubset({'rank', 'return'}):
        raise AssertionError('Unexpected forecast_unit in ' + forecast_id + ': ' + str(units))
    unit = next(iter(units))
    if 'rank_score' in z.columns:
        if not np.isfinite(pd.to_numeric(z['rank_score'], errors='coerce')).all():
            raise AssertionError('Existing rank_score missing/invalid')
        return z

    if unit == 'rank':
        if forecast_id != 'RANK_H1_ORIGINAL':
            raise AssertionError('Unknown rank-domain source: ' + forecast_id)
        v = A.val.loc[A.val.fold_id.eq(fold_id) & A.val.phase.ne('calib'),
                      ['dt', 'ticker', 'score_rank']].copy()
        v['dt'] = pd.to_datetime(v['dt']).dt.normalize()
        v['ticker'] = v['ticker'].astype(str).str.strip().str.upper()
        v['rank_score'] = v.groupby('dt')['score_rank'].rank(pct=True, method='average')
        v['split'] = 'select'
        o = A.oos.loc[A.oos.fold_id.eq(fold_id),
                      ['dt', 'ticker', 'deep_score']].copy()
        o['dt'] = pd.to_datetime(o['dt']).dt.normalize()
        o['ticker'] = o['ticker'].astype(str).str.strip().str.upper()
        o['rank_score'] = pd.to_numeric(o['deep_score'], errors='coerce')
        o['split'] = 'test'
        reference = pd.concat([v[['dt', 'ticker', 'split', 'rank_score']],
                               o[['dt', 'ticker', 'split', 'rank_score']]], ignore_index=True)
        if reference.duplicated(['dt', 'ticker', 'split']).any():
            raise AssertionError('Duplicate frozen reference keys in rank_score recovery')
        z = z.merge(reference, on=['dt', 'ticker', 'split'], how='left',
                    validate='many_to_one')
    else:
        # Ranking return-model predictions is auxiliary only: return-based
        # decision rules consume mu directly. Compute within each model/day,
        # never across the repeated predictions of all U models together.
        z['rank_score'] = z.groupby(['model', 'split', 'dt'])['mu'].rank(
            pct=True, method='average')

    if not np.isfinite(pd.to_numeric(z['rank_score'], errors='coerce')).all():
        absent = z.loc[~np.isfinite(pd.to_numeric(z['rank_score'], errors='coerce')),
                       ['dt', 'ticker', 'split', 'model']].head(8)
        raise AssertionError('Rank score could not be restored from pre-decision sources: '
                             + str(absent.to_dict('records')))
    if not z['rank_score'].between(0, 1, inclusive='both').all():
        raise AssertionError('Recovered rank_score lies outside [0,1]')
    return z


def selective_baseline_candidates(E,valday,unit):
    """Validation-only selection before test, using past covariance information."""
    dt=pd.Timestamp(valday.dt.iloc[0]);p=valday.copy()
    a=(p.mu.to_numpy(float) if unit=='return' else p.rank_score.to_numpy(float))
    p['_selection']=a
    c=p.sort_values(['_selection','ticker'],ascending=[False,True],kind='stable')
    names=[]
    for t in c.ticker:
        if t not in E.a.hist.columns:continue
        if E.a.hist.loc[E.a.hist.index<dt,t].tail(126).notna().sum()<20:continue
        names.append(t)
        if len(names)==20:break
    if len(names)<10:raise AssertionError('Validation cannot create feasible candidate pool')
    return names


def validation_lambda_multiplier(E,select_predictions,fold_id,forecast_id,mults=(.25,.5,1.,2.,4.)):
    """Only SELECT-phase matured outcomes choose lambda factor; no OOS tuning.
    Select forecasts must be independent of select actual outcomes.
    """
    g=select_predictions.sort_values('dt')
    dates=sorted(pd.unique(g.dt))
    test_first=pd.Timestamp(E.a.calendar[E.a.calendar.fold_id.eq(fold_id)].dt.min())
    records=[]
    for dt,day in g.groupby('dt',sort=True):
        dt=pd.Timestamp(dt)
        if not (day.future_exit_date_3d<test_first).all():continue
        names=selective_baseline_candidates(E,day,day.forecast_unit.iloc[0])
        cov,good=E.cov(dt,names)
        if cov is None or len(good)<10:continue
        pick=day.set_index('ticker').loc[good]
        if pick.forecast_unit.iloc[0]=='rank':
            score=pick.rank_score.to_numpy(float)
            alpha=base_alpha(score,float(E.a.params[fold_id]['alpha_scale']))
        else:
            zz=pick.mu.to_numpy(float);alpha=zz-zz.mean()
        M=interval_gate(float(day.vix_pct.iloc[0]),.80)
        prm=E.a.params[fold_id]
        base_lam=BASE_LAMBDA*(1+float(prm['vix_gamma'])*M)
        real=pick.future_ret_3d.to_numpy(float)
        if hasattr(E.solver,'bind'):E.solver.bind(dt,good,fold_id)
        if hasattr(E.solver,'set_mechanism'):E.solver.set_mechanism('VALIDATION_LAMBDA')
        for lam_multiplier in mults:
            w=E.solver.solve(alpha,cov,base_lam*lam_multiplier,cap=.10)
            gross=float(np.dot(w,real))
            records.append({'dt':dt,'lam_mult':float(lam_multiplier),'net':gross-DEFAULT_COST_BP/10000})
    x=pd.DataFrame(records)
    if not len(x):raise AssertionError('Missing matured SELECT outcomes for lambda tuning '+forecast_id)
    rows=[]
    for m,g in x.groupby('lam_mult'):
        h=g.sort_values('dt').copy()
        if len(h)<45:raise AssertionError('Validation lambda selection too small: '+str(len(h)))
        # Validation local 3-phase index, same H3 metric definition.
        h['phase']=np.arange(len(h))%3
        rows.append({'forecast_id':forecast_id,'fold_id':fold_id,'lambda_multiplier':float(m),
           'n_select_dates':len(h),'validation_sharpe':metrics_return(h.net,h.phase)['sharpe']})
    s=pd.DataFrame(rows)
    chosen=s.sort_values(['validation_sharpe','lambda_multiplier'],ascending=[False,True],kind='stable').iloc[0]
    return float(chosen.lambda_multiplier),s


def paired_three_phase_bootstrap(x,y,ph,reps=3000,block=24,seed=84210):
    """Calendar-resampled paired CI, preserving original H3 phase labels."""
    a=np.asarray(x,float);b=np.asarray(y,float);p=np.asarray(ph,int)
    assert len(a)==len(b)==len(p) and len(a)>=30
    obs=metrics_return(a,p)['sharpe']-metrics_return(b,p)['sharpe']
    vals=np.empty(reps,float);mdiff=np.empty(reps,float);nullmean=np.empty(reps,float)
    rng=np.random.default_rng(seed)
    d=a-b;obs_mean=float(d.mean());centered=d-obs_mean
    for i in range(reps):
        idx=circular_indices(len(a),block,rng)
        vals[i]=metrics_return(a[idx],p[idx])['sharpe']-metrics_return(b[idx],p[idx])['sharpe']
        mdiff[i]=float(d[idx].mean())
        nullmean[i]=float(centered[idx].mean())
    lo,hi=np.quantile(vals,[.025,.975]);tail=(1+np.count_nonzero(vals<=0))/(reps+1)
    mean_ci=np.quantile(mdiff,[.025,.975])
    centered_p=(1+np.sum(np.abs(nullmean)>=abs(obs_mean)))/(reps+1)
    return {'delta_sharpe':obs,'ci_lower':float(lo),'ci_upper':float(hi),
            'bootstrap_fraction_le_0':float(tail),
            'mean_h3_return_delta':obs_mean,
            'mean_delta_ci_lower':float(mean_ci[0]),'mean_delta_ci_upper':float(mean_ci[1]),
            'exploratory_centered_null_p_mean':float(centered_p),
            'bootstrap_n':reps,'block_calendar_dates':block,
            'note':'Sharpe percentile CI descriptive; centered-null p tests MEAN return, not Sharpe; historical OOS repeatedly inspected'}


def economic_extended_metrics(returns,phase):
    """Sharpe-protocol-compatible supplementary metrics; phase NAV is NOT
    a single daily-invested account NAV. 6bp cost is already included in `returns`.
    """
    x=np.asarray(returns,float);p=np.asarray(phase,int)
    if len(x)<30 or len(x)!=len(p) or not np.isfinite(x).all():
        raise AssertionError('Invalid H3 phase economic series')
    cagr=[];calmar=[];maxdd=[]
    for k in range(3):
        y=x[p==k]
        if len(y)<12 or (y<=-1).any():
            return dict(cagr_mean_phase=np.nan,calmar_mean_phase=np.nan,
                        maxdd_worst_phase_ext=np.nan)
        nav=np.cumprod(1+y)
        peak=np.maximum.accumulate(np.r_[1,nav])[1:]
        dd=float(np.min(nav/peak-1))
        annual=(float(np.prod(1+y))**(84/len(y))-1)
        cagr.append(annual);maxdd.append(dd)
        calmar.append(annual/max(abs(dd),1e-6))
    return dict(cagr_mean_phase=float(np.mean(cagr)),
                calmar_mean_phase=float(np.mean(calmar)),
                maxdd_worst_phase_ext=float(np.min(maxdd)),
                hit_rate_h3=float(np.mean(x>0)),
                median_h3_return=float(np.median(x)),
                worst_h3_return=float(np.min(x)),
                var5_h3_return=float(np.quantile(x,.05)),
                cvar5_h3_return=float(np.mean(np.sort(x)[:max(1,math.ceil(.05*len(x)))])))

"""Bounded engineering instrumentation; no numerical or scientific definitions."""
from collections import OrderedDict
import time,os

class BoundedExactLRU(OrderedDict):
    def __init__(self,initial=(),capacity=4000):
        if int(capacity)<1:raise ValueError('Positive covariance cache capacity required')
        self.capacity=int(capacity);self.hits=0;self.misses=0;self.evictions=0
        super().__init__()
        for k,v in dict(initial).items():self[k]=v
    def __getitem__(self,key):
        value=super().__getitem__(key);self.move_to_end(key);self.hits+=1;return value
    def __setitem__(self,key,value):
        self.misses+=1;super().__setitem__(key,value);self.move_to_end(key)
        if len(self)>self.capacity:self.popitem(last=False);self.evictions+=1

def peak_rss_bytes():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if os.sys.platform=='darwin' else 1024)
    except ImportError:
        try:
            import psutil
            m=psutil.Process().memory_info();return getattr(m,'peak_wset',None)
        except ImportError:return None

class CubeRuntimeProfiler:
    """Inclusive timings are explicitly labeled; do not add nested categories."""
    def __init__(self):self.shard='UNSCOPED';self.rows={};self.started=time.perf_counter()
    def set_shard(self,shard):self.shard=shard;self.rows={};self.started=time.perf_counter()
    def timed(self,category,callback,*args,**kwargs):
        start=time.perf_counter()
        try:return callback(*args,**kwargs)
        finally:
            row=self.rows.setdefault(category,{'calls':0,'inclusive_wall_seconds':0.})
            row['calls']+=1;row['inclusive_wall_seconds']+=time.perf_counter()-start
    def instrument_engine(self,E,covariance_capacity=4000):
        E.cov_cache=BoundedExactLRU(E.cov_cache,capacity=covariance_capacity)
        for name in ('context','cov'):
            original=getattr(E,name)
            def wrapped(*args,_name=name,_original=original,**kwargs):return self.timed(_name,_original,*args,**kwargs)
            setattr(E,name,wrapped)
        return self
    def snapshot(self):
        return [{'shard':self.shard,'category':name,'peak_ram_bytes':peak_rss_bytes(),
                 'shard_wall_seconds':time.perf_counter()-self.started,'timing_semantics':'INCLUSIVE; nested categories must not be summed',**values}
                for name,values in sorted(self.rows.items())]
