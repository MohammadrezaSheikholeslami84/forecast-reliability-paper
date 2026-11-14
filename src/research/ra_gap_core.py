"""Incremental study 13-16: PIT model health, paired interactions, MVO mechanisms,
financial-unit downside error. These utilities are deterministic and have no
file-system or Kaggle dependencies until the caller invokes file loaders.
"""
from __future__ import annotations
import re, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor


def find_cube_shards(roots):
    """Find completed Notebook11 FULL11 files by logical experiment identifier.
    Never silently combine colliding saved versions.
    """
    result={}
    for root in [Path(x) for x in roots]:
        if not root.exists():
            raise FileNotFoundError(f'Notebook11 output root does not exist: {root}')
        for p in root.rglob('FULL11__*.parquet'):
            sections=p.stem.split('__')
            if len(sections)!=4 or sections[0]!='FULL11':continue
            _,forecast,model,protocol=sections
            if protocol not in ('FROZEN','VAL_TUNED'):continue
            key=(forecast,model,protocol)
            if key in result and result[key].resolve()!=p.resolve():
                raise RuntimeError('Ambiguous Notebook11 saved versions: '+str(key)+' : '+str(result[key])+' '+str(p))
            result[key]=p
    return result


def safe_rank_ic(score,ret,min_names=10):
    x=np.asarray(score,float);y=np.asarray(ret,float)
    good=np.isfinite(x)&np.isfinite(y)
    if good.sum()<min_names or np.unique(x[good]).size<3 or np.unique(y[good]).size<3:
        return np.nan
    return float(spearmanr(x[good],y[good]).statistic)


def past_only_health(rankic_events,decision_dates,halflife=30,min_history=20,max_history=252):
    """Health is lagged realized OOS RankIC. An event is available only if its
    maturity timestamp is STRICTLY prior to the decision date (conservative
    close-before-signal contract). Future labels and contemporaneous IC are never used.
    """
    ev=rankic_events.copy()
    need={'dt','label_matured_at','rank_ic'}
    if not need.issubset(ev):raise KeyError('Missing RankIC event fields '+str(need-set(ev)))
    ev['dt']=pd.to_datetime(ev.dt).dt.normalize()
    ev['label_matured_at']=pd.to_datetime(ev.label_matured_at).dt.normalize()
    ev=ev.dropna(subset=['rank_ic','label_matured_at']).sort_values('dt').reset_index(drop=True)
    if ev.dt.duplicated().any():raise AssertionError('Duplicate RankIC event date')
    if (ev.label_matured_at<=ev.dt).any():raise AssertionError('RankIC matured before/equal to source signal date')
    ordered=pd.DatetimeIndex(pd.to_datetime(pd.Series(decision_dates)).dt.normalize()).unique().sort_values()
    rows=[]
    for dt in ordered:
        history=ev[(ev.dt<dt)&(ev.label_matured_at<dt)].sort_values('dt').tail(max_history)
        if len(history)>=min_history:
            last=history.rank_ic.ewm(halflife=halflife,adjust=False).mean().iloc[-1]
            health=float(last)
            state='HEALTHY' if health>0 else 'UNHEALTHY'
            most_recent=pd.Timestamp(history.label_matured_at.max())
            if not most_recent<dt:raise AssertionError('PIT health leakage')
        else:
            health=np.nan;state='UNKNOWN';most_recent=pd.NaT
        rows.append({'dt':dt,'model_health_ewm_ic':health,'model_health_state':state,
                     'available_rankic_events':len(history),'last_matured_label_date':most_recent})
    return pd.DataFrame(rows)


def full_cube_validation(z,archive_dates=None):
    need=['dt','phase','net','gross','forecast_id','reliability_model','protocol','mechanism']
    miss=set(need)-set(z)
    if miss:raise AssertionError(f'Incomplete Cube11 file: {sorted(miss)}')
    z=z.copy();z['dt']=pd.to_datetime(z.dt).dt.normalize()
    if 'fold_id' in z and z.fold_id.nunique()!=26:
        raise AssertionError('FULL11 source does not cover all 26 OOS folds')
    if z[['dt','phase','net','gross']].isna().any().any():raise AssertionError('Incomplete returns')
    if (z.groupby('mechanism').dt.nunique()!=z.dt.nunique()).any() or z.duplicated(['dt','mechanism']).any():
        raise AssertionError('Incomplete or duplicate Cube11 method-date panel')
    if z.forecast_id.nunique()!=1 or z.reliability_model.nunique()!=1 or z.protocol.nunique()!=1:
        raise AssertionError('Cube11 source mixes forecast/reliability/protocol')
    if archive_dates is not None and set(z.dt)!=set(pd.to_datetime(list(archive_dates))):
        raise AssertionError('Cube11 date universe differs from reference H3 execution')
    # Inferred gross-to-net cost is 6 bps on every executed H3 event.
    if not np.allclose(z.gross-z.net,0.0006,atol=1e-8,rtol=0):
        raise AssertionError('Cube11 full-liquidation cost convention has changed')
    phase=z.groupby('dt').phase.nunique()
    if not phase.eq(1).all():raise AssertionError('Inconsistent phase across policies')
    return z


def block_ci_interaction(contrast, high, reps=2500, block=24, seed=84210,min_per_state=35):
    """Calendar-block bootstrap on precomputed paired portfolio return contrast.
    The null p-value is a centered-bootstrap approximation, NOT an exact randomization test.
    """
    x=np.asarray(contrast,float);s=np.asarray(high,bool)
    if len(x)!=len(s) or not np.isfinite(x).all():raise AssertionError('Invalid paired economic contrast')
    if s.sum()<min_per_state or (~s).sum()<min_per_state:
        return {'status':'INSUFFICIENT_STATE_COUNTS','n':len(x),'n_high':int(s.sum()),
                'n_low':int((~s).sum()),'effect':np.nan,'ci_low':np.nan,'ci_high':np.nan,'p_centered':np.nan,'n_valid_boot':0}
    if reps<100 or block<1:raise ValueError('Bootstrap needs at least 100 replicates and a positive block')
    obs=float(x[s].mean()-x[~s].mean())
    rng=np.random.default_rng(seed);n=len(x);out=[]
    for _ in range(reps):
        starts=rng.integers(0,n,size=math.ceil(n/block))
        ix=np.concatenate([((start+np.arange(block))%n) for start in starts])[:n]
        xx=x[ix];ss=s[ix]
        if ss.sum()<min_per_state or (~ss).sum()<min_per_state:continue
        out.append(float(xx[ss].mean()-xx[~ss].mean()))
    if len(out)<max(90,int(reps*.65)):
        raise AssertionError('Poor block bootstrap support by regime: increase sample or reduce block')
    arr=np.asarray(out)
    return {'status':'EXPLORATORY_BOOTSTRAP','n':n,'n_high':int(s.sum()),'n_low':int((~s).sum()),
            'effect':obs,'ci_low':float(np.quantile(arr,.025)),'ci_high':float(np.quantile(arr,.975)),
            'p_centered':float((1+np.sum(np.abs(arr-obs)>=abs(obs)))/(len(arr)+1)),
            'n_valid_boot':len(arr),'block':block,'reps_requested':reps}


def adjusted_holm(p):
    x=np.asarray(p,float)
    if not np.isfinite(x).all():raise ValueError('Holm input must be finite')
    n=len(x);order=np.argsort(x);out=np.empty(n,float);running=0.
    for rank,ix in enumerate(order):
        running=max(running,(n-rank)*x[ix]);out[ix]=min(1.,running)
    return out


def make_interaction_panel(a,b,place_a,place_b):
    """Define model x placement contrast for a fixed forecaster and common H3 dates.
    Contrast D = [U_A: P-Q] - [U_B: P-Q].
    Baseline no-U is included as a separate validation check by the caller.
    """
    aa=full_cube_validation(a);bb=full_cube_validation(b)
    ma,mb=aa.reliability_model.iloc[0],bb.reliability_model.iloc[0]
    for df in [aa,bb]:
        if not {place_a,place_b,'VIX_SCORE'}.issubset(set(df.mechanism)):
            raise ValueError('Missing required placement mechanism in full Cube11 file')
    if not (set(aa.dt)==set(bb.dt) and aa.forecast_id.iloc[0]==bb.forecast_id.iloc[0]
            and aa.protocol.iloc[0]==bb.protocol.iloc[0]):
        raise AssertionError('Reliability cross-comparison must hold forecast/protocol/date fixed')
    ta=aa.pivot(index='dt',columns='mechanism',values='net').sort_index()
    tb=bb.pivot(index='dt',columns='mechanism',values='net').sort_index()
    if not np.allclose(ta['VIX_SCORE'],tb['VIX_SCORE'],atol=5e-5,rtol=0):
        raise AssertionError('No-U baseline is not matched across reliability definitions')
    phases=aa.drop_duplicates('dt').set_index('dt').phase.reindex(ta.index).astype(int)
    contrast=(ta[place_a]-ta[place_b])-(tb[place_a]-tb[place_b])
    result=pd.DataFrame({'dt':ta.index,'phase':phases.to_numpy(), 'interaction_return':contrast.to_numpy(),
                         'A_policy_1':ta[place_a].to_numpy(),'A_policy_0':ta[place_b].to_numpy(),
                         'B_policy_1':tb[place_a].to_numpy(),'B_policy_0':tb[place_b].to_numpy(),
                         'baseline':ta['VIX_SCORE'].to_numpy()})
    if result.isna().any().any():raise AssertionError('Missing period in paired interactions')
    return result


def overprediction_target(mu,realized_return):
    """Positive error from OVERESTIMATING predicted economic return, NOT max(0,-return)."""
    mu=np.asarray(mu,float);realized=np.asarray(realized_return,float)
    if mu.shape!=realized.shape or not np.isfinite(mu).all() or not np.isfinite(realized).all():
        raise AssertionError('Invalid H3 error target')
    return np.maximum(0.,mu-realized)


def fit_h3_overprediction_quantile(blocks,feat_cols,seed=84210,quantile=.75,target="overprediction"):
    """Fit on matured error_fit, adjust on separate matured adjust, predict select/test.
    Assumes blocks come from ra_reliability_core.mature_splits() purged chronology.
    """
    fit,adj=blocks['error_fit'],blocks['adjust']
    select,test=blocks['select'],blocks['test']
    assert fit.maturity.max()<adj.dt.min() and adj.maturity.max()<select.dt.min()
    assert select.maturity.max()<test.dt.min()
    if target not in ("overprediction","realized_loss"):
        raise ValueError("target must be overprediction or realized_loss")
    target_fn=(lambda f: overprediction_target(f.mu.to_numpy(),f.future_ret_3d.to_numpy())) if target=="overprediction" else (lambda f: np.maximum(0.,-f.future_ret_3d.to_numpy(float)))
    yfit=target_fn(fit);yadj=target_fn(adj)
    mdl=HistGradientBoostingRegressor(loss='quantile',quantile=quantile,max_iter=80,
        max_leaf_nodes=12,max_depth=4,learning_rate=.05,l2_regularization=10.,
        early_stopping=False,random_state=seed)
    cols=list(feat_cols)
    def feature(g):
        x=g[cols].to_numpy(float)
        if not np.isfinite(x).all():raise AssertionError('Missing point-in-time features for downside U')
        return x
    mdl.fit(feature(fit),yfit)
    raw_adj=np.maximum(0,mdl.predict(feature(adj)))
    residual=yadj-raw_adj
    # Empirical conformal-style adjustment for ONE-SIDED TARGET (no finite-sample
    # conditional guarantee; drifting time series violates exchangeability).
    delta=float(np.quantile(residual,quantile,method='higher'))
    outputs={}
    for stage,frame in [('select',select),('test',test)]:
        q=frame[['dt','ticker','fold_id','mu','future_ret_3d','maturity']].copy()
        q['u_pred_q75']=np.maximum(0,mdl.predict(feature(frame))+delta)
        q['target_realized']=target_fn(frame)
        q['split']=stage
        outputs[stage]=q
    return outputs,{'target':target,'fit_n':len(fit),'adjust_n':len(adj),'select_n':len(select),
        'q75_offset':delta,'adjust_coverage':float(np.mean(yadj<=np.maximum(0,raw_adj+delta))),
        'fit_matured_last':str(fit.maturity.max()),'adjust_matured_last':str(adj.maturity.max()),
        'select_start':str(select.dt.min()),'test_start':str(test.dt.min())}


def mean_score_uncertainty_coupling(alpha,u):
    x=np.asarray(alpha,float);v=np.asarray(u,float)
    if x.shape!=v.shape or len(x)<10:return np.nan
    return safe_rank_ic(np.abs(x),v,min_names=10)
