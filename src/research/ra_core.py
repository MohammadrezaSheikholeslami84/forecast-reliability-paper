"""Research-only Kaggle foundation. Frozen IAFM'26 finance contract.

Inputs are licensed outputs from prior Kaggle notebooks. No output of this
package is a confirmation sample: 2019-2025 OOS has been repeatedly inspected.
No silent synthetic data, future-based tuning, or invented transaction fills.
"""
from __future__ import annotations
import os, re, math, json, hashlib, warnings
from pathlib import Path
from bisect import bisect_right, insort
from dataclasses import dataclass, replace
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge, HuberRegressor, QuantileRegressor
from sklearn.isotonic import IsotonicRegression

SEED=84210
N_EXPECT=1584
FOLDS_EXPECT=26
STOCK_DATES_EXPECT=79187
# Two distinct original projects MUST NOT be conflated:
# PAPER: global OOS sleeves, paper Notebook 09 and mechanism-audit weights.
# TOURNAMENT: calendar-year-reset sleeves, original Notebook 04 archive.
PAPER_SHARPE=0.987956824907915
FROZEN_SHARPE=1.0475332395547516  # independently observed Notebook 00 Tournament replay; must be verified against archive
REFERENCE_PROTOCOL='controlled_mvo_tournament_not_paper'
DEFAULT_COST_BP=6.0
DEFAULT_CAP=.10
BASE_LAMBDA=10.


def norm(s): return pd.to_datetime(s, errors='raise').dt.tz_localize(None).dt.normalize() if hasattr(pd.to_datetime(s, errors='raise').dt, 'tz_localize') else pd.to_datetime(s,errors='raise').dt.normalize()
def jsonable(x):
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.floating,)):return float(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,(pd.Timestamp,)):return str(x)
    if isinstance(x,(Path,)):return str(x)
    if isinstance(x,(np.ndarray,)):return x.tolist()
    raise TypeError(str(type(x)))
def atomic_json(x,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(x,indent=2,default=jsonable,allow_nan=False));temp.replace(path)
def require(df,cols,name):
    missing=sorted(set(cols)-set(df.columns))
    if missing:raise AssertionError(f'{name} missing columns {missing}; source version changed')
def unique(df,keys,name):
    if df.duplicated(keys).any():raise AssertionError(f'{name}: duplicate {keys}')
def hash_files(paths):
    return {k:{'path':str(v),'bytes':int(v.stat().st_size)} for k,v in paths.items() if Path(v).is_file()}

def paths_from_env():
    root=Path(os.getenv('RA_KAGGLE_NOTEBOOK_ROOT','/kaggle/input/notebooks/PRIVATE_IDENTITY_002'))
    mvo=Path(os.getenv('RA_MVO_DIR',str(root/'notebook2ea61c2b67'/'eodhd_controlled_mvo_tournament_v1')))
    deep=Path(os.getenv('RA_DEEP_DIR',str(root/'notebookfad22899b2'/'eodhd_deep_rank_harmonized_v1')))
    panel=Path(os.getenv('RA_PANEL_FILE','/kaggle/input/datasets/PRIVATE_SOURCE_006'))
    # Kaggle may use newer mount aliases. Discover a UNIQUE matching previous
    # notebook artifact rather than silently choosing another saved version.
    if os.getenv('RA_AUTO_DISCOVER_INPUTS','1')=='1' and Path('/kaggle/input').exists():
        def one_if_missing(folder,required_filename,explicit_env):
            if folder.exists() or os.getenv(explicit_env):return folder
            hits=sorted({x.parent for x in Path('/kaggle/input').rglob(required_filename) if x.is_file()})
            if len(hits)==1:return hits[0]
            if len(hits)>1:raise AssertionError(f'Ambiguous Kaggle {required_filename} outputs: {hits}; set {explicit_env} explicitly')
            return folder
        mvo=one_if_missing(mvo,'common_oos_signal_panel.parquet','RA_MVO_DIR')
        deep=one_if_missing(deep,'deep_rank_oos_signals.parquet','RA_DEEP_DIR')
        if not panel.exists() and not os.getenv('RA_PANEL_FILE'):
            hit=sorted(set(Path('/kaggle/input').rglob('model_ready_panel.parquet')))
            if len(hit)==1:panel=hit[0]
            elif len(hit)>1:raise AssertionError(f'Ambiguous Kaggle panel files; set RA_PANEL_FILE explicitly: {hit}')
    meta=Path(os.getenv('RA_FEATURE_META',str(panel.parent/'feature_columns.json')))
    if not meta.is_file() and not os.getenv('RA_FEATURE_META') and Path('/kaggle/input').exists():
        hits=sorted(set(Path('/kaggle/input').rglob('feature_columns.json')))
        if len(hits)==1:meta=hits[0]
        elif len(hits)>1:raise AssertionError('Ambiguous feature_columns.json; set RA_FEATURE_META explicitly: '+str(hits))
    training=Path(os.getenv('RA_TRAIN_FEATURE_FILE',str(panel)))
    if not os.getenv('RA_TRAIN_FEATURE_FILE') and Path('/kaggle/input').exists():
        hits=sorted(set(Path('/kaggle/input').rglob('unified_v5_panel.parquet')))
        if len(hits)==1:training=hits[0]
        elif len(hits)>1:raise AssertionError('Ambiguous Stage-1 feature panels; set RA_TRAIN_FEATURE_FILE explicitly: '+str(hits))
    return dict(oos=mvo/'common_oos_signal_panel.parquet',validation=deep/'deep_rank_validation_signals.parquet',
       val_mvo=mvo/'common_validation_signal_panel.parquet',deep_oos=deep/'deep_rank_oos_signals.parquet',
       pools=mvo/'tables/05_candidate_pool_audit.csv',params=mvo/'tables/02_shared_formula_params_by_fold.csv',
       weights=mvo/'controlled_mvo_fully_invested_weights.parquet',vix=deep/'tables/00B_vix_source_audit.csv',
       strict_h3=mvo/'tables/08_h3_strict_common_returns.parquet',
       panel=panel,feature_meta=meta,training=training)

def require_official_upstream_h3(roots, kind):
    """Prevent mixing legacy archive H3 outputs with re-priced official H3 notebooks."""
    for root in roots:
        root=Path(root)
        f=root/'H3_OFFICIAL_PROTOCOL.json'
        if not f.is_file():
            raise FileNotFoundError(f'{kind}: {root} has no H3_OFFICIAL_PROTOCOL.json; rerun upstream using XNYS EODHD V2')
        record=json.loads(f.read_text())
        if record.get('protocol')!=OFFICIAL_H3_PROTOCOL:
            raise AssertionError(f'{kind}: upstream H3 protocol mismatch: {record.get("protocol")}')

def output_dir(tag):
    root=Path(os.getenv('RA_OUTPUT_ROOT','/kaggle/working'))
    root.mkdir(parents=True,exist_ok=True)
    out=root/f'RA_{tag.upper()}'
    out.mkdir(parents=True,exist_ok=True)
    return out

def save(df, out, name):
    """Atomic shard writes for multi-session Kaggle execution.

    The temporary file stays in the destination directory, so os.replace is
    atomic on the same filesystem; interrupted writes cannot masquerade as
    complete shards. Output columns and formats are unchanged.
    """
    import os, tempfile
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    dest=out/name
    if name.endswith('.json'):
        atomic_json(df,dest)
        return dest
    if not (name.endswith('.parquet') or name.endswith('.csv')):
        raise ValueError(name)
    fd,tmp=tempfile.mkstemp(prefix='.'+name+'.tmp.',dir=str(out))
    os.close(fd)
    try:
        if name.endswith('.parquet'):df.to_parquet(tmp,index=False)
        else:df.to_csv(tmp,index=False)
        os.replace(tmp,dest)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    return dest

def percentile_vix(vix_csv,dates):
    """Reuse *the exact original deep notebook's PIT VIX percentile*.

    Its 00B_vix_source_audit.csv stores dt, vix_source_date, vix,
    vix_pit_percentile. Re-ranking the audit's VIX levels changes the stress
    gate and cannot be called a frozen-baseline reproduction. The raw-VIX
    fallback is restricted to genuinely raw source histories.
    """
    raw=pd.read_csv(vix_csv)
    low={str(x).lower():x for x in raw.columns}
    dates_req=pd.DatetimeIndex(pd.to_datetime(list(dates))).normalize().unique()
    if 'vix_pit_percentile' in low:
        if 'dt' not in low or 'vix_source_date' not in low:
            raise AssertionError('Original VIX audit missing dt/vix_source_date; PIT unavailable')
        x=raw.rename(columns={low['dt']:'dt',low['vix_source_date']:'source_dt',
                              low['vix_pit_percentile']:'vix_pct'})
        x['dt']=norm(x.dt);x['source_dt']=norm(x.source_dt)
        x['vix_pct']=pd.to_numeric(x.vix_pct,errors='coerce')
        x=x.dropna(subset=['dt']).copy()
        if x.dt.duplicated().any():raise AssertionError('Duplicate dt in original VIX audit')
        needed=x.set_index('dt').reindex(dates_req)
        if needed[['vix_pct','source_dt']].isna().any().any():
            missing=needed[needed.vix_pct.isna() | needed.source_dt.isna()].index
            raise AssertionError(f'Original VIX PIT audit has {len(missing)} missing requested days; attach correct saved version')
        age=(pd.Series(needed.index,index=needed.index)-needed.source_dt).dt.days
        if not needed.vix_pct.between(0,1).all() or (age<0).any() or (age>7).any():
            raise AssertionError('Invalid original PIT VIX percentile or unverified release date / staleness')
        return needed.vix_pct.to_dict()
    # Dedicated raw VIX history only (NOT an already engineered VIX PIT audit).
    dc=next((low[k] for k in ['date','dt','observation_date','datetime'] if k in low),None)
    vc=next((low[k] for k in ['vixcls','vix','vix_close','actual_vix','close','value'] if k in low),None)
    if dc is None or vc is None:raise AssertionError('Unrecognized VIX date/price schema')
    v=raw[[dc,vc]].rename(columns={dc:'vix_date',vc:'vix_level'}).copy()
    v['vix_date']=norm(v.vix_date);v['vix_level']=pd.to_numeric(v.vix_level,errors='coerce')
    v=v.dropna().drop_duplicates('vix_date').sort_values('vix_date')
    seen=[];pct=[]
    for x in v.vix_level.to_numpy(float):
        pct.append((bisect_right(seen,float(x))+1)/(len(seen)+1));insort(seen,float(x))
    v['vix_pct']=pct
    day=pd.DataFrame({'dt':dates_req.sort_values()})
    ret=pd.merge_asof(day,v[['vix_date','vix_pct']],left_on='dt',right_on='vix_date',direction='backward')
    assert ret.vix_pct.notna().all() and ((ret.dt-ret.vix_date).dt.days<=7).all(), 'Raw VIX PIT source unavailable/stale'
    return ret.set_index('dt').vix_pct.to_dict()

@dataclass
class Inputs:
    oos:pd.DataFrame
    val:pd.DataFrame
    deep_oos:pd.DataFrame
    panel:pd.DataFrame
    pools:dict
    params:dict
    frozen:pd.DataFrame
    calendar:pd.DataFrame
    vix_map:dict
    hist:pd.DataFrame
    paths:dict


def load_inputs(strict=True,features=False):
    ps=paths_from_env()
    necessary=['oos','validation','deep_oos','pools','params','weights','vix','panel']
    if features:necessary.append('feature_meta')
    bad={x:str(ps[x]) for x in necessary if not ps[x].is_file()}
    if bad:raise FileNotFoundError('Attach original Kaggle notebooks/dataset via Add Input, or set RA_* overrides. Missing:\n'+json.dumps(bad,indent=2))
    oos=pd.read_parquet(ps['oos'])
    val=pd.read_parquet(ps['validation'])
    deep=pd.read_parquet(ps['deep_oos'])
    cols=['dt','ticker','future_ret','future_ret_3d','future_entry_date_3d','future_exit_date_3d','future_entry_adj_open_3d','future_exit_adj_close_3d','vol_20d',
          'future_entry_date','future_entry_adj_open','future_exit_date','future_exit_adj_close']
    panel=pd.read_parquet(ps['panel'],columns=cols)
    if features:
        # The outcome dataset and original 99+468 Stage-1 neural features can be
        # DIFFERENT files. Previous H3 studies used unified_v5_panel separately.
        meta=json.loads(ps['feature_meta'].read_text())
        extra=list(dict.fromkeys(meta['sample_feature_columns']+meta['intraday_slot_feature_columns']))
        if len(meta['sample_feature_columns'])!=99 or len(meta['intraday_slot_feature_columns'])!=468:
            raise AssertionError('Original paper neural feature manifest is not 99 + 468')
        forbidden={'future_ret','future_ret_3d','future_entry_date_3d','future_exit_date_3d',
                   'future_entry_adj_open_3d','future_exit_adj_close_3d','target_rank'}
        if set(extra)&forbidden:raise AssertionError('Target-side features in training manifest: '+str(set(extra)&forbidden))
        # Training-feature-file can coincide with the outcome-file ONLY if its
        # schema genuinely has all features; never fill 99+468 columns with zeros.
        import pyarrow.parquet as pq
        fp=ps['training']
        if not fp.is_file():raise FileNotFoundError('Attach original unified_v5_panel.parquet Stage-1 features, or set RA_TRAIN_FEATURE_FILE: '+str(fp))
        have=set(pq.ParquetFile(fp).schema_arrow.names)
        missing=sorted(set(['dt','ticker']+extra)-have)
        if missing:
            raise AssertionError(f'Neural Stage-1 input is missing {len(missing)} of 99+468 features: '+str(missing[:12])+
                '; Add Input unified_v5_panel.parquet, set RA_TRAIN_FEATURE_FILE')
        fcols=['dt','ticker']+[c for c in extra if c not in ('dt','ticker')]
        trainfeat=pd.read_parquet(fp,columns=fcols)
        trainfeat['dt']=norm(trainfeat.dt);trainfeat['ticker']=trainfeat.ticker.astype(str)
        unique(trainfeat,['dt','ticker'],'Stage-1 neural feature panel')
        panel['dt']=norm(panel.dt);panel['ticker']=panel.ticker.astype(str)
        overlap=[c for c in extra if c in panel.columns]
        if overlap:
            check=panel[['dt','ticker']+overlap].merge(trainfeat[['dt','ticker']+overlap],on=['dt','ticker'],how='inner',suffixes=('_outcome','_stage1'))
            for c in overlap:
                a=pd.to_numeric(check[c+'_outcome'],errors='coerce').to_numpy(float)
                b=pd.to_numeric(check[c+'_stage1'],errors='coerce').to_numpy(float)
                ok=np.isclose(a,b,rtol=1e-5,atol=1e-8,equal_nan=True)
                if not ok.all():raise AssertionError(f'Original Stage-1 {c} differs from H3 outcome panel: {int((~ok).sum())} rows; resolve input versions')
            # Preserve outcome copy for shared finance pipeline, avoid duplicate columns.
            trainfeat=trainfeat.drop(columns=overlap)
        panel=panel.merge(trainfeat,on=['dt','ticker'],how='left',validate='one_to_one',indicator='_neural_feature_source')
        # Full candidate-universe OOS and original training history must exist.
        original_oos_dates=pd.to_datetime(oos['dt']).dt.normalize().unique()
        oosmask=panel.dt.isin(original_oos_dates)
        if not panel.loc[oosmask,'_neural_feature_source'].eq('both').all():
            n=int((~panel.loc[oosmask,'_neural_feature_source'].eq('both')).sum())
            raise AssertionError(f'Missing Stage-1 features for {n} OOS stock-dates; attach the complete original Stage-1 output')
        missing_fraction=float((~panel._neural_feature_source.eq('both')).mean())
        if missing_fraction>.05:raise AssertionError(f'Stage-1 feature coverage is too low: {1-missing_fraction:.2%}')
        panel=panel.drop(columns=['_neural_feature_source'])
        print('[SOURCE CONTRACT]',len(meta['sample_feature_columns']),'daily +',len(meta['intraday_slot_feature_columns']),
              'intraday features; Stage-1:',fp,'H3 targets:',ps['panel'],'row_match:',f'{1-missing_fraction:.2%}')
    pools=pd.read_csv(ps['pools']);params=pd.read_csv(ps['params']);frozen=pd.read_parquet(ps['weights'])
    require(oos,['dt','ticker','fold_id','deep_score','deep_u_pct','future_ret'],'common_oos_signal_panel')
    require(val,['dt','ticker','fold_id','phase','score_rank','deep_score_raw','rank_error_abs','future_ret'],'deep_rank_validation_signals')
    require(deep,['dt','ticker','fold_id','score_rank','deep_score_raw','sigma_T_rank','sigma_A_rank','sigma_E_rank'],'deep_rank_oos_signals')
    require(pools,['dt','fold_id','backbone','candidate_names'],'candidate_pool_audit')
    require(params,['fold_id','alpha_scale','lcb_kappa','robust_kappa','vix_gamma'],'shared_formula_params')
    require(frozen,['dt','ticker','method','weight'],'frozen weights')
    for df in [oos,val,deep,panel,frozen,pools]:df['dt']=norm(df['dt'])
    for df in [oos,val,deep,panel,frozen]:df['ticker']=df['ticker'].astype(str)
    for df in [oos,val,deep,pools,params]:df['fold_id']=df['fold_id'].astype(int)
    for c in ['future_entry_date_3d','future_exit_date_3d','future_entry_date','future_exit_date']:panel[c]=norm(panel[c])
    for c in ['future_entry_adj_open','future_exit_adj_close']:panel[c]=pd.to_numeric(panel[c],errors='coerce')
    val['phase']=val.phase.astype(str).str.strip().str.lower()
    assert set(val.phase)=={'calib','select'}, 'Calibration/selection phases changed'
    unique(oos,['dt','ticker'],'oos');unique(val,['dt','ticker','fold_id'],'validation')
    unique(deep,['dt','ticker','fold_id'],'deep');unique(panel,['dt','ticker'],'panel')
    if strict:
        assert len(oos)==STOCK_DATES_EXPECT and oos.dt.nunique()==N_EXPECT and oos.fold_id.nunique()==FOLDS_EXPECT
        assert len(deep)==STOCK_DATES_EXPECT and len(params)==FOLDS_EXPECT
        assert oos.deep_score.between(0,1).all() and oos.deep_u_pct.between(0,1).all()
    fpool=pools.loc[pools.backbone.eq('deep')].copy()
    pool_map={(int(r.fold_id),pd.Timestamp(r.dt)):[x for x in str(r.candidate_names).split('|') if x] for r in fpool.itertuples()}
    pmap={int(r.fold_id):r._asdict() for r in params.itertuples(index=False)}
    cal=oos[['dt','fold_id']].drop_duplicates().sort_values('dt').reset_index(drop=True)
    # This is the Tournament Notebook 04 schedule, NOT the published paper
    # Notebook 09 globally indexed three-phase schedule. Keep the two separate.
    cal['phase']=cal.groupby(cal.dt.dt.year).cumcount()%3
    vmap=percentile_vix(ps['vix'],list(cal.dt)+list(val.dt))
    if 'vix_pit_percentile' in oos.columns:
        d=oos[['dt','vix_pit_percentile']].drop_duplicates('dt')
        expected=d.dt.map(vmap)
        if not np.allclose(d.vix_pit_percentile.to_numpy(float),expected.to_numpy(float),rtol=0,atol=1e-10):
            raise AssertionError('Original common-OOS VIX pct differs from PIT source export')
    cal['vix_pct']=cal.dt.map(vmap);cal['gate']=np.maximum(0,(cal.vix_pct-.8)/.2).clip(0,1)
    # PAPER Notebook 09 reports 470 dates (high OR extreme VIX). The attached
    # deep-rank B audit yields 365 gate-positive dates on this Tournament OOS.
    # These refer to different provenance/contexts: do not equate the counts. In particular, do not confuse VIX gate activation with dates
    # where a reliability haircut materially moves portfolio weights.
    # Hard validation of the original VIX PIT values already happens above
    # (against the frozen common OOS when that column is available). The
    # definitive source-fidelity tests compare tournament weights, prices,
    # dates and archive; paper Sharpe is an external result, not an invariant.
    active=int(cal.gate.gt(0).sum())
    print('[VIX AUDIT] dates=',len(cal),' active_gt_0=',active,
          ' vix_pct_missing=',int(cal.vix_pct.isna().sum()),
          ' vix_pct_range=',(float(cal.vix_pct.min()),float(cal.vix_pct.max())),
          ' source=',ps['vix'])
    if strict:
        if len(cal)!=N_EXPECT:
            raise AssertionError(f'OOS calendar mismatch: found {len(cal)} unique dates; expected {N_EXPECT}')
        if cal.vix_pct.isna().any() or not cal.vix_pct.between(0,1).all():
            raise AssertionError('PIT VIX coverage or percentile invalid; stop before portfolio backtest')
        if active==0:
            raise AssertionError('No VIX gate activation on entire OOS calendar; check PIT VIX source')
        if active!=470:
            warnings.warn(f'VIX gate active on {active} / {len(cal)} dates, not archival 470. '
                'The 470 count comes from PAPER Notebook 09, while the current '
                'source is the Tournament/deep-rank audit. Do NOT use 470 as a '
                'fidelity requirement for this input.',RuntimeWarning)
        assert len(pool_map)==N_EXPECT
        assert set(pool_map)=={(int(r.fold_id),pd.Timestamp(r.dt)) for r in cal.itertuples()}
    hist=panel.pivot_table(index='dt',columns='ticker',values='future_ret',aggfunc='last').sort_index()
    return Inputs(oos,val,deep,panel,pool_map,pmap,frozen,cal,vmap,hist,ps)

def interval_gate(p,threshold=.8):return float(np.clip((float(p)-threshold)/(1-threshold),0,1))
def penalty(u,tau=.75,shape='quadratic'):
    x=np.maximum(0,(np.asarray(u,dtype=float)-tau)/max(1e-10,1-tau))
    if shape=='quadratic':return x*x
    if shape=='linear':return x
    if shape=='cubic':return x**3
    if shape=='softplus':
        # normalized and shifted to zero exactly at tau
        z=np.asarray(u,float);z=np.where(z>tau,np.logaddexp(0,20*(z-tau))-np.log(2),0)
        return z/max(np.logaddexp(0,20*(1-tau))-np.log(2),1e-10)
    raise KeyError(shape)

def base_alpha(score,scale):
    s=np.asarray(score,float);sd=float(np.std(s))
    if sd<1e-12:return np.zeros_like(s)
    return (s-s.mean())/sd*float(scale)

def covariance_for_date(hist,dt,tickers,model='ledoit_wolf',lookback=126,minobs=20,horizon='H1'):
    h=hist.loc[hist.index<pd.Timestamp(dt),tickers].tail(lookback).copy()
    good=[t for t in tickers if h[t].notna().sum()>=minobs]
    if len(good)<10:return None,[]
    h=h[good]
    for t in good:
        med=h[t].median();h[t]=h[t].fillna(float(med) if np.isfinite(med) else 0.)
    h=h.dropna(how='any')
    if len(h)<minobs:return None,[]
    a=h.to_numpy(float)
    if model=='ledoit_wolf':C=LedoitWolf().fit(a).covariance_
    elif model=='sample':C=np.cov(a,rowvar=False)
    elif model=='diagonal':C=np.diag(np.var(a,axis=0,ddof=1))
    elif model=='ewma':
        w=.97**np.arange(len(a)-1,-1,-1);w/=w.sum()
        m=np.average(a,axis=0,weights=w);z=a-m
        C=(z*w[:,None]).T@z/max(1-float((w*w).sum()),1e-8)
    elif model=='factor_shrink':
        samp=np.cov(a,rowvar=False)
        mkt=a.mean(axis=1);mv=np.var(mkt,ddof=1)
        load=np.array([np.cov(a[:,i],mkt)[0,1]/max(mv,1e-12) for i in range(a.shape[1])])
        residual=a-mkt[:,None]*load
        target=np.outer(load,load)*mv+np.diag(np.var(residual,axis=0,ddof=1))
        C=.5*samp+.5*target
    else:raise ValueError(model)
    C=np.asarray(C,float);C=(C+C.T)/2
    mn=np.linalg.eigvalsh(C).min()
    if mn<1e-10:C+=(1e-10-mn)*np.eye(len(C))
    return C,good

class PortfolioSolver:
    """CVXPY parameterized DPP implementation of the *same* objective.
    Optional SLSQP only for toy smoke tests; scientific runs demand CVXPY.
    """
    def __init__(self,smoke_only=False):
        self.smoke=bool(smoke_only)
        self.cache={}
        if not self.smoke:
            try:import cvxpy as cp
            except ImportError as e:raise ImportError('Kaggle requires cvxpy and CLARABEL; install cvxpy before running') from e
            self.cp=cp
    def solve(self,alpha,C,lam=10.,cap=.1,tail=None,robust=0.,scale=.01,M=0.,warm=True):
        a=np.asarray(alpha,float);cov=np.asarray(C,float)
        n=len(a)
        if tail is None:tail=np.zeros(n,float)
        d=np.asarray(tail,float)
        assert cov.shape==(n,n) and len(d)==n and np.isfinite(a).all() and np.isfinite(cov).all()
        if n*cap<1-1e-8:raise AssertionError('Infeasible cap and candidate count')
        if self.smoke:
            def fun(w):return -(a@w-float(lam)*w@cov@w-float(robust)*float(scale)*float(M)*np.linalg.norm(d*w))
            res=minimize(fun,np.ones(n)/n,method='SLSQP',bounds=[(0,cap)]*n,
                         constraints={'type':'eq','fun':lambda x:x.sum()-1},options={'maxiter':500,'ftol':1e-11})
            if not res.success:raise RuntimeError('Toy SLSQP failure '+res.message)
            return np.maximum(res.x,0)/np.maximum(res.x,0).sum()
        cp=self.cp
        if n not in self.cache:
            w=cp.Variable(n)
            qa=cp.Parameter(n);LL=cp.Parameter((n,n));r=cp.Parameter(n,nonneg=True);upper=cp.Parameter(nonneg=True)
            prob=cp.Problem(cp.Maximize(qa@w-cp.sum_squares(LL@w)-cp.norm(cp.multiply(r,w),2)),
                            [cp.sum(w)==1,w>=0,w<=upper])
            assert prob.is_dpp(), 'CVXPY parameterized solver not DPP'
            self.cache[n]=(w,qa,LL,r,upper,prob)
        w,qa,LL,r,upper,prob=self.cache[n]
        qa.value=a
        try:L=np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:L=np.linalg.cholesky(cov+1e-9*np.eye(n))
        LL.value=np.sqrt(float(lam))*L.T
        r.value=np.maximum(0,float(robust)*float(scale)*float(M)*d)
        upper.value=cap
        try:prob.solve(solver=cp.CLARABEL,warm_start=warm,verbose=False)
        except Exception:prob.solve(solver=cp.SCS,warm_start=warm,verbose=False)
        if prob.status not in ('optimal','optimal_inaccurate') or w.value is None:raise RuntimeError('MVO solver '+str(prob.status))
        z=np.maximum(np.asarray(w.value,float).ravel(),0);z/=z.sum()
        if abs(z.sum()-1)>1e-6 or z.max()>cap+2e-5:raise AssertionError('MVO constraints violated')
        return z

def metrics_return(rets,phase=None,cost_bp=DEFAULT_COST_BP):
    """H3 paper metric *only* mean of three phase Sharpes; all other metrics clearly labeled."""
    ret=np.asarray(rets,float)
    if phase is None: phase=np.arange(len(ret))%3
    ph=np.asarray(phase,int)
    if len(ret)<30 or not np.isfinite(ret).all():return dict(n=len(ret),sharpe=np.nan)
    sr=[];ar=[];vol=[];md=[];sort=[]
    for p in range(3):
        x=ret[ph==p];annual=84
        if len(x)<12 or x.std(ddof=1)<1e-12:return dict(n=len(ret),sharpe=np.nan)
        sr.append(np.sqrt(annual)*x.mean()/x.std(ddof=1));ar.append(float(x.mean()*annual))
        vol.append(float(x.std(ddof=1)*np.sqrt(annual)))
        nav=np.cumprod(1+x);dd=nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1
        md.append(float(dd.min()) if len(dd) else np.nan)
        below=np.minimum(0,x);sort.append(float(x.mean()*np.sqrt(annual)/max(np.sqrt(np.mean(below**2)),1e-12)))
    # CAGR from phasewise returns, not a unique daily-invested NAV
    var=np.var(ret,ddof=1)
    es=float(np.mean(np.sort(ret)[:max(1,int(np.ceil(.05*len(ret))))]))
    return {'n':len(ret),'sharpe':float(np.mean(sr)),'annual_mean_return_phase':float(np.mean(ar)),
            'annual_volatility_phase':float(np.mean(vol)),'maxdd_mean_phase':float(np.mean(md)),
            'maxdd_worst_phase':float(np.min(md)),'sortino_mean_phase':float(np.mean(sort)),
            'mean_h3_return':float(np.mean(ret)),'es5_h3_return':es,
            'ce_gamma2_period':float(np.mean(ret)-.5*2*var),
            'ce_gamma5_period':float(np.mean(ret)-.5*5*var),
            'cost_bp_roundtrip':cost_bp}

def phase_sharpe(df,col='net'):
    return metrics_return(df[col],df['phase'])['sharpe']




def legacy_original_h3_execution(panel, oos_dates):
    """Reproduce original notebook 04 `build_raw_holding_returns(H=3)` price clock.

    Dates use the complete model_ready_panel first-session next-entry calendar,
    not merely the OOS calendar. Exit prices come from future_exit_date / close,
    NOT `future_ret_3d`. This is evaluation-only target-side information.
    """
    price_cols=['dt','ticker','future_entry_date','future_entry_adj_open',
                'future_exit_date','future_exit_adj_close']
    require(panel,price_cols,'original H3 execution price source')
    px=panel[price_cols].copy()
    px['dt']=norm(px.dt);px['ticker']=px.ticker.astype(str)
    for c in ('future_entry_date','future_exit_date'):px[c]=norm(px[c])
    for c in ('future_entry_adj_open','future_exit_adj_close'):
        px[c]=pd.to_numeric(px[c],errors='coerce')
    # Matches the original drop_duplicates semantics and stable order.
    entry=(px[['dt','ticker','future_entry_date','future_entry_adj_open']]
             .drop_duplicates(['dt','ticker']))
    exits=(px[['future_exit_date','ticker','future_exit_adj_close']]
             .rename(columns={'future_exit_date':'exit_date',
                              'future_exit_adj_close':'exit_price'})
             .dropna().drop_duplicates(['exit_date','ticker']))
    calendar=pd.DatetimeIndex(sorted(entry.future_entry_date.dropna().unique()))
    index={pd.Timestamp(d):i for i,d in enumerate(calendar)}
    by_dt={pd.Timestamp(d):g for d,g in entry.groupby('dt',sort=False)}
    price_exit_dates=set(pd.to_datetime(exits.exit_date))
    oos=pd.DatetimeIndex(sorted(pd.to_datetime(list(oos_dates)).unique()))
    records=[];reject=[]
    for year in sorted(set(oos.year)):
        year_dates=pd.DatetimeIndex([dt for dt in oos if dt.year==year])
        for phase in range(3):
            for signal_date in year_dates[phase::3]:
                dt=pd.Timestamp(signal_date)
                ep=by_dt.get(dt)
                if ep is None or ep.empty:
                    reject.append({'dt':dt,'reason':'no_entry_rows'});continue
                unique_entry=ep.future_entry_date.dropna().unique()
                if len(unique_entry)!=1:
                    reject.append({'dt':dt,'reason':'multiple_or_missing_entry_dates'});continue
                entry_date=pd.Timestamp(unique_entry[0]);pos=index.get(entry_date)
                if pos is None or pos+2>=len(calendar):
                    reject.append({'dt':dt,'reason':'exit_beyond_price_calendar'});continue
                exit_date=pd.Timestamp(calendar[pos+2])
                if entry_date.year!=year or exit_date.year!=year:
                    reject.append({'dt':dt,'reason':'cross_year_h3_excluded'});continue
                if exit_date not in price_exit_dates:
                    reject.append({'dt':dt,'reason':'exit_price_date_missing'});continue
                records.append({'dt':dt,'phase':phase,
                                'entry_date':entry_date,'exit_date':exit_date})
    if not records:
        raise RuntimeError('Original H3 trade calendar empty: inspect first-session entry fields')
    clock=pd.DataFrame(records).sort_values('dt').reset_index(drop=True)
    unique(clock,['dt'],'original three-sleeve execution calendar')
    assets=clock.merge(entry[['dt','ticker','future_entry_adj_open']],on='dt',how='left',validate='one_to_many')
    assets=assets.merge(exits,on=['exit_date','ticker'],how='left',validate='many_to_one')
    assets['price_valid']=(assets.future_entry_adj_open.gt(0)&assets.exit_price.gt(0)
                           &assets.future_entry_adj_open.notna()&assets.exit_price.notna())
    assets['asset_return']=np.where(assets.price_valid,
        assets.exit_price/assets.future_entry_adj_open-1.,np.nan)
    unique(assets,['dt','ticker'],'original H3 asset price grid')
    return clock,assets,pd.DataFrame(reject,columns=['dt','reason'])


# ------------------ Official NYSE H3 execution, version 2 ------------------
OFFICIAL_H3_PROTOCOL='official_xnys_eodhd_adjusted_prices_v2'
DEFAULT_EODHD_DAILY='/kaggle/input/datasets/PRIVATE_SOURCE_004'

def _official_h3_sessions():
    try:
        import exchange_calendars as xcals
    except ImportError as exc:
        raise ImportError('Install exchange_calendars (e.g. %pip install exchange_calendars) before the shared scientific engine cell') from exc
    cal=xcals.get_calendar('XNYS',start='2014-01-01',end='2027-12-31')
    result=pd.DatetimeIndex(cal.sessions)
    if result.tz is not None:result=result.tz_localize(None)
    result=result.normalize()
    for d in ('2025-01-09','2025-02-17','2021-07-05'):
        if pd.Timestamp(d) in result:raise AssertionError('XNYS calendar missing known exchange closure '+d)
    if pd.Timestamp('2025-11-28') not in result:raise AssertionError('XNYS missing 2025-11-28 half-session')
    return result, getattr(xcals,'__version__','unknown')

def _official_h3_exit_dates(enter,sessions):
    enter=pd.to_datetime(enter,errors='coerce').dt.normalize()
    index=sessions.get_indexer(pd.DatetimeIndex(enter))
    good=(index>=0)&(index+2<len(sessions))
    outs=np.full(len(enter),np.datetime64('NaT'),'datetime64[ns]')
    outs[good]=sessions.take(index[good]+2).to_numpy(dtype='datetime64[ns]')
    return pd.to_datetime(outs),good

def _official_h3_load_eodhd():
    file=Path(os.getenv('RA_H3_EODHD_FILE',DEFAULT_EODHD_DAILY))
    if not file.is_file():raise FileNotFoundError('Official H3 requires EODHD daily.parquet Kaggle Add Input: '+str(file))
    x=pd.read_parquet(file,columns=['Date','ticker','Open','Close','Adjusted_close'])
    x=x.rename(columns={'Date':'market_date','Open':'raw_open','Close':'raw_close','Adjusted_close':'adjusted_close'})
    x['market_date']=pd.to_datetime(x.market_date).dt.normalize()
    x['ticker']=x.ticker.astype(str).str.strip().str.upper()
    unique(x,['market_date','ticker'],'EODHD DAILY source')
    for col in ('raw_open','raw_close','adjusted_close'):
        x[col]=pd.to_numeric(x[col],errors='coerce')
    x['adjusted_open']=x.raw_open*(x.adjusted_close/x.raw_close)
    invalid=~(np.isfinite(x.raw_open)&(x.raw_open>0)&np.isfinite(x.raw_close)&(x.raw_close>0)&
             np.isfinite(x.adjusted_close)&(x.adjusted_close>0)&np.isfinite(x.adjusted_open)&(x.adjusted_open>0))
    if invalid.any():raise AssertionError('EODHD has invalid price/factor rows ('+str(int(invalid.sum()))+'); no silent price repairs')
    return x[['market_date','ticker','adjusted_open','adjusted_close']],file

def _official_h3_panel_labels(panel,daily,sessions):
    """Correct all H3 supervised labels and maturity dates with the SAME clock/price contract as economic PnL."""
    x=panel[['dt','ticker','future_entry_date_3d','future_entry_adj_open_3d',
             'future_ret_3d','future_exit_date_3d','future_exit_adj_close_3d']].copy()
    x['dt']=norm(x.dt);x['ticker']=x.ticker.astype(str).str.strip().str.upper()
    x['future_entry_date_3d']=pd.to_datetime(x.future_entry_date_3d,errors='coerce').dt.normalize()
    unique(x,['dt','ticker'],'H3 label origin panel')
    exit_dates,good=_official_h3_exit_dates(x.future_entry_date_3d,sessions)
    x['corrected_exit_date']=exit_dates
    x=x.merge(daily.rename(columns={'market_date':'future_entry_date_3d','adjusted_open':'raw_eodhd_entry'})
              [['future_entry_date_3d','ticker','raw_eodhd_entry']],on=['future_entry_date_3d','ticker'],how='left',validate='many_to_one')
    x=x.merge(daily.rename(columns={'market_date':'corrected_exit_date','adjusted_close':'corrected_exit_price'})
              [['corrected_exit_date','ticker','corrected_exit_price']],on=['corrected_exit_date','ticker'],how='left',validate='many_to_one')
    legacy=pd.to_numeric(x.future_entry_adj_open_3d,errors='coerce')
    new=pd.to_numeric(x.raw_eodhd_entry,errors='coerce')
    both=np.isfinite(legacy)&(legacy>0)&np.isfinite(new)&(new>0)
    if both.any():
        max_error=float(np.max(np.abs(legacy[both]-new[both])/legacy[both]))
        if max_error>1e-10:raise AssertionError(f'Legacy entry prices differ from EODHD adjusted Open; maximum relative error={max_error}')
    x['corrected_entry_price']=x.raw_eodhd_entry
    valid=(x.corrected_entry_price.gt(0)&np.isfinite(x.corrected_entry_price)&
           x.corrected_exit_price.gt(0)&np.isfinite(x.corrected_exit_price))
    x['corrected_h3_return']=np.where(valid,x.corrected_exit_price/x.corrected_entry_price-1,np.nan)
    return x,valid

@dataclass
class Context:
    dt:pd.Timestamp
    fid:int
    tickers:list
    candidate:pd.DataFrame
    full_day:pd.DataFrame
    C:np.ndarray
    vix_pct:float
    scale:float
    prm:dict
    phase:int
    ref_weights:pd.Series
    ret1:pd.Series
    ret3:pd.Series
    def canonical(self):return base_alpha(self.candidate.deep_score.to_numpy(float),self.scale)

class ResearchEngine:
    def __init__(self, inputs, strict=True, covariance='ledoit_wolf'):
        self.a=inputs;self.strict=strict;self.covariance=covariance
        self.solver=PortfolioSolver(smoke_only=bool(int(os.getenv('RA_SMOKE_SOLVER','0'))))
        self.contexts={};self.cov_cache={}
        self.calendar=self.a.calendar.sort_values('dt').copy()
        self.day_oos={pd.Timestamp(dt):g.set_index('ticker',drop=False) for dt,g in self.a.oos.groupby('dt',sort=True)}
        self.aux=self.a.deep_oos[['dt','ticker','fold_id','deep_score_raw','sigma_A_rank','sigma_E_rank','sigma_T_rank']].copy()
        self.aux=self.aux.rename(columns={'deep_score_raw':'raw_head_mean'})
        self.day_aux={pd.Timestamp(dt):g.set_index('ticker',drop=False) for dt,g in self.aux.groupby('dt',sort=True)}
        self.ret1=self.a.panel.set_index(['dt','ticker'])['future_ret']
        self.ret3=self.a.panel.set_index(['dt','ticker'])['future_ret_3d']
        self.clock=self.a.panel.set_index(['dt','ticker'])[['future_entry_date_3d','future_exit_date_3d']]
        self.frozen=self.a.frozen
        source=self.a.paths.get('strict_h3')
        if source is None or not Path(source).is_file():
            raise FileNotFoundError('The original tables/08_h3_strict_common_returns.parquet is required. '
                  'Attach original Notebook04 Kaggle Saved Version; do not substitute new H3 labels.')
        original=pd.read_parquet(source)
        require(original,['method','signal_date','phase','gross_return','entry_date','exit_date'],str(source))
        original=original[original.method.eq('deep__lcb_vixlambda_robust')].copy()
        if 'H' in original.columns:original=original[original.H.eq(3)]
        if original.empty:raise AssertionError('No original Ours H3 rows in archival strict-common ledger')
        original['dt']=norm(original.signal_date)
        original['entry_date']=norm(original.entry_date)
        original['exit_date']=norm(original.exit_date)
        original['phase']=original.phase.astype(int)
        unique(original,['dt'],'original strict-common H3 source')
        self.archived_h3=original.sort_values('dt').reset_index(drop=True)
        self.h3_clock,self.h3_assets,self.h3_excluded=legacy_original_h3_execution(
            self.a.panel,self.calendar.dt)
        self.h3_by_date={pd.Timestamp(dt):g for dt,g in self.h3_assets.groupby('dt',sort=False)}
        self.h3_archive_dates=set(self.archived_h3.dt)
        if len(self.h3_archive_dates) != len(self.archived_h3):
            raise AssertionError('Archived H3 reference has duplicate dates')
        self.h3_protocol='archival_tournament_legacy'
        self.ref_methods=set(self.frozen.method.unique())
        assert 'deep__lcb_vixlambda_robust' in self.ref_methods
        self.ref_day={pd.Timestamp(dt):g.set_index('ticker')['weight'] for dt,g in
               self.frozen[self.frozen.method.eq('deep__lcb_vixlambda_robust')].groupby('dt')}
        self.vix_day={pd.Timestamp(r.dt):float(r.vix_pct) for r in self.calendar.itertuples()}
        self.val=self.a.val.copy()
        self.val['deep_score']=self.val.groupby(['fold_id','dt'])['score_rank'].rank(pct=True,method='average')
        self.validated_folds={}
        for fid,g in self.val.groupby('fold_id'):
            ca=g[g.phase.eq('calib')];se=g[g.phase.eq('select')];test=self.a.oos[self.a.oos.fold_id.eq(fid)]
            if not(len(ca)>100 and len(se)>100 and ca.dt.max()<se.dt.min()<test.dt.min()):
                raise AssertionError('Chronology failure fold '+str(fid))
            self.validated_folds[int(fid)]=(ca.copy(),se.copy())
        # Separate published manuscript metric from the tournament reference.
        self.paper_reference_sharpe=PAPER_SHARPE
        self.tournament_archive_sharpe=phase_sharpe(pd.DataFrame({
            'net':self.archived_h3.gross_return.to_numpy(float)-DEFAULT_COST_BP/10000.,
            'phase':self.archived_h3.phase.to_numpy(int)}))
        self.ref_metrics={}
    def cov(self,dt,tickers,kind=None,horizon='H1'):
        kind=kind or self.covariance
        key=(pd.Timestamp(dt),tuple(tickers),kind,horizon)
        if key in self.cov_cache:return self.cov_cache[key]
        if horizon=='H1':h=self.a.hist
        elif horizon=='H3':
            # Explicit maturity filter: future_ret_3d for signal d may be used only once exit has occurred
            sub=self.a.panel[self.a.panel.future_exit_date_3d<pd.Timestamp(dt)]
            h=sub.pivot_table(index='dt',columns='ticker',values='future_ret_3d',aggfunc='last').sort_index()
            h=h.reindex(columns=self.a.hist.columns)
        else:raise KeyError(horizon)
        obj=covariance_for_date(h,dt,tickers,kind)
        self.cov_cache[key]=obj
        return obj
    def context(self,dt,selection_names=None,covariance=None,horizon='H1'):
        dt=pd.Timestamp(dt)
        if selection_names is None and covariance in (None,'ledoit_wolf') and horizon=='H1' and dt in self.contexts:return self.contexts[dt]
        r=self.calendar[self.calendar.dt.eq(dt)]
        if len(r)!=1:raise KeyError(dt)
        fid=int(r.fold_id.iloc[0]);all_day=self.day_oos[dt]
        names=self.a.pools[(fid,dt)] if selection_names is None else selection_names
        if len(set(names))!=len(names):raise AssertionError('Repeated ticker in candidate pool')
        if len(names)<10:raise AssertionError('Candidate pool size infeasible')
        missing=set(names)-set(all_day.index)
        if missing:raise AssertionError('Missing candidate signals '+str(missing))
        C,good=self.cov(dt,names,covariance,horizon)
        if C is None:raise RuntimeError('Covariance unavailable '+str(dt))
        if len(good)<10:raise AssertionError('No feasible covariance-complete candidate pool')
        g=all_day.loc[good].copy()
        aux=self.day_aux[dt].loc[good]
        for col in ['raw_head_mean','sigma_A_rank','sigma_E_rank','sigma_T_rank']:
            g[col]=aux[col].to_numpy()
        if g.raw_head_mean.isna().any():raise AssertionError('Missing raw Rank Head in deep_oos')
        p=self.a.params[fid]
        w=self.ref_day[dt]
        ri=self.ret1.reindex(pd.MultiIndex.from_product([[dt],good],names=['dt','ticker']))
        r3=self.ret3.reindex(pd.MultiIndex.from_product([[dt],good],names=['dt','ticker']))
        ri.index=good;r3.index=good
        ctx=Context(dt,fid,good,g,all_day,C,self.vix_day[dt],float(p['alpha_scale']),p,int(r.phase.iloc[0]),w,ri,r3)
        if selection_names is None and (covariance in (None,'ledoit_wolf')) and horizon=='H1':self.contexts[dt]=ctx
        return ctx
    def reference_gate(self,n_sample=12,atol=1e-5):
        """HARD STOP: Tournament Notebook 04 weights and H3 archive must reproduce.
        L1 precision check can differ at ~1e-8 from solver implementations.
        """
        from numpy.random import default_rng
        if self.strict and len(self.calendar)!=N_EXPECT:raise AssertionError('Unexpected frozen calendar')
        dts=list(self.calendar.dt)
        if n_sample<1:n_sample=len(dts)
        gate_dates=[pd.Timestamp(t) for t in self.calendar.loc[self.calendar.gate.gt(0),'dt']]
        if not gate_dates:raise AssertionError('No VIX-gated dates for diagnostic MVO re-solve')
        idx=np.linspace(0,len(gate_dates)-1,min(n_sample,len(gate_dates)),dtype=int)
        probe=[gate_dates[i] for i in idx]
        err=[]
        for dt in probe:
            c=self.context(dt)
            u=c.candidate.deep_u_pct.to_numpy(float)
            p=c.prm;M=interval_gate(c.vix_pct,.8);d=penalty(u,.75)
            lam=10*(1+float(p['vix_gamma'])*M)
            alpha=c.canonical()-float(p['lcb_kappa'])*c.scale*M*d
            out=self.solver.solve(alpha,c.C,lam,cap=.1,tail=d,robust=float(p['robust_kappa']),scale=c.scale,M=M)
            real=c.ref_weights.reindex(c.tickers).fillna(0.).to_numpy(float)
            err.append({'dt':dt,'max_weight_error':np.max(np.abs(out-real)),'active_share_error':np.abs(out-real).sum()/2})
        errors=pd.DataFrame(err)
        mx=float(errors.max_weight_error.max())
        failures=errors.loc[errors.max_weight_error>atol].copy()
        # Re-solving an optimization problem and replaying authentic archived
        # weights are distinct scientific checks. Re-solve errors MUST remain
        # visible, but they do not invalidate a separately reconciled archived
        # trading ledger. This is not a waiver of price/clock/return checks.
        mode=os.getenv('RA_FIDELITY_MODE','archival').strip().lower()
        if mode not in ('archival','recomputed'):
            raise ValueError('RA_FIDELITY_MODE must be archival or recomputed')
        if self.solver.smoke:
            raise RuntimeError('SMOKE optimizer cannot establish reference fidelity; STOP')
        errors['recomputed_weight_fidelity_pass']=errors.max_weight_error<=atol
        errors['archival_exception']=(mode=='archival') & (~errors.recomputed_weight_fidelity_pass)
        errors['reference_weight_source']='original_archived_weights'
        audit_dir=output_dir('00_FROZEN_INPUT_AUDIT')
        save(errors,audit_dir,'00A_MVO_RESOLVE_FIDELITY_DIAGNOSTIC.csv')
        self.fidelity_provenance={
            'mode':mode,'sampled_optimizer_dates':int(len(errors)),
            'sampled_mismatched_dates':int(len(failures)),
            'recomputed_max_weight_error':mx,
            'recomputed_pass':len(failures)==0,
            'archival_exception_accepted':bool(mode=='archival' and len(failures)),
            'optimizer_reproduction_complete':bool(len(failures)==0 and len(errors)==len(self.calendar)),
            'optimizer_reproduction_not_proven':bool(len(failures) or len(errors)!=len(self.calendar)),
            'exception_dates':[str(pd.Timestamp(x).date()) for x in failures.dt],
            'reference_weight_source':'original_archived_weights',
            'optimizer_check_status':'DIAGNOSTIC_ONLY' if mode=='archival' else 'HARD_STOP_ON_MISMATCH'}
        if mode=='recomputed' and len(failures):
            raise RuntimeError('RECOMPUTED MVO FIDELITY FAIL: max error %.9g; mismatched=%s. '
                'Archived weights unchanged. STOP.'%(mx,failures[['dt','max_weight_error']].to_dict('records')))
        if mode=='archival' and len(failures):
            warnings.warn('ARCHIVAL REPLAY / UNRESOLVED MVO RE-SOLVE DISCREPANCIES: %d of %d sampled dates '
                '(max weight error %.9g; dates %s). Independently validate full archived '
                'price/date/H3 return ledger before using these results; new MVO arms are EXPLORATORY.'%
                (len(failures),len(errors),mx,self.fidelity_provenance['exception_dates']),RuntimeWarning)
        ref=self.reference_returns()
        src=self.archived_h3
        observed=phase_sharpe(ref)
        # Reference return is computed INDEPENDENTLY from original first-session
        # entry/exit prices and original archive weights, never overwritten.
        chk=ref.merge(src[['dt','phase','gross_return','entry_date','exit_date']],
               on='dt',how='outer',suffixes=('_rebuilt','_original'),
               indicator=True,validate='one_to_one')
        chk['gross_abs_error']=(chk.gross-chk.gross_return).abs()
        chk['phase_match']=chk.phase_rebuilt.eq(chk.phase_original)
        chk['entry_match']=chk.entry_date_rebuilt.eq(chk.entry_date_original)
        chk['exit_match']=chk.exit_date_rebuilt.eq(chk.exit_date_original)
        audit_dir=output_dir('00_FROZEN_INPUT_AUDIT')
        save(chk,audit_dir,'00B_ORIGINAL_H3_PERIOD_RECONCILIATION.csv')
        if not chk['_merge'].eq('both').all():
            details=chk.loc[~chk['_merge'].eq('both'),['dt','_merge']].head(12).to_dict('records')
            raise RuntimeError('Original H3 date coverage mismatch; see 00B_ORIGINAL_H3_PERIOD_RECONCILIATION.csv: '+str(details))
        bad_clock=~(chk.phase_match & chk.entry_match & chk.exit_match)
        if bad_clock.any():
            raise RuntimeError('Original H3 execution date/phase mismatch on '+str(
                chk.loc[bad_clock,'dt'].dt.date.astype(str).head(10).tolist())+
                '; inspect 00B_ORIGINAL_H3_PERIOD_RECONCILIATION.csv')
        mx_ret=float(chk.gross_abs_error.max())
        if not np.isfinite(mx_ret) or mx_ret>1e-6:
            worst=chk.nlargest(5,'gross_abs_error')[['dt','gross','gross_return','gross_abs_error']]
            raise RuntimeError('Original H3 price/return reconstruction disagreement, max %.9g. Worst dates: %s. '
                'See 00B_ORIGINAL_H3_PERIOD_RECONCILIATION.csv; do NOT report new economic results'%
                (mx_ret,worst.to_dict('records')))
        # The archived returns are from Tournament Notebook 04, which uses
        # YEAR-RESET sleeves and 98% coverage. The PAPER Sharpe is from separate
        # Notebook 09: GLOBAL sleeves and 95% price coverage. Never assert that
        # these two *different samples / methods* have the same Sharpe.
        archived_net=src.gross_return.to_numpy(float)-DEFAULT_COST_BP/10000.
        archival_sr=phase_sharpe(pd.DataFrame({'net':archived_net,
                  'phase':src.phase.to_numpy(int)}))
        if not np.isfinite(archival_sr):
            raise RuntimeError('Tournament H3 archive Sharpe is nonfinite')
        if self.strict and abs(observed-archival_sr)>1e-8:
            raise RuntimeError('Tournament H3 rebuilt Sharpe %.12f differs from its OWN '
                'archived Sharpe %.12f after exact trade reconstruction; STOP' %
                (observed,archival_sr))
        # Optional SECOND independent check: Notebook 04's own saved headline.
        headline_path=Path(self.a.paths['strict_h3']).parent/'10_h3_headline_metrics.csv'
        if headline_path.is_file():
            hd=pd.read_csv(headline_path)
            if {'method','sharpe'}.issubset(hd.columns):
                h=hd[hd.method.eq('deep__lcb_vixlambda_robust')]
                if len(h)!=1:raise RuntimeError('Ambiguous Tournament headline method in '+str(headline_path))
                h_sr=float(h.sharpe.iloc[0])
                if abs(h_sr-archival_sr)>1e-8:
                    raise RuntimeError('Tournament headline CSV %.12f differs from archived '
                                       'H3 ledger %.12f; inspect saved notebook version' %
                                       (h_sr,archival_sr))
        if abs(archival_sr-FROZEN_SHARPE)>1e-6:
            raise RuntimeError('TOURNAMENT BASELINE MISMATCH: saved ledger Sharpe %.12f != independently verified Notebook00 %.12f; STOP' %
                               (archival_sr,FROZEN_SHARPE))
        self.reference_sharpe=float(archival_sr)
        self.fidelity_provenance.update({
            'reference_protocol':REFERENCE_PROTOCOL,
            'tournament_reproduced_sharpe':archival_sr,
            'published_paper_sharpe_context_only':PAPER_SHARPE,
            'paper_metric_directly_comparable':False,
            'reason':'Tournament Notebook 04 per-year sleeves and 98% coverage vs paper Notebook 09 global sleeves and 95% coverage',
            'tournament_h3_periods':len(src),
            'note':'Never compute paper-relative delta from these mismatched protocols'})
        self.fidelity_provenance.update({'archived_h3_sharpe':archival_sr,
            'rebuilt_h3_sharpe':observed,'rebuilt_h3_max_gross_error':mx_ret,
            'archived_executed_periods':len(src),'oos_signal_dates':len(self.calendar)})
        return errors,ref,observed
    def activate_official_h3(self, out=None, replace_training_labels=True):
        """After archived reference_gate ONLY: switch all economic H3 returns and H3 label maturities.

        Keeps archival results intact. No price guesses, no reoptimization. This is a NEW
        protocol, not a claim to reproduce manuscript 0.988 or Tournament 1.047533.
        """
        if getattr(self,'h3_protocol','archival')==OFFICIAL_H3_PROTOCOL:
            return self.official_h3_audit
        if not hasattr(self,'fidelity_provenance'):
            raise AssertionError('Run archived reference_gate before activating Official H3; keep the archive immutable')
        daily,file=_official_h3_load_eodhd()
        sessions,cal_version=_official_h3_sessions()
        old_clock=self.h3_clock.copy()
        old_assets=self.h3_assets.copy()
        archive_dates=pd.DatetimeIndex(sorted(self.h3_archive_dates)).normalize()
        # FULL OOS economic execution: 1,584 original signals minus 18
        # cross-year exits. This is independent of the archived 1,303-day
        # strict-common method-intersection filter.
        full=self.calendar[['dt','phase']].copy().sort_values('dt')
        full['dt']=norm(full.dt)
        session_ix=sessions.get_indexer(pd.DatetimeIndex(full.dt))
        if (session_ix<0).any() or (session_ix+3>=len(sessions)).any():
            raise AssertionError('Full OOS signals not covered by NYSE sessions')
        full['entry_date']=sessions.take(session_ix+1).values
        full['exit_date']=sessions.take(session_ix+3).values
        year_ok=full.exit_date.dt.year.eq(full.dt.dt.year)
        excluded_cross_year=full.loc[~year_ok].copy()
        official=full.loc[year_ok].copy()
        if len(full)!=1584 or len(official)!=1566 or len(excluded_cross_year)!=18:
            raise AssertionError('Unexpected Official H3 full-OOS calendar; inspect input dates')
        official=official.merge(old_clock[['dt','exit_date']].rename(columns={'exit_date':'legacy_exit_date'}),
                                on='dt',how='left',validate='one_to_one')
        official['exit_clock_changed']=official.legacy_exit_date.notna() & official.exit_date.ne(official.legacy_exit_date)
        if not official.dt.is_unique:raise AssertionError('Duplicate signal dates in Official H3')
        # Non-overlap within each year/phase sleeve: a new entry may not precede
        # the preceding close on that same funded sleeve.
        for (_, _),g in official.groupby([official.dt.dt.year,'phase']):
            g=g.sort_values('dt')
            if len(g)>1 and (g.exit_date.iloc[:-1].to_numpy()>=g.entry_date.iloc[1:].to_numpy()).any():
                raise AssertionError('Official H3 causes overlapping funded sleeve periods')
        # The 1,566-day economic universe and the original 1,303-day archival
        # price universe need not contain exactly the same ticker rows.
        # Include their genuine union on eligible dates. This does NOT fabricate
        # prices/weights or relax the archived price-contract checks below.
        active_dates=pd.DatetimeIndex(official.dt)
        live_keys=self.a.oos.loc[self.a.oos.dt.isin(active_dates),['dt','ticker']].copy()
        archival_keys=old_assets.loc[old_assets.dt.isin(active_dates),['dt','ticker']].copy()
        for keys in (live_keys,archival_keys):
            keys['dt']=norm(keys.dt)
            keys['ticker']=keys.ticker.astype(str).str.strip().str.upper()
        unique(live_keys,['dt','ticker'],'full-OOS signal keys')
        unique(archival_keys,['dt','ticker'],'archival comparison keys')
        only_archived=archival_keys.merge(live_keys,on=['dt','ticker'],how='left',indicator=True)
        n_archived_only=int(only_archived['_merge'].eq('left_only').sum())
        tickers=pd.concat([live_keys,archival_keys],ignore_index=True).drop_duplicates(['dt','ticker'])
        unique(tickers,['dt','ticker'],'full-OOS plus archival H3 asset universe')
        print('[H3] Full-OOS signal rows:',len(live_keys),
              '| additional archival validation rows:',n_archived_only,flush=True)
        grid=tickers.merge(official[['dt','phase','entry_date','exit_date']],on='dt',how='left',validate='many_to_one')
        grid=grid.merge(daily.rename(columns={'market_date':'entry_date','adjusted_open':'future_entry_adj_open'})
                 [['entry_date','ticker','future_entry_adj_open']],on=['entry_date','ticker'],how='left',validate='many_to_one')
        grid=grid.merge(daily.rename(columns={'market_date':'exit_date','adjusted_close':'exit_price'})
                 [['exit_date','ticker','exit_price']],on=['exit_date','ticker'],how='left',validate='many_to_one')
        if grid.entry_date.isna().any() or grid.exit_date.isna().any():raise AssertionError('Official H3 grid missing execution clock')
        grid['price_valid']=(grid.future_entry_adj_open.gt(0)&np.isfinite(grid.future_entry_adj_open)&
                              grid.exit_price.gt(0)&np.isfinite(grid.exit_price))
        grid['asset_return']=np.where(grid.price_valid,grid.exit_price/grid.future_entry_adj_open-1,np.nan)
        unique(grid,['dt','ticker'],'Official H3 asset price grid')
        # Same-universe fidelity verification: old_assets is the LEGACY PRICE GRID,
        # NOT the 1,303-day strict-common return ledger. Comparing 1,303-day
        # verify rows with the 1,566-day archival_keys caused a false AssertionError
        # saying "missing 0 archival comparison keys". Both sides now use the
        # SAME official-eligible calendar (1,566 dates), without weakening checks.
        audit_scope=old_assets.loc[old_assets.dt.isin(active_dates),
            ['dt','ticker','future_entry_adj_open','exit_date','exit_price','price_valid']].copy()
        unique(audit_scope,['dt','ticker'],'eligible legacy price audit')
        old_keys=audit_scope[['dt','ticker']].copy()
        verify=audit_scope.merge(
            grid[['dt','ticker','future_entry_adj_open','exit_date','exit_price']],
            on=['dt','ticker'],how='left',validate='one_to_one',indicator=True,
            suffixes=('_archive','_official'))
        missing_keys=verify.loc[verify['_merge'].ne('both'),['dt','ticker']]
        if not missing_keys.empty:
            raise AssertionError(f'Official H3 missing {len(missing_keys)} archival comparison keys; '
                                 f'examples={missing_keys.head(8).to_dict(orient="records")}')
        verify=verify.drop(columns=['_merge'])
        if len(verify)!=len(old_keys):
            raise AssertionError('Official H3 archival verification row count changed unexpectedly')
        print('[H3] Legacy price rows checked on official-eligible dates:',len(verify),
              '| legacy price dates outside official calendar:',
              int(old_assets.loc[~old_assets.dt.isin(active_dates),'dt'].nunique()),
              '| strict-common return dates (separate):',len(archive_dates),flush=True)
        old_entry=pd.to_numeric(verify.future_entry_adj_open_archive,errors='coerce')
        new_entry=pd.to_numeric(verify.future_entry_adj_open_official,errors='coerce')
        matched=old_entry.gt(0)&new_entry.gt(0)&np.isfinite(old_entry)&np.isfinite(new_entry)
        if not matched.all():raise AssertionError('EODHD missing at least one archived H3 ENTRY price')
        max_entry=float(np.max(np.abs(old_entry-new_entry)/old_entry))
        if max_entry>1e-10:raise AssertionError(f'EODHD price-adjustment contract inconsistent: {max_entry}')
        same=verify.exit_date_archive.eq(verify.exit_date_official)&verify.price_valid.fillna(False)&verify.exit_price_official.gt(0)
        if same.any():
            close_err=(verify.loc[same,'exit_price_archive']-verify.loc[same,'exit_price_official']).abs()
            if float(close_err.max())>1e-6:raise AssertionError('Same-date archived adjusted CLOSE differs from EODHD source')
        label,valid=_official_h3_panel_labels(self.a.panel,daily,sessions)
        if len(label)!=len(self.a.panel):raise AssertionError('Panel target row mismatch')
        # Label input may be one large panel; align through explicit unique keys.
        target=label[['dt','ticker','corrected_exit_date','corrected_entry_price',
                      'corrected_exit_price','corrected_h3_return']]
        if replace_training_labels:
            p=self.a.panel
            p['dt']=norm(p.dt)
            p['ticker']=p.ticker.astype(str).str.strip().str.upper()
            unique(p,['dt','ticker'],'unmodified target panel')
            aligned=p[['dt','ticker']].merge(target,on=['dt','ticker'],how='left',validate='one_to_one')
            for col in ('future_ret_3d','future_exit_date_3d','future_exit_adj_close_3d'):
                p['archive_'+col]=p[col]
            p['future_ret_3d']=aligned.corrected_h3_return.to_numpy()
            p['future_exit_date_3d']=aligned.corrected_exit_date.to_numpy()
            p['future_exit_adj_close_3d']=aligned.corrected_exit_price.to_numpy()
            p['future_entry_adj_open_3d']=aligned.corrected_entry_price.to_numpy()
            self.ret3=p.set_index(['dt','ticker'])['future_ret_3d']
            self.clock=p.set_index(['dt','ticker'])[['future_entry_date_3d','future_exit_date_3d']]
        self.legacy_h3_clock=old_clock
        self.legacy_h3_assets=old_assets
        self.h3_archive_dates=set(pd.DatetimeIndex(official.dt))  # active execution set; archived reference retained separately
        self.h3_clock=official[['dt','phase','entry_date','exit_date']].copy()
        self.h3_assets=grid[['dt','ticker','future_entry_adj_open','entry_date','exit_date',
                             'exit_price','price_valid','asset_return']].copy()
        self.h3_by_date={pd.Timestamp(d):g for d,g in self.h3_assets.groupby('dt',sort=False)}
        self.h3_protocol=OFFICIAL_H3_PROTOCOL
        audit={'protocol':OFFICIAL_H3_PROTOCOL,'source':str(file),'calendar_version':cal_version,
               'archived_signal_dates':len(archive_dates),'official_economic_signal_dates':len(official),
               'excluded_cross_year_signal_dates':len(excluded_cross_year),'entry_prices_checked':int(len(verify)),'additional_archival_validation_rows':n_archived_only,
               'max_relative_entry_error':max_entry,
               'official_vs_archival_exit_date_mismatches':int(official.exit_clock_changed.sum()),
               'missing_economic_grid_rows':int((~grid.price_valid).sum()),
               'training_labels_corrected':bool(replace_training_labels),
               'target_rows':int(len(label)),
               'target_exit_clock_changes':int(label.corrected_exit_date.ne(label.future_exit_date_3d).sum()),
               'target_missing_adjusted_prices':int((~valid).sum()),
               'archival_sharpe_is_separate':float(self.tournament_archive_sharpe),
               'paper_sharpe_is_separate':float(self.paper_reference_sharpe),
               'previously_viewed_OOS':'EXPLORATORY; no fresh confirmatory holdout'}
        self.official_h3_audit=audit
        if out is not None:
            out=Path(out);out.mkdir(parents=True,exist_ok=True)
            save(official,out,'H3_OFFICIAL_CLOCK_AUDIT.csv')
            save(grid,out,'H3_OFFICIAL_PRICE_GRID.parquet')
            atomic_json(audit,out/'H3_OFFICIAL_PROTOCOL.json')
            # Write changed training labels for independent checking, not full 385MB panel.
            labeldiff=label.loc[label.corrected_exit_date.ne(label.future_exit_date_3d),
                ['dt','ticker','future_exit_date_3d','corrected_exit_date','future_ret_3d','corrected_h3_return']]
            save(labeldiff,out,'H3_CHANGED_LABEL_DATES.csv')
        print('[H3] Official XNYS/EODHD active; executed signal dates=',len(official),
               ' strict-common archival dates=',len(archive_dates),
               ' excluded cross-year=',len(excluded_cross_year),
              ' changed archive exits=',int(official.exit_clock_changed.sum()),
              ' missing price rows=',int((~grid.price_valid).sum()),
              ' corrected label clock rows=',audit['target_exit_clock_changes'],flush=True)
        return audit

    def reference_returns(self):
        weights=self.frozen[self.frozen.method.eq('deep__lcb_vixlambda_robust')][['dt','ticker','weight']].copy()
        return self.evaluate_weights(weights,'FROZEN_OURS')
    def evaluate_weights(self,weights,strategy,cost_bp=DEFAULT_COST_BP,strict=True):
        """Matched H3 mechanics on the active execution protocol (archival or official EODHD).

        Original fully-invested H3 returns: signal date -> next adjusted open,
        third trading session adjusted close, same-year phase sleeves;
        missing prices require >=98% weight coverage. Net = gross - roundtrip
        bp, not turnover-derived cost. All novel weights use identical asset prices.
        """
        w=weights[['dt','ticker','weight']].copy()
        w['dt']=norm(w.dt);w['ticker']=w.ticker.astype(str)
        unique(w,['dt','ticker'],strategy+' weights')
        budget=w.groupby('dt').weight.sum()
        if len(budget)!=len(self.calendar) or (budget-1).abs().max()>5e-5:
            raise RuntimeError(f'Unmatched weight dates/budget {strategy}: {len(budget)}')
        h1=self.a.panel[['dt','ticker','future_ret']]
        q=w.merge(h1,on=['dt','ticker'],how='left',validate='many_to_one')
        grouped={pd.Timestamp(dt):g for dt,g in q.groupby('dt',sort=False)}
        rows=[]
        clock=self.h3_clock.set_index('dt')
        fid_lookup=self.calendar.set_index('dt')['fold_id'].to_dict()
        for dt in sorted(self.h3_archive_dates):
            g=grouped.get(dt,pd.DataFrame())
            if g.empty:raise RuntimeError(f'{strategy}: missing archived signal date {dt}')
            positive=g[g.weight>1e-12].copy()
            if positive.empty:raise RuntimeError(f'{strategy}: empty invested portfolio {dt}')
            px=self.h3_by_date.get(dt)
            if px is None:raise RuntimeError(f'{strategy}: original execution prices unavailable {dt}')
            trade=positive.merge(px[['ticker','price_valid','asset_return']],on='ticker',
                                 how='left',validate='one_to_one')
            valid=trade.price_valid.fillna(False).astype(bool)
            total_abs=float(trade.weight.abs().sum())
            covered=float(trade.loc[valid,'weight'].abs().sum())
            coverage=covered/total_abs if total_abs>0 else 0.
            if coverage<.98:
                raise RuntimeError(f'{strategy}: H3 >=98% execution price coverage FAIL '
                     f'on {dt.date()}, coverage={coverage:.6f}')
            good=trade.loc[valid]
            # Original uses weight / sum(valid signed weights) for fully-invested methods.
            invested=float(good.weight.sum())
            if invested<=0:raise RuntimeError(f'{strategy}: invalid invested weights on {dt}')
            gross=float(np.dot(good.weight,good.asset_return)/invested)
            h1_ok=positive.future_ret.notna()
            h1_valid_weight=float(positive.loc[h1_ok,'weight'].sum())
            h1_value=(float(np.dot(positive.loc[h1_ok,'weight'],positive.loc[h1_ok,'future_ret'])/
                  h1_valid_weight) if h1_valid_weight>.95 else np.nan)
            clk=clock.loc[dt]
            fid=int(fid_lookup[dt])
            rows.append({'dt':dt,'fold_id':fid,'phase':int(clk.phase),'strategy':strategy,
                'entry_date':pd.Timestamp(clk.entry_date),'exit_date':pd.Timestamp(clk.exit_date),
                'gross':gross,'net':gross-cost_bp/10000.,'h1_gross':h1_value,
                'h1_net':h1_value-cost_bp/10000.,'coverage':coverage})
        result=pd.DataFrame(rows).sort_values('dt').reset_index(drop=True)
        if strict and set(result.dt)!=self.h3_archive_dates:
            raise AssertionError('New H3 returns do not share exact archival executed periods')
        return result
    def execution_coverage_diagnostics(self, weights, strategy, threshold=.98):
        """Evaluation-only audit of *future* price coverage, never a trade-time selector.

        This audit explicitly does not fill prices, rewrite weights, or grant a
        missing-data exception. It identifies all archival H3 periods where an
        independently selected portfolio cannot satisfy the original >=98% rule.
        """
        require(weights, ['dt','ticker','weight'], 'portfolio for execution audit')
        w=weights[['dt','ticker','weight']].copy()
        w['dt']=norm(w.dt);w['ticker']=w.ticker.astype(str)
        unique(w,['dt','ticker'],strategy+' execution audit')
        archive_dates=set(self.h3_archive_dates)
        if set(pd.to_datetime(w.dt))!=set(pd.to_datetime(self.calendar.dt)):
            raise AssertionError('Execution audit requires all OOS signal dates')
        summaries=[];missing=[]
        for dt in sorted(archive_dates):
            day=w.loc[w.dt.eq(dt)&w.weight.gt(1e-12)].copy()
            if day.empty:raise AssertionError('No invested positions: '+str(dt))
            px=self.h3_by_date.get(dt)
            if px is None:raise AssertionError('No H3 grid: '+str(dt))
            cols=['ticker','price_valid','asset_return','future_entry_adj_open','exit_price']
            trade=day.merge(px[cols],on='ticker',how='left',validate='one_to_one')
            valid=trade.price_valid.fillna(False).astype(bool)
            total_abs=float(trade.weight.abs().sum())
            covered=float(trade.loc[valid,'weight'].abs().sum())
            coverage=covered/total_abs if total_abs>0 else 0.
            failed=trade.loc[~valid].copy()
            for r in failed.itertuples():
                missing.append({'strategy':strategy,'dt':dt,'ticker':r.ticker,
                    'weight':float(r.weight),
                    'missing_grid_row':bool(pd.isna(r.price_valid)),
                    'entry_price':float(r.future_entry_adj_open) if pd.notna(r.future_entry_adj_open) else np.nan,
                    'exit_price':float(r.exit_price) if pd.notna(r.exit_price) else np.nan})
            summaries.append({'strategy':strategy,'dt':dt,'price_coverage':coverage,
                 'price_coverage_threshold':float(threshold),'eligible':bool(coverage>=threshold),
                 'n_positive':len(trade),'n_invalid':len(failed),
                 'invalid_weight':float(total_abs-covered),
                 'missing_tickers':','.join(failed.ticker.astype(str).tolist())})
        return pd.DataFrame(summaries),pd.DataFrame(missing,columns=[
            'strategy','dt','ticker','weight','missing_grid_row','entry_price','exit_price'])

    def selection(self,day,kind='score',u_col='deep_u_pct',strength=.25,n=20,horizon='H1'):
        """Select among date-eligible names; changing selection changes covariance."""
        dt=pd.Timestamp(day.dt.iloc[0]);all_day=self.day_oos[dt].copy()
        if u_col not in all_day.columns:
            if u_col in day.columns:all_day=all_day.join(day[[u_col]],how='left')
            else:raise KeyError('Missing pool-wide U for selection: '+u_col)
        original=all_day.deep_score.to_numpy(float)
        u=all_day[u_col].to_numpy(float)
        if not np.isfinite(u).all():raise RuntimeError('Unreliability missing on full pool')
        if kind=='score':v=original
        elif kind=='lcb':v=original-float(strength)*u
        elif kind=='optimistic':v=original+float(strength)*u
        elif kind=='uar':
            shifted=original-original.min()+1e-4
            v=shifted/(.10+u)
        elif kind=='lus':
            good=u<np.quantile(u,.75)
            v=np.where(good,original,-1e6)
        elif kind=='historic':v=original-float(strength)*u
        else:raise ValueError(kind)
        df=all_day.copy();df['_sel']=v
        order=df.sort_values('_sel',ascending=False,kind='mergesort')
        good=[]
        for ticker in order.ticker:
            if ticker not in self.a.hist.columns:continue
            if int(self.a.hist.loc[self.a.hist.index<dt,ticker].tail(126).notna().sum())<20:continue
            good.append(ticker)
            if len(good)>=n:break
        if len(good)<10:raise AssertionError('Selection infeasible')
        if kind=='lus' and (order.set_index('ticker').loc[good,'_sel']<-1e5).any():
            raise AssertionError('LUS lost enough candidate names; explicitly retune threshold on validation')
        return good
    def run(self,name,decider,out,shard=None,force=False,coverage_failure='raise'):
        """Crash-safe fold shard; failed/incomplete folds never silently accepted.

        coverage_failure='quarantine' is for exploratory *screening*, not a new
        execution rule. Ineligible strategies have weights and a diagnostic,
        but NO archival returns or performance metrics, so they cannot enter
        full-calendar comparisons or downstream publication tables.
        """
        if coverage_failure not in ('raise','quarantine'):
            raise ValueError('Unknown coverage_failure setting')
        out=Path(out);out.mkdir(exist_ok=True,parents=True)
        manifest=out/(name+'__CONFIG.json')
        if manifest.exists():
            prev=json.loads(manifest.read_text())
            if prev['name']!=name:raise AssertionError('Output directory strategy collision')
        else:atomic_json({'name':name,'protocol':getattr(self,'h3_protocol',REFERENCE_PROTOCOL),'baseline_sharpe_tournament_ARCHIVE_ONLY':FROZEN_SHARPE,
               'published_paper_sharpe_context_only':PAPER_SHARPE},manifest)
        folds=sorted(self.a.params)
        if shard is not None:folds=[int(x) for x in folds if x in shard]
        # Reuse archived MVO decisions, but ALWAYS reprice under new Official H3.
        reuse_dir=os.getenv('RA_H3_REUSE_WEIGHT_DIR','').strip()
        if reuse_dir and getattr(self,'h3_protocol','archival')==OFFICIAL_H3_PROTOCOL:
            previous=Path(reuse_dir)/(name+'_weights.parquet')
            if previous.is_file() and not (out/(name+'_weights.parquet')).exists():
                wold=pd.read_parquet(previous)
                require(wold,['dt','ticker','weight'],str(previous))
                wold['dt']=norm(wold.dt)
                unique(wold,['dt','ticker'],'reused H3 weights')
                if set(wold.dt)!=set(self.calendar.dt) or (wold.groupby('dt').weight.sum()-1).abs().max()>5e-5:
                    raise AssertionError('Saved weight cache differs from OOS calendar/budget: '+str(previous))
                foldmap=self.calendar.set_index('dt')['fold_id'].to_dict()
                for fid in folds:
                    file=out/f'{name}_weights_fold_{fid:02d}.parquet'
                    if not file.exists():
                        shard=wold.loc[wold.dt.map(foldmap).eq(fid)].copy()
                        if set(shard.dt)!=set(self.calendar.loc[self.calendar.fold_id.eq(fid),'dt']):
                            raise AssertionError('Incomplete reusable fold weight cache '+str(fid))
                        save(shard,out,file.name)
                print('[H3] Reused exact cached MVO weights for',name,'from',previous,flush=True)
        allpieces=[]
        for fid in folds:
            fname=out/f'{name}_weights_fold_{fid:02d}.parquet'
            if fname.exists() and not force:
                q=pd.read_parquet(fname)
                unique(q,['dt','ticker'],'cached '+name)
                expected=set(self.calendar.loc[self.calendar.fold_id.eq(fid),'dt'])
                if set(pd.to_datetime(q.dt))!=expected:raise AssertionError('Cached fold not complete '+str(fname))
                if (q.groupby('dt').weight.sum()-1).abs().max()>1e-4:raise AssertionError('Invalid saved weights')
                allpieces.append(q);continue
            rec=[]
            for r in self.calendar.loc[self.calendar.fold_id.eq(fid)].itertuples():
                ctx=self.context(r.dt)
                ws=decider(ctx)
                if isinstance(ws,pd.Series):w=ws
                else:w=pd.Series(np.asarray(ws,float),index=ctx.tickers)
                if abs(w.sum()-1)>1e-5 or w.min()<-2e-5:raise AssertionError('Invalid weights on '+str(r.dt))
                rec.extend({'dt':ctx.dt,'ticker':ticker,'weight':float(weight),'fold_id':fid,'strategy':name} for ticker,weight in w.items())
            if not rec:raise AssertionError('Empty fold '+str(fid))
            q=pd.DataFrame(rec);save(q,out,fname.name);allpieces.append(q)
            print('COMPLETED',name,'fold',fid,'/',max(folds))
        ww=pd.concat(allpieces,ignore_index=True)
        if len(folds)==FOLDS_EXPECT and ww.dt.nunique()==N_EXPECT:
            save(ww,out,name+'_weights.parquet')
            try:
                rr=self.evaluate_weights(ww,name)
            except RuntimeError as exc:
                marker='H3 >=98% execution price coverage FAIL'
                if coverage_failure!='quarantine' or marker not in str(exc):
                    raise
                # No strategy-specific date deletion, no hidden forward filling.
                # Saved weights are retained so Kaggle fold computations do NOT
                # need to be repeated to inspect the failing positions.
                summary,missing=self.execution_coverage_diagnostics(ww,name)
                invalid=summary.loc[~summary.eligible]
                if invalid.empty:raise AssertionError('Coverage failure without diagnostic') from exc
                save(summary,out,name+'_H3_COVERAGE_BY_DATE.csv')
                save(missing,out,name+'_H3_MISSING_PRICE_POSITIONS.csv')
                stale=[str(out/(name+f)) for f in ('_returns.csv','_metrics.csv')
                       if (out/(name+f)).exists()]
                if stale:
                    raise RuntimeError('Contradictory stale economic results exist; use a clean output directory: '+str(stale)) from exc
                atomic_json({'strategy':name,'status':'EXCLUDED_UNEXECUTABLE_FULL_ARCHIVE',
                   'rule':'H3 future entry/exit coverage must be >=98% on EVERY original executed date',
                   'missing_data_not_imputed':True,'strategy_dates_excluded_or_imputed':0,
                   'n_archived_executed_dates':len(self.h3_archive_dates),
                   'n_failed_dates':len(invalid),
                   'first_failed_dates':[str(x.date()) for x in invalid.dt.head(15)],
                   'min_price_coverage':float(summary.price_coverage.min()),
                   'weights_saved':name+'_weights.parquet',
                   'comparability':'NO archival H3 economic comparison or publication claim for this method'},
                   out/(name+'_H3_INELIGIBLE.json'))
                print('QUARANTINED',name,':',len(invalid),'archival H3 dates below 98% coverage;',
                      'first:',str(invalid.dt.iloc[0].date()),'coverage:',float(invalid.price_coverage.iloc[0]),
                      '; weights retained, no economic returns computed')
                return ww,None
            save(rr,out,name+'_returns.csv')
            save(pd.DataFrame([{'strategy':name,**metrics_return(rr.net,rr.phase)}]),out,name+'_metrics.csv')
            return ww,rr
        print('PARTIAL SHARD: no all-OOS metric',len(folds),'folds',ww.dt.nunique(),'dates')
        return ww,None
    def baseline_weights(self,ctx,which='vix'):
        prm=ctx.prm;M=interval_gate(ctx.vix_pct,.8)
        if which=='standard':M=0.
        lam=BASE_LAMBDA*(1+float(prm['vix_gamma'])*M)
        return pd.Series(self.solver.solve(ctx.canonical(),ctx.C,lam),index=ctx.tickers)

def compare_weights(a,b):
    z=a[['dt','ticker','weight']].merge(b[['dt','ticker','weight']],on=['dt','ticker'],how='outer',suffixes=('_a','_b')).fillna(0)
    return z.assign(dw=z.weight_a-z.weight_b).groupby('dt').agg(active_share=('dw',lambda x:float(np.abs(x).sum()/2)),
        max_abs_change=('dw',lambda x:float(np.abs(x).max()))).reset_index()

def decision_summary(engine,weights,returns,baseline_weights=None,cap=.10):
    m=metrics_return(returns.net,returns.phase)
    w=weights.copy();wm=w.groupby('dt').weight
    mx=wm.max();hhi=wm.apply(lambda a:float(np.square(a).sum()))
    m.update({'hhi_mean':hhi.mean(),'effective_n_mean':np.mean(1/hhi),'n_at_cap_mean':float(np.mean(w.groupby('dt').weight.apply(lambda x:(x>float(cap)-1e-5).sum()))),
            'n_positive_mean':float(np.mean(w.groupby('dt').weight.apply(lambda x:(x>1e-6).sum())))})
    if baseline_weights is not None:
        d=compare_weights(weights,baseline_weights);m['active_share_vs_base_mean']=d.active_share.mean();m['weight_changed_dates_1pct']=int((d.active_share>.01).sum())
    return m


def prepare_fold_return_mappers(engine,out=None,alpha_ridge=100.0):
    """Calibration *only*; no OOS target fitting. Each model maps rank signals
    to expected cross-sectional excess H1/H3 return, never an OOS fitted scale.
    An intercept shared by the entire date cannot change fully invested weights.
    """
    rows=[];models={};stats_rows=[]
    meta=engine.a.panel[['dt','ticker','future_ret','future_ret_3d','future_exit_date_3d']]
    trading_dates=sorted(pd.unique(engine.a.panel.dt))
    next_close={pd.Timestamp(trading_dates[i]):pd.Timestamp(trading_dates[i+1]) for i in range(len(trading_dates)-1)}
    for fid,(ca,select) in sorted(engine.validated_folds.items()):
        data=ca[['dt','ticker','score_rank','deep_score','deep_score_raw']].merge(meta,on=['dt','ticker'],how='left',suffixes=('','_panel'),validate='many_to_one')
        assert data.future_ret_3d.notna().any()
        for h,ycol in [('H1','future_ret'),('H3','future_ret_3d')]:
            dat=data.dropna(subset=[ycol,'score_rank','deep_score','deep_score_raw']).copy()
            if h=='H3':
                dat=dat[dat.future_exit_date_3d<pd.Timestamp(select.dt.min())]
            else:
                # H1 target for the last calibration signal may only mature
                # DURING the first validation/selection trading session.
                dat=dat[dat.dt.map(next_close)<pd.Timestamp(select.dt.min())]
            # center each past cross-section rather than exposing aggregate market drift
            dat['_ret']=dat[ycol]-dat.groupby('dt')[ycol].transform('mean')
            for feature in ['deep_score','deep_score_raw']:
                x=dat[feature].to_numpy(float);y=dat['_ret'].to_numpy(float)
                if len(x)<100:raise AssertionError(f'Insufficient calibration {fid} {h} {feature}')
                # A fixed family and regularization, not selected using future Sharpe
                for model_name in ['ridge','huber','isotonic']:
                    if model_name=='ridge':
                        # scale shrink in return units, regularization small relative to observations
                        m=Ridge(alpha=float(alpha_ridge),fit_intercept=True).fit(x[:,None],y)
                        pred=m.predict(x[:,None])
                    elif model_name=='huber':
                        m=HuberRegressor(epsilon=1.35,alpha=1e-4,max_iter=300).fit(x[:,None],y)
                        pred=m.predict(x[:,None])
                    else:
                        # monotonicity is an explicit hypothesis: more score => no lower expected return
                        m=IsotonicRegression(increasing=True,out_of_bounds='clip').fit(x,y)
                        pred=m.predict(x)
                    key=(int(fid),h,feature,model_name)
                    models[key]=m
                    stats_rows.append({'fold_id':fid,'horizon':h,'feature':feature,'mapper':model_name,
                        'n_calibration':len(dat),'rmse_in_calib':np.sqrt(np.mean((y-pred)**2)),
                        'slope_if_linear':float(np.asarray(m.coef_).ravel()[0]) if model_name!='isotonic' else np.nan,
                        'pred_std_calib':float(np.std(pred)),'realized_std_calib':float(np.std(y)),
                        'max_calibration_decision_dt':str(dat.dt.max()),'first_selection_dt':str(select.dt.min())})
    if out:save(pd.DataFrame(stats_rows),out,'00_CALIBRATION_MAPPER_MANIFEST.csv')
    return models,pd.DataFrame(stats_rows)

def mapped_alpha(ctx,models,key='rank_z',ref_horizon='H1'):
    if key=='rank_z':return ctx.canonical()
    if key=='raw_z':return base_alpha(ctx.candidate.raw_head_mean.to_numpy(float),ctx.scale)
    if key in ['rank_z_shrink_half','rank_z_shrink_double']:
        return ctx.canonical()*(.5 if key.endswith('half') else 2.)
    # e.g. rank_H1_ridge, raw_H3_huber
    aliases={'rank':'deep_score','raw':'deep_score_raw'}
    src,horizon,method=key.split('_',2)
    if src not in aliases or horizon not in ('H1','H3') or method not in ('ridge','huber','isotonic'):
        raise KeyError('Return mapper unknown '+key)
    feat=aliases[src];m=models[(ctx.fid,horizon,feat,method)]
    x=ctx.candidate.deep_score.to_numpy(float) if feat=='deep_score' else ctx.candidate.raw_head_mean.to_numpy(float)
    z=m.predict(x) if method=='isotonic' else m.predict(x[:,None])
    return np.asarray(z,float)-np.mean(z)

def fit_quantile_calibrators(engine,source='sigma_T_rank',tau=.75):
    models={};rows=[]
    trading_dates=sorted(pd.unique(engine.a.panel.dt))
    next_close={pd.Timestamp(trading_dates[i]):pd.Timestamp(trading_dates[i+1]) for i in range(len(trading_dates)-1)}
    for fid,(ca,sel) in sorted(engine.validated_folds.items()):
        require(ca,[source,'rank_error_abs'],'validation q75')
        ca=ca[ca.dt.map(next_close)<pd.Timestamp(sel.dt.min())].copy()
        x=ca[source].to_numpy(float);y=ca.rank_error_abs.to_numpy(float)
        valid=np.isfinite(x)&np.isfinite(y)
        x=x[valid];y=y[valid]
        med=float(np.median(x));sc=float(np.quantile(x,.75)-np.quantile(x,.25))
        if sc<1e-8:sc=max(float(x.std()),1e-8)
        model=QuantileRegressor(quantile=tau,alpha=1e-4,solver='highs',fit_intercept=True)
        model.fit(((x-med)/sc).reshape(-1,1),y)
        floor=max(float(np.quantile(y[y>0],.05)),1e-6) if (y>0).any() else 1e-6
        models[fid]=(model,med,sc,floor)
        rows.append({'fold_id':fid,'slope':float(model.coef_[0])/sc,'n_calib':len(x),'floor':floor})
    return models,pd.DataFrame(rows)

def apply_q75(df,calibrators,col='sigma_T_rank'):
    parts=[]
    for fid,g in df.groupby('fold_id'):
        m,med,sc,floor=calibrators[int(fid)]
        xx=g[col].to_numpy(float)
        gg=g[['dt','ticker','fold_id']].copy()
        gg['U_q75']=np.maximum(m.predict(((xx-med)/sc).reshape(-1,1)),floor)
        parts.append(gg)
    return pd.concat(parts,ignore_index=True)

def add_expected_u(engine,kind='original'):
    """Shared OOS labels for post-hoc validity, never fed to tradable signals."""
    o=engine.a.oos[['dt','ticker','fold_id','deep_score','deep_u_pct','future_ret']].copy()
    deepcols=['dt','ticker','score_rank','rank_error_abs','sigma_T_rank','sigma_A_rank','sigma_E_rank']
    require(engine.a.deep_oos,deepcols,'deep_oos')
    o=o.merge(engine.a.deep_oos[deepcols],on=['dt','ticker'],validate='one_to_one')
    vol=engine.a.panel[['dt','ticker','vol_20d','future_ret_3d']]
    o=o.merge(vol,on=['dt','ticker'],validate='one_to_one')
    o['score_extremity']=np.abs(o.deep_score-.5)
    o['score_extremity_pct']=o.groupby('dt').score_extremity.rank(pct=True,method='average')
    for c in ['sigma_A_rank','sigma_E_rank','sigma_T_rank','vol_20d']:
        o[c+'_pct']=o.groupby('dt')[c].rank(pct=True,method='average')
    o['actual_h3_downside']=np.maximum(0,-o.future_ret_3d)
    o['oracle_error_pct']=o.groupby('dt').rank_error_abs.rank(pct=True,method='average')
    return o

def historical_error_quantiles(engine,min_n=12,window=126,tau=.75,history='fold_calibration_plus_matured_oos'):
    """Liu-inspired stock-specific historical residual quantiles using PIT errors.
    More conservative than exact paper replication; fallback to historically pooled
    percentile when ticker history is sparse. Never use current OOS target to decide.
    """
    output=[]
    allcal=engine.val[engine.val.phase.eq('calib')][['dt','ticker','rank_error_abs']].copy()
    oos=engine.a.deep_oos[['dt','ticker','rank_error_abs']].copy()
    source=pd.concat([allcal,oos],ignore_index=True)
    source=source.drop_duplicates(['dt','ticker'],keep='first').sort_values('dt')
    # Release at NEXT available source date. A rank error for decision-date d
    # uses next-session outcome and is not usable before next close.
    all_dates=np.array(sorted(set(engine.a.panel.dt)),dtype='datetime64[ns]')
    unique_dt=np.array(sorted(source.dt.unique()),dtype='datetime64[ns]')
    ix=np.searchsorted(all_dates,unique_dt,side='right')
    released=np.array([all_dates[i] if i<len(all_dates) else np.datetime64('NaT') for i in ix])
    release=dict(zip(unique_dt,released))
    source['_release']=source.dt.map(lambda z:pd.Timestamp(release[np.datetime64(z,'ns')]) if not np.isnat(release[np.datetime64(z,'ns')]) else pd.NaT)
    by_ticker={t:g.sort_values('_release') for t,g in source.groupby('ticker')}
    validpool=source.sort_values('_release')
    for dt,day in engine.a.oos.groupby('dt',sort=True):
        dt=pd.Timestamp(dt)
        pooled=validpool[(validpool._release<=dt)&(validpool.dt<dt)].tail(5000).rank_error_abs.dropna().to_numpy(float)
        base=float(np.quantile(pooled,tau)) if len(pooled)>=100 else np.nan
        for ticker in day.ticker:
            g=by_ticker.get(ticker)
            if g is None:arr=np.array([])
            else:arr=g[(g._release<=dt)&(g.dt<dt)].tail(window).rank_error_abs.dropna().to_numpy(float)
            q=float(np.quantile(arr,tau)) if len(arr)>=min_n else base
            output.append({'dt':dt,'ticker':ticker,'historical_q':q,'history_n':len(arr),'used_pooled_fallback':len(arr)<min_n})
    ans=pd.DataFrame(output)
    if ans.historical_q.isna().any():raise AssertionError('Historical residual q needs calibration warm-up')
    ans['historical_u_pct']=ans.groupby('dt').historical_q.rank(pct=True,method='average')
    return ans

def daily_rank_spearman(y,score,dates):
    d=pd.DataFrame({'dt':pd.to_datetime(dates),'y':np.asarray(y,float),'score':np.asarray(score,float)})
    vals=[]
    for dt,g in d.groupby('dt'):
        if len(g)<8 or g.y.nunique()<2 or g.score.nunique()<2:continue
        v=stats.spearmanr(g.y,g.score,nan_policy='omit').statistic
        vals.append({'dt':dt,'spearman':float(v),'n':len(g)})
    return pd.DataFrame(vals)

def original_top20_mask(frame, top20_map):
    """Point-in-time Top-20 membership for each row without Series .dt accessor ambiguity."""
    require(frame,['dt','ticker'],'Top-20 membership')
    dates=pd.to_datetime(frame['dt'],errors='raise').dt.normalize()
    mapping={pd.Timestamp(d).normalize():[str(t) for t in tickers] for d,tickers in top20_map.items()}
    missing=set(dates)-set(mapping)
    if missing:raise AssertionError('Frozen Top-20 pool dates missing: '+str(sorted(missing)[:10]))
    rows=pd.MultiIndex.from_arrays([dates,frame['ticker'].astype(str)],names=['dt','ticker'])
    allowed=pd.MultiIndex.from_tuples([(d,t) for d,names in mapping.items() for t in names],names=['dt','ticker'])
    return pd.Series(rows.isin(allowed),index=frame.index,name='in_original_top20')

def risk_coverage(frame,signal,error='rank_error_abs',fractions=(.1,.25,.5,.75,.9,1.0),top20_map=None):
    g=frame.copy()
    if top20_map is not None:
        g=g.loc[original_top20_mask(g,top20_map)].copy()
    records=[]
    for frac in fractions:
        errs=[]
        for dt,day in g.groupby('dt'):
            h=day[[signal,error]].dropna().sort_values(signal,kind='mergesort')
            n=max(1,int(np.ceil(frac*len(h))))
            if len(h):errs.extend(h[error].iloc[:n].to_numpy(float))
        if errs:records.append({'signal':signal,'coverage_fraction':frac,'mean_selected_error':float(np.mean(errs)),'n_selected':len(errs)})
    return pd.DataFrame(records)

def conditional_error_increment(frame,features_base=('score_extremity','vol_20d'),candidate='sigma_T_rank',target='rank_error_abs',n_splits=5):
    """Chronological forward-only linear baseline vs +U, no random KFold."""
    from sklearn.preprocessing import StandardScaler
    df=frame.dropna(subset=list(features_base)+[candidate,target]).sort_values('dt')
    dates=np.array(sorted(df.dt.unique()))
    if len(dates)<100:raise AssertionError('Insufficient independent time units')
    splits=[];min_train=max(30,int(len(dates)*.40));chunk=max(1,(len(dates)-min_train)//n_splits)
    for a in range(min_train,len(dates),chunk):
        tt=dates[a:min(len(dates),a+chunk)]
        if len(tt)<5:continue
        xtr=df[df.dt<dates[a]];xte=df[df.dt.isin(tt)]
        pred=[]
        for fields in [list(features_base),list(features_base)+[candidate]]:
            s=StandardScaler().fit(xtr[fields])
            model=Ridge(alpha=10.).fit(s.transform(xtr[fields]),xtr[target])
            pred.append(model.predict(s.transform(xte[fields])))
        splits.append({'test_start':str(tt.min()),'n_test':len(xte),'baseline_mae':float(np.mean(np.abs(xte[target]-pred[0]))),
                       'plus_U_mae':float(np.mean(np.abs(xte[target]-pred[1]))),'delta_mae':float(np.mean(np.abs(xte[target]-pred[1]))-np.mean(np.abs(xte[target]-pred[0])))})
    return pd.DataFrame(splits)


def pooled_performance(return_tables,baseline='FROZEN_OURS',cost_grid=(0,3,6,12,25,50)):
    """Only same-date complete matched returns, fixed roundtrip fee.
    NEVER label these simulated per-period costs as observed execution turnover.
    """
    if isinstance(return_tables,dict):
        tables=[x.copy().assign(strategy=k) for k,x in return_tables.items()]
    else:tables=return_tables
    full=pd.concat(tables,ignore_index=True)
    require(full,['dt','phase','strategy','gross','net'],'returns')
    full['dt']=norm(full.dt)
    reference=set(full.loc[full.strategy.eq(baseline),'dt'])
    if not reference:raise AssertionError('No designated reference')
    wide=full.pivot(index='dt',columns='strategy',values='net')
    matched=wide.dropna().index
    if set(matched)!=reference:raise AssertionError('Missing common OOS dates, no unequal horizons allowed')
    summary=[]
    for method,g in full.groupby('strategy'):
        gg=g[g.dt.isin(matched)].sort_values('dt')
        for bp in cost_grid:
            x=gg.gross.to_numpy(float)-bp/10000
            row={'strategy':method,'roundtrip_bp':bp,**metrics_return(x,gg.phase.to_numpy(),bp)}
            summary.append(row)
    return pd.DataFrame(summary)

def circular_indices(n,block,rng):
    ix=[]
    while len(ix)<n:
        start=int(rng.integers(0,n))
        ix.extend((start+np.arange(block))%n)
    return np.asarray(ix[:n],int)

def paired_bootstrap(df,method='Ours',control='VIX',date='dt',phase='phase',replicates=10000,blocks=(12,24,36),seed=SEED):
    """Paired calendar circular block bootstrap of same-protocol mean-phase Sharpe.
    Probability mass on one sign is *descriptive*, not a formal fixed-null test.
    """
    assert date in df and phase in df and method in df and control in df
    d=df.sort_values(date).dropna(subset=[method,control])
    x=d[method].to_numpy(float);y=d[control].to_numpy(float);ph=d[phase].to_numpy(int)
    obs=metrics_return(x,ph)['sharpe']-metrics_return(y,ph)['sharpe']
    res=[];samples=[]
    for b in blocks:
        rng=np.random.default_rng(seed+int(b))
        dist=np.full(replicates,np.nan)
        for k in range(replicates):
            ix=circular_indices(len(x),b,rng)
            dist[k]=metrics_return(x[ix],ph[ix])['sharpe']-metrics_return(y[ix],ph[ix])['sharpe']
        dist=dist[np.isfinite(dist)]
        if len(dist)<.90*replicates:raise RuntimeError('Bootstrap invalid replicates')
        lo,hi=np.quantile(dist,[.025,.975]);prob_nonpos=(1+np.count_nonzero(dist<=0))/(len(dist)+1)
        res.append({'method':method,'control':control,'block':b,'n':len(x),'delta_sr':obs,
                    'ci_low':lo,'ci_high':hi,'bootstrap_fraction_le_zero':prob_nonpos,
                    'exploratory_twosided_tail_fraction':min(1,2*min(prob_nonpos,1-prob_nonpos)),
                    'replicates_valid':len(dist)})
        samples.append(pd.DataFrame({'block':b,'sample':np.arange(len(dist)),'delta_sr':dist}))
    return pd.DataFrame(res),pd.concat(samples,ignore_index=True)

def state_bootstrap(df,method,control,state_col,replicates=2000,blocks=(12,24,36),seed=SEED,min_obs=25):
    """Resample full calendar then filter on originally labeled states.
    Sparse regimes will remain exploratory with effective-dependence caveats.
    """
    d=df.sort_values('dt').dropna(subset=[method,control,state_col]);row=[]
    x=d[method].to_numpy(float);y=d[control].to_numpy(float);ph=d.phase.to_numpy(int)
    st=d[state_col].to_numpy()
    for state in sorted(pd.unique(st)):
        mask=st==state
        if sum(mask)<min_obs:continue
        obs=metrics_return(x[mask],ph[mask])['sharpe']-metrics_return(y[mask],ph[mask])['sharpe']
        for b in blocks:
            rng=np.random.default_rng(seed+int(b)+len(str(state))*11)
            vals=[]
            for i in range(replicates):
                idx=circular_indices(len(x),b,rng)
                z=idx[st[idx]==state]
                if len(z)<min_obs:continue
                q=metrics_return(x[z],ph[z])['sharpe']-metrics_return(y[z],ph[z])['sharpe']
                if np.isfinite(q):vals.append(q)
            if len(vals)<replicates*.50:continue
            lo,hi=np.quantile(vals,[.025,.975])
            row.append({'state':str(state),'n_calendar_dates':int(mask.sum()),'block':b,'delta_sr':obs,
                         'ci_low':lo,'ci_high':hi,'valid_boots':len(vals),'interpretation':'exploratory conditional'})
    return pd.DataFrame(row)

def holm_adjust(p):
    p=np.asarray(p,float);out=np.full(len(p),np.nan)
    ii=np.where(np.isfinite(p))[0]
    order=ii[np.argsort(p[ii])]
    running=0
    for rank,i in enumerate(order):
        running=max(running,float(p[i])*(len(order)-rank))
        out[i]=min(1,running)
    return out

def max_t_paired_mean(df,strategies,control='VIX',replicates=2000,block=24,seed=SEED):
    """Studentized max-T reality-check analogue, on *mean H3 return*,
    not the Hansen SPA statistic and not a test of Sharpe directly.
    """
    names=[k for k in strategies if k!=control]
    d=df.dropna(subset=names+[control]).sort_values('dt')
    a=d[names].to_numpy(float)-d[control].to_numpy(float)[:,None]
    n,k=a.shape
    sd=np.std(a,axis=0,ddof=1);valid=sd>1e-10
    if not valid.any():raise AssertionError('All mean-return differentials are constant')
    T=np.sqrt(n)*np.mean(a,axis=0)/np.maximum(sd,1e-10)
    centered=a-a.mean(axis=0)[None,:]
    rng=np.random.default_rng(seed)
    boot=np.empty(replicates)
    for i in range(replicates):
        ix=circular_indices(n,block,rng)
        z=centered[ix]
        ss=np.maximum(z.std(axis=0,ddof=1),1e-10)
        boot[i]=np.max((np.sqrt(n)*z.mean(axis=0)/ss)[valid])
    return pd.DataFrame({'method':names,'mean_return_diff':a.mean(axis=0),'test_t':T,
         'max_t_adjusted_p':[(1+np.sum(boot>=t))/(replicates+1) for t in T],
         'family_size':k,'method_note':'exploratory max-t on mean H3 returns, not Hansen SPA'}),boot

def factor_ols(portfolio,factors,rf_col='RF'):
    """Optional. Explicitly require correctly aligned *H3 horizon* factor returns.
    No fabricated factors, and no comparison of daily factor returns to H3 portfolios.
    """
    require(portfolio,['entry_date','exit_date','net'],'period portfolios')
    require(factors,['entry_date','exit_date',rf_col],'aligned H3 factors')
    z=portfolio.merge(factors,on=['entry_date','exit_date'],how='inner',validate='many_to_one')
    if len(z)<.95*len(portfolio):raise AssertionError('Factor source has insufficient H3 coverage')
    k=[x for x in factors.columns if x not in ['entry_date','exit_date',rf_col]]
    x=np.column_stack([np.ones(len(z)),z[k].to_numpy(float)])
    y=z.net.to_numpy(float)-z[rf_col].to_numpy(float)
    beta=np.linalg.lstsq(x,y,rcond=None)[0]
    resid=y-x@beta
    return pd.DataFrame({'factor':['intercept']+k,'coefficient':beta,'n':len(z),
                         'warning':'Descriptive OLS; add HAC SE and matched H3 factor construction before significance claims'})

def evidence_card(tag,out,inputs,extra=None):
    data={'experiment':tag,'generated_utc':pd.Timestamp.utcnow().isoformat(),
          'frozen_reference_sharpe':FROZEN_SHARPE,  # backwards-compatible key, now ALWAYS Tournament
          'frozen_tournament_reference_sharpe':FROZEN_SHARPE,'published_paper_sharpe_not_comparable':PAPER_SHARPE,
          'reference_protocol':REFERENCE_PROTOCOL,'oos_2019_2025_repeatedly_inspected':True,
          'all_modified_strategy_results':'EXPLORATORY_UNLESS_INDEPENDENT_NEW_HOLDOUT',
          'transaction_cost_contract':'6bp completed roundtrip; not observed execution turnover',
          'input_sources':hash_files(inputs.paths),'extras':extra or {}}
    atomic_json(data,Path(out)/'RESEARCH_MANIFEST.json')
    return data


def spa_approximate(differentials,replicates=3000,block=24,seed=SEED):
    """Hansen-style SPA studentized positive mean-performance statistic.
    Circular fixed-block bootstrap (not stationary bootstrap); transparent
    approximation, not a certified exact replication of Hansen (2005).
    All columns are matched H3 return differences, never Sharpe differences.
    """
    z=np.asarray(differentials,float)
    if z.ndim!=2 or not np.isfinite(z).all():raise AssertionError('SPA matrix invalid')
    n,k=z.shape
    means=z.mean(axis=0)
    rng=np.random.default_rng(seed)
    boot_means=np.empty((replicates,k))
    for b in range(replicates):
        idx=circular_indices(n,block,rng)
        boot_means[b]=(z[idx]-means).mean(axis=0)
    omega=np.maximum(np.sqrt(n)*np.std(boot_means,axis=0,ddof=1),1e-10)
    t=np.sqrt(n)*means/omega
    critical=-np.sqrt(2*np.log(np.log(max(n,4))))
    # Very poor competitors remain centered at their negative means.
    mu_c=np.where(t<critical,means,0.)
    observed=float(max(0,np.max(t)))
    bs=np.maximum(0, np.max(np.sqrt(n)*(boot_means+mu_c[None,:])/omega[None,:],axis=1))
    p=(1+int(np.sum(bs>=observed)))/(replicates+1)
    return ({'max_studentized_mean_t':observed,'p_spa_style':p,'n_periods':n,'n_competitors':k,
            'bootstrap_block':block,'reps':replicates,
            'method':'Hansen-SPA-style circular-block approximation on mean H3 returns, not Sharpe, not exact stationary bootstrap'},
            pd.DataFrame({'method_index':np.arange(k),'mean_diff':means,'longrun_se':omega/np.sqrt(n),'studentized_t':t,'truncated_center':mu_c}))

