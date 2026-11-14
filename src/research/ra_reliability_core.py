"""Kaggle research suite extension: strictly time-ordered reliability fitting.

This module assumes the original ra_core.py symbols have been executed/imported.
H1 rank errors are in rank points; return errors and downside shortfall
are in simple-return units. Forecasts are never fitted on OOS labels.
"""
from __future__ import annotations
from ra_core import *
import os, re, json, math, warnings
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, HuberRegressor, QuantileRegressor, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score, log_loss

REL_QUANTILES=(.50,.75,.90)
REL_FEATURES_BASE=('score','score_abs','vol20','vix_pct')
REL_FEATURES_U=('score','score_abs','vol20','vix_pct','sigma_a','sigma_e','sigma_t')
REL_TARGETS=('ABS_FORECAST_ERROR','H3_DOWNSIDE_SHORTFALL','H3_LOSS_PROBABILITY','H3_OVERPREDICTION_ERROR','H3_EXPECTED_LOSS_SEVERITY')
REL_MODELS={
    'ORIGINAL_U_PERCENTILE':('proxy',None,'ABS_FORECAST_ERROR'),
    'ALEATORIC_PROXY':('proxy',None,'ABS_FORECAST_ERROR'),
    'EPISTEMIC_PROXY':('proxy',None,'ABS_FORECAST_ERROR'),
    'TOTAL_SIGMA_PROXY':('proxy',None,'ABS_FORECAST_ERROR'),
    'GAUSSIAN_Q75':('distribution',.75,'ABS_FORECAST_ERROR'),
    'STUDENT_T4_Q75':('distribution',.75,'ABS_FORECAST_ERROR'),
    'CONSTANT_Q50':('constant',.50,'ABS_FORECAST_ERROR'),
    'CONSTANT_Q75':('constant',.75,'ABS_FORECAST_ERROR'),
    'CONSTANT_Q90':('constant',.90,'ABS_FORECAST_ERROR'),
    'LINEAR_SIGMA_Q75':('linear_sigma',.75,'ABS_FORECAST_ERROR'),
    'LINEAR_NO_U_Q75':('linear_base',.75,'ABS_FORECAST_ERROR'),
    'LINEAR_WITH_U_Q75':('linear_full',.75,'ABS_FORECAST_ERROR'),
    'HGB_NO_U_Q75':('hgb_base',.75,'ABS_FORECAST_ERROR'),
    'HGB_WITH_U_Q50':('hgb_full',.50,'ABS_FORECAST_ERROR'),
    'HGB_WITH_U_Q75':('hgb_full',.75,'ABS_FORECAST_ERROR'),
    'HGB_WITH_U_Q90':('hgb_full',.90,'ABS_FORECAST_ERROR'),
    'RIDGE_CONFORMAL_Q75':('ridge',.75,'ABS_FORECAST_ERROR'),
    'HUBER_CONFORMAL_Q75':('huber',.75,'ABS_FORECAST_ERROR'),
    'MLP_CONFORMAL_Q75':('mlp',.75,'ABS_FORECAST_ERROR'),
    'ISOTONIC_SIGMA_Q75':('isotonic',.75,'ABS_FORECAST_ERROR'),
    'HISTORICAL_TICKER_Q75':('ticker',.75,'ABS_FORECAST_ERROR'),
    'SCORE_VOL_BIN_Q75':('bins',.75,'ABS_FORECAST_ERROR'),
    'H3_DOWNSIDE_Q90':('hgb_downside',.90,'H3_DOWNSIDE_SHORTFALL'),
    'H3_LOSS_LOGIT':('logit',None,'H3_LOSS_PROBABILITY'),
    'H3_LOSS_HGB':('hgb_class',None,'H3_LOSS_PROBABILITY'),
    'H3_LOSS_CONSTANT':('const_class',None,'H3_LOSS_PROBABILITY'),
    'H3_OVERPRED_Q75':('hgb_overpred',.75,'H3_OVERPREDICTION_ERROR'),
    'H3_OVERPRED_Q90':('hgb_overpred',.90,'H3_OVERPREDICTION_ERROR'),
    'H3_OVERPRED_CONSTANT_Q75':('constant',.75,'H3_OVERPREDICTION_ERROR'),
    'H3_EXPECTED_LOSS_SEVERITY':('hgb_loss_severity',None,'H3_EXPECTED_LOSS_SEVERITY'),
    'H3_LOSS_SEVERITY_CONSTANT':('constant_severity',None,'H3_EXPECTED_LOSS_SEVERITY'),
}


def strict_quantile(a,quantile):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    if not len(a):raise ValueError('Quantile cannot be fitted on missing samples')
    return float(np.quantile(a,quantile,method='higher'))


def mature_splits(frame,maturity_col='maturity'):
    """Chronological, non-overlapping calibration blocks with label purges."""
    g=frame[frame.split.eq('calib')].copy()
    dates=np.array(sorted(pd.unique(g.dt)),dtype='datetime64[ns]')
    if len(dates)<25:raise AssertionError('Insufficient fold calibration dates for 3 independent blocks')
    a=int(np.floor(len(dates)*.40));b=int(np.floor(len(dates)*.75))
    if not (8<=a<b-6<len(dates)-4):raise AssertionError('Bad calibration block sizes')
    boundaries=(pd.Timestamp(dates[a]),pd.Timestamp(dates[b]))
    first_select=pd.Timestamp(frame.loc[frame.split.eq('select'),'dt'].min())
    first_test=pd.Timestamp(frame.loc[frame.split.eq('test'),'dt'].min())
    if not (pd.Timestamp(dates[-1])<first_select<first_test):raise AssertionError('Calib/select/test time order invalid')
    keys={
        'map_fit':g[(g.dt<boundaries[0])&(g[maturity_col]<boundaries[0])].copy(),
        'error_fit':g[(g.dt>=boundaries[0])&(g.dt<boundaries[1])&(g[maturity_col]<boundaries[1])].copy(),
        'adjust':g[(g.dt>=boundaries[1])&(g[maturity_col]<first_select)].copy(),
        'select':frame[(frame.split.eq('select'))&(frame[maturity_col]<first_test)].copy(),
        'test':frame[frame.split.eq('test')].copy(),
    }
    if min(len(keys[k]) for k in ['map_fit','error_fit','adjust','select'])<70:
        raise AssertionError('Maturity purge leaves too few rows; do not relax chronological policy')
    for k,v in keys.items():
        if k!='test' and v.empty:raise AssertionError('Empty maturity-purged block '+k)
    return keys,dict(map_fit_end=str(keys['map_fit'].dt.max()),error_fit_end=str(keys['error_fit'].dt.max()),adjust_end=str(keys['adjust'].dt.max()),select_start=str(first_select),test_start=str(first_test),n_map_fit=len(keys['map_fit']),n_error_fit=len(keys['error_fit']),n_adjust=len(keys['adjust']),n_select=len(keys['select']))


def next_session_map(panel):
    """H1 label maturity on the official XNYS calendar (including last OOS date).

    The panel's last date is not necessarily the last market session; therefore
    using its next row incorrectly produces NaT for 2025-12-26.  The realized
    H1 label itself must still exist independently; no outcome is imputed.
    """
    import exchange_calendars as xcals
    cal=xcals.get_calendar('XNYS')
    dates=pd.DatetimeIndex(pd.to_datetime(panel['dt']).dt.normalize().unique()).sort_values()
    out={}
    for d in dates:
        session=pd.Timestamp(d)
        if not cal.is_session(session):
            raise AssertionError(f'Panel signal date is not an XNYS session: {session}')
        next_date=pd.Timestamp(cal.next_session(session)).tz_localize(None).normalize()
        out[session]=next_date
    if not all(v>k for k,v in out.items()):
        raise AssertionError('Invalid H1 maturity calendar ordering')
    return out


def clean_forecast_input(f):
    req=['dt','ticker','fold_id','split','raw_score','rank_score','sigma_a','sigma_e','sigma_t','original_u_pct','future_ret','future_ret_3d','future_exit_date_3d','vol20','vix_pct']
    missing=sorted(set(req)-set(f.columns))
    if missing:raise AssertionError('Forecast input schema missing '+str(missing))
    f=f.copy()
    f['dt']=pd.to_datetime(f.dt).dt.normalize()
    f['future_exit_date_3d']=pd.to_datetime(f.future_exit_date_3d).dt.normalize()
    f['ticker']=f.ticker.astype(str)
    if f.duplicated(['dt','ticker','fold_id','split']).any():raise AssertionError('Duplicate predictor stock-date')
    for c in ['raw_score','rank_score','sigma_a','sigma_e','sigma_t','original_u_pct','vol20','vix_pct']:
        if not np.isfinite(f[c]).all():raise AssertionError(f'NaN/inf predictor {c}')
    if (f[['sigma_a','sigma_e','sigma_t']]<0).any().any():raise AssertionError('Negative sigma')
    return f


def original_forecast_fold(A,E,fid):
    """Join existing frozen score streams to original label/feature panel."""
    v=A.val[A.val.fold_id.eq(fid)].copy()
    o=A.deep_oos[A.deep_oos.fold_id.eq(fid)].copy()
    oo=A.oos[A.oos.fold_id.eq(fid)][['dt','ticker','deep_score','deep_u_pct']]
    for c in ['sigma_A_rank','sigma_E_rank','sigma_T_rank','score_rank','deep_score_raw','rank_error_abs']:
        if c not in v or c not in o:raise AssertionError('Original deep rank output lacks '+c)
    v=v[['dt','ticker','fold_id','phase','score_rank','deep_score_raw','rank_error_abs','sigma_A_rank','sigma_E_rank','sigma_T_rank']].copy()
    v['split']=np.where(v.phase.eq('calib'),'calib','select')
    v['rank_score']=v.groupby('dt')['score_rank'].rank(pct=True,method='average')
    v['original_u_pct']=v.groupby('dt')['sigma_T_rank'].rank(pct=True,method='average')
    o=o.merge(oo,on=['dt','ticker'],validate='one_to_one')
    o['split']='test';o['rank_score']=o.deep_score;o['original_u_pct']=o.deep_u_pct
    original=[]
    for z in (v,o):
        t=z[['dt','ticker','fold_id','split','score_rank','deep_score_raw','rank_score','rank_error_abs','sigma_A_rank','sigma_E_rank','sigma_T_rank','original_u_pct']].copy()
        t=t.rename(columns={'score_rank':'raw_score','deep_score_raw':'network_raw_mean','sigma_A_rank':'sigma_a','sigma_E_rank':'sigma_e','sigma_T_rank':'sigma_t'})
        original.append(t)
    q=pd.concat(original,ignore_index=True)
    panel=A.panel[['dt','ticker','future_ret','future_ret_3d','future_exit_date_3d','vol_20d']].rename(columns={'vol_20d':'vol20'})
    q=q.merge(panel,on=['dt','ticker'],how='left',validate='many_to_one')
    q['vix_pct']=q.dt.map(A.vix_map)
    nextmap=next_session_map(A.panel)
    q['h1_maturity']=q.dt.map(nextmap)
    q['maturity']=q.h1_maturity
    required=['future_ret','future_ret_3d','future_exit_date_3d','vol20','h1_maturity']
    missing=q[required].isna()
    if missing.any().any():
        detail=(q.assign(_missing_cols=missing.apply(
            lambda row: ','.join(row.index[row.to_numpy()]),axis=1))
            .loc[missing.any(axis=1),['dt','ticker','split','_missing_cols']])
        print('[FOLD LABEL AVAILABILITY]',fid, 'missing_rows=',len(detail),
              'by_split=',detail.groupby('split').size().to_dict(),
              'columns=',missing.sum().to_dict())
        # In calibration/selection, missing outcomes invalidate the fitting audit.
        # At the very end of OOS, labels can be right-censored. Never fabricate them.
        if detail.split.ne('test').any():
            raise AssertionError('Missing historical training/calibration labels: '+
                                 str(detail.loc[detail.split.ne('test')].head(8).to_dict('records')))
        raise AssertionError('Test labels right-censored; cannot provide full-fold reliability metrics. '+
                             'Remove only the affected dates via a documented common economic date mask '+
                             'across every forecaster, or supply independently validated future EODHD prices. '+
                             'Examples: '+str(detail.head(8).to_dict('records')))
    return clean_forecast_input(q)


def make_rank_forecast_bundle(q,fid):
    """Original rank and independently calibrated H1/H3 return mappings.

    The mapper is trained only in the earliest calibration block. Its
    predicted residual is then evaluated on disjoint error-fit/adjust blocks.
    """
    res={}
    raw=q.copy();raw['forecast_id']='RANK_H1_ORIGINAL';raw['forecast_target']='rank_H1'
    raw['mu']=raw.raw_score;raw['actual_error']=raw.rank_error_abs
    raw['maturity']=raw.h1_maturity;raw['forecast_unit']='rank'
    splits,_=mature_splits(raw)
    # Original rank error forecast is evaluated on stock-specific independent calibration dates
    res['RANK_H1_ORIGINAL']=(raw,None)
    for h,ycol,clock in [('H1','future_ret','h1_maturity'),('H3','future_ret_3d','future_exit_date_3d')]:
        for prefix,signal in [('RANK_TO_RETURN','raw_score'),('RAW_HEAD_TO_RETURN','network_raw_mean')]:
            x=q.copy();x['maturity']=x[clock]
            spl,chrono=mature_splits(x)
            fit=spl['map_fit'].dropna(subset=[ycol,signal]).copy()
            # Train rank-quantile and UNRANKED Gaussian mean mappings separately.
            # The original network's deep_score_raw preserves magnitude before
            # within-day percentile transformation; score_rank does not.
            y=fit[ycol].to_numpy(float)
            mapping=Ridge(alpha=10.,fit_intercept=True).fit(fit[[signal]],y)
            x['mu']=mapping.predict(x[[signal]])
            x['actual_error']=np.abs(x[ycol].to_numpy(float)-x.mu.to_numpy(float))
            x['forecast_unit']='return';x['forecast_target']='return_'+h
            x['forecast_id']=prefix+'_'+h
            res[prefix+'_'+h]=(x,{'horizon':h,'source':signal,'map_slope':float(mapping.coef_[0]),
                                      'intercept':float(mapping.intercept_),**chrono})
    return res


def direct_sources(roots,folds):
    """Existing Notebook 06 output contract: one parquet per mode x fold x seed.
    Automatic file discovery never mixes conflicting copies.
    """
    matches=defaultdict(dict)
    for root in roots:
        root=Path(root)
        if not root.exists():raise FileNotFoundError(str(root))
        for p in root.rglob('PRED__*__F??__S*.parquet'):
            m=re.fullmatch(r'PRED__(.+)__F(\d\d)__S(\d+)\.parquet',p.name)
            if not m:continue
            mode,fid,seed=m.group(1),int(m.group(2)),int(m.group(3))
            if (mode,seed) in matches and fid in matches[(mode,seed)] and matches[(mode,seed)][fid]!=p:
                raise AssertionError('Ambiguous direct model versions, keep one source per fold: '+p.name)
            matches[(mode,seed)][fid]=p
    complete={}
    for (mode,seed),pathmap in sorted(matches.items()):
        missing=sorted(set(folds)-set(pathmap))
        if missing:raise AssertionError(f'Incomplete requested direct forecast {(mode,seed)} missing folds {missing}; attach all shards')
        complete[(mode,seed)]=pathmap
    return complete


def direct_frame_for_fold(A,fid,mode,seed,path):
    z=pd.read_parquet(path)
    req=['dt','ticker','fold_id','seed','split','model_mode','mu_return','sigma_A_return','sigma_E_return','sigma_T_return','U_ret_q75']
    missing=sorted(set(req)-set(z.columns))
    if missing:raise AssertionError(f'Notebook06 output schema changed: {missing}')
    if z.fold_id.nunique()!=1 or int(z.fold_id.iloc[0])!=fid or z.seed.nunique()!=1 or int(z.seed.iloc[0])!=seed:
        raise AssertionError('Direct forecast fold/seed mismatch')
    if set(z.model_mode)!={mode}:raise AssertionError('Direct mode mislabelled')
    if z.duplicated(['dt','ticker','split']).any():raise AssertionError('Direct duplicate predictor')
    z=z[z.split.isin(['fit','adjust','select','test'])].copy()
    z['dt']=pd.to_datetime(z.dt).dt.normalize()
    q=original_forecast_fold(A,None,fid)
    base=q[['dt','ticker','rank_score','raw_score','original_u_pct','future_ret','future_ret_3d','future_exit_date_3d','h1_maturity','vol20','vix_pct']].drop_duplicates(['dt','ticker'])
    # Direct fit/adjust dates need feature values from A.panel and VIX; original rank val may not include them.
    source=A.panel[['dt','ticker','future_ret','future_ret_3d','future_exit_date_3d','vol_20d']].rename(columns={'vol_20d':'vol20'})
    z=z.drop(columns=[c for c in ['future_ret','future_ret_3d'] if c in z.columns])
    z=z.merge(source,on=['dt','ticker'],how='left',validate='many_to_one')
    z=z.merge(base[['dt','ticker','raw_score','rank_score','original_u_pct']],on=['dt','ticker'],how='left',validate='one_to_one')
    # For direct training fit/adjust the original rank forecast might not be present; use
    # the model's return forecast as score, and the direct sigma as the U source.
    z['raw_score']=z.raw_score.fillna(z.mu_return)
    z['rank_score']=z.rank_score.fillna(z.groupby('dt').mu_return.rank(pct=True,method='average'))
    z['original_u_pct']=z.original_u_pct.fillna(z.groupby('dt').sigma_T_return.rank(pct=True,method='average'))
    z['vix_pct']=z.dt.map(A.vix_map)
    # VIX may not cover direct fit/adjust earlier calibration blocks. Model features
    # need market state there: obtain PIT history from original VIX CSV, no OOS labels.
    if z.vix_pct.isna().any():
        vnew=percentile_vix(A.paths['vix'],z.dt.unique())
        z['vix_pct']=z.vix_pct.fillna(z.dt.map(vnew))
    z['sigma_a']=z.sigma_A_return.abs()
    z['sigma_e']=z.sigma_E_return.abs()
    z['sigma_t']=z.sigma_T_return.abs()
    if 'STUDENT' in mode and ('student_sigma_form' not in z.columns or
        not z.student_sigma_form.eq('predictive_std').all()):
        # Compatibility: pre-audit Notebook06 exported Student-t scale, not std.
        z['sigma_a']*=np.sqrt(2.0)
        z['sigma_t']=np.sqrt(z.sigma_a**2+z.sigma_e**2)
    z['mu']=z.mu_return.astype(float)
    z['native_u']=z.U_ret_q75.astype(float)
    horizon='H3' if mode.startswith('H3') else 'H1'
    z['maturity']=z.future_exit_date_3d if horizon=='H3' else z.dt.map(next_session_map(A.panel))
    actual=z.future_ret_3d if horizon=='H3' else z.future_ret
    z['actual_error']=np.abs(actual-z.mu)
    z['forecast_id']='DIRECT_'+mode+'_S'+str(seed)
    z['forecast_target']='return_'+horizon
    z['forecast_unit']='return';z['fold_id']=fid
    if z[['mu','actual_error','sigma_a','sigma_e','sigma_t','vix_pct','vol20','maturity']].isna().any().any():
        raise AssertionError('Direct source missing target/error/uncertainty/market data')
    if not set(['fit','adjust','select','test']).issubset(set(z.split)):
        raise AssertionError('Direct source lacks all mandatory fit/adjust/select/test blocks')
    z['split']=z['split'].replace({'fit':'error_fit','adjust':'adjust'})
    return clean_forecast_input(z)


def fold_blocks_for_forecast(f):
    if 'calib' in set(f.split):
        spl,audit=mature_splits(f)
    else:
        spl={s:f[f.split.eq(s)].copy() for s in ['error_fit','adjust','select','test']}
        first_select=pd.Timestamp(spl['select'].dt.min());first_test=pd.Timestamp(spl['test'].dt.min())
        assert spl['error_fit'].maturity.max()<spl['adjust'].dt.min()
        assert spl['adjust'].maturity.max()<first_select
        spl['select']=spl['select'][spl['select'].maturity<first_test].copy()
        audit=dict(n_error_fit=len(spl['error_fit']),n_adjust=len(spl['adjust']),n_select=len(spl['select']),select_start=str(first_select),test_start=str(first_test))
    for s in ['error_fit','adjust','select','test']:
        if len(spl[s])<70:raise AssertionError(f'Invalid or too small {s} block')
    return spl,audit


def feat_matrix(df,features):
    X=df[list(features)].to_numpy(float)
    if not np.isfinite(X).all():raise AssertionError('Missing numerical input in '+str(features))
    return X


def quantile_adjust(raw_pred,truth,tau):
    """Time-ordered conformal-style correction; no coverage guarantee under drift."""
    residual=np.asarray(truth,float)-np.asarray(raw_pred,float)
    n=len(residual)
    if n<40:raise AssertionError('Too few adjustment observations')
    level=min(1.,math.ceil((n+1)*tau)/n)
    return strict_quantile(residual,level)


def model_predict_many(name,blocks,forecast_unit,seed=84210):
    """Fit one strictly time-ordered forecaster. Returns predictions only for
    SELECT and TEST. Does not train on either set's realized labels.
    """
    kind,tau,goal=REL_MODELS[name]
    fit,adjust=blocks['error_fit'],blocks['adjust']
    dest={k:blocks[k].copy() for k in ['select','test']}
    if goal=='ABS_FORECAST_ERROR':
        yfit=fit.actual_error.to_numpy(float);yadj=adjust.actual_error.to_numpy(float)
        if not (np.isfinite(yfit).all() and np.isfinite(yadj).all()):raise AssertionError('Error label missing')
    elif goal=='H3_DOWNSIDE_SHORTFALL':
        yfit=np.maximum(0,-fit.future_ret_3d.to_numpy(float));yadj=np.maximum(0,-adjust.future_ret_3d.to_numpy(float))
    elif goal=='H3_OVERPREDICTION_ERROR':
        if forecast_unit!='return':
            raise AssertionError('Overprediction requires a return-unit forecast, not raw rank scores')
        yfit=np.maximum(0,fit.mu.to_numpy(float)-fit.future_ret_3d.to_numpy(float))
        yadj=np.maximum(0,adjust.mu.to_numpy(float)-adjust.future_ret_3d.to_numpy(float))
    elif goal=='H3_EXPECTED_LOSS_SEVERITY':
        yfit=np.maximum(0,-fit.future_ret_3d.to_numpy(float))
        yadj=np.maximum(0,-adjust.future_ret_3d.to_numpy(float))
    elif goal=='H3_LOSS_PROBABILITY':
        yfit=(fit.future_ret_3d.to_numpy(float)<0).astype(int)
        yadj=(adjust.future_ret_3d.to_numpy(float)<0).astype(int)
    else:raise KeyError(goal)
    fcols=REL_FEATURES_BASE if kind in ('linear_base','hgb_base') else REL_FEATURES_U
    info={'model':name,'kind':kind,'goal':goal,'quantile':tau,'n_fit':len(fit),'n_adjust':len(adjust),'adjustment':np.nan}
    if kind=='proxy':
        col={'ORIGINAL_U_PERCENTILE':'original_u_pct','ALEATORIC_PROXY':'sigma_a','EPISTEMIC_PROXY':'sigma_e','TOTAL_SIGMA_PROXY':'sigma_t'}[name]
        for s,g in dest.items():g['u_value']=g[col].to_numpy(float)
    elif kind=='distribution':
        for s,g in dest.items():
            if kind=='distribution' and name.startswith('STUDENT'):
                # Approximate |Student-t4| q75 using its sigma_t scale converted to t-scale.
                const=stats.t.ppf((1+.75)/2,df=4)/np.sqrt(2.)
            else:const=stats.norm.ppf((1+.75)/2)
            g['u_value']=np.maximum(0,const*g.sigma_t.to_numpy(float))
    elif kind=='constant':
        q=float(np.quantile(yfit,tau))
        for g in dest.values():g['u_value']=q
    elif kind=='ticker':
        pooled=float(np.quantile(yfit,tau));ticket=fit.assign(y=yfit).groupby('ticker').y
        tq=ticket.agg(['count',lambda x:np.quantile(x,tau)]);tq.columns=['n','q']
        look=tq.q.where(tq.n>=15).to_dict()
        for g in dest.values():g['u_value']=g.ticker.map(look).fillna(pooled).astype(float)
    elif kind=='bins':
        f=fit.copy();f['y']=yfit
        f['scorebin']=pd.qcut(f.score_abs.rank(method='first'),3,labels=False)
        f['volbin']=pd.qcut(f.vol20.rank(method='first'),3,labels=False)
        x=float(np.quantile(yfit,tau))
        table=f.groupby(['scorebin','volbin']).y.quantile(tau).to_dict()
        sb=np.quantile(f.score_abs.to_numpy(float),[1/3,2/3]);vb=np.quantile(f.vol20.to_numpy(float),[1/3,2/3]);
        for g in dest.values():
            ss=np.searchsorted(sb,g.score_abs.to_numpy(float),side='right')
            vv=np.searchsorted(vb,g.vol20.to_numpy(float),side='right')
            g['u_value']=[float(table.get((int(a),int(b)),x)) for a,b in zip(ss,vv)]
    elif kind=='constant_severity':
        positive=yfit[yfit>0]
        m=float(positive.mean()) if len(positive) else 0.
        for g in dest.values():g['u_value']=m
    elif kind=='const_class':
        p=float(np.mean(yfit))
        for g in dest.values():g['u_value']=p
    elif kind=='hgb_loss_severity':
        positive=fit.loc[yfit>0]
        if len(positive)<70:raise AssertionError('Insufficient matured positive-loss examples')
        mdl=HistGradientBoostingRegressor(loss='squared_error',max_iter=90,max_leaf_nodes=12,learning_rate=.05,l2_regularization=5.,early_stopping=False,random_state=seed)
        mdl.fit(feat_matrix(positive,REL_FEATURES_U),yfit[yfit>0])
        for g in dest.values():g['u_value']=np.maximum(0,mdl.predict(feat_matrix(g,REL_FEATURES_U)))
    elif kind in ('logit','hgb_class'):
        if len(np.unique(yfit))<2:raise AssertionError('All labels identical for H3 downside classifier')
        if kind=='logit':mdl=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500,random_state=seed))
        else:mdl=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=12,learning_rate=.05,l2_regularization=10.,early_stopping=False,random_state=seed)
        mdl.fit(feat_matrix(fit,REL_FEATURES_U),yfit)
        # Optional isotonic probability adjustment on the *separate* adjustment block
        rawadj=mdl.predict_proba(feat_matrix(adjust,REL_FEATURES_U))[:,1]
        calibration=IsotonicRegression(out_of_bounds='clip').fit(rawadj,yadj)
        for g in dest.values():
            g['u_value']=np.clip(calibration.predict(mdl.predict_proba(feat_matrix(g,REL_FEATURES_U))[:,1]),0,1)
    else:
        if kind=='linear_sigma': fcols=('sigma_t',)
        if kind=='isotonic':fcols=('sigma_t',)
        X=feat_matrix(fit,fcols)
        if kind in ('linear_sigma','linear_base','linear_full'):
            mdl=make_pipeline(StandardScaler(),QuantileRegressor(quantile=tau,alpha=.0001,solver='highs'))
        elif kind in ('hgb_base','hgb_full','hgb_downside','hgb_overpred'):
            mdl=HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=90,max_leaf_nodes=12,learning_rate=.05,l2_regularization=5.,early_stopping=False,random_state=seed)
        elif kind=='ridge': mdl=make_pipeline(StandardScaler(),Ridge(alpha=20.))
        elif kind=='huber':mdl=make_pipeline(StandardScaler(),HuberRegressor(alpha=1e-4,max_iter=300,epsilon=1.35))
        elif kind=='mlp': mdl=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,16),activation='relu',max_iter=180,alpha=10.,early_stopping=False,random_state=seed))
        elif kind=='isotonic': mdl=IsotonicRegression(increasing=True,out_of_bounds='clip')
        else:raise KeyError(name)
        if kind=='isotonic':mdl.fit(X.ravel(),yfit)
        else:mdl.fit(X,yfit)
        Xa=feat_matrix(adjust,fcols)
        pa=mdl.predict(Xa.ravel() if kind=='isotonic' else Xa)
        # Native direct quantile methods should already model q_tau; calibrate
        # against the held-out adjustment block for equally fair coverage.
        offset=quantile_adjust(pa,yadj,tau)
        info['adjustment']=float(offset)
        for g in dest.values():
            Xg=feat_matrix(g,fcols)
            raw=mdl.predict(Xg.ravel() if kind=='isotonic' else Xg)
            g['u_value']=np.maximum(0,raw+offset)
    # Use independently precomputed native U from Notebook06; it is already
    # calibrated on that notebook's adjust block; never re-fit it using OOS.
    for split,g in dest.items():
        if g.u_value.isna().any() or not np.isfinite(g.u_value).all():raise AssertionError(f'{name} missing prediction {split}')
        if (g.u_value<0).any() and goal!='H3_LOSS_PROBABILITY':raise AssertionError('Negative reliability prediction')
        if goal=='H3_LOSS_PROBABILITY' and not g.u_value.between(0,1).all():raise AssertionError('Probability out of range')
        g['u_pct']=g.groupby('dt').u_value.rank(pct=True,method='average')
    info['has_raw_uncertainty_input']=kind not in ('constant','const_class','linear_base','hgb_base','bins')
    return dest,info


def predictive_metrics(frame,selected_only=False):
    """Quantile and probability metrics correctly separated by target units."""
    g=frame.copy()
    if selected_only:g=g[g.is_original_top20]
    if not len(g):return {'n':0}
    name=g.model.iloc[0];kind,tau,goal=REL_MODELS[name]
    if goal=='ABS_FORECAST_ERROR':truth=g.actual_error.to_numpy(float)
    elif goal=='H3_DOWNSIDE_SHORTFALL':truth=np.maximum(0,-g.future_ret_3d.to_numpy(float))
    elif goal=='H3_OVERPREDICTION_ERROR':
        if not g.forecast_unit.eq('return').all():raise AssertionError('Overprediction evaluated only in return units')
        truth=np.maximum(0,g.mu.to_numpy(float)-g.future_ret_3d.to_numpy(float))
    elif goal=='H3_EXPECTED_LOSS_SEVERITY':truth=np.maximum(0,-g.future_ret_3d.to_numpy(float))
    elif goal=='H3_LOSS_PROBABILITY':truth=(g.future_ret_3d.to_numpy(float)<0).astype(float)
    else:raise KeyError(goal)
    pred=g.u_value.to_numpy(float)
    ok=np.isfinite(truth)&np.isfinite(pred)
    if goal=='H3_EXPECTED_LOSS_SEVERITY':ok &= (g.future_ret_3d.to_numpy(float)<0)
    if ok.sum()<20:raise AssertionError('Too few matched predictions for metric')
    y=truth[ok];z=pred[ok]
    m={'n':int(len(y)),'n_dates':int(g.dt.nunique()),'goal':goal,
       'spearman_pooled':safe_rank_spearman(y,z)}
    # Spearman within decision-date, equally weighting dates rather than 79K stock rows.
    within=[]
    for _,d in g.loc[ok].groupby('dt'):
        if len(d)>=8 and d.u_value.nunique()>1:
            if goal=='ABS_FORECAST_ERROR':yy=d.actual_error
            elif goal in ('H3_DOWNSIDE_SHORTFALL','H3_EXPECTED_LOSS_SEVERITY'):yy=np.maximum(0,-d.future_ret_3d)
            elif goal=='H3_OVERPREDICTION_ERROR':yy=np.maximum(0,d.mu-d.future_ret_3d)
            else:yy=(d.future_ret_3d<0).astype(int)
            if yy.nunique()>1:
                within.append(stats.spearmanr(yy,d.u_value).statistic)
    m['spearman_daily_mean']=float(np.mean(within)) if within else np.nan
    if goal=='H3_LOSS_PROBABILITY':
        m.update(brier=float(brier_score_loss(y,z)),logloss=float(log_loss(y,np.clip(z,1e-6,1-1e-6),labels=[0,1])),
            roc_auc=float(roc_auc_score(y,z)) if len(np.unique(y))==2 else np.nan,
            average_precision=float(average_precision_score(y,z)) if len(np.unique(y))==2 else np.nan)
        m['calibration_error_10bins']=float(ece_probability(y,z))
    else:
        if goal=='H3_EXPECTED_LOSS_SEVERITY':m['conditional_on_realized_loss']=True
        m['mae']=float(np.mean(np.abs(y-z)));m['rmse']=float(np.sqrt(np.mean((y-z)**2)))
        if tau is not None and kind not in ('proxy',):
            m['pinball']=float(np.mean(np.maximum(tau*(y-z),(tau-1)*(y-z))))
            m['coverage']=float(np.mean(y<=z))
            m['coverage_gap']=float(m['coverage']-tau)
    return m


def ece_probability(y,p,n_bins=10):
    y=np.asarray(y,float);p=np.asarray(p,float)
    e=0.
    for a,b in zip(np.linspace(0,1,n_bins+1)[:-1],np.linspace(0,1,n_bins+1)[1:]):
        mask=(p>=a)&(p<b if b<1 else p<=b)
        if mask.any():e+=mask.mean()*abs(y[mask].mean()-p[mask].mean())
    return e


def curve_by_coverage(frame,coverages=(.1,.25,.5,.75,.9,1.)):
    """Risk coverage: error of least-unreliable stocks, versus random identity."""
    d=frame.copy();goal=d.goal.iloc[0]
    ycol='actual_error' if goal=='ABS_FORECAST_ERROR' else 'future_ret_3d'
    rows=[]
    for frac in coverages:
        obtained=[];bench=[]
        for dt,g in d.groupby('dt'):
            # Overprediction loss needs the return forecast and realized return on the
            # same rows. Keep both in the risk-coverage subset before sorting.
            columns=['u_value',ycol]
            if goal=='H3_OVERPREDICTION_ERROR':
                if 'mu' not in g.columns or 'future_ret_3d' not in g.columns:
                    raise KeyError('H3 overprediction curve requires mu and future_ret_3d')
                if not g.forecast_unit.eq('return').all():
                    raise AssertionError('H3 overprediction is only defined for return forecasts')
                columns=['u_value','mu','future_ret_3d']
            sub=g[columns].dropna().sort_values('u_value',kind='stable')
            if not len(sub):continue
            n=max(1,int(np.ceil(frac*len(sub))))
            if goal=='H3_LOSS_PROBABILITY': err=(sub[ycol]<0).astype(float).to_numpy()
            elif goal in ('H3_DOWNSIDE_SHORTFALL','H3_EXPECTED_LOSS_SEVERITY'):err=np.maximum(0,-sub[ycol].to_numpy(float))
            elif goal=='H3_OVERPREDICTION_ERROR':err=np.maximum(0,sub.mu.to_numpy(float)-sub.future_ret_3d.to_numpy(float))
            else:err=sub[ycol].to_numpy(float)
            obtained.extend(err[:n]);bench.extend(err)
        rows.append({'coverage':frac,'mean_selected_risk':float(np.mean(obtained)) if obtained else np.nan,
          'full_universe_risk':float(np.mean(bench)) if bench else np.nan,
          'n_selected':len(obtained)})
    curve=pd.DataFrame(rows)
    curve['aurc_proxy']=np.trapezoid(curve.mean_selected_risk,curve.coverage) if hasattr(np,'trapezoid') else np.trapz(curve.mean_selected_risk,curve.coverage)
    return curve


def post_mvo_capped_projection(w,mask,cap=.1):
    """Remove excluded assets and project remaining positions onto [0,cap] simplex.
    This is **not** the same optimization as re-solving MVO.
    """
    base=np.asarray(w,float);keep=np.asarray(mask,bool)
    if base.size!=keep.size or keep.sum()*cap<1-1e-9:raise AssertionError('Hard-filter cap infeasible')
    v=base[keep]
    lo=-max(2.,float(np.max(v))+1);hi=1.0
    for _ in range(85):
        mid=(lo+hi)/2
        z=np.clip(v+mid,0,cap)
        if z.sum()<1:lo=mid
        else:hi=mid
    ans=np.zeros_like(base);ans[keep]=np.clip(v+(lo+hi)/2,0,cap)
    if abs(ans.sum()-1)>1e-7 or ans.max()>cap+1e-9:raise AssertionError('Projection constraints invalid')
    return ans


def per_date_rank(g,values):
    s=pd.Series(np.asarray(values,float),index=g.index)
    return s.rank(pct=True,method='average').to_numpy(float)


def infer_research_sources(rootlist):
    """Find precisely one RA10 per-forecast-fold cache in explicit Kaggle mount roots."""
    files=defaultdict(dict)
    for raw in rootlist:
        root=Path(raw)
        if not root.is_dir():raise FileNotFoundError('RA10 result root '+str(root))
        for f in root.rglob('REL10__*__F??.parquet'):
            m=re.fullmatch(r'REL10__(.+)__F(\d\d)\.parquet',f.name)
            if not m:continue
            key=m.group(1);fid=int(m.group(2))
            if fid in files[key] and files[key][fid]!=f:
                raise AssertionError(f'Duplicate RA10 cache {key}/{fid}; set exact input directory')
            files[key][fid]=f
    if not files:raise FileNotFoundError('No REL10 forecast predictions found; Add Input Notebook10 Save Version')
    return files


def audit_cube_input(d,forecast_id,expected_oos):
    req=['dt','ticker','fold_id','split','forecast_id','model','goal','u_value','u_pct','mu','forecast_unit','forecast_target','actual_error','future_ret_3d']
    missing=sorted(set(req)-set(d.columns))
    if missing:raise AssertionError('Cube input schema changed '+str(missing))
    if set(d.forecast_id)!={forecast_id}:raise AssertionError('Cube forecast ID mismatch')
    d=d.copy();d['dt']=pd.to_datetime(d.dt).dt.normalize()
    test=d[d.split.eq('test')];models=set(d.model)
    if not models:raise AssertionError('Missing fitted reliability models')
    for model,g in test.groupby('model'):
        if len(g)!=expected_oos or g.dt.nunique()!=1584 or g.duplicated(['dt','ticker']).any():
            raise AssertionError(f'Not full 26 fold OOS {forecast_id}/{model}: {len(g)}')
    for model,g in d[d.split.eq('select')].groupby('model'):
        if g.fold_id.nunique()!=26:raise AssertionError(f'Incomplete select predictions {forecast_id}/{model}')
    return d

# Extension: direct-head native q75 and independent-seed ensemble, if available.
REL_MODELS['DIRECT_NATIVE_Q75']=('native',.75,'ABS_FORECAST_ERROR')


def ensemble_direct_frames(frames,mode,seeds):
    """Compose one independent-seed ensemble with matched predictions.

    Total epistemic variance = average per-network MC variance + across-seed
    disagreement; this is descriptive and assumes comparable model scales.
    """
    if len(frames)<2:raise AssertionError('Independent ensemble needs two or more distinct trained seeds')
    ordered=sorted(zip(seeds,frames),key=lambda p:p[0]);seeds=[a for a,_ in ordered];frames=[b for _,b in ordered]
    key=['dt','ticker','split','fold_id']
    keys=frames[0][key].sort_values(key).reset_index(drop=True)
    for d in frames[1:]:
        if not keys.equals(d[key].sort_values(key).reset_index(drop=True)):
            raise AssertionError('Independent forecast seeds do not cover identical date/ticker/split keys')
    merged=frames[0][key+['future_ret','future_ret_3d','future_exit_date_3d','vol20','vix_pct','raw_score','rank_score','original_u_pct','maturity']].copy()
    for j,d in enumerate(frames):
        z=d[key+['mu','sigma_a','sigma_e']].rename(columns={c:c+'_S'+str(j) for c in ['mu','sigma_a','sigma_e']})
        merged=merged.merge(z,on=key,validate='one_to_one')
    mu=np.column_stack([merged['mu_S'+str(j)] for j in range(len(frames))])
    al=np.column_stack([merged['sigma_a_S'+str(j)] for j in range(len(frames))])
    ep=np.column_stack([merged['sigma_e_S'+str(j)] for j in range(len(frames))])
    merged['mu']=mu.mean(axis=1)
    merged['sigma_a']=np.sqrt(np.mean(al**2,axis=1))
    merged['sigma_e']=np.sqrt(np.mean(ep**2,axis=1)+np.var(mu,axis=1,ddof=1))
    merged['sigma_t']=np.sqrt(merged.sigma_a**2+merged.sigma_e**2)
    merged['raw_score']=merged.mu
    merged['rank_score']=merged.groupby('dt').mu.rank(pct=True,method='average')
    merged['original_u_pct']=merged.groupby('dt').sigma_t.rank(pct=True,method='average')
    horizon='H3' if mode.startswith('H3') else 'H1'
    target=merged.future_ret_3d if horizon=='H3' else merged.future_ret
    merged['actual_error']=np.abs(target-merged.mu)
    merged['forecast_unit']='return'
    merged['forecast_target']='return_'+horizon
    merged['forecast_id']='ENSEMBLE_'+mode+'_S'+'_'.join(map(str,seeds))
    # This is a new ensemble; per-network native q75 is NOT a calibrated
    # ensemble q75 and must not be silently reused.
    merged['native_u']=np.nan
    merged=merged.drop(columns=[c for c in merged.columns if re.fullmatch(r'(mu|sigma_a|sigma_e)_S\d+',c)])
    return clean_forecast_input(merged)


def partial_rank_association(data,y_col='actual_error',u_col='u_value',base=('score_abs','vol20')):
    """Pooled rank-residual partial association (descriptive, NOT causal)."""
    d=data.dropna(subset=[y_col,u_col,*base])
    if len(d)<100:return np.nan
    v=d[[y_col,u_col,*base]].rank(pct=True).to_numpy(float)
    Z=np.column_stack([np.ones(len(v)),v[:,2:]])
    ry=v[:,0]-Z@np.linalg.lstsq(Z,v[:,0],rcond=None)[0]
    ru=v[:,1]-Z@np.linalg.lstsq(Z,v[:,1],rcond=None)[0]
    return float(stats.pearsonr(ry,ru).statistic) if ry.std()>0 and ru.std()>0 else np.nan


def summarize_risk_model(g,selected_only=False):
    m=predictive_metrics(g,selected_only)
    if not len(g):return m
    if m.get('goal')=='ABS_FORECAST_ERROR':
        d=g[g.is_original_top20].copy() if selected_only else g
        m['partial_rank_corr_vs_score_vol']=partial_rank_association(d)
    return m


def paired_error_model_bootstrap(oos,challenger,control,tau=.75,top20=False,reps=3000,block=24,seed=84210):
    """Paired chronological block test of improvement in Q75 pinball loss.

    The centered bootstrap p is a descriptive pre-specified testing analogue;
    original OOS was previously explored, so this is NOT a fresh confirmation.
    Positive gain means challenger has lower pinball loss than control.
    """
    g=oos[oos.model.isin([challenger,control])].copy()
    if top20:g=g[g.is_original_top20]
    a=g[g.model.eq(challenger)][['dt','ticker','actual_error','u_value']].rename(columns={'actual_error':'ya','u_value':'qa'})
    b=g[g.model.eq(control)][['dt','ticker','actual_error','u_value']].rename(columns={'actual_error':'yb','u_value':'qb'})
    match=a.merge(b,on=['dt','ticker'],how='inner',validate='one_to_one')
    if len(match)!=len(a) or len(match)!=len(b):raise AssertionError('Unmatched paired predictive sample')
    if not np.allclose(match.ya,match.yb,rtol=0,atol=1e-10):raise AssertionError('Paired predictive targets disagree')
    y=match.ya.to_numpy(float)
    qa=match.qa.to_numpy(float);qb=match.qb.to_numpy(float)
    def pin(q):return np.maximum(tau*(y-q),(tau-1)*(y-q))
    match['gain']=pin(qb)-pin(qa)
    daily=match.groupby('dt').gain.mean().sort_index().to_numpy(float)
    if len(daily)!=N_EXPECT:raise AssertionError('Not full 1584-date paired OOS for error model bootstrap')
    obs=float(daily.mean());rng=np.random.default_rng(seed)
    dist=np.empty(reps,float);null=np.empty(reps,float)
    for i in range(reps):
        ii=circular_indices(len(daily),block,rng)
        dist[i]=daily[ii].mean()
        null[i]=(daily[ii]-daily.mean()).mean()
    ci=np.quantile(dist,[.025,.975]);p=(1+np.sum(np.abs(null)>=abs(obs)))/(reps+1)
    return {'challenger':challenger,'control':control,'top20_only':top20,
      'n_dates':len(daily),'n_stockdates':len(match),'improvement_pinball':obs,
      'ci_lower':float(ci[0]),'ci_upper':float(ci[1]),
      'exploratory_centered_null_p':float(p),'block_calendar_dates':block,
      'n_boot':reps,'interpretation':'Historical OOS is repeatedly viewed; post-hoc exploratory evidence'}


def resume_saved_kaggle_shards(destination,roots,config_file,expected_config,compare_keys,prefixes):
    """Attach prior Kaggle Save Version(s) as Add Input and resume safely.

    Only manifest-verified caches are copied into the current working directory.
    Conflicting copied shards raise instead of choosing an arbitrary version.
    """
    import shutil,hashlib
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
    count=0
    for item in roots:
        root=Path(item)
        if not root.is_dir():raise FileNotFoundError('Resume input directory not found '+str(root))
        if (root/config_file).exists():configured=[root/config_file]
        else:configured=list(root.rglob(config_file))
        if len(configured)!=1:raise AssertionError(f'Resume root {root} must have exactly one {config_file}; got {len(configured)}')
        folder=configured[0].parent
        meta=json.loads(configured[0].read_text())
        for key in compare_keys:
            if meta.get(key)!=expected_config.get(key):
                raise AssertionError(f'Resume config {key} differs from current study; no cache reuse')
        for src in folder.iterdir():
            if not src.is_file() or not src.name.startswith(tuple(prefixes)):continue
            dst=dest/src.name
            if dst.exists():
                def digest(p):
                    h=hashlib.sha256()
                    with p.open('rb') as fh:
                        while True:
                            b=fh.read(2**20)
                            if not b:break
                            h.update(b)
                    return h.hexdigest()
                if digest(src)!=digest(dst):raise AssertionError('Conflicting saved model artifacts '+src.name)
            else:
                shutil.copy2(src,dst);count+=1
    return count

def safe_rank_spearman(y, z):
    """Undefined rank correlation is missing, including near-constant arrays."""
    yy=np.asarray(y,dtype=float); zz=np.asarray(z,dtype=float)
    valid=np.isfinite(yy)&np.isfinite(zz)
    yy=yy[valid]; zz=zz[valid]
    if len(yy)<3 or np.unique(yy).size<2 or np.unique(zz).size<2:
        return np.nan
    result=stats.spearmanr(yy,zz).statistic
    return float(result) if np.isfinite(result) else np.nan

