"""Official-1566 VIX control parity against independently validated upstream data.

An approximate historical Sharpe on a different ledger cannot validate this
registered official ledger. Check every date, price return, fee and phase.
"""
import numpy as np
import pandas as pd

def validate_official_vix(weights,returns,golden,assets,signal_dates):
    w=weights[['dt','ticker','weight']].copy();r=returns.copy();g=golden.copy()
    for df in (w,r,g):df['dt']=pd.to_datetime(df.dt)
    if w.duplicated(['dt','ticker']).any() or r.dt.duplicated().any() or g.dt.duplicated().any():raise AssertionError('Duplicate official VIX keys')
    if len(r)!=1566 or len(g)!=1566 or set(w.dt)!=set(pd.to_datetime(signal_dates)):raise AssertionError('Official VIX calendar coverage differs')
    if (w.weight<0).any() or w.weight.max()>.1+2e-5 or (w.groupby('dt').weight.sum()-1).abs().max()>1e-6:raise AssertionError('Official VIX portfolio constraints violated')
    if set(r.dt)!=set(g.dt):raise AssertionError('Official VIX executed dates differ from independently validated control')
    z=r.set_index('dt').sort_index();gold=g.set_index('dt').reindex(z.index)
    if not np.array_equal(z.phase.to_numpy(int),gold.phase.to_numpy(int)):raise AssertionError('Official VIX H3 phase mismatch')
    for field in ('entry_date','exit_date'):
        if not pd.to_datetime(z[field]).equals(pd.to_datetime(gold[field])):raise AssertionError('Official VIX clock mismatch: '+field)
    for field in ('gross','net'):
        if not np.allclose(z[field],gold[field],rtol=0,atol=1e-12):raise AssertionError('Official VIX pointwise control mismatch: '+field)
    if not np.allclose(z.gross-z.net,.0006,rtol=0,atol=1e-14):raise AssertionError('Official VIX six-basis-point fee mismatch')
    a=assets[['dt','ticker','asset_return']].copy();a['dt']=pd.to_datetime(a.dt)
    q=w[w.dt.isin(z.index)].merge(a,on=['dt','ticker'],how='left',validate='one_to_one')
    if q.asset_return.isna().any():raise AssertionError('Official VIX price replay has missing securities')
    q['pnl']=q.weight*q.asset_return;independent=q.groupby('dt').pnl.sum().reindex(z.index)
    err=float(np.max(np.abs(independent-z.gross)))
    if err>1e-12:raise AssertionError('Official VIX differs from independent weight/price dot product')
    sharpes=[]
    for phase in (0,1,2):
        v=z.loc[z.phase.eq(phase),'net'].to_numpy()
        sharpes.append(float(np.sqrt(84)*v.mean()/v.std(ddof=1)))
    return {'pass':True,'official_economic_dates':1566,'signal_dates':len(set(w.dt)),
        'max_independent_gross_error':err,'official_vix_sharpe':float(np.mean(sharpes)),
        'reference':'Pinned upstream RANK_H1_ORIGINAL/FROZEN/VIX_SCORE, all26 folds; independently validated prices and constraints',
        'legacy_0_9532429_used_as_acceptance_threshold':False}
