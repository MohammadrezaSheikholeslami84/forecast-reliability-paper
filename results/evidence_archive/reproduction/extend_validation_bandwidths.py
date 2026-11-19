from pathlib import Path
import numpy as np,pandas as pd
from arch.bootstrap import SPA
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
import competitor_style_validation as v
O=Path(__file__).resolve().parent;OUT=v.OUT
spa=pd.read_csv(OUT/'PRIMARY_28_STRATEGY_SPA.csv')
if not spa.block_dates.eq(126).any():
    x,dates,phase,pol,ctl,hashes=v.primary.source_panel();D=x[:,pol]-x[:,ctl];active=D.std(axis=0)>0
    test=SPA(np.zeros(len(D)),-D[:,active],block_size=126,reps=9999,bootstrap='circular',studentize=True,nested=False,seed=20263245)
    test.compute();p=test.pvalues
    row=dict(block_dates=126,replications=9999,registered_paths=28,nonzero_studentized_paths=int(active.sum()),consistent_p=float(p['consistent']),lower_p=float(p['lower']),upper_p=float(p['upper']),null='No registered policy has a positive expected net H3 return differential versus matched control',not_DSR=True)
    spa=pd.concat([spa,pd.DataFrame([row])],ignore_index=True);spa.to_csv(OUT/'PRIMARY_28_STRATEGY_SPA.csv',index=False);print('126-date SPA',row['consistent_p'],flush=True)
daily=pd.read_csv(OUT/'DATE_LEVEL_ERROR_DIAGNOSTICS_10962.csv',parse_dates=['dt']);dates=sorted(daily.dt.unique())
old=pd.read_csv(OUT/'SEVEN_SCORE_HAC_RISK_COVERAGE_420_ROWS.csv');rows=[]
for lag in [60,126]:
    current=[]
    for scope in v.SCOPES:
        for m in v.primary.MEASURES:
            z=daily[daily.measure.eq(m)].set_index('dt').loc[dates]
            mask=np.ones(len(z),bool) if scope=='ALL' else z.regime.eq(scope).to_numpy()
            for metric,col in [('spearman','mean_seed_spearman')]+[(f'mae_retention_{n}_minus_random_bp',f'delta_mae_{n}_bp') for n in [25,50,75]]:
                d=v.hac(z[col].to_numpy(),mask,lag)
                direction=d['estimate']>0 if metric=='spearman' else d['estimate']<0
                directional=float(norm.sf(d['hac_z'])) if metric=='spearman' else float(norm.cdf(d['hac_z']))
                current.append(dict(scope=scope,measure=m,diagnostic=metric,lag_dates=lag,**d,p_directional=directional,expected_direction=bool(direction),serial_unit='DATE_SEED_AVERAGE_WITH_ORIGINAL_GAPS'))
    p=multipletests([r['p_two_sided'] for r in current],method='holm')[1]
    for r,z in zip(current,p):r.update(p_holm_140=float(z),reject_05=bool(z<.05))
    rows.extend(current)
pd.concat([old,pd.DataFrame(rows)],ignore_index=True).to_csv(OUT/'SEVEN_SCORE_HAC_RISK_COVERAGE_ALL_700_ROWS.csv',index=False)
print('Long-bandwidth sensitivities appended; primary outputs unchanged.',flush=True)
