"""Independently reconcile compact placebo tables, without downloading weights.

This validates report arithmetic/coverage. Full-path/bootstrap recomputation is
explicitly not claimed by this compact-only validator.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

def validate(folder):
 p=Path(folder)
 s=json.loads((p/'SPECIFICITY_COMPLETENESS.json').read_text())
 q=pd.read_csv(p/'ALL_ACTUAL_AND_PLACEBO_FINANCIAL_RESULTS.csv')
 e=pd.read_csv(p/'CONDITIONAL_RANDOMIZATION_EFFECTS.csv')
 t=pd.read_csv(p/'PAIRED_TEMPORAL_BOOTSTRAP_HOLM.csv')
 a=pd.read_csv(p/'ACTUAL_POLICY_FORMULA_PARITY.csv')
 m=pd.read_csv(p/'MATCHING_COVERAGE.csv')
 keys=['measure','cell','fee','scope']
 assert len(q)==7800 and not q.duplicated(keys+['permutation']).any()
 assert len(e)==234 and not e.duplicated(keys+['metric']).any()
 assert len(t)==90 and not t.duplicated(keys+['metric']).any()
 assert len(a)==14094 and a.max_weight_error.max()<=1e-4
 assert len(m)==4698 and not m.duplicated(['dt','seed']).any()
 assert s['dates']==1566 and s['placebos_per_config']==99
 errs=[]
 for key,g in q.groupby(keys):
  assert set(g.permutation)==set(range(100))
  assert g.n_dates.nunique()==1 and g.n_dates.iloc[0]>0
  for metric,col in [('MEAN_H3','mean_h3'),('CE','ce_gamma2'),('ES5','es5')]:
   x=g.set_index('permutation')[col];v=e
   for k,value in zip(keys,key):v=v[v[k].eq(value)]
   r=v[v.metric.eq(metric)].iloc[0]
   vals=[abs(r.actual-x.loc[0]),abs(r.placebo_mean-x.loc[1:].mean()),abs(r.actual_minus_placebo-(x.loc[0]-x.loc[1:].mean())),abs(r.permutation_p_upper-(1+(x.loc[1:]>=x.loc[0]).sum())/100)]
   errs.extend(vals)
 assert max(errs)<1e-10
 for metric,g in t.groupby('metric'):
  assert len(g)==30
  pv=g.p.to_numpy();order=np.argsort(pv);out=np.empty(len(pv));running=0
  for rank,k in enumerate(order):
   running=max(running,(len(pv)-rank)*pv[k]);out[k]=min(1,running)
  assert np.max(abs(out-g.p_holm.to_numpy()))<1e-10
 assert t[['ci_low','ci_high','estimate','p','p_holm']].notna().all().all()
 assert (t.ci_low<=t.ci_high).all() and t.valid_bootstrap_replicates.min()>=1900
 result={'compact_reporting_status':'PASS','financial_rows':len(q),'randomization_contrasts':len(e),'temporal_bootstrap_contrasts':len(t),'actual_policy_formula_rows':len(a),'max_report_arithmetic_error':max(errs),'not_independently_replayed':['full cloud randomized return paths','temporal bootstrap draws'],'scope':'Independent compact table reconciliation, not full scientific acceptance'}
 (p/'INDEPENDENT_COMPACT_VALIDATION.json').write_text(json.dumps(result,indent=2))
 return result

if __name__=='__main__':
 import sys
 print(json.dumps(validate(sys.argv[1]),indent=2))
