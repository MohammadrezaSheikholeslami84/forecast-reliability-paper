"""Optional Carhart analysis: never substitutes unmatched H3/close-close inputs."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

PRIMARY_SHA='ddcc15e4ecfa5cc4c948fc9ca4576f5ac30099bd82aafdc811a38b5351688a75'

def run_if_validated(input_dir,output_dir):
    root=Path(input_dir);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    names=['PRIMARY_MATCHED_MONTHLY_MTM_RETURNS.csv','CARHART_MONTHLY_FACTORS.csv','DAILY_MTM_RECONSTRUCTION_RECEIPT.json']
    missing=[n for n in names if not (root/n).exists()]
    if missing:
        result={'status':'NOT_TESTED_MISSING_MATCHED_INPUTS','missing':missing,'alpha_estimated':False}
        (out/'CARHART_INPUT_STATUS.json').write_text(json.dumps(result,indent=2));return result
    receipt=json.loads((root/names[2]).read_text())
    assert receipt['status']=='PASS_DAILY_MTM_RECONSTRUCTION'
    assert receipt['primary_paths_sha256']==PRIMARY_SHA
    assert receipt['validated_distinct_primary_phase_paths']==105  # 35 unique policy/control paths x 3 phases
    assert receipt['maximum_h3_return_anchor_error']<=1e-12
    assert receipt['monthly_returns_sha256']==hashlib.sha256((root/names[0]).read_bytes()).hexdigest()
    assert receipt['portfolio_protocol']=={'target':'DIRECT_RETURN','K':15,'cost':'FIXED_6BP','source':'FROZEN_PRIMARY','aggregation':'DAILY_MTM_THEN_CALENDAR_MONTH_COMPOUNDING'}
    r=pd.read_csv(root/names[0]);f=pd.read_csv(root/names[1]);keys=['month','measure','stage']
    assert not r.duplicated(keys).any() and not f.month.duplicated().any()
    assert r.groupby(['measure','stage']).ngroups==28
    assert receipt['factor_units']=='DECIMAL_MONTHLY_RETURNS'
    z=r.merge(f,on='month',how='left',validate='many_to_one')
    columns=['policy_net_return','control_net_return','MKT_RF','SMB','HML','MOM','RF']
    assert np.isfinite(z[columns].to_numpy(float)).all()
    common=set(z.month)
    assert all(set(g.month)==common for _,g in z.groupby(['measure','stage']))
    assert len(common)>=60
    rows=[]
    for (m,c),g in z.groupby(['measure','stage']):
        g=g.sort_values('month');delta=g.policy_net_return-g.control_net_return
        # Both legs are fully funded, so the common risk-free return cancels.
        x=sm.add_constant(g[['MKT_RF','SMB','HML','MOM']]);fit=sm.OLS(delta,x).fit(cov_type='HAC',cov_kwds={'maxlags':3},use_t=True)
        ci=fit.conf_int().loc['const']
        rows.append(dict(measure=m,stage=c,n_months=len(g),alpha_monthly_bp=fit.params['const']*1e4,alpha95_low_bp=ci.iloc[0]*1e4,alpha95_high_bp=ci.iloc[1]*1e4,p_two_sided=fit.pvalues['const'],beta_market=fit.params['MKT_RF'],beta_size=fit.params['SMB'],beta_value=fit.params['HML'],beta_momentum=fit.params['MOM']))
    result=pd.DataFrame(rows);result['p_holm_28']=multipletests(result.p_two_sided,method='holm')[1];result.to_csv(out/'CARHART_PRIMARY_MATCHED_RESULTS.csv',index=False)
    status={'status':'COMPUTED_FROM_VALIDATED_MATCHED_INPUTS','alpha_estimated':True,'not_DSR':True,'not_new_holdout':True}
    (out/'CARHART_INPUT_STATUS.json').write_text(json.dumps(status,indent=2));return status

if __name__=='__main__':
    import os
    print(json.dumps(run_if_validated(os.environ.get('CARHART_INPUT_DIR','.'),os.environ.get('CARHART_OUTPUT_DIR','CARHART_GATE_OUTPUT')),indent=2))
