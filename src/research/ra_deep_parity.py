"""Independent comparison of saved benchmark inputs, portfolios and economics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

def phase_sharpe_independent(net,phase):
    out=[]
    for p in (0,1,2):
        z=np.asarray(net)[np.asarray(phase)==p]
        if len(z)<12 or np.std(z,ddof=1)<1e-12:return None
        out.append(float(np.sqrt(84)*np.mean(z)/np.std(z,ddof=1)))
    return float(np.mean(out))

def compare_modes(folder,*,assets=None,report_dir=None):
    folder=Path(folder);reports=[];failures=[]
    specs={m:json.loads((folder/m/'RUN.json').read_text()) for m in ('ORIGINAL','EXISTING','DEEP')}
    tol=specs['ORIGINAL']['tolerances']
    if any(s['tolerances']!=tol for s in specs.values()):raise AssertionError('Predetermined tolerances changed')
    wk=['pass','forecast','fold','model','protocol','dt','mechanism','ticker'];rk=wk[:-1]
    weights={};returns={};requests={}
    for mode in specs:
        d=folder/mode;w=pd.read_parquet(d/'WEIGHTS.parquet');r=pd.read_csv(d/'RETURNS.csv',parse_dates=['dt','entry','exit'])
        w['dt']=pd.to_datetime(w.dt)
        assert not w.duplicated(wk).any() and not r.duplicated(rk).any()
        weights[mode]=w.set_index(wk).weight.sort_index();returns[mode]=r.set_index(rk).sort_index()
        group=w.groupby(rk).weight
        assert np.max(np.abs(group.sum()-1))<=1e-6 and w.weight.min()>=0 and w.weight.max()<=.1+2e-5
        valid=r.net.notna()
        assert np.allclose(r.loc[valid,'gross']-r.loc[valid,'net'],.0006,atol=1e-14,rtol=0)
        req=json.loads((d/'REQUESTS.json').read_text());requests[mode]=req
        audit=pd.read_csv(d/'SOLVER_CALL_AUDIT.csv')
        assert set(audit.status).issubset({'optimal','optimal_inaccurate'})
        assert all(x['budget_violation']<=1e-6 and x['cap_violation']<=2e-5 for x in req)
        if assets is not None:
            ww=w[w.dt.isin(r.loc[valid,'dt'])].copy()
            z=ww.merge(assets[['dt','ticker','asset_return']],on=['dt','ticker'],how='left',validate='many_to_one')
            assert z.asset_return.notna().all()
            z['pnl']=z.weight*z.asset_return;calculated=z.groupby(rk).pnl.sum()
            reported=returns[mode].gross.dropna();assert set(calculated.index)==set(reported.index)
            diff=(calculated-reported.reindex(calculated.index)).abs()
            assert diff.max()<=1e-12,('independent price replay',mode,diff.max())
        # Full input arrays permit independent objective replay; preliminary
        # diagnostics without them retain input-bit hashes and are labeled quick.
        for file in d.glob('INPUT_VALUES_*.npz'):
            with np.load(file) as z:
                relevant={key.removesuffix('_alpha') for key in z.files if key.endswith('_alpha')}
                grouped={}
                for row in req:
                    if row['input_hash'] in relevant:grouped.setdefault(row['input_hash'],[]).append(row)
                # Decompress each immutable input only once; still independently
                # evaluate EVERY returned weight vector, including warm repeats.
                for h,rows in grouped.items():
                    a=z[h+'_alpha'];C=z[h+'_cov'];rr=z[h+'_r'];lam,cap,warm=z[h+'_scalars']
                    W=np.asarray([row['weights']for row in rows])
                    values=W@a-lam*np.einsum('ij,jk,ik->i',W,C,W)-np.linalg.norm(W*rr,axis=1)
                    assert np.allclose(values,[row['objective']for row in rows],atol=tol['objective_atol'],rtol=tol['objective_rtol'])
    ref_req={r['input_hash']:r for r in requests['ORIGINAL']}
    for mode in ('EXISTING','DEEP'):
        a=weights['ORIGINAL'];b=weights[mode]
        if not a.index.equals(b.index):raise AssertionError('Eligible/selected portfolio security keys differ')
        dw=np.abs(a-b);wpass=np.isclose(a,b,atol=tol['weights_atol'],rtol=tol['weights_rtol'])
        ra=returns['ORIGINAL'];rb=returns[mode]
        assert ra.index.equals(rb.index)
        for c in ('entry','exit','selected_names'):assert ra[c].equals(rb[c]),('clock/selection mismatch',mode,c)
        dr=(ra.net-rb.net).abs();rpass=np.isclose(ra.net,rb.net,atol=tol['returns_atol'],rtol=tol['returns_rtol'],equal_nan=True)
        obj=[];objrel=[];request_bad=[]
        for r in requests[mode]:
            other=ref_req.get(r['input_hash'])
            if other is None:raise AssertionError('New expected-return/covariance/effective-penalty input bits differ')
            diff=abs(r['objective']-other['objective']);obj.append(diff);objrel.append(diff/max(abs(other['objective']),np.finfo(float).tiny))
            if not np.isclose(r['objective'],other['objective'],atol=tol['objective_atol'],rtol=tol['objective_rtol']):request_bad.append(r['input_hash'])
        # Compare turnover in each nonoverlapping H3 phase independently.
        turnover_difference=0.;metric_difference=0.;metric_groups_tested=0;turnover_groups_tested=0
        groupkeys=['pass','forecast','fold','model','protocol','mechanism']
        rb_groups=rb.reset_index().groupby(groupkeys)
        wa_groups=a.reset_index().groupby(groupkeys);wb_groups=b.reset_index().groupby(groupkeys)
        for key,aa in ra.reset_index().groupby(groupkeys):
            bb=rb_groups.get_group(key).sort_values('dt');aa=aa.sort_values('dt')
            if 'phase' in aa:
                sa=phase_sharpe_independent(aa.net.dropna(),aa.loc[aa.net.notna(),'phase']);sb=phase_sharpe_independent(bb.net.dropna(),bb.loc[bb.net.notna(),'phase'])
                if sa is not None and sb is not None:metric_difference=max(metric_difference,abs(sa-sb));metric_groups_tested+=1
                all_WA=wa_groups.get_group(key);all_WB=wb_groups.get_group(key)
                for phase in (0,1,2):
                    dates=set(aa.loc[aa.phase.eq(phase),'dt']);WA=all_WA;WB=all_WB
                    WA=WA[WA.dt.isin(dates)].pivot(index='dt',columns='ticker',values='weight').fillna(0).sort_index()
                    WB=WB[WB.dt.isin(dates)].pivot(index='dt',columns='ticker',values='weight').fillna(0).sort_index().reindex(columns=WA.columns,fill_value=0)
                    turnover_difference=max(turnover_difference,float((WA.diff().abs().sum(axis=1)-WB.diff().abs().sum(axis=1)).abs().max()))
                    turnover_groups_tested+=1
        row={'mode':mode,'pass':bool(np.all(wpass) and np.all(rpass) and not request_bad and metric_difference<=tol['sharpe_atol']),
             'weight_comparisons':len(dw),'max_weight_absolute_difference':float(dw.max()),'max_weight_relative_difference':float((dw/np.maximum(np.abs(a),np.finfo(float).tiny)).max()),
             'return_comparisons':len(dr),'max_net_return_difference':float(dr.max()),'max_objective_difference':max(obj),'max_objective_relative_difference':max(objrel),
             'objective_comparisons':len(obj),'new_input_bits':0,'selected_security_sets_equal':True,'clock_equal':True,
             'weight_failures':int(np.sum(~wpass)),'return_failures':int(np.sum(~rpass)),'objective_failures':len(request_bad),
             'metric_groups_tested':metric_groups_tested,'turnover_groups_tested':turnover_groups_tested,
             'max_phase_sharpe_difference':metric_difference if metric_groups_tested else None,'max_phase_turnover_difference':turnover_difference if turnover_groups_tested else None}
        reports.append(row)
        if not row['pass']:failures.append(row)
    result={'pass':not failures,'production_shards_committed':0,'quick':specs['ORIGINAL']['quick'],'tolerances':tol,'comparisons':reports,
            'archived_mvo_discrepancy':'Preserved independently; never used as tolerance for new differences.'}
    report_dir=Path(report_dir) if report_dir is not None else folder;report_dir.mkdir(parents=True,exist_ok=True)
    (report_dir/'NUMERICAL_PARITY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    pd.DataFrame(reports).to_csv(report_dir/'NUMERICAL_PARITY.csv',index=False)
    if failures:raise AssertionError('Numerical parity failed; candidate rejected. See NUMERICAL_PARITY.json')
    return result
