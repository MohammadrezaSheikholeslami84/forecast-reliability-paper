# Notebook 15 - Mechanistic MVO intervention on U, with FIXED forecast, covariance and selection.
# No future return information is used when solving perturbed portfolios.
import os,json,warnings
from pathlib import Path
import numpy as np,pandas as pd

A=load_inputs(strict=True)
E=ResearchEngine(A,strict=True)
OUT=output_dir('15_CONSTRAINT_WEIGHT_RESPONSE')
E.reference_gate(n_sample=int(os.getenv('RA15_FIDELITY_DATES','12')),atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
roots=[Path(s.strip()) for s in os.getenv('RA15_REL10_ROOTS','').split(',') if s.strip()]
if not roots and Path('/kaggle/input').exists():
    p=sorted(Path('/kaggle/input').rglob('RA10_CONFIG.json'))
    if len(p)==1:roots=[p[0].parent]
    elif len(p)>1:raise AssertionError('Ambiguous Notebook10 Save Versions; specify RA15_REL10_ROOTS')
if not roots:raise FileNotFoundError('Attach Notebook10 Save Version and set RA15_REL10_ROOTS if auto-discovery fails')
require_official_upstream_h3(roots,'15')
sources=infer_research_sources(roots)
forecast=os.getenv('RA15_FORECAST','RANK_TO_RETURN_H3').strip()
model=os.getenv('RA15_MODEL','HGB_WITH_U_Q75').strip()
if forecast not in sources:raise AssertionError('Selected forecast unavailable from Notebook10')
max_days=int(os.getenv('RA15_MAX_DATES','80'))
if max_days<12:raise ValueError('Need >=12 decision dates in intervention sample')
cap_grid=[float(x.strip()) for x in os.getenv('RA15_CAPS','0.10,0.12,0.15,0.20').split(',')]
if not cap_grid or min(cap_grid)<.10 or max(cap_grid)>.5:raise ValueError('Cap grid outside [0.10,0.50]')
delta=float(os.getenv('RA15_U_PERTURBATION','0.15'))
if not 0<delta<=.5:raise ValueError('Perturbation must be in (0,0.5]')
# Use ONE forecast & U model and a finite, calendar-stratified set of exact executed H3 dates.
parts=[]
for fid in range(26):
    if fid not in sources[forecast]:raise FileNotFoundError(f'Missing Notebook10 REL10 fold {fid} for {forecast}')
    z=pd.read_parquet(sources[forecast][fid]);z=z[(z.model.eq(model))&(z.split.eq('test'))].copy()
    z['dt']=pd.to_datetime(z.dt).dt.normalize()
    if z.empty or z.duplicated(['dt','ticker']).any():raise AssertionError('Missing/duplicate U rows for fold '+str(fid))
    exp=len(A.oos[A.oos.fold_id.eq(fid)])
    if len(z)!=exp:raise AssertionError('Incomplete fold '+str(fid))
    parts.append(z)
full=pd.concat(parts,ignore_index=True)
if set(full.dt)!=set(A.calendar.dt):raise AssertionError('Notebook10 OOS dates incomplete')
calendar=A.calendar[A.calendar.dt.isin(E.h3_archive_dates)].copy()
calendar['year']=calendar.dt.dt.year
calendar['high_vix']=calendar.gate.gt(0)
selected=[]
for (_,is_stress),g in calendar.groupby(['year','high_vix']):
    d=g.dt.sort_values().to_list()
    n=max(1,round(max_days*len(d)/len(calendar)))
    selected.extend([d[i] for i in np.linspace(0,len(d)-1,min(n,len(d)),dtype=int)])
selected=sorted(set(selected))
if len(selected)>max_days:
    selected=[selected[i] for i in np.linspace(0,len(selected)-1,max_days,dtype=int)]
if not selected:raise AssertionError('Empty intervention sampling')
per_day={dt:g for dt,g in full[full.dt.isin(selected)].groupby('dt')}
results=[];ticker_rows=[]
for j,dt in enumerate(selected):
    day=per_day[dt]
    # VIX-only SCORE candidate selection is U-independent and frozen for every intervention.
    names=select_candidates_from_day(E,day,'SCORE',forecast,n=20)
    ctx,rel=cube_context(E,day,names)
    alpha=(ctx.canonical() if rel.forecast_unit.iloc[0]=='rank' else rel.mu.to_numpy(float)-rel.mu.to_numpy(float).mean())
    if not np.isfinite(alpha).all():raise AssertionError('Invalid alpha')
    raw_u=rel.u_pct.to_numpy(float)
    # Elevate high-U tail only; fixed membership/score, fixed C, fixed VIX and lambda.
    cut=float(np.quantile(raw_u,.75))
    hit=raw_u>=cut
    perturbed=np.clip(raw_u+delta*hit,0,1)
    M_actual=interval_gate(ctx.vix_pct,.8)
    lam=BASE_LAMBDA*(1+float(ctx.prm['vix_gamma'])*M_actual)
    scale=safe_decision_scale(rel,ctx)
    kappa=float(ctx.prm['lcb_kappa'])
    coupling=mean_score_uncertainty_coupling(alpha,raw_u)
    for gate_mode,M in [('ACTUAL_VIX',M_actual),('ALWAYS_ON',1.)]:
     for cap in cap_grid:
        if cap*len(ctx.tickers)<1-1e-9:raise AssertionError('Cap makes portfolio infeasible')
        zero=E.solver.solve(alpha,ctx.C,lam,cap=cap)
        original=E.solver.solve(alpha-kappa*scale*M*penalty(raw_u,.75),ctx.C,lam,cap=cap)
        changed=E.solver.solve(alpha-kappa*scale*M*penalty(perturbed,.75),ctx.C,lam,cap=cap)
        active_weight=.5*np.abs(changed-original).sum()
        u_effect_on_weight=.5*np.abs(original-zero).sum()
        cap_active=int(np.count_nonzero(original>=cap-1e-5))
        gross_orig,gnet_orig,*_=stockdate_h3_return(E,dt,pd.Series(original,index=ctx.tickers),cost_bp=6.) if abs(cap-.1)<1e-8 else (np.nan,np.nan,None,None)
        # Cap>10% is intentionally MECHANISM-ONLY, because the archived strict
        # economic evaluator enforces the paper's 10% cap. Don't call that
        # evaluator with changed constraints and accidentally report invalid PnL.
        results.append({'dt':dt,'fold_id':ctx.fid,'phase':ctx.phase,'forecast_id':forecast,
            'reliability_model':model,'regime_actual_vix_active':M_actual>0,
            'market_gate_strength':float(M_actual),'gate_mode':gate_mode,'gate_used':M,
            'cap':cap,'lambda_same':lam,'n_selected':len(ctx.tickers),'n_preturb_tickers':int(hit.sum()),
            'base_cap_binding':int(np.count_nonzero(zero>=cap-1e-5)),
            'original_cap_binding':cap_active,
            'perturbed_cap_binding':int(np.count_nonzero(changed>=cap-1e-5)),
            'weight_response_to_delta_u':float(active_weight),
            'weight_change_from_no_u':float(u_effect_on_weight),
            'coupling_spearman_absalpha_u':coupling,
            'h3_unperturbed_policy_gross_only_cap10':gross_orig,
            'h3_unperturbed_policy_net_only_cap10':gnet_orig})
        for i,ticker in enumerate(ctx.tickers):
            ticker_rows.append({'dt':dt,'gate_mode':gate_mode,'cap':cap,'ticker':ticker,
              'alpha_fixed':float(alpha[i]),'u_baseline':float(raw_u[i]),
              'u_perturbed':float(perturbed[i]),'weight_no_u':float(zero[i]),
              'weight_original_u':float(original[i]),'weight_perturbed_u':float(changed[i]),
              'is_original_weight_at_cap':bool(original[i]>=cap-1e-5)})
        # Mathematical sanity: if M=0, the unperturbed and perturbed
        # objectives must coincide (solver tolerance allowed).
        if M<1e-12 and active_weight>4e-4:
            raise AssertionError('U unexpectedly affects MVO when U-gate is zero')
    if (j+1)%20==0:print('Constraint intervention completed',j+1,'/',len(selected))
r=pd.DataFrame(results);t=pd.DataFrame(ticker_rows)
save(r,OUT,'MECH15_WEIGHT_RESPONSE_BY_DATE_CAP_GATE.csv')
save(t,OUT,'MECH15_PER_STOCK_COUNTERFACTUAL_WEIGHTS.parquet')
summary=r.groupby(['gate_mode','cap','regime_actual_vix_active'],as_index=False).agg(
    n_decision_dates=('dt','nunique'),mean_weight_response=('weight_response_to_delta_u','mean'),
    median_weight_response=('weight_response_to_delta_u','median'),
    mean_effect_actual_u=('weight_change_from_no_u','mean'),
    mean_binding_caps=('original_cap_binding','mean'),
    mean_coupling=('coupling_spearman_absalpha_u','mean'))
save(summary,OUT,'MECH15_RESPONSE_BY_BINDING_AND_GATE.csv')
# Stock-level comparison: does the same uncertainty intervention move weights
# differently when a stock's ORIGINAL optimized weight is at the cap?
t['absolute_delta_weight']=np.abs(t.weight_perturbed_u-t.weight_original_u)
t['u_was_intervened_on']=t.u_perturbed>t.u_baseline+1e-12
by_binding=t.groupby(['gate_mode','cap','is_original_weight_at_cap','u_was_intervened_on'],
                    as_index=False).agg(n_stockdates=('ticker','size'),
        mean_abs_weight_response=('absolute_delta_weight','mean'),
        fraction_weight_moved=('absolute_delta_weight',lambda v:float((v>1e-5).mean())),
        mean_original_weight=('weight_original_u','mean'))
save(by_binding,OUT,'MECH15_BINDING_STOCK_LEVEL_RESPONSE.csv')
atomic_json({'study':'causal-style numerical intervention on ONLY U; keep candidate membership/alpha/covariance/VIX/lambda fixed',
    'intervention':'increase top quartile U by delta (clip to [0,1])',
    'delta':delta,'caps':cap_grid,'sample_dates':len(selected),'is_economic_claim':False,
    'economic_only_original_cap':.10,'reference_policy':'Original 26fold strict H3 validated',
    'note':'Mechanism-only perturbation; future return is not used to choose weights; '+
           'non-10% cap rows have no price-based economic performance by design.'},OUT/'MECH15_MANIFEST.json')
print('Notebook15 complete',len(r),'date-cap-gate tests at',OUT)
