# %% CELL: REUSE FROZEN KAGGLE SOURCES
A=load_inputs(strict=True);E=ResearchEngine(A,strict=True)
OUT=output_dir('01_SCORE_TO_RETURN_MVO')
_repro,_locked,_sr=E.reference_gate(n_sample=12,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
save(_repro,OUT,'00_FIDELITY.csv')
models,mapper_audit=prepare_fold_return_mappers(E,OUT,alpha_ridge=float(os.getenv('RA_CAL_RIDGE_ALPHA','1.0')))
# %% CELL: PROTOCOL AND PREDECLARED MAPPING FAMILY
# Mapping in *expected realized return units*: calibrated only using fold CALIB.
# Rank_z uses the original paper Eq. (6). Raw_z preserves predicted intervals.
MAPPERS=['rank_z','raw_z','rank_z_shrink_half','rank_z_shrink_double',
         'rank_H1_ridge','raw_H1_ridge','rank_H1_huber','raw_H1_huber',
         'rank_H1_isotonic','raw_H1_isotonic','rank_H3_ridge','raw_H3_ridge',
         'rank_H3_huber','raw_H3_huber','rank_H3_isotonic','raw_H3_isotonic']
# Default runs every registered method; shard by RA_FOLDS='0,1,2' and resume.
SHARD=[int(i) for i in os.getenv('RA_FOLDS','').split(',') if i.strip()] or None
selected=os.getenv('RA_MAPPERS','').strip()
if selected:MAPPERS=[x for x in MAPPERS if x in [y.strip() for y in selected.split(',')]]
assert MAPPERS
print('Mapping variants:',MAPPERS,'shard:',SHARD)

# %% CELL: EXACT MVO COMPARISONS (SAME TOP20, COV, VIX, COST)
ALL={}
INELIGIBLE=[]
BASE=E.frozen[E.frozen.method.eq('deep__lcb_vixlambda_robust')][['dt','ticker','weight']]
save(E.reference_returns(),OUT,'00_LOCKED_OURS_RETURNS.csv')
for kind in MAPPERS:
  for alloc in ('VIX','OURS_LEGACY_SCALE','OURS_RETURN_SCALE'):
    tag=f'{kind}__{alloc}'
    def strategy(ctx,kind=kind,alloc=alloc):
      predicted=mapped_alpha(ctx,models,kind)
      m=interval_gate(ctx.vix_pct);p=ctx.prm;d=penalty(ctx.candidate.deep_u_pct.to_numpy(float))
      lam=10*(1+float(p['vix_gamma'])*m)
      # C isolates mapping from allocation. Two Ours scales expose unit mismatch.
      if alloc=='VIX':kappa=robust=0.;pmult=0.
      else:
        kappa=float(p['lcb_kappa']);robust=float(p['robust_kappa'])
        pmult=(ctx.scale if alloc=='OURS_LEGACY_SCALE' else max(float(np.std(predicted)),1e-6))
      alpha=predicted-kappa*pmult*m*d
      w=E.solver.solve(alpha,ctx.C,lam,cap=.1,tail=d,robust=robust,scale=pmult,M=m)
      return pd.Series(w,index=ctx.tickers)
    weights,returns=E.run(tag,strategy,OUT,shard=SHARD,coverage_failure='quarantine')
    if returns is None:
      flag=OUT/(tag+'_H3_INELIGIBLE.json')
      if flag.exists():
        info=json.loads(flag.read_text())
        INELIGIBLE.append({'method':tag,'status':info['status'],
            'n_failed_dates':info['n_failed_dates'],
            'min_price_coverage':info['min_price_coverage'],
            'first_failed_date':info['first_failed_dates'][0]})
      continue
    ALL[tag]=(weights,returns)
    if len(ALL)%6==0:print('Finished',len(ALL),'complete mapping-policy variants')
# %% CELL: TABLES, DELTAS, MVO SCALING DIAGNOSTICS
save(pd.DataFrame(INELIGIBLE,columns=['method','status','n_failed_dates',
  'min_price_coverage','first_failed_date']),OUT,'01_INELIGIBLE_ARCHIVAL_STRATEGIES.csv')
print('VALID full-calendar methods:',len(ALL),'/',3*len(MAPPERS),
      '; methods quarantined due to insufficient real execution prices:',len(INELIGIBLE))
if not ALL:raise RuntimeError('No full-archival eligible strategy in 01: inspect 01_INELIGIBLE_ARCHIVAL_STRATEGIES.csv')
if ALL:
  rows=[];return_tables={'FROZEN_OURS':E.reference_returns()}
  for key,(w,r) in ALL.items():
    return_tables[key]=r
    rows.append({'method':key,**decision_summary(E,w,r,BASE)})
  summary=pd.DataFrame(rows).sort_values('sharpe',ascending=False)
  save(summary,OUT,'01_ALL_ECONOMIC_METRICS.csv')
  wide=pd.concat([v[['dt','phase','net']].rename(columns={'net':k}) for k,v in return_tables.items()],ignore_index=False)
  # Concatenation across columns with dates must be by index, not by row order.
  base=E.reference_returns()[['dt','phase','net']].rename(columns={'net':'FROZEN_OURS'}).set_index(['dt','phase'])
  for k,v in return_tables.items():
      if k!='FROZEN_OURS':base=base.join(v.set_index(['dt','phase'])[['net']].rename(columns={'net':k}),how='inner',validate='one_to_one')
  assert len(base)==len(E.archived_h3),'Unmatched original archived H3 executed calendar'
  save(base.reset_index(),OUT,'02_FULL_MATCHED_H3_RETURNS.csv')
  cost=pooled_performance(return_tables,baseline='FROZEN_OURS');save(cost,OUT,'03_STATIC_ROUNDTRIP_COST_SWEEP.csv')
  # Economic optimizer sensitivity: alpha vs covariance lambda vs penalty magnitude
  measures=[]
  for r in A.calendar.itertuples():
    ctx=E.context(r.dt)
    for kind in MAPPERS:
      v=mapped_alpha(ctx,models,kind)
      measures.append({'dt':ctx.dt,'fold_id':ctx.fid,'mapper':kind,'scale_raw_alpha_std':float(np.std(v)),
        'paper_scale':ctx.scale,'alpha_max_minus_min':float(np.ptp(v)),
        'risk_coefficient':float(10*(1+ctx.prm['vix_gamma']*interval_gate(ctx.vix_pct))),
        'fraction_at_original_cap':float(np.mean(ctx.ref_weights.reindex(ctx.tickers).fillna(0).to_numpy()>.1-1e-5))})
  save(pd.DataFrame(measures),OUT,'04_SCALE_AND_CONSTRAINT_DIAGNOSTICS.csv')
  print(summary[['method','sharpe','annual_mean_return_phase','annual_volatility_phase','maxdd_worst_phase','active_share_vs_base_mean']].to_string(index=False))
evidence_card('01_score_return',OUT,A,extra={'n_variants':len(ALL),'all_complete':len(ALL)==3*len(MAPPERS),
 'archival_ineligible_methods':len(INELIGIBLE),
 'full_archival_methods':len(ALL),
 'economic_table_scope':'ONLY variants with >=98% H3 price coverage on every archived executed date',
 'experimental':'Return-Calibration uses CALIB only; historical OOS is repeatedly inspected',
 'covariance_contract':'H1 historical covariance throughout; horizon-H3 covariance separately tested in 04'})
