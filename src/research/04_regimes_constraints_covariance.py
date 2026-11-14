# %% CELL: FROZEN BASELINE AND PARAMETER AUDIT
A=load_inputs(strict=True);E=ResearchEngine(A,strict=True)
OUT=output_dir('04_REGIMES_AND_OPTIMIZER')
E.reference_gate(n_sample=12,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
SHARD=[int(x) for x in os.getenv('RA_FOLDS','').split(',') if x.strip()] or None
RUN_GRID=bool(int(os.getenv('RA_04_RUN_GATE_TAU_GRID','1')))
models,_=prepare_fold_return_mappers(E)
q_models,_=fit_quantile_calibrators(E)
qtable=apply_q75(add_expected_u(E),q_models)
magU={pd.Timestamp(dt):g.set_index('ticker').U_q75 for dt,g in qtable.groupby('dt')}
# Only training/calibration sample defines the magnitude threshold.
mag_threshold={}
for fid,(cal,sel) in E.validated_folds.items():
    mag_threshold[fid]=float(np.quantile(cal.rank_error_abs.dropna(),.75))

# %% CELL: GATE / BURDEN / PENALTY / COVARIANCE / LAMBDA / CAP
# The intent is EXPLORATORY sensitivity on previously viewed 2019-2025 OOS.
GATES=['paper','always','burden','vix_burden','vix_or_burden','no_gate']
SHAPES=['quadratic','linear','cubic','softplus']
CAPS=[.10,.12,.15,.20]
COVS=['ledoit_wolf','sample','diagonal','ewma','factor_shrink']
LAMBDA_GRID=[2.,5.,10.,20.,50.]
RETURN_MAPS=['rank_z','raw_H1_ridge','raw_H3_ridge']
metrics=[];all_ret={};all_weights={}

# Note: burden measures the *original selected Top20*, not 50-stock full-universe.
def burden_score(ctx):
    u=ctx.candidate.deep_u_pct.to_numpy(float)
    return float(np.clip(((u>.75).mean()-.10)/.30,0,1))
def get_gate(ctx,gate_name,threshold=.8):
    v=interval_gate(ctx.vix_pct,threshold)
    b=burden_score(ctx)
    return {'paper':v,'always':1.,'burden':b,'vix_burden':v*b,
            'vix_or_burden':max(v,b),'no_gate':0.}[gate_name]

def policy(ctx,mapper='rank_z',gate='paper',shape='quadratic',tau=.75,cap=.10,
           covmodel='ledoit_wolf',covh='H1',lambda0=10.,use_magnitude=False,
           haircut=True,robust=True):
    c=ctx if covmodel=='ledoit_wolf' and covh=='H1' else E.context(ctx.dt,covariance=covmodel,horizon=covh)
    p=c.prm;u=c.candidate.deep_u_pct.to_numpy(float)
    m=get_gate(c,gate)
    if use_magnitude:
        v=magU[c.dt].reindex(c.tickers).to_numpy(float)
        ref=mag_threshold[c.fid]
        d=np.clip(np.maximum(0,v-ref)/max(ref,1e-6),0,1)**2
    else:d=penalty(u,tau,shape)
    alpha=mapped_alpha(c,models,mapper)
    scale=c.scale if mapper=='rank_z' else max(float(np.std(alpha)),1e-6)
    if haircut:alpha=alpha-float(p['lcb_kappa'])*scale*m*d
    lam=float(lambda0)*(1+float(p['vix_gamma'])*interval_gate(c.vix_pct))
    strength=float(p['robust_kappa']) if robust else 0.
    w=E.solver.solve(alpha,c.C,lam,cap=cap,tail=d,robust=strength,scale=scale,M=m)
    return pd.Series(w,index=c.tickers)

def run(name,**kwargs):
    w,r=E.run(name,lambda ctx:policy(ctx,**kwargs),OUT,shard=SHARD)
    if r is not None:metrics.append({'policy':name,**decision_summary(E,w,r,E.frozen[E.frozen.method.eq('deep__lcb_vixlambda_robust')],cap=float(kwargs.get('cap',.10)))});all_ret[name]=r;all_weights[name]=w

# %% CELL: ALL GATE MECHANISMS, TAIL TYPES, CONSTANT AND MAGNITUDE PENALTIES
for gate in GATES:run('GATE__'+gate,gate=gate)
for shape in SHAPES:run('TAIL_SHAPE__'+shape,shape=shape)
run('MAGNITUDE_CALIBRATED_U',use_magnitude=True)
run('HAIRCUT_ONLY',haircut=True,robust=False)
run('ROBUST_ONLY',haircut=False,robust=True)
run('NO_RELIABILITY',haircut=False,robust=False)
for coeff in LAMBDA_GRID:run('LAMBDA_'+str(int(coeff)),lambda0=coeff)
for cap in CAPS:run('CAP_'+str(cap).replace('.','p'),cap=cap)
# %% CELL: COVARIANCE AND HORIZON ALIGNMENT
for cov in COVS:
  run('COV_H1__'+cov,covmodel=cov,covh='H1')
  # H3 covariance built ONLY from periods with matured exits prior to decision
  run('COV_H3__'+cov,covmodel=cov,covh='H3')
  run('COV_H3_SCALED_LAMBDA__'+cov,covmodel=cov,covh='H3',lambda0=10./3.)
for mapper in RETURN_MAPS:
  for c in ['H1','H3']:
    run('MAPPER_HOR_COV__'+mapper+'__'+c,mapper=mapper,covh=c)
# %% CELL: COMPLETE 5x5 VIX GATE AND U-TAIL TAU GRID
if RUN_GRID:
    for gate in (.70,.75,.80,.85,.90):
      for tau in (.65,.70,.75,.80,.85):
        key=f'GATE_TAU__VIX{int(gate*100)}__TAIL{int(tau*100)}'
        def chooser(ctx,gate=gate,tau=tau):
          c=ctx;p=c.prm;u=c.candidate.deep_u_pct.to_numpy(float)
          M=interval_gate(c.vix_pct,gate);d=penalty(u,tau)
          # Risk-aversion VIX gate and reliability gate both use varied VIX cutoff,
          # replicating original 25-cell sensitivity rather than a hybrid.
          a=c.canonical()-float(p['lcb_kappa'])*c.scale*M*d
          lam=10*(1+float(p['vix_gamma'])*M)
          w=E.solver.solve(a,c.C,lam,cap=.10,tail=d,robust=float(p['robust_kappa']),scale=c.scale,M=M)
          return pd.Series(w,index=c.tickers)
        w,r=E.run(key,chooser,OUT,shard=SHARD)
        if r is not None:metrics.append({'policy':key,**decision_summary(E,w,r)});all_ret[key]=r
# %% CELL: MAIN RESULT TABLES AND ATTRIBUTION
if metrics:
    table=pd.DataFrame(metrics).sort_values('sharpe',ascending=False)
    save(table,OUT,'01_REGIME_SHAPE_COV_CAP_METRICS.csv')
    return_table={'FROZEN_OURS':E.reference_returns(),**all_ret}
    save(pooled_performance(return_table),OUT,'02_ALL_MODELS_STATIC_COST_SWEEP.csv')
    for key in ['GATE__always','GATE__burden','MAGNITUDE_CALIBRATED_U','COV_H3__ledoit_wolf']:
        if key in all_weights:
            res=compare_weights(all_weights[key],E.frozen[E.frozen.method.eq('deep__lcb_vixlambda_robust')])
            save(res,OUT,'03_ACTIVE_SHARE__'+key+'.csv')
    print(table[['policy','sharpe','annual_volatility_phase','maxdd_worst_phase','n_at_cap_mean']].to_string(index=False))
evidence_card('04_regimes_constraints',OUT,A,extra={'n_complete_policies':len(metrics),
 'preexisting_gate_tau':'grid was previously run; current rerun is provenance-locked, not parameter selection',
 'conditional_burden_definition':'predeclared fraction of original Top20 U>75th percentile',
 'h3_cov_label_maturity_filter':'future_exit_date_3d strictly before decision dt'})
