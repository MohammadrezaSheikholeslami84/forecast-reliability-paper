# %% CELL: BASE CONTRACT AND OPTIONAL CPU SHARDS
A=load_inputs(strict=True);E=ResearchEngine(A,strict=True)
OUT=output_dir('03_SELECTION_ALLOCATION_AND_PAPERS')
E.reference_gate(n_sample=10,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
OFFICIAL_OURS_SR=phase_sharpe(E.reference_returns())
SHARD=[int(x) for x in os.getenv('RA_FOLDS','').split(',') if x.strip()] or None
MODE=os.getenv('RA_03_MODE','all').lower()  # all, factorial, controls, placebo, longshort
assert MODE in ('all','factorial','controls','placebo','longshort')
# The historical U follows the Liu idea, not its exact 25-year long-short data protocol.
old_u=historical_error_quantiles(E,min_n=12,window=126,tau=.75)
liu_by_date={pd.Timestamp(dt):g.set_index('ticker') for dt,g in old_u.groupby('dt')}
vol=A.oos[['dt','ticker']].merge(A.panel[['dt','ticker','vol_20d']],on=['dt','ticker'],validate='one_to_one')
vol['vol_pct']=vol.groupby('dt').vol_20d.rank(pct=True,method='average')
vol_by_date={pd.Timestamp(dt):g.set_index('ticker') for dt,g in vol.groupby('dt')}
models,mp_audit=prepare_fold_return_mappers(E)
portfolio_results={};weight_results={}
# %% CELL: ALL SELECTORS, ALLOCATORS AND CONTROLS
# 'score + Ours' reproduces original paper when selection and context identical.
SELECTORS={'score':('score',0.),'LCB_025':('lcb',.25),'LCB_050':('lcb',.50),
           'UAR':('uar',0.),'LUS':('lus',0.),'OPTIMISTIC_025':('optimistic',.25)}
ALLOCATORS=['VIX','OURS','ETCIL_UA','CS_HALF','VOL_PROXY','EXTREMITY_PROXY',
            'HIST_RESIDUAL','OPTIMISTIC_U','CONSERVATIVE_U','RELIABILITY_ALWAYS_ON',
            'NO_HAIRCUT_ROBUST_ONLY','HAIRCUT_ONLY']

# Return-scale controls separately, not one mixed competitor.
RETURN_INPUTS=['rank_z','rank_H1_ridge','raw_H1_ridge','rank_H3_ridge']

def decide(ctx,selector='score',allocation='OURS',mapper='rank_z',conf=.25):
    if selector=='score':c=ctx
    else:
        names=E.selection(ctx.full_day,kind=SELECTORS[selector][0],strength=SELECTORS[selector][1],n=20)
        c=E.context(ctx.dt,selection_names=names)
    u=c.candidate.deep_u_pct.to_numpy(float)
    M=interval_gate(c.vix_pct);p=c.prm
    mu=mapped_alpha(c,models,mapper)
    scale=(c.scale if mapper=='rank_z' else max(float(np.std(mu)),1e-6))
    tail=penalty(u);gamma=float(p['vix_gamma']);lam=10*(1+gamma*M)
    k=float(p['lcb_kappa']);r=float(p['robust_kappa'])
    if allocation=='VIX':pass
    elif allocation=='OURS':mu=mu-k*scale*M*tail
    elif allocation=='ETCIL_UA':
        # Etcil-inspired; percentile confidence 0.1..0.9, positives only
        confidence=.1+.8*(1-u)
        mu=np.maximum(mu,0)*confidence+np.minimum(mu,0)
        M=0.;r=0.;k=0.  # Do not claim equivalent to original Etcil training
    elif allocation=='CS_HALF':mu=np.maximum(mu,0)*.5+np.minimum(mu,0);r=0.;M=0.
    elif allocation=='VOL_PROXY':
        volpct=vol_by_date[c.dt].reindex(c.tickers).vol_pct.to_numpy(float)
        tail=penalty(volpct);mu=mu-k*scale*M*tail
    elif allocation=='EXTREMITY_PROXY':
        day=E.day_oos[c.dt]
        ss=(day.deep_score-.5).abs().rank(pct=True,method='average')
        tail=penalty(ss.reindex(c.tickers).to_numpy(float));mu=mu-k*scale*M*tail
    elif allocation=='HIST_RESIDUAL':
        u=liu_by_date[c.dt].reindex(c.tickers).historical_u_pct.to_numpy(float)
        tail=penalty(u);mu=mu-k*scale*M*tail
    elif allocation=='OPTIMISTIC_U':mu=mu+k*scale*M*tail;r=0.
    elif allocation=='CONSERVATIVE_U':mu=mu-k*scale*M*tail;r=0.
    elif allocation=='RELIABILITY_ALWAYS_ON':M=1.;lam=10*(1+gamma*interval_gate(c.vix_pct));mu=mu-k*scale*tail
    elif allocation=='NO_HAIRCUT_ROBUST_ONLY':pass
    elif allocation=='HAIRCUT_ONLY':mu=mu-k*scale*M*tail;r=0.
    else:raise KeyError(allocation)
    robust=(r if allocation in ('OURS','VOL_PROXY','EXTREMITY_PROXY','HIST_RESIDUAL','RELIABILITY_ALWAYS_ON','NO_HAIRCUT_ROBUST_ONLY') else 0.)
    w=E.solver.solve(mu,c.C,lam,cap=.1,tail=tail,robust=robust,scale=scale,M=M)
    return pd.Series(w,index=c.tickers)

# %% CELL: (ETCIL) SELECTION x ALLOCATION FACTORIAL: 6 x 2
if MODE in ('all','factorial'):
  for s in SELECTORS:
    for a in ('VIX','OURS'):
      tag='FACTORIAL__'+s+'__'+a
      w,r=E.run(tag,lambda ctx,s=s,a=a:decide(ctx,s,a,'rank_z'),OUT,shard=SHARD)
      if r is not None:portfolio_results[tag]=r;weight_results[tag]=w
  keys={k:v for k,v in portfolio_results.items() if k.startswith('FACTORIAL__')}
  required=['FACTORIAL__score__VIX','FACTORIAL__score__OURS',
            'FACTORIAL__LCB_025__VIX','FACTORIAL__LCB_025__OURS']
  missing=[k for k in required if k not in keys]
  if missing:
    save(pd.DataFrame({'missing_required_arm':missing}),OUT,'01_FACTORIAL_UNAVAILABLE_ARMS.csv')
    print('FACTORIAL 2x2 NOT ESTIMABLE; missing:',missing)
  else:
    df=keys['FACTORIAL__score__VIX'][['dt','phase','net']].rename(columns={'net':'A'}).set_index(['dt','phase'])
    mapping={'B':'FACTORIAL__score__OURS','C':'FACTORIAL__LCB_025__VIX','D':'FACTORIAL__LCB_025__OURS'}
    for name,k in mapping.items():df=df.join(keys[k].set_index(['dt','phase'])[['net']].rename(columns={'net':name}),validate='one_to_one')
    df=df.reset_index();df['selection_increment_C_A']=df.C-df.A
    df['allocation_increment_B_A']=df.B-df.A
    df['interaction_D_C_minus_B_A']=(df.D-df.C)-(df.B-df.A)
    save(df,OUT,'01_2x2_INTERACTION_PERIOD_RETURNS.csv')
    save(pd.DataFrame([{'contrast':'selection_C-A','delta_avg_h3':df.selection_increment_C_A.mean()},
       {'contrast':'allocation_B-A','delta_avg_h3':df.allocation_increment_B_A.mean()},
       {'contrast':'interaction','delta_avg_h3':df.interaction_D_C_minus_B_A.mean()}]),OUT,'02_FACTORIAL_MEAN_EFFECTS.csv')
# %% CELL: ETCIL / LIU / CHO DECISION CONTROLS
if MODE in ('all','controls'):
  for mapper in RETURN_INPUTS:
    for a in ALLOCATORS:
      tag='CONTROL__'+mapper+'__'+a
      w,r=E.run(tag,lambda ctx,mapper=mapper,a=a:decide(ctx,'score',a,mapper),OUT,shard=SHARD)
      if r is not None:portfolio_results[tag]=r;weight_results[tag]=w
# %% CELL: CHO NOISE / PERMUTED UNCERTAINTY, ORACLE (NONTRADEABLE)
# Never confuse an oracle future-error policy with deployable performance.
if MODE in ('all','placebo'):
  for rep in range(int(os.getenv('RA_03_PLACEBO_REPS','99'))):
    tag=f'CHO_CONDITIONAL_SHUFFLE_{rep:03d}'
    def placebo(ctx,rep=rep):
      u=ctx.candidate.deep_u_pct.to_numpy(float).copy()
      score=np.abs(ctx.candidate.deep_score.to_numpy(float)-.5)
      volp=vol_by_date[ctx.dt].reindex(ctx.tickers).vol_pct.to_numpy(float)
      sb=pd.qcut(pd.Series(score).rank(method='first'),2,labels=False).to_numpy()
      vb=pd.qcut(pd.Series(volp).rank(method='first'),2,labels=False).to_numpy()
      rng=np.random.default_rng(SEED+int(ctx.dt.strftime('%Y%m%d'))+rep*10007)
      for group in np.unique(sb*2+vb):
         ix=np.flatnonzero(sb*2+vb==group)
         if len(ix)>=2:u[ix]=rng.permutation(u[ix])
      p=ctx.prm;M=interval_gate(ctx.vix_pct);d=penalty(u)
      a=ctx.canonical()-float(p['lcb_kappa'])*ctx.scale*M*d
      lam=10*(1+float(p['vix_gamma'])*M)
      w=E.solver.solve(a,ctx.C,lam,tail=d,robust=float(p['robust_kappa']),scale=ctx.scale,M=M)
      return pd.Series(w,index=ctx.tickers)
    w,r=E.run(tag,placebo,OUT,shard=SHARD)
    if r is not None:portfolio_results[tag]=r
  # Oracle from realized forward error: strictly post-hoc, no backtest claim
  deep_oos=E.a.deep_oos.set_index(['dt','ticker'])
  def oracle(ctx):
    ii=pd.MultiIndex.from_product([[ctx.dt],ctx.tickers],names=['dt','ticker'])
    values=deep_oos.reindex(ii).rank_error_abs.to_numpy(float)
    u=pd.Series(values).rank(pct=True,method='average').to_numpy()
    d=penalty(u);p=ctx.prm;M=interval_gate(ctx.vix_pct)
    alpha=ctx.canonical()-float(p['lcb_kappa'])*ctx.scale*M*d
    lam=10*(1+float(p['vix_gamma'])*M)
    w=E.solver.solve(alpha,ctx.C,lam,tail=d,robust=float(p['robust_kappa']),scale=ctx.scale,M=M)
    return pd.Series(w,index=ctx.tickers)
  w,r=E.run('ORACLE_FUTURE_ERROR_NONTRADEABLE',oracle,OUT,shard=SHARD)
  if r is not None:portfolio_results['ORACLE_FUTURE_ERROR_NONTRADEABLE']=r
# %% CELL: LIU LONG-SHORT (ALTERNATE LEVERAGE/PORTFOLIO, NOT DIRECTLY MATCHED TO MVO)
if MODE in ('all','longshort'):
    records=[]
    # Liu-inspired, not a literal monthly-finance replication. The paper's
    # crucial distinction is separate optimistic long and pessimistic short
    # scores (mu+q for longs, mu-q for shorts), not a single score for both.
    for rule in ['POINT','LIU_BOUNDS','REVERSE_BOUNDS']:
      for coeff in [0.,.1,.25,.5]:
        if rule=='POINT' and coeff!=0:continue
        tag=f'LIU_LONGSHORT__{rule}__{coeff:.2f}'
        dates=[]
        for day in A.calendar.itertuples():
          dt=pd.Timestamp(day.dt)
          if dt not in E.h3_archive_dates:continue  # same funded official H3 sleeve calendar
          all_day=E.day_oos[dt]
          mu=all_day.deep_score.to_numpy(float)-.5
          q=liu_by_date[dt].reindex(all_day.ticker).historical_q.to_numpy(float)
          assert np.isfinite(q).all()
          if rule=='POINT':longscore=mu;shortscore=mu
          elif rule=='LIU_BOUNDS':longscore=mu+coeff*q;shortscore=mu-coeff*q
          else:longscore=mu-coeff*q;shortscore=mu+coeff*q
          tickers=all_day.ticker.to_numpy()
          longix=np.argsort(-longscore,kind='stable')[:10]
          remaining=np.array([i for i in range(len(tickers)) if i not in set(longix)])
          shortix=remaining[np.argsort(shortscore[remaining],kind='stable')[:10]]
          long=tickers[longix];short=tickers[shortix]
          if len(short)!=10 or set(long)&set(short):raise AssertionError('Long/short selection infeasible')
          r3=E.ret3.reindex(pd.MultiIndex.from_product([[dt],np.r_[long,short]],names=['dt','ticker']))
          if r3.isna().any():raise AssertionError('Long-short return missing, no silent pruning')
          gross=float(r3.iloc[:10].mean()-r3.iloc[10:].mean())
          dates.append({'dt':dt,'phase':day.phase,'gross':gross,'net':gross-.0012,
                        'rule':tag,'leverage':2.,'roundtrip_bp_for_gross_2':12})
        p=pd.DataFrame(dates)
        save(p,OUT,tag+'_RETURNS.csv');portfolio_results[tag]=p.assign(strategy=tag)
# %% CELL: COMBINED ECONOMIC METRICS / STATIC COST GRID
if portfolio_results:
  allmetrics=[];ref=E.reference_returns()
  for key,ret in portfolio_results.items():
    m=metrics_return(ret.net,ret.phase)
    w=weight_results.get(key)
    if w is not None:m.update(decision_summary(E,w,ret,E.frozen[E.frozen.method.eq('deep__lcb_vixlambda_robust')]))
    allmetrics.append({'strategy':key,'research_only':key.startswith('ORACLE_'),
        'long_short_not_comparable':key.startswith('LIU_LONGSHORT'),**m})
  tab=pd.DataFrame(allmetrics).sort_values('sharpe',ascending=False)
  save(tab,OUT,'03_ALL_STRATEGY_ECONOMIC_METRICS.csv')
  print(tab[['strategy','sharpe','annual_mean_return_phase','maxdd_worst_phase']].head(35).to_string(index=False))
  # Exclude leveraged long-short and nontradable oracles from main comparison
  comparable={k:v for k,v in portfolio_results.items() if not k.startswith(('LIU_LONGSHORT','ORACLE_'))}
  comparable['FROZEN_OURS']=ref
  if len(comparable)>1:
    grid=pooled_performance(comparable)
    save(grid,OUT,'04_ROUNDTRIP_COST_SWEEP.csv')
  else:
    print('No comparable cost sweep: frozen reference only')
  placebo=tab[tab.strategy.str.startswith('CHO_CONDITIONAL_SHUFFLE')]
  if len(placebo)>0:
    save(pd.DataFrame([{'n_permutations':len(placebo),'mean_null_sr':placebo.sharpe.mean(),
       'real_ours_sr':OFFICIAL_OURS_SR,
       'randomization_one_sided_p':(1+sum(placebo.sharpe>=OFFICIAL_OURS_SR))/(len(placebo)+1)}]),OUT,
       '05_CHO_PORTFOLIO_PLACEBO_INFERENCE.csv')
evidence_card('03_selection_allocation_papers',OUT,A,extra={'mode':MODE,
  'shard':SHARD,'strategies_complete':len(portfolio_results),
  'oracle':'LOOKAHEAD NONTRADEABLE','liu_longshort':'DIFFERENT leverage and costs; exploratory only',
  'etcil':'method adaptation with original rank-derived alpha, not exact replication'})

atomic_json({'protocol':OFFICIAL_H3_PROTOCOL,'economic_clock':'XNYS_NEXT_OPEN_THIRD_SESSION_ADJ_CLOSE',
             'paper_sharpe_different_protocol':PAPER_SHARPE,'tournament_sharpe_ARCHIVE_ONLY':FROZEN_SHARPE},
            OUT/'07_EVALUATION_PROTOCOL_LIMITATIONS.json')
