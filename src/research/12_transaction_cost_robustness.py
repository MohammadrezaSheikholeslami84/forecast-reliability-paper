# %% CELL: PREDECLARED COST PROTOCOL AND ORIGINAL H3 REPRODUCTION
# Cost sensitivity is a SCENARIO model, not observed order-level transaction data.
A=load_inputs(strict=True)
E=ResearchEngine(A,strict=True)
OUT=output_dir('12_TRANSACTION_COST_ROBUSTNESS')
E.reference_gate(n_sample=int(os.getenv('RA_COST_FIDELITY_DATES','12')),atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
COST_GRID_BP=(0.,3.,6.,12.,20.,25.,40.,50.,75.,80.,100.)
STRESS_BASE_BP=(3.,6.,12.,25.,50.)
STRESS_MULT=(1.,2.,3.,5.)
ORIGINAL_ONE_WAY_BP=3.
COST_REFERENCE='VIX'
BOOT_REPS=int(os.getenv('RA_COST12_BOOT_REPS','1500'))
BOOT_REPS=max(250,BOOT_REPS)
INCLUDE_CUBE=os.getenv('RA_COST12_INCLUDE_CUBE','0')=='1'
CUBE_METHODS=tuple(x.strip() for x in os.getenv(
    'RA_COST12_CUBE_METHODS','VIX_SCORE,CURRENT_OURS,PRE_LUS__VIX,PRE_LUS__OURS,POST_MVO_FILTER_REOPT,POST_MVO_FILTER_PROJECT').split(',') if x.strip())
PRIMARY=tuple(x.strip() for x in os.getenv('RA_COST12_PRIMARY','FROZEN_OURS').split(',') if x.strip())

# Keep fee-unit mappings explicit: bp per ONE trade vs total portfolio-period fee.
unit_rows=[
 {'paper':'Original IAFM', 'one_way_bp_per_unit_traded':3.,'full_liquidation_period_bp':6.,'note':'Long-only, fully invested, buy then liquidate at exit'},
 {'paper':'Liu (adapted long-only equivalent)', 'one_way_bp_per_unit_traded':20.,'full_liquidation_period_bp':40.,'note':'Liu actually studies a different long/short/monthly design; this is only a cost-unit conversion'},
 {'paper':'Etcil (adapted long-only equivalent)', 'one_way_bp_per_unit_traded':25.,'full_liquidation_period_bp':50.,'note':'Etcil applies 25bp to actual two-way TURNOVER, not a 50bp flat fee; only equivalent for full liquidation'},
 {'paper':'Liu gross-2 long/short hypothetical', 'one_way_bp_per_unit_traded':20.,'full_liquidation_period_bp':80.,'note':'Gross exposure 2, complete buy/sell each side; not comparable to original long-only MVO'},
]
save(pd.DataFrame(unit_rows),OUT,'00_PAPER_COST_UNIT_MAPPING.csv')

# %% CELL: PURE COST SCENARIO HELPERS, STRICT DATE ALIGNMENT
# Each period is the original exact-3-session sleeve with full liquidation.
def normalize_return_frame(df,name,ref):
    require(df,['dt','phase','gross'],name)
    q=df.copy()
    q['dt']=pd.to_datetime(q.dt,errors='raise').dt.normalize()
    if q.dt.duplicated().any():raise AssertionError(name+': duplicate dates')
    q['phase']=q.phase.astype(int)
    if len(q)!=len(ref) or set(q.dt)!=set(ref.dt):
        raise AssertionError(name+': unmatched original executed H3 calendar; cannot compare')
    jj=q[['dt','phase','gross']].merge(ref[['dt','phase']].rename(columns={'phase':'ref_phase'}),on='dt',validate='one_to_one')
    if not jj.phase.eq(jj.ref_phase).all():raise AssertionError(name+': H3 yearly phase mismatch')
    if not np.isfinite(jj.gross.to_numpy(float)).all():raise AssertionError(name+': missing/nonfinite gross returns')
    if 'entry_date' in q and 'exit_date' in q:
        vv=q[['dt','entry_date','exit_date']].copy()
        bb=ref[['dt','entry_date','exit_date']].copy()
        for z in (vv,bb):
            z['entry_date']=pd.to_datetime(z.entry_date).dt.normalize()
            z['exit_date']=pd.to_datetime(z.exit_date).dt.normalize()
        chk=vv.merge(bb,on='dt',suffixes=('_new','_old'),validate='one_to_one')
        for col in ('entry_date','exit_date'):
            if not chk[col+'_new'].eq(chk[col+'_old']).all():
                raise AssertionError(name+': original H3 price/holding clock mismatch')
    return jj[['dt','phase','gross']].sort_values('dt').reset_index(drop=True)


def net_with_fee(gross,fee_bp):
    g=np.asarray(gross,float);fee=np.broadcast_to(np.asarray(fee_bp,float),g.shape)
    if np.any(fee<0) or not np.isfinite(fee).all():raise AssertionError('Invalid transaction cost scenario')
    return g-fee/1e4


def variable_stress_fee(base_bp, multiplier, original_gate):
    gate=np.clip(np.asarray(original_gate,float),0.,1.)
    if base_bp<0 or multiplier<1:raise ValueError('nonnegative base and multiplier >= 1 required')
    return float(base_bp)*(1.+(float(multiplier)-1.)*gate)


def cost_break_even_sr(gross,ph,benchmark_sr):
    # Mean of three phase Sharpes is exactly affine in flat cost bp.
    s0=metrics_return(net_with_fee(gross,0),ph)['sharpe']
    s1=metrics_return(net_with_fee(gross,1),ph)['sharpe']
    slope=s0-s1
    if not np.isfinite(slope) or slope<=1e-12:return np.nan
    return float((s0-benchmark_sr)/slope)


def cost_row(name,frame,scenario,fee,benchmark_frame,shock_multiplier=1.,base_bp=None):
    x=net_with_fee(frame.gross,fee)
    y=net_with_fee(benchmark_frame.gross,fee)
    m=metrics_return(x,frame.phase)
    b=metrics_return(y,benchmark_frame.phase)
    return {'strategy':name,'scenario':scenario,'base_roundtrip_bp':float(np.asarray(fee).mean() if base_bp is None else base_bp),
      'stress_multiplier':float(shock_multiplier),'mean_applied_cost_bp':float(np.asarray(fee).mean()),
      'max_applied_cost_bp':float(np.asarray(fee).max()),
      'sharpe':m['sharpe'],'delta_sharpe_vs_vix_same_cost':float(m['sharpe']-b['sharpe']),
      'annual_return_phase':m['annual_mean_return_phase'],'annual_volatility_phase':m['annual_volatility_phase'],
      'maxdd_worst_phase':m['maxdd_worst_phase'],'sortino_mean_phase':m['sortino_mean_phase'],
      'es5_h3_return':m['es5_h3_return'],'ce_gamma2_period':m['ce_gamma2_period'],
      'mean_excess_h3_return_vs_vix':float(np.mean(x-y)),'n_dates':len(frame)}

# %% CELL: COLLECT PREVIOUS KAGGLE SAVED RETURNS WITHOUT RE-SOLVING ALL STRATEGIES
ours_ref=E.reference_returns()
vix_w,vix_ref=E.run('COST12_VIX',lambda ctx:E.baseline_weights(ctx,'vix'),OUT)
assert vix_ref is not None
vix_sr=phase_sharpe(vix_ref)
assert abs(vix_sr-0.9532429)<.005,'VIX-only reference differs; check original inputs'
OURS=normalize_return_frame(ours_ref,'FROZEN_OURS',ours_ref)
VIX=normalize_return_frame(vix_ref,'VIX',ours_ref)
strategies={'FROZEN_OURS':OURS,'VIX':VIX}
origins=[{'strategy':'FROZEN_OURS','source':'original frozen weights','complete':True},
         {'strategy':'VIX','source':'recomputed matched VIX-only MVO','complete':True}]
roots=[Path(s.strip()) for s in os.getenv('RA_COST12_INPUT_DIRS','').split(',') if s.strip()]
for root in roots:
    if not root.is_dir():raise FileNotFoundError(root)
    for file in sorted(root.glob('*_returns.csv')):
        name=file.name[:-len('_returns.csv')]
        if name in strategies:raise RuntimeError('Duplicate strategy '+name+'; choose one Saved Version')
        if name.startswith(('ORACLE_','LIU_LONGSHORT','CHO_CONDITIONAL_SHUFFLE')):
            origins.append({'strategy':name,'source':str(file),'complete':False,'reason':'Excluded nontradable or unmatched mechanism'})
            continue
        raw=pd.read_csv(file)
        try:
            strategies[name]=normalize_return_frame(raw,name,ours_ref)
            origins.append({'strategy':name,'source':str(file),'complete':True})
        except (ValueError,AssertionError,KeyError) as exc:
            origins.append({'strategy':name,'source':str(file),'complete':False,'reason':str(exc)[:350]})
# The 3D Cube exports FULL11__*.parquet: only use predeclared mechanisms if requested.
if INCLUDE_CUBE:
    cube_roots=[Path(s.strip()) for s in os.getenv('RA_COST12_CUBE_DIRS','').split(',') if s.strip()]
    if not cube_roots:raise RuntimeError('RA_COST12_INCLUDE_CUBE=1 requires RA_COST12_CUBE_DIRS')
    require_official_upstream_h3(cube_roots,'12 optional cube economics')
    for root in cube_roots:
        if not root.is_dir():raise FileNotFoundError(root)
        for file in sorted(root.glob('FULL11__*.parquet')):
            part=pd.read_parquet(file,columns=['dt','phase','mechanism','gross'])
            for mechanism in CUBE_METHODS:
                sub=part[part.mechanism.eq(mechanism)]
                if sub.empty:continue
                label='CUBE__'+file.stem.removeprefix('FULL11__')+'__'+mechanism
                if label in strategies:raise RuntimeError('Duplicate cube policy '+label)
                try:
                    strategies[label]=normalize_return_frame(sub,label,ours_ref)
                    origins.append({'strategy':label,'source':str(file),'complete':True})
                except (AssertionError,KeyError,ValueError) as exc:
                    origins.append({'strategy':label,'source':str(file),'complete':False,'reason':str(exc)[:350]})
save(pd.DataFrame(origins),OUT,'01_COST_STRATEGY_PROVENANCE.csv')
print('Matched H3 strategies available for costs:',len(strategies))
if len(strategies)==2:print('Baseline-only cost analysis. Add previous notebook outputs via RA_COST12_INPUT_DIRS to compare new policies.')

# %% CELL: UNIFORM FULL-LIQUIDATION COST SWEEP: 0 TO 100 BP, MATCHED VIX CONTROL
rows=[]
for name,frame in strategies.items():
    for bp in COST_GRID_BP:
        fee=np.full(len(frame),bp,float)
        rows.append(cost_row(name,frame,'STATIC_FULL_LIQUIDATION',fee,VIX))
static=pd.DataFrame(rows)
save(static,OUT,'02_STATIC_COST_GRID_0_TO_100_BP.csv')

# Ensure the same full-liquidation charge cancels from *mean return differential*,
# even though different volatilities can cause the difference in Sharpe to change.
for n,z in static.groupby('strategy'):
    if np.ptp(z.mean_excess_h3_return_vs_vix.to_numpy(float))>1e-12:
        raise AssertionError('Uniform-cost net mean difference should be unchanged: '+n)

# %% CELL: STRESS-SENSITIVE SPREAD/SLIPPAGE SCENARIOS (STYLIZED, NOT OBSERVED)
calendar=A.calendar[['dt','vix_pct','gate']].copy()
calendar['dt']=pd.to_datetime(calendar.dt).dt.normalize()
if calendar.dt.duplicated().any():raise AssertionError('Duplicate VIX calendar')
gate=VIX[['dt']].merge(calendar[['dt','gate','vix_pct']],on='dt',validate='one_to_one')
assert not gate.isna().any().any(), 'Missing historical PIT VIX state'
shock=[]
for name,frame in strategies.items():
    if not frame.dt.equals(VIX.dt):raise AssertionError('Unmatched strategy date order')
    for base_bp in STRESS_BASE_BP:
        for mult in STRESS_MULT:
            fee=variable_stress_fee(base_bp,mult,gate.gate.to_numpy(float))
            shock.append(cost_row(name,frame,'STRESS_GATE_WEIGHTED_FEES',fee,VIX,shock_multiplier=mult,base_bp=base_bp))
save(pd.DataFrame(shock),OUT,'03_STRESS_MULTIPLIED_COST_GRID.csv')

# %% CELL: BREAKEVEN COSTS, COST TO MATCH VIX@6BP; TIGHTER HISTORICAL EVIDENCE
vix6=net_with_fee(VIX.gross,6.)
benchmark_sr=metrics_return(vix6,VIX.phase)['sharpe']
break_rows=[]
for name,frame in strategies.items():
    breakeven_sr=cost_break_even_sr(frame.gross,frame.phase,benchmark_sr)
    breakeven_mean_bp=float(1e4*(frame.gross.mean()-vix6.mean()))
    break_rows.append({'strategy':name,'break_even_roundtrip_bp_sharpe_vs_vix_at_6bp':breakeven_sr,
       'break_even_roundtrip_bp_mean_return_vs_vix_at_6bp':breakeven_mean_bp,
       'interpretation':'If negative, the model cannot match benchmark at nonnegative roundtrip cost under this scenario; neither number estimates market transaction costs'})
save(pd.DataFrame(break_rows),OUT,'04_BREAK_EVEN_COST_VS_VIX_AT_6BP.csv')

# %% CELL: PAIRED PHASE-AWARE BLOCK INFERENCE, PREDECLARED FAMILY ONLY
for name in PRIMARY:
    if name not in strategies:raise KeyError('RA_COST12_PRIMARY must name an attached complete strategy: '+name)
    if name=='VIX':raise AssertionError('Do not bootstrap VIX against itself')
infer=[]
for bp in (6.,25.,40.,50.,80.,100.):
    bv=net_with_fee(VIX.gross,bp)
    for name in PRIMARY:
        xx=net_with_fee(strategies[name].gross,bp)
        d=pd.DataFrame({'dt':VIX.dt,'phase':VIX.phase,'METHOD':xx,'VIX':bv})
        tb,_=paired_bootstrap(d,'METHOD','VIX',replicates=BOOT_REPS,blocks=(12,24,36),seed=SEED+int(bp))
        tb.insert(0,'roundtrip_bp',bp);tb.insert(0,'strategy',name)
        infer.append(tb)
save(pd.concat(infer,ignore_index=True),OUT,'05_COST_SWEEP_PAIRED_BLOCK_BOOTSTRAP.csv')

# %% CELL: OPTIONAL EXECUTION LEDGER: DIAGNOSTIC ONLY, NEVER SILENTLY REWRITE H3 COSTS
ledger_path=os.getenv('RA_COST12_EXECUTION_LEDGER','').strip()
if ledger_path:
    p=Path(ledger_path)
    if not p.is_file():raise FileNotFoundError(p)
    led=pd.read_csv(p)
    require(led,['dt','ticker','side','quantity','fill_price','fee_paid'],'provided actual order fills')
    for key in ('quantity','fill_price','fee_paid'):
        led[key]=pd.to_numeric(led[key],errors='raise')
    if not (led.quantity.gt(0)&led.fill_price.gt(0)&led.fee_paid.ge(0)).all():
        raise AssertionError('Invalid observed fill data')
    led['notional']=led.quantity*led.fill_price
    led['fee_bp_trade']=10000*led.fee_paid/led.notional
    ledger_report=led.groupby('side').agg(n_trades=('ticker','size'),
       notional=('notional','sum'),fees=('fee_paid','sum'),
       median_fee_bp_trade=('fee_bp_trade','median')).reset_index()
    ledger_report['notional_weighted_fee_bp_trade']=10000*ledger_report.fees/ledger_report.notional
    save(ledger_report,OUT,'06_OBSERVED_FILL_COST_DESCRIPTIVE.csv')
    status='USER_LEDGER_PARTIAL: Fill-level fees analyzed; matching to historical H3 backtest trades and AUM not established.'
else:
    status='NO_REAL_EXECUTION_LEDGER: Actual spreads, turnover, slippage and market impact are NOT measured.'

# %% CELL: PLOT AND PROVENANCE REPORT
import matplotlib.pyplot as plt
plot=static[static.strategy.isin([x for x in PRIMARY if x in static.strategy.unique()]+['VIX'])]
fig,ax=plt.subplots(figsize=(9,5))
for name,g in plot.groupby('strategy'):
    ax.plot(g.base_roundtrip_bp,g.sharpe,marker='o',label=name)
ax.axvline(6.,linestyle='--',linewidth=1)
ax.set_xlabel('Assumed full-liquidation roundtrip cost (bp per H3 period)')
ax.set_ylabel('H3 Sharpe, mean of three phases')
ax.set_title('Fixed cost sensitivity: same returns, no retraining')
ax.legend(loc='best');fig.tight_layout();fig.savefig(OUT/'FIG01_COST_SENSITIVITY.png',dpi=170);plt.close(fig)
evidence_card('12_transaction_cost_robustness',OUT,A,extra={
 'historical_oos_reuse':'exploratory 2019-2025','baseline_one_way_bp':ORIGINAL_ONE_WAY_BP,
 'cost_grid_roundtrip_bp':list(COST_GRID_BP),'stress_multiplier':list(STRESS_MULT),
 'original_execution':'fully-liquidated independent H3 sleeves, not continuous drift-adjusted rebalancing',
 'actual_execution_status':status,
 'no_market_impact_model':'not estimable without AUM, per-asset order sizes, spread/liquidity and fill timing',
 'Etcil_comparability':'25bp*two-way turnover in source paper; 50bp is only full-liquidation equivalent',
 'Liu_comparability':'20bp per trade in source paper; 40bp full-liquidation long-only equivalent, long-short gross-2 would be 80bp'})
print('COST12 COMPLETE: scenarios',len(static),'stress scenarios',len(shock),'strategies',len(strategies))
print('True transaction-cost evidence:',status)
