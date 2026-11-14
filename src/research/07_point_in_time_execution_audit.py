# %% CELL: CHRONOLOGICAL INFORMATION RELEASE / VENDOR PROVENANCE AUDIT
A=load_inputs(strict=True);E=ResearchEngine(A,strict=True)
OUT=output_dir('07_PIT_EXECUTION_AUDIT')
E.reference_gate(n_sample=8,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
# Only attached Kaggle sources can prove PIT membership, News availability and fills.
security=os.getenv('RA_SECURITY_MASTER_CSV','').strip()
feature_clock=os.getenv('RA_FEATURE_CLOCK_CSV','').strip()
execution=os.getenv('RA_EXECUTION_LEDGER_CSV','').strip()
# %% CELL: MATURITY CHECKS (NO FUTURE TARGET IN PREDECISION FORECAST)
clock=A.panel[['dt','ticker','future_entry_date_3d','future_exit_date_3d','future_ret','future_ret_3d']].copy()
clock['h3_exit_before_signal']=(clock.future_exit_date_3d<=clock.dt)
clock['h3_after_signal']=(clock.future_exit_date_3d>clock.dt)
assert int(clock.h3_exit_before_signal.sum())==0,'Future label timestamps inconsistent'
# From target-side future_ret at signal date s, forward H1 realization is next session s+1.
calendar_dates=np.array(sorted(A.panel.dt.unique()),dtype='datetime64[ns]')
nextdate={pd.Timestamp(calendar_dates[i]):pd.Timestamp(calendar_dates[i+1]) for i in range(len(calendar_dates)-1)}
A.panel['h1_release_dt']=A.panel.dt.map(nextdate)
rows=[]
for dt in A.calendar.dt:
    dt=pd.Timestamp(dt)
    histdates=A.hist.loc[A.hist.index<dt].tail(126).index
    if len(histdates)==0:continue
    latest=pd.Timestamp(histdates[-1])
    matured=nextdate.get(latest,pd.NaT)
    rows.append({'decision_dt':dt,'latest_source_signal_dt':latest,'h1_label_maturity_dt':matured,
       'matured_by_after_close':bool(pd.notna(matured) and matured<=dt),
       'matured_by_before_close':bool(pd.notna(matured) and matured<dt),
       'label_source':'future_ret, derived from next open-to-close'})
save(pd.DataFrame(rows),OUT,'01_H1_COVARIANCE_LABEL_CLOCK.csv')
# H3 matured covariance prototype is in Notebook 04 (H3_COV); no paper baseline alteration.
# %% CELL: POINT-IN-TIME UNIVERSE MEMBERSHIP
provenance=[]
if security:
    sm=pd.read_csv(security)
    require(sm,['dt','ticker','point_in_time_eligible'],'security master')
    sm['dt']=norm(sm.dt);sm['ticker']=sm.ticker.astype(str)
    unique(sm,['dt','ticker'],'security master')
    m=A.oos[['dt','ticker']].merge(sm,on=['dt','ticker'],how='left',validate='one_to_one')
    unverified=m.point_in_time_eligible.isna().sum()
    invalid=(m.point_in_time_eligible==False).sum()
    save(pd.DataFrame([{'n_stockdates':len(m),'n_without_source_PIT_eligibility':unverified,
      'n_ineligible_universe_rows':invalid}]),OUT,'02_SECURITY_MASTER_VERIFICATION.csv')
    if unverified or invalid:
        provenance.append({'issue':'Historical eligibility and delisting','status':'VIOLATIONS_OR_MISSING',
          'evidence':'02_SECURITY_MASTER_VERIFICATION.csv','comment':'Do not claim PIT survival-safe universe'})
    else:provenance.append({'issue':'Historical eligibility and delisting','status':'USER_SUPPLIED_SOURCE_COVERAGE_PASS',
          'evidence':'02_SECURITY_MASTER_VERIFICATION.csv','comment':'Completeness/vendor history still requires independent audit'})
else:provenance.append({'issue':'Historical eligibility and delisting','status':'UNVERIFIED',
                         'evidence':'','comment':'No point-in-time security master attached'})
# %% CELL: NEWS / FEATURE TIMESTAMP AVAILABILITY
if feature_clock:
    fc=pd.read_csv(feature_clock)
    require(fc,['dt','ticker','feature','available_timestamp','decision_timestamp'],'feature clock')
    fc['available_timestamp']=pd.to_datetime(fc.available_timestamp,utc=True)
    fc['decision_timestamp']=pd.to_datetime(fc.decision_timestamp,utc=True)
    fc['late']=fc.available_timestamp>fc.decision_timestamp
    save(fc.groupby('feature').agg(rows=('late','size'),late_records=('late','sum')).reset_index(),
         OUT,'03_NEWS_AND_FEATURE_TIMESTAMP_AUDIT.csv')
    provenance.append({'issue':'News / feature timing','status':'SAMPLED_ROWS_CHECKED_ONLY' if not fc.late.any() else 'TIMESTAMP_VIOLATIONS',
         'evidence':'03_NEWS_AND_FEATURE_TIMESTAMP_AUDIT.csv','comment':'Only covered rows and sources were verified'})
else:provenance.append({'issue':'News / feature timing','status':'UNVERIFIED','evidence':'',
                        'comment':'Aggregated indicators cannot prove actual source publication/processing timestamps'})
# %% CELL: TRUE TURNOVER VS TARGET ROTATION (DO NOT MISLABEL)
# Full H3 target weights cycle over three sleeves. Rotation is NOT broker turnover.
w=A.frozen[A.frozen.method.eq('deep__lcb_vixlambda_robust')][['dt','ticker','weight']].copy()
w['phase']=w.dt.map(A.calendar.set_index('dt').phase.to_dict())
turn=[]
for p,z in w.groupby('phase'):
    previous=None
    for dt,g in z.groupby('dt',sort=True):
       cur=g.set_index('ticker').weight
       if previous is not None:
         names=previous.index.union(cur.index)
         rotation=.5*(cur.reindex(names,fill_value=0)-previous.reindex(names,fill_value=0)).abs().sum()
         turn.append({'dt':dt,'phase':p,'target_weight_rotation_not_fills':rotation,
                      'gross_rebalance_L1_not_fills':rotation*2})
       previous=cur
save(pd.DataFrame(turn),OUT,'04_TARGET_ROTATION_PROXY.csv')
if execution:
    ledger=pd.read_csv(execution)
    require(ledger,['dt','ticker','side','quantity','fill_price','fee_paid','phase'],'execution ledger')
    if (ledger.fill_price<=0).any() or (ledger.quantity<0).any():raise AssertionError('Invalid recorded fills')
    # Dollar turnover requires rowwise product quantity*fill price, not quantity alone.
    ledger['fill_notional']=ledger.quantity*ledger.fill_price
    actual=ledger.groupby(['dt','phase']).agg(dollar_notional=('fill_notional','sum'),actual_fees=('fee_paid','sum'),n_fills=('ticker','size')).reset_index()
    save(actual,OUT,'05_ACTUAL_EXECUTION_AGGREGATE.csv')
    provenance.append({'issue':'Observed turnover and trading costs','status':'PARTIAL_USER_LEDGER_VERIFIED',
       'evidence':'05_ACTUAL_EXECUTION_AGGREGATE.csv',
       'comment':'Dollar trading flow and fees derived from attached fills; needs consistent AUM and NAV to estimate basis points'})
else:provenance.append({'issue':'Observed turnover and trading costs','status':'UNVERIFIED',
                        'evidence':'04_TARGET_ROTATION_PROXY.csv','comment':'No executed fill ledger; original 6bp full liquidation is hypothetical'})
# %% CELL: REPORT EVIDENCE BLOCKERS
provenance.append({'issue':'Original labels in historical covariance','status':'TIMING_AUDITED_VENDOR_CLOCK_UNVERIFIED',
                   'evidence':'01_H1_COVARIANCE_LABEL_CLOCK.csv',
                   'comment':'Need exact adjusted price release timestamp at market decision cutoff'})
save(pd.DataFrame(provenance),OUT,'06_PROVENANCE_AND_CAVEAT_REGISTER.csv')
evidence_card('07_pit_execution',OUT,A,extra={'provenance':provenance,
 'paper_mvo_h3_three_nonoverlapping_sleeves':'REFERENCE REPRODUCED',
 'no_unseen_test_data_2019_2025':True})
print(pd.DataFrame(provenance).to_string(index=False))
