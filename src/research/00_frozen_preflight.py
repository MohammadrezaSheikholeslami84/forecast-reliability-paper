# %% CELL: INPUT AND FROZEN REPRODUCTION GATES
# %% CELL: INPUT AND FROZEN REPRODUCTION GATES
A=load_inputs(strict=True)
OUT=output_dir('00_FROZEN_INPUT_AUDIT')
# Diagnostic export before numerical fidelity verification, so the VIX
# provenance/count remains inspectable even if the optimizer reproduces poorly.
_vix_diag=A.calendar[['dt','fold_id','vix_pct','gate','phase']].copy()
save(_vix_diag,OUT,'00_PIT_VIX_GATE_DIAGNOSTIC.csv')
print('[PRE-FIDELITY VIX AUDIT] active dates:',int(_vix_diag.gate.gt(0).sum()),
      '/ total:',len(_vix_diag))
E=ResearchEngine(A,strict=True)
checks,locked,sr=E.reference_gate(n_sample=int(os.getenv('RA_FIDELITY_DATES','20')),atol=1e-4)
save(checks,OUT,'01_FROZEN_MVO_WEIGHT_REPRO.csv')
save(pd.DataFrame([E.fidelity_provenance]),OUT,'01B_FROZEN_FIDELITY_PROVENANCE.csv')
save(locked,OUT,'02_FROZEN_MATCHED_H3_RETURNS.csv')
save(E.h3_excluded,OUT,'00C_ORIGINAL_H3_EXCLUDED_SIGNALS.csv')
save(E.h3_clock,OUT,'00D_ORIGINAL_H3_REBUILT_TRADE_CLOCK.csv')
print('[ORIGINAL H3 EXACT] archived periods:',len(E.archived_h3),'signal dates:',len(E.calendar),
      'reconstructed SR:',sr,'archive SR:',E.fidelity_provenance['archived_h3_sharpe'])
save(pd.DataFrame([{'model':'FROZEN_OURS',**metrics_return(locked.net,locked.phase)}]),OUT,'03_FROZEN_METRICS.csv')
print('TOURNAMENT replay PASS; matched H3 mean-of-phase Sharpe:',sr)
print('PAPER published H3 Sharpe (different original Notebook09/weights):',PAPER_SHARPE)
print('PROVENANCE WARNING: no paper-relative delta is valid from Tournament data A+B+C.')
# %% CELL: PROVENANCE, CORRECTNESS, HORIZON CLOCK
r=[]
for fid,(ca,se) in sorted(E.validated_folds.items()):
    oos=A.oos[A.oos.fold_id.eq(fid)]
    r.append({'fold_id':fid,'calib_last':str(ca.dt.max().date()),'select_first':str(se.dt.min().date()),
      'select_last':str(se.dt.max().date()),'oos_first':str(oos.dt.min().date()),
      'n_calib':len(ca),'n_select':len(se),'n_test':len(oos),
      'chronology_pass':bool(ca.dt.max()<se.dt.min()<oos.dt.min())})
save(pd.DataFrame(r),OUT,'04_CHRONOLOGY_FOLD_AUDIT.csv')
cal=A.calendar;pool_sizes=[]
for row in cal.itertuples():
  pool_sizes.append({'dt':row.dt,'fold_id':row.fold_id,'pool_size':len(A.pools[(row.fold_id,row.dt)]),'vix_pct':row.vix_pct,'gate':row.gate})
save(pd.DataFrame(pool_sizes),OUT,'05_OOS_STATE_AND_POOL.csv')
price=A.panel.dropna(subset=['future_ret_3d','future_entry_adj_open_3d','future_exit_adj_close_3d']).copy()
calculated=price.future_exit_adj_close_3d/price.future_entry_adj_open_3d-1
err=(calculated-price.future_ret_3d).abs()
assert err.max()<1e-6,'H3 execution price-to-return mismatch'
priceaudit=pd.DataFrame([{'checked_rows':len(price),'max_abs_return_error':float(err.max()),
  'n_missing_entry_exit':int((A.panel.future_entry_date_3d.isna()|A.panel.future_exit_date_3d.isna()).sum()),
  'n_PIT_vendor_verified':0,
  'status':'Price arithmetic PASS; actual source availability, survivorship and news clock UNVERIFIED'}])
save(priceaudit,OUT,'06_LABEL_CLOCK_ARITHMETIC.csv')
# Freeze simple conditional bootstrap + sensitivity proof, *not* economic change
state=cal.copy();state['joint_stress']=np.where(state.gate>0,'high','low')
save(state,OUT,'07_DATE_LEVEL_STATES.csv')
# %% CELL: RESOLVED INPUT CONTRACT AND MANIFEST
manifest=evidence_card('00_frozen_preflight',OUT,A,extra={'baseline_exact':sr,'fidelity_max_abs':float(checks.max_weight_error.max()),
 'calendar_dates':len(cal),'expected_forecast_rows':len(A.oos),'folds':A.oos.fold_id.nunique(),
 'gate_active_dates':int(cal.gate.gt(0).sum()),'covariance_label_release_clock':'NOT_VENDOR_VERIFIED',
 'reuses_original_tournament_stored_weights':True,
 'published_paper_reference_unverified':PAPER_SHARPE,'fidelity_provenance':E.fidelity_provenance})
print('Audit outputs:',OUT)
print(pd.DataFrame(r).tail(3).to_string(index=False))
print('All original test dates:',len(cal),' / Gate-active:',int(cal.gate.gt(0).sum()))

# %% CELL: PROVENANCE, CORRECTNESS, HORIZON CLOCK
r=[]
for fid,(ca,se) in sorted(E.validated_folds.items()):
    oos=A.oos[A.oos.fold_id.eq(fid)]
    r.append({'fold_id':fid,'calib_last':str(ca.dt.max().date()),'select_first':str(se.dt.min().date()),
      'select_last':str(se.dt.max().date()),'oos_first':str(oos.dt.min().date()),
      'n_calib':len(ca),'n_select':len(se),'n_test':len(oos),
      'chronology_pass':bool(ca.dt.max()<se.dt.min()<oos.dt.min())})
save(pd.DataFrame(r),OUT,'04_CHRONOLOGY_FOLD_AUDIT.csv')
cal=A.calendar;pool_sizes=[]
for row in cal.itertuples():
  pool_sizes.append({'dt':row.dt,'fold_id':row.fold_id,'pool_size':len(A.pools[(row.fold_id,row.dt)]),'vix_pct':row.vix_pct,'gate':row.gate})
save(pd.DataFrame(pool_sizes),OUT,'05_OOS_STATE_AND_POOL.csv')
price=A.panel.dropna(subset=['future_ret_3d','future_entry_adj_open_3d','future_exit_adj_close_3d']).copy()
calculated=price.future_exit_adj_close_3d/price.future_entry_adj_open_3d-1
err=(calculated-price.future_ret_3d).abs()
assert err.max()<1e-6,'H3 execution price-to-return mismatch'
priceaudit=pd.DataFrame([{'checked_rows':len(price),'max_abs_return_error':float(err.max()),
  'n_missing_entry_exit':int((A.panel.future_entry_date_3d.isna()|A.panel.future_exit_date_3d.isna()).sum()),
  'n_PIT_vendor_verified':0,
  'status':'Price arithmetic PASS; actual source availability, survivorship and news clock UNVERIFIED'}])
save(priceaudit,OUT,'06_LABEL_CLOCK_ARITHMETIC.csv')
# Freeze simple conditional bootstrap + sensitivity proof, *not* economic change
state=cal.copy();state['joint_stress']=np.where(state.gate>0,'high','low')
save(state,OUT,'07_DATE_LEVEL_STATES.csv')

# %% CELL: RESOLVED INPUT CONTRACT AND MANIFEST
manifest=evidence_card('00_frozen_preflight',OUT,A,extra={'baseline_exact':sr,'fidelity_max_abs':float(checks.max_weight_error.max()),
 'calendar_dates':len(cal),'expected_forecast_rows':len(A.oos),'folds':A.oos.fold_id.nunique(),
 'gate_active_dates':int(cal.gate.gt(0).sum()),'covariance_label_release_clock':'NOT_VENDOR_VERIFIED',
 'reuses_original_stored_weights':True})
print('Audit outputs:',OUT)
print(pd.DataFrame(r).tail(3).to_string(index=False))
print('All original test dates:',len(cal),' / Gate-active:',int(cal.gate.gt(0).sum()))
