# %% CELL: FROZEN DATA CONTRACT
A=load_inputs(strict=True);E=ResearchEngine(A,strict=True)
OUT=output_dir('02_UNCERTAINTY_VALIDITY')
ck,rr,sr=E.reference_gate(n_sample=8,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
print('Loaded validated reference:',sr)
# %% CELL: PIT LABELS, LINEAR q75 RECONSTRUCTION, ALEATORIC/EPISTEMIC
q_models,q_audit=fit_quantile_calibrators(E,source='sigma_T_rank',tau=.75)
save(q_audit,OUT,'01_FOLD_Q75_SLOPES.csv')
frame=add_expected_u(E)
q75=apply_q75(frame,q_models)
frame=frame.merge(q75,on=['dt','ticker','fold_id'],validate='one_to_one')
frame['reconstructed_u_pct']=frame.groupby('dt').U_q75.rank(pct=True,method='average')
raw_delta=np.abs(frame.reconstructed_u_pct-frame.deep_u_pct)
save(pd.DataFrame([{'max_pct_difference':float(raw_delta.max()),'mean_pct_difference':float(raw_delta.mean()),
 'all_slopes_positive':bool(q_audit.slope.gt(0).all()),'q75_ties_possible':bool((raw_delta>1e-9).any()),
 'caveat':'Fold-local affine q75 does not change cross-sectional ranks if positive and no floor clipping'}]),OUT,
 '02_CALIBRATED_VS_RAW_RANK_EQUIVALENCE.csv')
# %% CELL: HISTORICAL LIU-INSPIRED UNCERTAINTY (ONLY PRIOR MATURED ERRORS)
# Always calculate, do not silently substitute full-sample volatility.
hist=historical_error_quantiles(E,min_n=int(os.getenv('RA_HIST_MIN_N','12')),
    window=int(os.getenv('RA_HIST_WINDOW','126')),tau=.75)
frame=frame.merge(hist,on=['dt','ticker'],validate='one_to_one')
# This reconstructed Liu-style confidence interval is not an exact replica of Liu et al.
save(frame[['dt','ticker','fold_id','historical_q','historical_u_pct','history_n','used_pooled_fallback']],OUT,
     '03_LIU_HISTORICAL_PIT_UNCERTAINTY.parquet')
# %% CELL: VALIDITY METRICS, RISK-COVERAGE, CONDITIONAL ERROR
signals=['deep_u_pct','sigma_A_rank_pct','sigma_E_rank_pct','sigma_T_rank_pct',
        'score_extremity_pct','vol_20d_pct','historical_u_pct','reconstructed_u_pct']
pool_map={pd.Timestamp(r.dt):A.pools[(int(r.fold_id),pd.Timestamp(r.dt))] for r in A.calendar.itertuples()}
valid=[];dailies=[];curves=[]
for name in signals:
    z=daily_rank_spearman(frame.rank_error_abs,frame[name],frame.dt)
    z['signal']=name
    valid.append({'signal':name,'mean_daily_error_spearman':float(z.spearman.mean()),
        'median_daily_error_spearman':float(z.spearman.median()),
        'pct_daily_positive':float((z.spearman>0).mean()),'n_days':len(z)})
    dailies.append(z)
    for cohort,pools in [('UNIVERSE',None),('ORIGINAL_TOP20',pool_map)]:
        cv=risk_coverage(frame,name,top20_map=pools)
        cv['cohort']=cohort;curves.append(cv)
save(pd.DataFrame(valid),OUT,'04_SIGNAL_ERROR_RANKING.csv')
save(pd.concat(dailies,ignore_index=True),OUT,'05_DAILY_ERROR_SPEARMAN.parquet')
save(pd.concat(curves,ignore_index=True),OUT,'06_RISK_COVERAGE_CURVES.csv')
control=conditional_error_increment(frame,features_base=('score_extremity','vol_20d'),candidate='sigma_T_rank',target='rank_error_abs')
save(control,OUT,'07_TEMPORAL_INCREMENTAL_ERROR_REGRESSION.csv')
# %% CELL: q75 COVERAGE, PINBALL VS BASELINES
pin=[];yy=frame.rank_error_abs.to_numpy(float)
for name in ['U_q75','historical_q']:
    q=frame[name].to_numpy(float)
    loss=np.where(yy>=q,.75*(yy-q),-.25*(yy-q))
    for scope in ('UNIVERSE','ORIGINAL_TOP20'):
        gg=frame if scope=='UNIVERSE' else frame[frame.apply(lambda r:r.ticker in pool_map[pd.Timestamp(r.dt)],axis=1)]
        y=gg.rank_error_abs.to_numpy(float);qg=gg[name].to_numpy(float)
        pin.append({'signal':name,'scope':scope,'pinball':float(np.mean(np.where(y>=qg,.75*(y-qg),-.25*(y-qg)))),
                    'coverage':float(np.mean(y<=qg)),'avg_predicted_error':float(np.mean(qg)),'n':len(y)})
save(pd.DataFrame(pin),OUT,'08_Q75_COVERAGE_AND_PINBALL.csv')
# %% CELL: CONDITIONAL CHO NOISE + SHUFFLE, NO LOOKAHEAD FOR TRADEABLE INPUT
# 99 realizations, within-date score-magnitude and historical-volatility 2x2 groups.
R=int(os.getenv('RA_UQ_PERM_REPS','99'));rng=np.random.default_rng(SEED)
null=[]
for dt,g in frame.groupby('dt',sort=True):
    local=g[['rank_error_abs','deep_u_pct','score_extremity','vol_20d']].copy()
    sx=pd.qcut(local.score_extremity.rank(method='first'),2,labels=False)
    vx=pd.qcut(local.vol_20d.rank(method='first'),2,labels=False)
    labels=sx.astype(str)+'_'+vx.astype(str)
    frame.loc[g.index,'conditional_stratum']=labels
# All permutations preserve date and score-vol stratum; signal distribution unchanged.
for rep in range(R):
    sh=[]
    for dt,g in frame.groupby('dt',sort=True):
        u=g.deep_u_pct.to_numpy(float).copy()
        strata=g.conditional_stratum.to_numpy()
        for block in pd.unique(strata):
            idx=np.flatnonzero(strata==block)
            if len(idx)>1:u[idx]=rng.permutation(u[idx])
        corr=stats.spearmanr(u,g.rank_error_abs.to_numpy(float)).statistic
        if np.isfinite(corr):sh.append(corr)
    null.append({'replicate':rep,'mean_daily_spearman':float(np.mean(sh))})
shuf=pd.DataFrame(null)
actual=float(pd.DataFrame(valid).set_index('signal').loc['deep_u_pct','mean_daily_error_spearman'])
p=(1+int((shuf.mean_daily_spearman>=actual).sum()))/(R+1)
save(shuf,OUT,'09_CONDITIONAL_SIGNAL_SHUFFLE_NULL.csv')
save(pd.DataFrame([{'actual_error_spearman':actual,'null_mean':float(shuf.mean_daily_spearman.mean()),
 'p_greater_one_sided':p,'replicates':R,'null':'same-date 2x2 score-vol controlled shuffle',
 'caution':'signal-level only; portfolio-level E8 already done in previous notebooks'}]),OUT,'10_CONDITIONAL_SIGNAL_SHUFFLE_TEST.csv')
# %% CELL: REGIME-SPECIFIC DIAGNOSTICS
calendar=A.calendar[['dt','vix_pct','gate']].copy()
frame=frame.merge(calendar,on='dt',validate='many_to_one')
frame['stress']=np.where(frame.gate>0,'HIGH','LOW')
frame['in_top20']=[t in pool_map[d] for d,t in zip(frame.dt,frame.ticker)]
regimes=[]
for (stress,group),z in frame.groupby(['stress','in_top20']):
    for signame in ['deep_u_pct','historical_u_pct','sigma_A_rank_pct','sigma_E_rank_pct']:
        srank=daily_rank_spearman(z.rank_error_abs,z[signame],z.dt)
        regimes.append({'stress':stress,'selected_top20':bool(group),'signal':signame,
                        'mean_daily_spearman':float(srank.spearman.mean()),'dates':len(srank),'n_stockdates':len(z)})
save(pd.DataFrame(regimes),OUT,'11_STRESS_AND_SELECTION_ERROR_VALIDITY.csv')
evidence_card('02_uq_literature',OUT,A,extra={'historical_quantiles_from_prior_matured_residuals':True,
 'cho_noise_comparison':'conditional signal-level permutation, 99 reps','all_OOS_exploratory':True,
 'calibration_uses_future_labels_only_in_fold_calib':True})
print(pd.DataFrame(valid).to_string(index=False));print('Saved',OUT)
