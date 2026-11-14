# %% CELL: ARCHIVE FIDELITY FIRST / OFFICIAL-PRICED BASELINES, COMMON COST, AND COMPLETE SOURCES
A=load_inputs(strict=True);E=ResearchEngine(A,strict=True)
OUT=output_dir('05_INFERENCE_AND_PAPER_TABLES')
E.reference_gate(n_sample=12,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
R=int(os.getenv('RA_REPORT_BOOT_REPS','1500'))
R_PRIMARY=int(os.getenv('RA_PRIMARY_BOOT_REPS','5000'))
SPA_REPS=int(os.getenv('RA_SPA_REPS','3000'))
# Attach notebook Saved Versions with Add Input, or set RA_EXPERIMENT_DIRS.
# Predeclared strategies must use study::strategy IDs and be locked BEFORE OOS inspection.
predeclared=tuple(x.strip() for x in os.getenv('RA_PRIMARY_FAMILY','REFERENCE::FROZEN_OURS').split(',') if x.strip())
assert len(set(predeclared))==len(predeclared)
ours=E.reference_returns();save(ours,OUT,'00_FROZEN_OURS.csv')
vixw,vix=E.run('INFERENCE_VIX_BASELINE',lambda ctx:E.baseline_weights(ctx,'vix'),OUT)
standw,stand=E.run('INFERENCE_STANDARD_BASELINE',lambda ctx:E.baseline_weights(ctx,'standard'),OUT)
sv=phase_sharpe(vix)
# Published VIX baseline differs by about 2e-6 across original files / solver versions.
assert np.isfinite(sv) and np.isfinite(phase_sharpe(ours)), 'Official H3 baseline metrics missing'
OFFICIAL_OURS_SR=phase_sharpe(ours)
assert E.h3_protocol==OFFICIAL_H3_PROTOCOL
orig_weights=E.frozen[E.frozen.method.eq('deep__lcb_vixlambda_robust')][['dt','ticker','weight']].copy()
print('Locked original Ours =',phase_sharpe(ours),'VIX-only =',sv,
      'Standard =',phase_sharpe(stand),'Bootstrap draws/arm =',R)

# %% CELL: DISCOVER COMPLETE ARCHIVED H3 EXECUTED RETURNS FROM ALL ATTACHED EXPERIMENTS
exp_root=report_discover_roots()
if not exp_root:
    raise FileNotFoundError('No attached RA study Saved Versions; Kaggle Add Input or set RA_EXPERIMENT_DIRS')
print('Discovered study Saved Versions:',*map(str,exp_root),sep='\n  ')
subset=os.getenv('RA_REPORT_CUBE_MECHANISMS','').strip()
cube_filter={x.strip() for x in subset.split(',') if x.strip()} if subset else None
include_cube=os.getenv('RA_REPORT_INCLUDE_CUBE','1')=='1'
candidates,source_audit=report_expand_study_inputs(
    exp_root,ours,include_cube=include_cube,cube_mechanisms=cube_filter)
save(source_audit,OUT,'01_EXPERIMENT_RETURN_PROVENANCE.csv')
invalid=source_audit[source_audit.status.isin(['EXCLUDED_INVALID_OR_INCOMPLETE',
   'EXCLUDED_UNEXECUTABLE_FULL_ARCHIVE'])]
if len(invalid) and os.getenv('RA_REPORT_ALLOW_PARTIAL','0')!='1':
    raise RuntimeError(str(len(invalid))+' attached strategy outputs are invalid or incomplete; '
      'see 01_EXPERIMENT_RETURN_PROVENANCE.csv. STOP rather than silently publish a partial method table. '
      'For a clearly labeled partial diagnostic ONLY, set RA_REPORT_ALLOW_PARTIAL=1. '      +invalid[['study','strategy','reason']].head(5).to_string(index=False))
if source_audit.empty or not source_audit.status.eq('COMPLETE_MATCHED_OFFICIAL_H3_6BP').any():
    raise RuntimeError('No COMPLETE, matched, six-basis-point strategy return stream was attached')
# Default requires each claimed full-OOS economic study, not merely its summary CSV.
required={x.strip() for x in os.getenv('RA_REPORT_REQUIRED_STUDIES','01,03,04,06,09,11').split(',') if x.strip()}
complete_studies={entry['study'] for entry in candidates}
missing=sorted(required-complete_studies)
if missing and os.getenv('RA_REPORT_ALLOW_PARTIAL','0')!='1':
    raise RuntimeError('Missing complete raw return streams from economic studies '+str(missing)+
      '. Run/attach all their Kaggle Saved Versions, or explicitly use RA_REPORT_ALLOW_PARTIAL=1'+
      ' to produce an INCOMPLETE research preview (not a final all-methods table).')
# Explicit incomplete diagnostics remain visible rather than silently dropped.
print('Complete matched economic strategy streams:',len(candidates),
      'Economic studies:',sorted(complete_studies),'Missing required:',missing)

# %% CELL: PRIMARY ALL-METHODS TABLE WITH MATCHED ORIGINAL & VIX CONTROLS
final,matched_ci=report_final_tables(
    ours,vix,stand,candidates,number_boots=R,block=24,
    primary_family=predeclared,ours_weights=orig_weights,vix_weights=vixw)
contract=report_table_validation(final,reference_sr=OFFICIAL_OURS_SR)
contract['reference_sharpe_official']=float(OFFICIAL_OURS_SR)
contract['tournament_archival_sharpe_NOT_COMPARABLE']=float(FROZEN_SHARPE)
contract['h3_protocol']=OFFICIAL_H3_PROTOCOL
contract['complete_studies']=sorted(complete_studies)
contract['required_studies']=sorted(required)
contract['missing_required_studies']=missing
contract['full_suite_study_coverage']=not bool(missing)
contract['bootstrap_draws_per_method']=R
contract['bootstrap_block_dates']=24
contract['primary_family_predeclared']=list(predeclared)
contract['n_source_streams_excluded']=int(len(source_audit)-source_audit.status.eq('COMPLETE_MATCHED_OFFICIAL_H3_6BP').sum())
contract['includes_cube']=include_cube
contract['cube_policy_filter']=sorted(cube_filter) if cube_filter is not None else 'ALL_COMPLETE'
# Final file is mandatory for Notebook08; it is never filled from incomparable summary Sharpe tables.
save(final,OUT,'FINAL_ALL_METHODS_COMPARISON.csv')
save(matched_ci,OUT,'FINAL_PAIRED_INFERENCE_VS_BOTH.csv')
save(final.loc[final.primary_family_predeclared],OUT,'FINAL_PRIMARY_FAMILY_COMPARISON.csv')
atomic_json(contract,OUT/'FINAL_PUBLICATION_CONTRACT.json')
print('FINAL ALL METHODS (two controls; exact H3):')
columns=['strategy_id','sharpe','delta_sr_vs_original_ours','delta_sr_vs_vix_only',
 'ci95_low_delta_sr_vs_ours','ci95_high_delta_sr_vs_ours',
 'exploratory_p_delta_sr_vs_ours','exploratory_p_delta_sr_vs_vix',
 'maxdd_worst_phase','sortino_mean_phase','cvar_5pct_h3',
 'mean_target_rotation_proxy_same_phase']
print(final[columns].head(35).to_string(index=False))
# Keep former intermediate output names for backwards-compatible research workflows.
summary=final.rename(columns={'strategy_id':'strategy','delta_sr_vs_vix_only':'delta_sharpe_vs_vix'})
save(summary,OUT,'03_ALL_ECONOMIC_METRICS.csv')
# Old ancillary SPA and diagnostic reports operate on a compact non-cube aligned table.
baseline={'FROZEN_OURS':ours,'VIX':vix,'STANDARD':stand}
loaded={}
for entry in candidates:
    if entry['study']=='11':continue
    name=entry['study']+'::'+entry['label']
    if name in loaded:raise RuntimeError('Duplicate strategy '+name)
    loaded[name]=(entry['source'],entry['returns'])
    baseline[name]=entry['returns']
wide=ours[['dt','phase','net']].rename(columns={'net':'FROZEN_OURS'}).set_index(['dt','phase'])
for name,df in baseline.items():
    if name=='FROZEN_OURS':continue
    q=df.set_index(['dt','phase'])[['net']].rename(columns={'net':name})
    wide=wide.join(q,how='left',validate='one_to_one')
if wide.isna().any().any() or len(wide)!=len(ours):
    raise AssertionError('Ancillary strict original calendar does not match')
paired=wide.reset_index().sort_values('dt').reset_index(drop=True)
save(paired,OUT,'02_PAIRED_ALL_H3_RETURNS.parquet')

# %% CELL: PREDECLARED 12/24/36 DATE SENSITIVITY AND MULTIPLICITY
preselected=[]
for x in predeclared:
    if x=='REFERENCE::FROZEN_OURS':preselected.append('FROZEN_OURS')
    elif x=='REFERENCE::STANDARD':preselected.append('STANDARD')
    elif x in paired.columns:preselected.append(x)
    else:
        print('Primary predeclared',x,'is cube-only: 24-date paired inference is in FINAL_PAIRED_INFERENCE_VS_BOTH.csv')
infer=[];bootparts=[]
# Use shared fast circular-calendar-block indices for every primary method and
# benchmark: no per-replicate Python metrics loops and no date misalignment.
for block in (12,24,36):
    ix=report_bootstrap_indices(len(ours),block,R_PRIMARY,SEED+block)
    phase=paired.phase.to_numpy(int)
    masks={k:phase[ix]==k for k in range(3)}
    bv=report_sharpe_draws(paired.VIX.to_numpy(float),phase,ix,masks)
    v_sr=metrics_return(paired.VIX,paired.phase)['sharpe']
    for name in preselected:
        if name=='VIX':continue
        method_sr=metrics_return(paired[name],paired.phase)['sharpe']
        md=report_sharpe_draws(paired[name].to_numpy(float),phase,ix,masks)
        x=report_critical_test(method_sr,v_sr,md,bv)
        p_sign=min(1.,2*min(x['bootstrap_fraction_delta_le_zero'],
                            1-x['bootstrap_fraction_delta_le_zero']))
        infer.append({'method':name,'control':'VIX','block':block,'n':len(ours),
          'delta_sr':x['delta_sr'],'ci_low':x['ci95_low'],'ci_high':x['ci95_high'],
          'bootstrap_fraction_le_zero':x['bootstrap_fraction_delta_le_zero'],
          'exploratory_twosided_tail_fraction':p_sign,
          'exploratory_centered_null_p':x['exploratory_centered_null_p'],
          'replicates_valid':R_PRIMARY})
        bootparts.append(pd.DataFrame({'block':block,'sample':np.arange(R_PRIMARY),
            'delta_sr':md-bv,'method':name}))
if infer:
    tb=pd.DataFrame(infer)
    tb['holm_exploratory_tail_fraction']=np.nan
    tb['holm_centered_null_p']=np.nan
    for block,group in tb.groupby('block'):
        idx=group.index
        tb.loc[idx,'holm_exploratory_tail_fraction']=holm_adjust(
            tb.loc[idx,'exploratory_twosided_tail_fraction'].to_numpy())
        tb.loc[idx,'holm_centered_null_p']=holm_adjust(
            tb.loc[idx,'exploratory_centered_null_p'].to_numpy())
    save(tb,OUT,'04_PAIRED_BLOCK_BOOTSTRAP_SHARPE.csv')
    save(pd.concat(bootparts,ignore_index=True),OUT,'05_BOOTSTRAP_SHARPE_DRAWS.parquet')
# Core 24-day CIs and centered-null exploratory p-values are already available
# for ALL complete methods, matched separately against BOTH frozen baselines.
# %% CELL: NO FORMAL CLAIMS FROM ORACLE / 2019-2025 RETUNING
# Separate executed oracle and leveraged long-short strategies from deployable comparisons.
tradeable=[c for c in paired.columns if c not in ('dt','phase','VIX','STANDARD')
           and not c.startswith(('ORACLE_','LIU_LONGSHORT','CHO_CONDITIONAL_SHUFFLE'))]
# Reference itself included; SPA-style multiple-comparison checks *mean period returns*.
if len(tradeable)>=2:
   dif=paired[tradeable].to_numpy(float)-paired.VIX.to_numpy(float)[:,None]
   spa,detail=spa_approximate(dif,replicates=SPA_REPS,block=24)
   save(pd.DataFrame([spa]),OUT,'06_SPA_STYLE_MULTIPLE_COMPARISON.csv')
   detail['strategy']=tradeable;save(detail,OUT,'07_SPA_STYLE_DETAIL.csv')
   maxret,max_samples=max_t_paired_mean(paired,tradeable,'VIX',replicates=SPA_REPS)
   save(maxret,OUT,'08_MAX_T_PAIRED_MEAN_CONTROL.csv')
# %% CELL: COST, YEAR, STRESS/BURDEN, SUBPERIOD, GAIN CONCENTRATION
# Recreate static full liquidation costs only; actual execution ledger separate.
all_by_cost={'FROZEN_OURS':ours,'VIX':vix,'STANDARD':stand}
for key,(_,x) in loaded.items():
   if key.startswith(('ORACLE_','LIU_LONGSHORT')):continue
   all_by_cost[key]=x
save(pooled_performance(all_by_cost),OUT,'09_COST_GRID_STATIC_FULL_LIQUIDATION.csv')
# Stress and burden are defined *using only predecision signals*, not future returns.
burden=[]
for r in A.calendar.itertuples():
  c=E.context(r.dt)
  burden.append({'dt':c.dt,'burden_fraction_top20':float((c.candidate.deep_u_pct>.75).mean()),
                 'high_stress':int(c.vix_pct>.8)})
context=pd.DataFrame(burden)
# Fixed threshold; if different from published regime definition, call it a new descriptive state.
context['high_burden']=context.burden_fraction_top20>=.30
context['joint_state']=np.where(context.high_stress.astype(bool),'HIGH_STRESS','LOW_STRESS')+'_'+np.where(context.high_burden,'HIGH_BURDEN','LOW_BURDEN')
paired=paired.merge(context,on='dt',validate='one_to_one')
save(paired[['dt','phase','joint_state','high_stress','burden_fraction_top20','FROZEN_OURS','VIX']],OUT,'10_JOINT_STATE_PAIRED.csv')
state=state_bootstrap(paired,'FROZEN_OURS','VIX','joint_state',replicates=min(3000,R),blocks=(12,24,36))
save(state,OUT,'11_CONDITIONAL_STATE_SHARPE_CI.csv')
yearly=[]
for yr,g in paired.groupby(paired.dt.dt.year):
    yearly.append({'year':int(yr),'n_dates':len(g),'mean_excess_ret':float((g.FROZEN_OURS-g.VIX).mean()),
                    'sharpe_diff_descriptive':metrics_return(g.FROZEN_OURS,g.phase)['sharpe']-metrics_return(g.VIX,g.phase)['sharpe']})
save(pd.DataFrame(yearly),OUT,'12_LEAVE_ONE_YEAR_CONTEXT.csv')
diff=paired.FROZEN_OURS-paired.VIX
for n in [1,5,10,20,50]:
    cut=np.argsort(-diff.to_numpy())[:n]
    remain=paired.drop(index=cut)
    yearly.append({'year':f'drop_top_{n}_dates','n_dates':len(remain),
                   'mean_excess_ret':float((remain.FROZEN_OURS-remain.VIX).mean()),
                   'sharpe_diff_descriptive':metrics_return(remain.FROZEN_OURS,remain.phase)['sharpe']-metrics_return(remain.VIX,remain.phase)['sharpe']})
save(pd.DataFrame(yearly),OUT,'13_GAIN_CONCENTRATION_AND_YEAR.csv')
# %% CELL: OPTIONAL FACTOR ALPHA (REQUIRES USER-SUPPLIED ALIGNED H3 FACTORS)
ff_path=os.getenv('RA_H3_FACTOR_FILE','').strip()
if ff_path:
   ff=pd.read_csv(ff_path,parse_dates=['entry_date','exit_date'])
   result=factor_ols(ours,ff)
   save(result,OUT,'14_H3_FACTOR_OLS_DESCRIPTIVE.csv')
else:
   save(pd.DataFrame([{'status':'NOT_RUN_NO_H3_FACTORS','reason':'Do not merge daily FF factors directly with three-session sleeves'}]),OUT,'14_FACTOR_REQUIREMENTS.csv')
# %% CELL: FIGURES AND CAMERA-READY SUMMARY
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(11,5));t=summary.head(22).sort_values('sharpe')
ax.barh(t.strategy,t.sharpe);ax.set_xlabel('H3 mean-of-three-phase Sharpe (sqrt 84)');ax.set_title('Comparative OOS economics: exploratory, no fresh holdout')
fig.tight_layout();fig.savefig(OUT/'FIG01_H3_SHARPE_COMPARISON.png',dpi=175);plt.close(fig)
fig,ax=plt.subplots(figsize=(10,5))
ax.hist((paired.FROZEN_OURS-paired.VIX),bins=60);ax.set_xlabel('Matched H3 return: Ours - VIX-only');ax.set_title('Date-level incremental-return distribution')
fig.tight_layout();fig.savefig(OUT/'FIG02_INCREMENTAL_RETURN_DISTRIBUTION.png',dpi=175);plt.close(fig)
# Publication figure: matched paired 95% exploratory CIs for both controls.
plot=final.loc[final.economic_comparable & ~final.original_baseline].head(18).iloc[::-1]
if len(plot):
    fig,axs=plt.subplots(1,2,figsize=(16,max(5,len(plot)*.43)))
    for ax,label,delta_col,lo_col,hi_col in [
      (axs[0],'Original Ours','delta_sr_vs_original_ours',
       'ci95_low_delta_sr_vs_ours','ci95_high_delta_sr_vs_ours'),
      (axs[1],'VIX-only','delta_sr_vs_vix_only',
       'ci95_low_delta_sr_vs_vix','ci95_high_delta_sr_vs_vix')]:
        x=plot[delta_col].to_numpy(float)
        lower=plot[lo_col].to_numpy(float)
        upper=plot[hi_col].to_numpy(float)
        xx=np.maximum(0.,x-lower)
        yy=np.maximum(0.,upper-x)
        ax.errorbar(x,range(len(plot)),xerr=np.vstack([xx,yy]),fmt='o',capsize=2)
        ax.axvline(0,linestyle='--',linewidth=1)
        ax.set_yticks(range(len(plot)),plot.strategy_id.str.slice(0,70))
        ax.set_xlabel('H3 mean-phase Sharpe difference, 95% paired bootstrap CI')
        ax.set_title('Compared with '+label+' (exploratory)')
    fig.tight_layout()
    fig.savefig(OUT/'FIG03_DELTA_SHARPE_VS_BOTH_REFERENCES.png',dpi=170)
    plt.close(fig)

evidence_card('05_inference_costs',OUT,A,extra={'n_prior_strategies':len(loaded),
 'all_OOS_exploratory':True,'primary_family':preselected,
 'sharpes_are_mean_phase_sqrt84':True,'SPA_approximation_on_MEAN_NOT_SHARPE':True,
 'actual_execution_cost_verification':'UNVERIFIED','point_in_time_membership':'UNVERIFIED'})
print('Published evidence bundle:',OUT)
