# %% CELL: COLLECT ALL THIRTEEN KAGGLE SAVE-VERSION OUTPUTS WITH MANIFEST CHECKS
A=load_inputs(strict=True);E=ResearchEngine(A,strict=True)
OUT=output_dir('08_MASTER_PAPER_REPORT')
E.reference_gate(n_sample=8,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
# Same strict Kaggle Saved-Version discovery as Notebook05.
# It rejects ambiguous duplicate versions, rather than silently mixing artifacts.
roots=report_discover_roots()
require_official_upstream_h3([r for r in roots if not r.name.startswith('RA_00_')],'08')
if len(roots)==0:raise FileNotFoundError('Attach finished Kaggle notebook versions or set RA_EXPERIMENT_DIRS')
print('Scanning',len(roots),'study output folders')
rows=[];status=[];tables={};md=[]
for root in roots:
    manifest=root/'RESEARCH_MANIFEST.json'
    manifest10=root/'RA10_CONFIG.json'
    manifest11=root/'CUBE11_CONFIG.json'
    if manifest.exists():
        data=json.loads(manifest.read_text())
        sr=float(data.get('frozen_reference_sharpe',np.nan))
        if not np.isfinite(sr) or abs(sr-FROZEN_SHARPE)>1e-6:
            raise AssertionError('Scientific contract mixed across versions '+str(root))
        name=data['experiment']
        artifact={'00_frozen_preflight':'03_FROZEN_METRICS.csv',
          '01_score_return':'01_ALL_ECONOMIC_METRICS.csv',
          '02_uq_literature':'11_STRESS_AND_SELECTION_ERROR_VALIDITY.csv',
          '03_selection_allocation_papers':'03_ALL_STRATEGY_ECONOMIC_METRICS.csv',
          '04_regimes_constraints':'01_REGIME_SHAPE_COV_CAP_METRICS.csv',
          '05_inference_costs':'03_ALL_ECONOMIC_METRICS.csv',
          '06_gpu_direct_return_multitask':'03_GPU_RETURN_MVO_ECONOMIC_METRICS.csv',
          '07_pit_execution':'06_PROVENANCE_AND_CAVEAT_REGISTER.csv',
          '09_cho_learned':'01_CHO_LEARNED_ALPHA_H3_ECONOMIC_COMPARISON.csv',
          '12_transaction_cost_robustness':'02_STATIC_COST_GRID_0_TO_100_BP.csv'}.get(name)
        completed=('RESULTS_PRESENT' if artifact and (root/artifact).exists() else
                   'MANIFEST_ONLY_NO_COMPLETE_RESULTS')
    elif manifest10.exists():
        data=json.loads(manifest10.read_text());sr=float(data.get('original_reference_sr',np.nan))
        if not np.isfinite(sr) or abs(sr-FROZEN_SHARPE)>1e-6:raise AssertionError('Notebook10 reference contract mismatch '+str(root))
        name='10_reliability_model_benchmark'
        comp=root/'RA10_COMPLETENESS.json'
        if not comp.exists():completed='PARTIAL_UNVERIFIED_COMPLETENESS'
        else:
            c=json.loads(comp.read_text())
            completed='FULL_PREDICTIVE_FOLDS_AVAILABLE' if len(c.get('complete_forecasts',[])) else 'PARTIAL_FOLD_SHARDS'
    elif manifest11.exists():
        data=json.loads(manifest11.read_text());sr=float(data.get('strict_reference_sharpe',np.nan))
        if not np.isfinite(sr) or abs(sr-FROZEN_SHARPE)>1e-6:raise AssertionError('Notebook11 reference contract mismatch '+str(root))
        name='11_forecast_reliability_decision_cube'
        comp=root/'CUBE11_COMPLETENESS_AND_CAVEATS.json'
        if not comp.exists():completed='PARTIAL_UNVERIFIED_COMPLETENESS'
        else:
            c=json.loads(comp.read_text())
            completed='FULL_ECONOMIC_ARMS_AVAILABLE' if int(c.get('full_oos_combinations',0))>0 else 'PARTIAL_FOLD_SHARDS'
    else:
        status.append({'study':root.name,'status':'NO_RECOGNIZED_MANIFEST','path':str(root)});continue
    status.append({'study':name,'status':completed,'path':str(root)})
    for file in sorted(root.glob('*.csv')):
        if not any(term in file.name.lower() for term in ['metrics','sharpe','regime','bootstrap','coverage','spearman','pinball','provenance','constraint','inference','cost','economic','complete','oracle','interaction','cube11','ra10','risk']):continue
        try:
            df=pd.read_csv(file)
            rows.append({'study':name,'file':file.name,'n':len(df),'cols':len(df.columns),'path':str(file)})
            table_selected=(any(x in file.name.lower() for x in [
                'all_economic_metrics','all_strategy_economic_metrics','regime_shape_cov_cap_metrics',
                'gpu_return_mvo_economic_metrics', 'cube11_complete_3d_economic_table',
                'ra10_full_oos_predictive_metrics','static_cost_grid_0_to_100_bp']))
            if table_selected:
                df['from_study']=name;df['source_table']=file.name
                key=f'{name}/{file.name}'
                if key in tables:
                    raise AssertionError(f'Duplicate scientific table {key}; mount one Saved Version per notebook or explicit unique roots')
                tables[key]=df
        except Exception as e:raise RuntimeError('Unreadable result '+str(file)) from e
save(pd.DataFrame(status),OUT,'01_STUDY_PROVENANCE.csv')
save(pd.DataFrame(rows,columns=['study','file','n','cols','path']),OUT,'02_ALL_EVIDENCE_FILES.csv')
if tables:
    combined=pd.concat(tables.values(),ignore_index=True,sort=False)
    save(combined,OUT,'03_MASTER_MODEL_COMPARISON.csv')
# %% CELL: REPORT A CLEAR DIFFERENCE BETWEEN RESULTS VS RECOMMENDATIONS
sdf=pd.DataFrame(status)
complete=set(sdf.loc[sdf.status.isin(['RESULTS_PRESENT','FULL_PREDICTIVE_FOLDS_AVAILABLE','FULL_ECONOMIC_ARMS_AVAILABLE']),'study'])
def state(study):
    if study in complete:return 'Executed study output included'
    return 'MISSING / not attached in this Kaggle run'
record=[
 ('Frozen reproduced','00_frozen_preflight','Tournament 26-fold year-reset three-phase SR 1.0475332396 (paper 0.9879568 incomparable)'),
 ('Rank vs raw expected-return calibration','01_score_return','Separates score magnitude and return-unit calibration'),
 ('Validity and Liu historical residuals','02_uq_literature','Conditional validity, risk-coverage and actual error q75'),
 ('Selection and allocation / Etcil and Cho','03_selection_allocation_papers','2x2 selection and allocation; confidence, oracle, noise'),
 ('Stress/gate/covariance','04_regimes_constraints','H3 matured covariance, soft/hard gates, cap effects'),
 ('Inference and fixed transaction costs','05_inference_costs','Paired circular bootstrap; mean-return SPA-style tests'),
 ('Direct return and multitask retrain','06_gpu_direct_return_multitask','All folds/seeds separate, matched economic comparison'),
 ('PIT vendor and fills verification','07_pit_execution','Explicit missing-source flags not fabricated'),
 ('Cho learned-input uncertainty controls','09_cho_learned','Real U versus constant and noise'),
 ('Predictive reliability model benchmarking','10_reliability_model_benchmark','Full fold-level error forecasts and Q75 calibration metrics'),
 ('Full forecast x reliability x decision cube','11_forecast_reliability_decision_cube','Matched H3 return metrics, selection x allocation and confidence intervals'),
 ('Paper-linked cost stress tests','12_transaction_cost_robustness','0 to 100bp full liquidation; VIX stress fee multipliers; break-even and paired inference')]
trace=pd.DataFrame([{'claim':a,'study':b,'expected':c,'status':state(b)} for a,b,c in record]);save(trace,OUT,'04_EXPERIMENT_COMPLETENESS_AND_CLAIMS.csv')
# %% CELL: AUTHORITATIVE FULL-OOS MATCHED TABLE FROM NOTEBOOK05
# A Sharpe-only master summary is not enough for statistical comparison: the
# full economic table must come from the matched-date 6bp return-stream report.
nb05=[r for r in roots if r.name=='RA_05_INFERENCE_AND_PAPER_TABLES']
if len(nb05)!=1:
    raise FileNotFoundError('Attach exactly ONE completed Notebook05 Saved Version via Kaggle Add Input, '
        'containing FINAL_ALL_METHODS_COMPARISON.csv and FINAL_PAIRED_INFERENCE_VS_BOTH.csv.')
nb05=nb05[0]
file_final=nb05/'FINAL_ALL_METHODS_COMPARISON.csv'
file_ci=nb05/'FINAL_PAIRED_INFERENCE_VS_BOTH.csv'
file_prov=nb05/'01_EXPERIMENT_RETURN_PROVENANCE.csv'
file_contract=nb05/'FINAL_PUBLICATION_CONTRACT.json'
for required_file in (file_final,file_ci,file_prov,file_contract):
    if not required_file.is_file():
        raise FileNotFoundError('Notebook05 is not final/complete; required output missing: '+str(required_file))
publication=pd.read_csv(file_final)
publication_ci=pd.read_csv(file_ci)
publication_prov=pd.read_csv(file_prov)
publication_contract=json.loads(file_contract.read_text())
assert publication_contract.get('h3_protocol')==OFFICIAL_H3_PROTOCOL, 'Notebook05 is not an Official H3 report'
validation=report_table_validation(publication,reference_sr=float(publication_contract['reference_sharpe_official']))
if (not publication_contract.get('full_suite_study_coverage',False)
    and os.getenv('RA_REPORT_ALLOW_PARTIAL','0')!='1'):
    raise RuntimeError('Notebook05 was a PARTIAL preview (required economic study streams missing). '
                       'Attach the other Saved Versions and rerun 05 first.')
if len(publication_ci)!=2*len(publication):
    raise AssertionError('Paired inference file must contain Ours and VIX controls for EVERY complete method')
if set(publication_ci.benchmark)!= {'ORIGINAL_OURS','VIX_ONLY'}:
    raise AssertionError('Paired inference file is not paired against both required baselines')
if not publication_ci.groupby('strategy_id').benchmark.nunique().eq(2).all():
    raise AssertionError('At least one method is missing one of two bootstrap comparator rows')
# No recomputation from heterogeneous table rows. Preserve exact paired 6bp records.
save(publication,OUT,'FINAL_ALL_METHODS_COMPARISON.csv')
save(publication_ci,OUT,'FINAL_PAIRED_INFERENCE_VS_BOTH.csv')
save(publication_prov,OUT,'FINAL_EXCLUDED_OR_INCOMPLETE_SOURCES.csv')
atomic_json({'origin':str(file_final),'matched_inference_source':str(file_ci),
             'source_contract':publication_contract,'validated_contract':validation},
            OUT/'FINAL_ALL_METHODS_VERIFICATION.json')
print('Verified final paired table from Notebook05:',len(publication),'strategies, '
      'two benchmarks, complete original archived H3 executed periods at 6bp')


# %% CELL: STANDARDIZED RANKED TABLES / PLOTS
import matplotlib.pyplot as plt
if tables:
  z=pd.concat(tables.values(),ignore_index=True,sort=False)
  # Do NOT rank predictive Pinball rows against economic Sharpe rows.
  econ=z.dropna(subset=['sharpe']).copy() if 'sharpe' in z else pd.DataFrame()
  # Fee-grid rows are SENSITIVITY SCENARIOS, not additional independent models.
  if 'source_table' in econ.columns:
    econ=econ[~econ.source_table.astype(str).str.contains('STATIC_COST_GRID_0_TO_100_BP',case=False,na=False)].copy()
  if len(econ):
    names=econ.get('strategy',pd.Series(index=econ.index,dtype='object')).copy()
    for col in ['method','policy','mechanism']:
        if col in econ.columns:names=names.fillna(econ[col].astype(str))
    econ['display_method']=names.fillna('UNKNOWN').astype(str)
    for col in ['forecast_id','reliability_model','protocol']:
        if col in econ.columns:
            econ['display_method']=econ['display_method']+' | '+econ[col].fillna('-').astype(str)
    save(econ.sort_values(['from_study','sharpe'],ascending=[True,False]),OUT,'05_SORTED_SHARPE_TABLE.csv')
    # A chart is a descriptive overview, NEVER a cross-study head-to-head ranking.
    view=econ[~econ.display_method.str.contains('ORACLE',case=False,na=False)].copy()
    view=view.sort_values('sharpe',ascending=False).head(25).sort_values('sharpe')
    if len(view):
        fig,ax=plt.subplots(figsize=(13,12));ax.barh((view.from_study+' | '+view.display_method).str.slice(0,110),view.sharpe)
        ax.set_xlabel('H3 mean-of-phase Sharpe')
        ax.set_title('Exploratory overview only; methods with different constraints are not automatically comparable')
        fig.tight_layout();fig.savefig(OUT/'FIG01_EXPLORATORY_SHARPE_OVERVIEW.png',dpi=165);plt.close(fig)
# %% CELL: MAKE FINAL MARKDOWN SCIENTIFIC HANDOFF (NO FIGURES CAN AUTHORIZE STRATEGY SUCCESS)
report=['# Decision-relevant forecast reliability: comprehensive research results',
        '', '**Status:** exploratory reanalysis of reused 2019-2025 OOS, not a fresh confirmatory holdout.',
        '', '## Baseline reproduction and protocol',
        '', 'Original 26 folds, 1,584 OOS dates, 79,187 stock-dates, Top-20 with 10% cap,',
        'Ledoit-Wolf historic covariance, exact 3-session sleeves, six basis points fixed completed roundtrip.',
        'Primary reported Sharpe = mean across 3 phase-specific annualized Sharpes (sqrt(84)),',
        'NOT daily marked-to-market NAV Sharpe (sqrt(252)).',
        '', '## Study completion (PARTIAL means not yet complete)']
report.extend(['',trace.to_markdown(index=False),'','## Empirical metrics tables'])
for key,df in tables.items():
    report.extend(['','### '+key,'',df.head(35).to_markdown(index=False,floatfmt='.5f')])
# %% CELL: ADD AUTHORITATIVE PAPER TABLE TO MASTER REPORT
publication_view=publication[publication.economic_comparable.eq(True)].copy()
important=['strategy_id','forecast_target','reliability_model','decision_mechanism',
 'sharpe','delta_sr_vs_original_ours','delta_sr_vs_vix_only',
 'ci95_low_delta_sr_vs_ours','ci95_high_delta_sr_vs_ours',
 'ci95_low_delta_sr_vs_vix','ci95_high_delta_sr_vs_vix',
 'exploratory_p_delta_sr_vs_ours','exploratory_p_delta_sr_vs_vix',
 'maxdd_worst_phase','sortino_mean_phase','cvar_5pct_h3',
 'mean_target_rotation_proxy_same_phase']
report.extend(['','## AUTHORITATIVE FINAL: matched all-methods comparison with both controls','',
  'The following table is derived from complete original archived H3 executed-period streams at identical 6bp assumed roundtrip cost.',
  'All entries are matched on yearly-reset three-phase chronology, not ranked by unrelated source Sharpe summaries.',
  'All OOS 2019-2025 hypotheses are **exploratory** because that period has already been investigated extensively.',
  '95% CIs are percentile paired circular calendar-block bootstrap intervals. The so-called p-values are **exploratory centered-bootstrap null approximations**, not confirmatory p-values.',
  'Turnover-like numbers are **target-weight rotation proxies**, NOT execution-level realized turnover.',
  '', '### Locked original controls', '',
  publication[publication.original_baseline][important].to_markdown(index=False,floatfmt='.5f'),
  '', '### Complete tradeable methods (top 60 shown; ALL methods in FINAL_ALL_METHODS_COMPARISON.csv)', '',
  publication_view[~publication_view.original_baseline][important].head(60).to_markdown(index=False,floatfmt='.5f'),
  '', '### What was excluded from primary comparisons', '',
  publication_prov[publication_prov.status.ne('COMPLETE_MATCHED_OFFICIAL_H3_6BP')].head(60).to_markdown(index=False),
  '', '### Core contract and multiplicity', '',
  '- Distinct paired inference exists for **Original Ours** and **VIX-only** for every complete comparable arm.',
  '- Exploratory Holm correction across all new arms is in the FINAL_ALL_METHODS_COMPARISON.csv columns.',
  '- Prespecified-family Holm fields are only populated for strategy IDs explicitly provided BEFORE observing outcomes.',
  '- Any missing study, incomplete training seed, different leverage, alternate cost or lookahead oracle is NOT silently called an improved portfolio.',
  ''])

report.extend(['','## Attribution and scientific interpretation rules',
'- Point-estimate Sharpe superiority alone is insufficient: report paired CIs and multiplicity.',
'- Stronger q75 pinball does not imply better portfolio utility without a decision-relevant target.',
'- Rank-to-return mapping must be selected/calibrated strictly on past validation, never on viewed OOS.',
'- Selection and allocation ablations must freeze the paired covariance, cost and candidate-eligibility protocol.',
'- Liu upper/lower bound sorting, Cho noise tests and Etcil UA-MVO are **method adaptations**, not source-paper replications.',
'- Oracle outcomes require future realizations and are NEVER tradeable or an attainable theoretical upper bound.',
'- Constant 6bp full liquidation is not observed execution turnover, spread, impact, or actual fills.',
'- Notebook12 extends static fees to 100bp, Liu 40bp and Etcil 50bp full-liquidation equivalents; it does not implement Etcil actual drift-adjusted turnover.',
'- Vendor-driven PIT security membership and news publication timestamps remain unverified unless actual vendor data supplied.',
'- Training new H3/Return models on already seen 2019-2025 OOS remains exploratory.',
'- Notebook10 error-model and Notebook11 decision-cube results are imported as separate scientific families, not a shared optimization ranking.',
'', '## Action plan for a truly confirmatory follow-up',
'1. Lock hypotheses, sample, model, cost, candidates and primary benchmark before acquiring genuinely new unseen data.',
'2. If mapping improves on old OOS, audit selector and magnitude realism before investing in larger architectures.',
'3. Carry forward only prespecified model families, and report all training seeds and relevant ablations.',
'4. Add valid point-in-time historical membership and execution/fill records or limit economic deployment claims.',
'', '## Literature positioning',
'- Liu et al. (2026): asset-level historical residual quantile and optimistic vs conservative selection.',
'- Cho (2026): real uncertainty versus noise and causal-limitation controls.',
'- Etcil et al. (2026): uncertainty-adjusted selection, direct return-based MVO, shrinkage and volatility proxies.',
'', '## Study files', '',pd.DataFrame(rows).head(120).to_markdown(index=False)])
(OUT/'RESEARCH_MASTER_REPORT.md').write_text('\n'.join(report),encoding='utf-8')
# archive only compact numeric reports and charts (not licensed raw predictions)
import zipfile
with zipfile.ZipFile(OUT/'RESEARCH_REPORT_TABLES_AND_FIGURES.zip','w',compression=zipfile.ZIP_DEFLATED) as zipf:
    for file in OUT.iterdir():
        if file.suffix in ['.csv','.md','.png','.json'] and file.stat().st_size<25*1024*1024:
            zipf.write(file,arcname=file.name)
evidence_card('08_master_report',OUT,A,extra={'n_studies_complete':len(complete),'n_input_roots':len(roots),
 'reports':'Data-driven, no fabricated completion',
 'authoritative_complete_matched_economic_strategies':len(publication),
 'publication_two_controls_verified':True,'all_historical_OOS_exploratory':True})
print('Master report:',OUT/'RESEARCH_MASTER_REPORT.md')
