from pathlib import Path
import json,hashlib,copy
R=Path(__file__).resolve().parent
P=R/'ai4ts27_research_completion/kaggle_kernels/reliability_specificity_placebo';P.mkdir(exist_ok=True,parents=True)
src=R/'ai4ts27_research_completion/kaggle_kernels/r21_reliability_completion_accelerated'
nb=json.loads((src/'ai4ts27-r21-reliability-completion-accelerated.ipynb').read_text())
nb['cells']=nb['cells'][:15]
nb['cells'][0]['source']='# Conditional information-specificity test\n\nThree predeclared Direct Return policies: Epistemic/Reweight, Total/Selection+Allocation, Boundary Instability/Allocation. 99 score permutations within predicted-return and past-volatility median strata per date and seed; original forecasts, prices, covariance, K=15, cap=10%, VIX policy, costs and optimizer definitions remain frozen. Full 2019–2025 OOS, all 26 folds and three seeds. Previously inspected data: exploratory evidence. Original unmatched shuffles remain archived and are not substituted for the conditional test.'
for c in nb['cells']:
 if c['cell_type']=='code':
  c['execution_count']=None;c['outputs']=[]
  c['source']=''.join(c['source']).replace('/kaggle/working/AI4TS27_R21_RELIABILITY_COMPLETION','/kaggle/working/RELIABILITY_SPECIFICITY_PLACEBO')
accel=(R/'ai4ts27_research_completion/r21_acceleration.py').read_text().split('def batched_bootstrap')[0]
code=accel+'\n'+(R/'specificity_bundle_solver.py').read_text()+'\n'+(R/'specificity_runtime.py').read_text()
nb['cells'].append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':code})
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
filename='reliability_specificity_placebo.ipynb';(P/filename).write_text(json.dumps(nb,ensure_ascii=False),encoding='utf-8')
meta=json.loads((src/'kernel-metadata.json').read_text());meta.update(id='PRIVATE_SOURCE_028',title='AI4TS27 Reliability Specificity Placebo',code_file=filename)
meta['kernel_sources'].append('PRIVATE_SOURCE_029')
(P/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
spec={'status':'PREPARED','existing_results_reused':['fixed forecast source and all actual policy paths','original unconditional Total/MVO shuffles archived; not equivalent to new conditional test'],'new_work':'conditional score assignment only','configs':[['EPISTEMIC','POST_ALLOCATION'],['TOTAL','BOTH'],['BOUNDARY_INSTABILITY','ALLOCATION_ONLY']],'target':'DIRECT_RETURN','K':15,'cap':.1,'vix_mode':1,'dates':1566,'folds':26,'seeds':[84210,84211,84212],'randomized_paths':99,'matching':'2 predicted-return median bins x 2 strictly-past 20-session volatility median bins; reassignment within each date/seed','permutations_shared_across_measures':True,'random_seed':20261112,'fees':['fixed 6bp','one-way target-weight turnover 3bp'],'bootstrap_reps':2000,'bootstrap_block':20,'inference_scopes':['ALL','LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN'],'multiplicity':'Holm separately for each metric across three configurations, both fees and five scopes','randomization_p_resolution':.01,'matching_is_approximate':True,'interpretation':'Exploratory conditional randomization diagnostic; not independent holdout or causal market claim','observed_hardware_required':True,'GPU':False,'maximum_initial_submissions':1,'maximum_diagnosed_mechanical_repairs':1,'compact_transfer_budget_bytes':10485760,'source_notebook_sha256':hashlib.sha256((src/'ai4ts27-r21-reliability-completion-accelerated.ipynb').read_bytes()).hexdigest(),'submitted_notebook_sha256':hashlib.sha256((P/filename).read_bytes()).hexdigest()}
(P/'PRE_RUN_SPEC.json').write_text(json.dumps(spec,indent=2))
print(P)
