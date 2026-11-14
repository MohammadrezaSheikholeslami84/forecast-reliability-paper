"""Re-evaluate saved returns/weights; never train, optimize, or alter R21."""
from pathlib import Path
import io,json,zipfile,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'final/harmonized_saved_results'
OUT.mkdir(parents=True,exist_ok=True)
DEL=Path('/workspace/Desktop/EODHD-DATA/deliverables')
REGIMES=['LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']
STAGES={'S0_A0':'CONTROL','S1_A0':'SELECTION','S0_A1':'ALLOCATION','S1_A1':'BOTH',
        'CONTROL':'CONTROL','SELECTION_ONLY':'SELECTION','ALLOCATION_ONLY':'ALLOCATION','BOTH':'BOTH'}
locks=[]
def load_zip(archive,name):
    with zipfile.ZipFile(DEL/archive) as z:
        member=next(n for n in z.namelist() if n.endswith('/'+name));b=z.read(member)
        locks.append(dict(archive=archive,member=member,sha256=hashlib.sha256(b).hexdigest()))
        return pd.read_parquet(io.BytesIO(b))
def normalize(d,family):
    d=d.copy();d['dt']=pd.to_datetime(d.dt).dt.tz_localize(None)
    if family=='R11':
        d['target']='DIRECT_RETURN';d['measure']=d.definition;d['k']=15;d['stage']=d.cell.map(STAGES)
    elif family=='R13':
        d['vix_policy']=0;d['k']=15;d['stage']=d.cell.map(STAGES)
    else:
        d['target']='DIRECT_RETURN';d['measure']=d.rule;d['vix_policy']=0;d['stage']='DEPTH_OR_BASELINE'
    d['family']=family
    d['policy_id']=family+'|'+d.target.astype(str)+'|'+d.measure.astype(str)+'|'+d.stage+'|g='+d.vix_policy.astype(str)+'|K='+d.k.astype(str)
    if family=='R14':d['policy_id']=family+'|'+d.policy
    return d

r11=normalize(load_zip('results (87).zip','R11_EQUAL_K_DATED_RETURNS.parquet'),'R11')
r13=normalize(load_zip('results (86).zip','R13_DECISION_MEASURE_DATED_RETURNS.parquet'),'R13')
r14p=ROOT/'collected/r14v5/AI4TS27_R14_DEPTH_BASELINES_SENSITIVITY/R14_DATED_POLICY_RETURNS.parquet'
locks.append(dict(path=str(r14p),sha256=hashlib.sha256(r14p.read_bytes()).hexdigest()))
r14=normalize(pd.read_parquet(r14p),'R14')
data=pd.concat([r11,r13,r14],ignore_index=True)
assert not data.duplicated(['policy_id','dt','seed']).any()
assert data.groupby(['policy_id','seed']).dt.nunique().eq(1566).all()
assert data.seed.nunique()==3 and data.fold_id.nunique()==26
clock=data[['dt','phase','regime','fold_id']].drop_duplicates()
assert not clock.duplicated('dt').any(), 'Different clocks cannot be pooled'
# Reprice exactly the same gross paths under both shared fee conventions.
data['FIXED_6BP']=data.gross_h3-.0006
data['TURNOVER_ONEWAY_3BP']=data.gross_h3-.0003*data.turnover_l1
assert abs(data.FIXED_6BP-data.net_h3_fixed6bp).dropna().max()<1e-12
assert abs(data.TURNOVER_ONEWAY_3BP-data.net_h3_turnover).max()<1e-12
data.to_parquet(OUT/'HARMONIZED_DATED_RETURNS.parquet',index=False)
def scopes(d):
    yield 'ALL',d
    for r in REGIMES:yield r,d[d.regime.eq(r)]
    for y in range(2019,2026):yield f'YEAR_{y}',d[d.dt.dt.year.eq(y)]
    yield 'COVID_20200220_20200324',d[d.dt.between('2020-02-20','2020-03-24')]
def financial(d,cost,contiguous=True):
    q=d.groupby(['dt','phase'],as_index=False)[cost].mean().sort_values('dt');x=q[cost].to_numpy()
    sr=[];so=[];dd=[];terminal=[]
    for _,g in q.groupby('phase'):
        a=g[cost].to_numpy();sd=a.std(ddof=1);down=np.sqrt(np.mean(np.minimum(a,0)**2))
        sr.append(np.sqrt(84)*a.mean()/sd if sd>0 else np.nan)
        so.append(np.sqrt(84)*a.mean()/down if down>0 else np.nan)
        w=np.r_[1.,np.cumprod(1+a)];dd.append(np.min(w/np.maximum.accumulate(w)-1));terminal.append(w[-1]-1)
    return dict(n_dates=len(x),mean_h3=x.mean(),ce_gamma2=x.mean()-x.var(),es5=np.sort(x)[:max(1,int(np.ceil(.05*len(x))))].mean(),
      var5=np.quantile(x,.05),volatility=x.std(ddof=1),sharpe=np.nanmean(sr),sortino_zero_target=np.nanmean(so),
      worst_phase_drawdown=min(dd) if contiguous else np.nan,phase_compounded_return=np.mean(terminal) if contiguous else np.nan,
      mean_turnover=d.turnover_l1.mean(),mean_hhi=d.hhi.mean(),effective_holdings=d.effective_holdings.mean())
rows=[]
META=['policy_id','family','target','measure','stage','vix_policy','k']
for key,g in data.groupby(META):
    for scope,z in scopes(g):
        for cost in ['FIXED_6BP','TURNOVER_ONEWAY_3BP']:
            rows.append(dict(zip(META,key),scope=scope,cost=cost,**financial(z,cost,scope not in REGIMES)))
summary=pd.DataFrame(rows);summary.to_csv(OUT/'ALL_HARMONIZED_FINANCIAL_METRICS.csv',index=False)

# Factorial effects are always computed within target, K, risk mode and family.
effects=[]
for key,g in summary[summary.family.isin(['R11','R13'])].groupby(['family','target','measure','vix_policy','k','scope','cost']):
    assert set(g.stage)=={'CONTROL','SELECTION','ALLOCATION','BOTH'}
    p=g.set_index('stage')
    for metric in ['mean_h3','ce_gamma2','es5','sharpe','sortino_zero_target','volatility','worst_phase_drawdown']:
        v=p[metric];s=v.SELECTION-v.CONTROL;a=v.ALLOCATION-v.CONTROL
        effects.append(dict(zip(['family','target','measure','vix_policy','k','scope','cost'],key),metric=metric,
          selection_only=s,allocation_only=a,combined=v.BOTH-v.CONTROL,
          selection_given_allocation=v.BOTH-v.ALLOCATION,allocation_given_selection=v.BOTH-v.SELECTION,
          selection_main=.5*(s+v.BOTH-v.ALLOCATION),allocation_main=.5*(a+v.BOTH-v.SELECTION),
          interaction=v.BOTH-v.SELECTION-v.ALLOCATION+v.CONTROL))
pd.DataFrame(effects).to_csv(OUT/'EQUAL_K_SELECTION_ALLOCATION_FACTORIAL.csv',index=False)

# Same-rule K contrasts: compare against that rule at K=20, never a different score.
depth=summary[summary.family.eq('R14')&summary.stage.eq('DEPTH_OR_BASELINE')].copy()
reference=depth[depth.k.eq(20)].drop_duplicates(['measure','scope','cost'])
depth=depth.merge(reference,on=['measure','scope','cost'],suffixes=('','_K20'),how='left',validate='many_to_one')
for col in ['mean_h3','ce_gamma2','es5','sharpe','sortino_zero_target','worst_phase_drawdown']:
    depth['delta_'+col+'_vs_same_rule_K20']=depth[col]-depth[col+'_K20']
depth.to_csv(OUT/'K_12_15_18_20_SAME_RULE_COMPARISONS.csv',index=False)

# Validate cross-family baseline parity; record numerical differences explicitly.
a=r11[r11.vix_policy.eq(0)&r11.stage.eq('CONTROL')&r11.measure.eq('SIGMA_E')]
b=r13[r13.target.eq('DIRECT_RETURN')&r13.stage.eq('CONTROL')&r13.measure.eq('BOUNDARY_INSTABILITY')]
pair=a.merge(b,on=['dt','seed'],suffixes=('_R11','_R13'),validate='one_to_one')
parity={c:float(abs(pair[c+'_R11']-pair[c+'_R13']).max()) for c in ['gross_h3','turnover_l1']}

# Stock accounting: sum contributions within each portfolio/date first, then
# average dates. Per-observation attribution is not portfolio basis points.
stock=[];mechanisms=[];interactions=[]
for family,archive,name in [('R11','results (87).zip','R11_EQUAL_K_FULL_WEIGHT_LEDGER.parquet'),
                            ('R13','results (86).zip','R13_DECISION_MEASURE_FULL_WEIGHTS.parquet')]:
    weights=normalize(load_zip(archive,name),family)
    weights['pnl']=weights.delta_weight*weights.realized_h3
    stock.append(weights.groupby(['policy_id','regime','ticker'],as_index=False).agg(mean_delta_weight=('delta_weight','mean'),mean_pnl=('pnl','mean'),observations=('weight','size')))
    date=(weights.groupby(['policy_id','dt','regime','seed','classification']).pnl.sum()
          .unstack('classification',fill_value=0.).stack().rename('pnl').reset_index())
    mechanisms.append(date.groupby(['policy_id','regime','classification'],as_index=False).agg(mean_portfolio_pnl=('pnl','mean'),observations=('pnl','size')))
    for keys,g in weights.groupby(['target','measure','vix_policy']):
        w=g.pivot(index=['dt','seed','regime','ticker'],columns='stage',values='weight')
        iw=w.BOTH-w.SELECTION-w.ALLOCATION+w.CONTROL
        t=iw.rename('weight_interaction').reset_index()
        z=t.groupby(['dt','seed','regime']).weight_interaction.agg(l1=lambda x:abs(x).sum(),l2=lambda x:np.sqrt((x*x).sum())).reset_index()
        z['family']=family;z['target']=keys[0];z['measure']=keys[1];z['vix_policy']=keys[2]
        interactions.append(z)
pd.concat(stock).to_csv(OUT/'STOCK_WEIGHT_PNL_BY_REGIME.csv',index=False)
pd.concat(mechanisms).to_csv(OUT/'PORTFOLIO_REMOVED_PROMOTED_RETAINED_PNL.csv',index=False)
pd.concat(interactions).to_csv(OUT/'WEIGHT_FACTORIAL_INTERACTION_NORMS.csv',index=False)

plt.rcParams.update({'pdf.fonttype':42,'font.size':9})
fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
e=pd.DataFrame(effects);q=e[e.target.eq('DIRECT_RETURN')&e.vix_policy.eq(0)&e.scope.eq('ALL')&e.cost.eq('FIXED_6BP')&e.metric.eq('ce_gamma2')]
grid=q.set_index('measure')[['selection_only','allocation_only','combined']]*1e4
bound=abs(grid.to_numpy()).max();im=axes[0].imshow(grid,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto')
axes[0].set_yticks(range(len(grid)),grid.index);axes[0].set_xticks(range(3),['Selection','Allocation','Both'],rotation=30)
axes[0].set_title('A  K=15: matched CE difference (bp)');fig.colorbar(im,ax=axes[0])
for i in range(len(grid)):
    for j in range(3):axes[0].text(j,i,f'{grid.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
for ax,col,title in [(axes[1],'sharpe','B  Selection depth: H3 Sharpe'),(axes[2],'ce_gamma2','C  Selection depth: CE (bp)')]:
    q=summary[summary.family.eq('R14')&summary.scope.eq('ALL')&summary.cost.eq('FIXED_6BP')]
    for rule,g in q[q.measure.isin(['RETURN_TOPK','EPI_LCB','TOTAL_LCB','LOW_EPI','SELECTION_STABILITY'])].groupby('measure'):
        g=g.sort_values('k');ax.plot(g.k,g[col]*(1e4 if col=='ce_gamma2' else 1),marker='o',label=rule)
    ax.set(title=title,xlabel='Candidate budget K',xticks=[12,15,18,20]);ax.legend(fontsize=6)
fig.savefig(OUT/'HARMONIZED_SELECTION_ALLOCATION_K.png',dpi=300)
fig.savefig(OUT/'HARMONIZED_SELECTION_ALLOCATION_K.pdf');plt.close(fig)

# Explicitly missing cross-K factorial cells are not synthesized from K=15.
missing=[]
for k in [12,18,20]:
    for target in ['DIRECT_RETURN','DIRECT_RANK']:
        for measure in sorted(set(r11.measure)|set(r13.measure)):
            missing.append(dict(k=k,target=target,measure=measure,scope='COMPLETE_SELECTION_X_ALLOCATION_FACTORIAL',status='NOT_TESTED'))
pd.DataFrame(missing).to_csv(OUT/'UNAVAILABLE_CROSS_K_FACTORIAL.csv',index=False)
status=dict(status='COMPLETED_SAVED_PATH_REEVALUATION',date_count=1566,seeds=3,policies=data.policy_id.nunique(),summary_rows=len(summary),
    cost_contracts=['FIXED_6BP','TURNOVER_ONEWAY_3BP'],r11_r13_control_parity_max=parity,
    full_K_factorial='K15_COMPLETE; other K only R14 depth study',independent_price_reconstruction=False,
    confirmatory=False,r21_modified=False)
(OUT/'HARMONIZATION_QA.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
(OUT/'INPUT_HASH_LOCKS.json').write_text(json.dumps(locks,indent=2),encoding='utf-8')
print(json.dumps(status,indent=2))
