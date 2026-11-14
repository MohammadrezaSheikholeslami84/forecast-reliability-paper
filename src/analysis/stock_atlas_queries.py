"""Exact saved-policy drill-down; component PnL is gross H3 contribution."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ATLAS=Path(globals().get('OUT',Path(__file__).resolve().parent/'ALL_RESEARCH_RESULTS_20261111/18_COMPLETE_STOCK_MECHANISM_ATLAS'))
def scope_name(year=None,regime=None):
    if year is not None and regime:return f'YEAR_{year}__{regime}'
    if year is not None:return f'YEAR_{year}'
    return regime or 'ALL'

@lru_cache(maxsize=1)
def financial_table():return pd.read_csv(ATLAS/'ALL_POLICY_FINANCIAL_METRICS_BY_YEAR_REGIME.csv.gz')
@lru_cache(maxsize=2)
def named_table(target,gate):return pd.read_csv(ATLAS/f'NAMED_STOCK_BY_YEAR_REGIME_{target}_VIX{gate}.csv.gz')

@lru_cache(maxsize=1)
def stock_risk_table():return pd.read_csv(ATLAS/'STOCK_CONTRIBUTION_RISK_ALL_YEAR_REGIMES.csv.gz')
@lru_cache(maxsize=1)
def wealth_table():return pd.read_csv(ATLAS/'STOCK_TERMINAL_WEALTH_ATTRIBUTION_ALL_YEARS.csv.gz')

@lru_cache(maxsize=2)
def dated_diagnostics(target,gate):
    r=pd.read_parquet(ATLAS/f'DATED_PORTFOLIO_DIAGNOSTICS_{target}_VIX{gate}.parquet');r['dt']=pd.to_datetime(r.dt);return r

def inspect_policy(target='DIRECT_RETURN',measure='EPISTEMIC',stage='POST_ALLOCATION',year=2022,regime=None,cost='net_h3_fixed6bp',vix_mode=1,seed='SEED_MEAN'):
    """Return all named stocks plus complete matched whole-portfolio metrics.

    Named contributions average ALL dates including absence; they are not
    compounded annual stock returns or standalone tradable stock portfolios.
    """
    scope=scope_name(year,regime);f=financial_table()
    q=f[(f.target==target)&(f.measure==measure)&(f.cell==stage)&(f.vix_policy==vix_mode)&(f.scope==scope)&(f.cost_protocol==cost)&(f.seed.astype(str)==str(seed))]
    if len(q)!=1:raise ValueError('No unique saved configuration: verify the supplied identifiers')
    n=named_table(target,vix_mode)
    n=n[(n.measure==measure)&(n.cell==stage)&(n.scope==scope)].copy()
    stocks=n.groupby('ticker').agg(mean_matched_stock_pnl_bp=('mean_matched_stock_pnl_bp','sum'),mean_weight_change_pp=('mean_weight_change_pp','sum'),mean_absolute_weight_change_pp=('mean_absolute_weight_change_pp','sum'),weight_up_seed_dates=('weight_up_seed_dates','sum'),weight_down_seed_dates=('weight_down_seed_dates','sum')).reset_index().sort_values('mean_matched_stock_pnl_bp')
    risk=stock_risk_table();risk=risk[(risk.target==target)&(risk.vix_policy==vix_mode)&(risk.measure==measure)&(risk.cell==stage)&(risk.scope==scope)]
    stocks=stocks.merge(risk[['ticker','component_sd_bp','component_es5_bp','component_var5_bp']],on='ticker',how='left',validate='one_to_one')
    wealth=wealth_table();wealth=wealth[(wealth.target==target)&(wealth.vix_policy==vix_mode)&(wealth.measure==measure)&(wealth.cell==stage)&(wealth.scope==scope)&(wealth.cost_protocol==cost)]
    if len(wealth):stocks=stocks.merge(wealth[['ticker','terminal_wealth_contribution_pp']],on='ticker',how='left',validate='one_to_one')
    d=dated_diagnostics(target,vix_mode);d=d[d.measure.eq(measure)]
    if year is not None:d=d[d.dt.dt.year.eq(year)]
    if regime and regime.startswith('COVID_20200220'):d=d[d.dt.between('2020-02-20','2020-03-24')]
    elif regime=='PAPER_COVID_20200219_20200323':d=d[d.dt.between('2020-02-19','2020-03-23')]
    elif regime=='PAPER_2022_SELLOFF_20220103_20221014':d=d[d.dt.between('2022-01-03','2022-10-14')]
    elif regime and regime!='ALL':d=d[d.regime.eq(regime)]
    if str(seed)!='SEED_MEAN':d=d[d.seed.eq(int(seed))]
    mechanical=['turnover_l1','active_share','allocation_sensitivity','hhi','effective_holdings','selection_overlap','replacement_count','uncertainty_exposure','cap_binding_count']
    actual=d[d.cell.eq(stage)][mechanical].mean();control=d[d.cell.eq('CONTROL')][mechanical].mean()
    mechanics=pd.DataFrame({'actual':actual,'control':control,'delta':actual-control})
    return {'scope':scope,'policy_label':f'{target} | {measure} | {stage} | VIX {vix_mode}', 'cost_label':cost,'whole_policy_financial_metrics':q.T,'whole_policy_weight_diagnostics':mechanics,'all_named_stocks':stocks,'stocks_by_position_category':n,'terminal_wealth_attribution':wealth,'interpretation':'Named-stock gross attribution averages three seeds; use SEED_MEAN for its matched financial comparison. Costs and nonlinear risk metrics belong to whole policy paths. Terminal wealth uses a documented ex-post policy-prefix/control-suffix accounting convention; no causal or investable single-stock counterfactual is implied.'}

def inspect_stock(ticker,target='DIRECT_RETURN',measure='EPISTEMIC',stage='POST_ALLOCATION',year=2022,regime=None,vix_mode=1,seed=None,date=None):
    cols=['dt','seed','fold_id','phase','regime','measure','ticker','CONTROL','SELECTION_ONLY','ALLOCATION_ONLY','BOTH','POST_ALLOCATION','realized_h3','reliability_z','uncertainty_percentile_in_candidate_set','selection_weight_component','allocation_weight_component','joint_weight_interaction','reweight_weight_component']
    filters=[('measure','==',measure),('ticker','==',ticker)]
    q=pd.read_parquet(ATLAS/f'STOCK_DATE_FACTORIAL_{target}_VIX{vix_mode}.parquet',columns=cols,filters=filters)
    q['dt']=pd.to_datetime(q.dt)
    if year is not None:q=q[q.dt.dt.year==year]
    if regime and regime.startswith('COVID_20200220'):q=q[q.dt.between('2020-02-20','2020-03-24')]
    elif regime=='PAPER_COVID_20200219_20200323':q=q[q.dt.between('2020-02-19','2020-03-23')]
    elif regime=='PAPER_2022_SELLOFF_20220103_20221014':q=q[q.dt.between('2022-01-03','2022-10-14')]
    elif regime and regime!='ALL':q=q[q.regime==regime]
    if seed is not None:q=q[q.seed==seed]
    if date is not None:q=q[q.dt==pd.Timestamp(date)]
    q=q.copy();q['actual_weight']=q[stage];q['control_weight']=q.CONTROL;q['weight_change_pp']=(q[stage]-q.CONTROL)*100;q['matched_gross_stock_pnl_bp']=(q[stage]-q.CONTROL)*q.realized_h3*10000
    eps=1e-12;dw=q[stage]-q.CONTROL
    q['observed_position_change']=np.select([abs(dw)<=eps,(q.CONTROL>eps)&(q[stage]<=eps),(q.CONTROL<=eps)&(q[stage]>eps),dw>eps],['UNCHANGED','POSITION_REMOVED','POSITION_ADDED','WEIGHT_INCREASED'],default='WEIGHT_REDUCED')
    q['cap_binding']=q[stage]>=.1-1e-6
    q['explanation_status']='OBSERVED_POLICY_MECHANICS; ELIGIBILITY_AND_OPTIMIZER_SHADOW_PRICES_NOT_RECORDED'
    if stage=='BOTH':
        terms=['selection_weight_component','allocation_weight_component','joint_weight_interaction']
        q['largest_absolute_mechanical_component']=q[terms].abs().idxmax(axis=1)
    return q.sort_values(['dt','seed'])

def plot_policy_stock_contributions(result,top_each_side=10):
    metric='terminal_wealth_contribution_pp' if 'terminal_wealth_contribution_pp' in result['all_named_stocks'] else 'mean_matched_stock_pnl_bp'
    q=result['all_named_stocks'].sort_values(metric)
    q=pd.concat([q.head(top_each_side),q.tail(top_each_side)]).drop_duplicates('ticker').sort_values(metric)
    fig,ax=plt.subplots(figsize=(7,5.5),layout='constrained')
    ax.barh(q.ticker,q[metric],color=np.where(q[metric]>=0,'#2171b5','#cb181d'))
    ax.axvline(0,color='black',lw=.7)
    ax.set_xlabel('Contribution to matched terminal wealth difference (pp)' if metric=='terminal_wealth_contribution_pp' else 'Mean matched gross H3 contribution (bp; zeros retained)',fontsize=9)
    ax.set_title(result['policy_label'].replace('_',' ')+'\n'+result['scope']+' | '+result['cost_label'],fontsize=9)

    return fig

def export_query(result,folder):
    p=Path(folder);p.mkdir(parents=True,exist_ok=True)
    result['whole_policy_financial_metrics'].to_csv(p/'WHOLE_POLICY_METRICS.csv')
    result['whole_policy_weight_diagnostics'].to_csv(p/'WHOLE_POLICY_WEIGHT_DIAGNOSTICS.csv')
    result['all_named_stocks'].to_csv(p/'ALL_NAMED_STOCKS.csv',index=False)
    result['stocks_by_position_category'].to_csv(p/'ALL_STOCK_CATEGORY_CONTRIBUTIONS.csv',index=False)
    plot_policy_stock_contributions(result).savefig(p/'STOCK_CONTRIBUTIONS.pdf')
