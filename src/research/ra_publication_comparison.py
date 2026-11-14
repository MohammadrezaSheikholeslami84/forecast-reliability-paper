"""Publication-grade paired reporting from frozen H3 Kaggle artifacts.

Only complete, same-calendar, same-yearly-three-phase, same-cost H3 return
streams enter the primary economic comparison. No OOS parameter selection.
All Sharpe inference remains exploratory for repeatedly used 2019-2025 OOS.

This file is embedded inside notebooks 05 and 08 by build_notebooks.py.
"""
from __future__ import annotations
from pathlib import Path
import os
import re
import json
import math
import numpy as np
import pandas as pd
from ra_core import metrics_return, require_official_upstream_h3

REPORT_COST_BP = 6.0
REPORT_DATE_COUNT = 1564  # Officially re-priced archived execution dates; verify live count from baseline
REPORT_DEFAULT_CUBE_MECHANISMS = None  # None means every complete cube policy.


def report_discover_roots(explicit=None, include_working=True):
    """Find genuine study output directories; never silently prefer one version."""
    if explicit is None:
        explicit = os.getenv('RA_EXPERIMENT_DIRS', '')
    if isinstance(explicit, str):
        user = [Path(x.strip()) for x in explicit.split(',') if x.strip()]
    else:
        user = [Path(x) for x in explicit]
    if user:
        for p in user:
            if not p.is_dir():
                raise FileNotFoundError('An explicit Saved-Version root does not exist: ' + str(p))
        roots = []
        for p in user:
            if p.name.startswith('RA_') and any((p/f).exists() for f in ('RESEARCH_MANIFEST.json','RA10_CONFIG.json','CUBE11_CONFIG.json')):
                roots.append(p)
            else:
                nested = sorted(x for x in p.rglob('RA_*') if x.is_dir() and (
                    (x/'RESEARCH_MANIFEST.json').is_file() or (x/'RA10_CONFIG.json').is_file() or
                    (x/'CUBE11_CONFIG.json').is_file()))
                if not nested:
                    raise FileNotFoundError('No recognized RA study folders below '+str(p))
                roots.extend(nested)
    else:
        bases = [Path('/kaggle/input/notebooks')]
        if include_working:
            bases.append(Path('/kaggle/working'))
        roots = []
        for base in bases:
            if base.exists():
                roots.extend(x for x in base.rglob('RA_*') if x.is_dir() and (
                    (x/'RESEARCH_MANIFEST.json').is_file() or (x/'RA10_CONFIG.json').is_file() or
                    (x/'CUBE11_CONFIG.json').is_file()))
    roots = sorted(set(p.resolve() for p in roots))
    if not roots:
        return []
    unique_study = {}
    for r in roots:
        m = re.match(r'^RA_(\d{2})_', r.name)
        if not m:
            continue
        identifier = m.group(1)
        if identifier in unique_study and unique_study[identifier] != r:
            raise RuntimeError('More than one Saved Version for Notebook '+identifier+
                ': '+str(unique_study[identifier])+' AND '+str(r)+
                '. Remove one input or explicitly specify RA_EXPERIMENT_DIRS.')
        unique_study[identifier] = r
    return list(unique_study.values())


def report_strategy_metadata(study, label, forecast_id='', reliability_model='', protocol='', mechanism=''):
    tag = str(label).upper()
    result = dict(forecast_target=str(forecast_id or ''), reliability_model=str(reliability_model or ''),
                  decision_mechanism=str(mechanism or ''), optimization_protocol=str(protocol or 'FROZEN'),
                  experimental_family=study, original_baseline=False,
                  economic_comparable=True, exclusion_reason='')
    if study == 'REFERENCE' and tag in ('FROZEN_OURS', 'VIX_ONLY', 'STANDARD'):
        result['forecast_target'] = 'RANK_H1_ORIGINAL'
        result['reliability_model'] = 'ORIGINAL_U_PERCENTILE' if tag == 'FROZEN_OURS' else 'NONE'
        result['decision_mechanism'] = 'ORIGINAL_OURS' if tag == 'FROZEN_OURS' else tag
        result['original_baseline'] = True
    elif study == '11':
        result['decision_mechanism'] = mechanism
    elif study == '01':
        # Native NB01 preserves the mapper in each strategy label. Reporting
        # every mapper as original H1 hides CALIB H1/H3 and rank/raw variants.
        # Keep the exact source mode; this does not certify its training labels.
        result['forecast_target'] = label.split('__')[0]
        result['decision_mechanism'] = label
        result['reliability_model'] = 'ORIGINAL_U_PERCENTILE'
    elif study == '06':
        # Native NB06 tags are GPU::<mode>::seed::pool::decision (using __).
        # GPU denotes the execution family, not the forecast. Preserve the
        # exact source mode, including its H1/H3 target and training head.
        result['forecast_target'] = label.split('__')[1] if label.startswith('GPU__') else label.split('__')[0]
        result['decision_mechanism'] = label
        result['reliability_model'] = 'TRAINED_DIRECT_RETURN_HEAD'
    else:
        result['decision_mechanism'] = label
        result['forecast_target'] = 'RANK_H1_ORIGINAL' if study in ('03','04','09') else 'NOT_SPECIFIED'
        result['reliability_model'] = 'STUDY_SPECIFIC'
    if 'ORACLE' in tag:
        result['economic_comparable'] = False
        result['exclusion_reason'] = 'NONTRADEABLE_LOOKAHEAD_ORACLE'
    elif 'LONGSHORT' in tag or 'LONG_SHORT' in tag:
        result['economic_comparable'] = False
        result['exclusion_reason'] = 'DIFFERENT_LEVERAGE_AND_COST_PROTOCOL'
    elif 'SHUFFLE' in tag or 'PLACEBO' in tag:
        result['economic_comparable'] = False
        result['exclusion_reason'] = 'RANDOMIZED_DIAGNOSTIC_NOT_DEPLOYABLE_POLICY'
    return result


def report_normalize_series(raw, ref, name, strict_fee=True):
    """Return validated aligned frame, or raise. No partial-date inner merges."""
    required = ('dt', 'phase', 'gross', 'net')
    miss = [c for c in required if c not in raw.columns]
    if miss:
        raise ValueError(name+' missing H3 return fields: '+str(miss))
    q = raw.copy()
    q['dt'] = pd.to_datetime(q['dt'], errors='raise').dt.normalize()
    q['phase'] = pd.to_numeric(q['phase'], errors='raise').astype(int)
    if q.dt.duplicated().any():
        raise ValueError(name+': duplicate decision dates (possible multi-seed mixed data)')
    if len(q) != len(ref) or set(q.dt) != set(ref.dt):
        raise ValueError(name+': incomplete or mismatched OOS calendar '+str(len(q)))
    if not np.isfinite(q[['gross', 'net']].to_numpy(dtype=float)).all():
        raise ValueError(name+': nonfinite returns')
    keys = ref[['dt', 'phase', 'entry_date', 'exit_date']].copy()
    keys['dt'] = pd.to_datetime(keys.dt).dt.normalize()
    z = keys.merge(q, on='dt', how='left', suffixes=('_ref', ''),validate='one_to_one',indicator=True)
    if not z['_merge'].eq('both').all() or not z.phase_ref.eq(z.phase).all():
        raise ValueError(name+': H3 date/yearly-phase mismatch')
    clock_status = 'DATE_PHASE_ONLY_RESULT_HAS_NO_PRICE_CLOCK'
    if all(x in q.columns for x in ('entry_date', 'exit_date')):
        for k in ('entry_date', 'exit_date'):
            if not pd.to_datetime(z[k], errors='raise').dt.normalize().eq(
                pd.to_datetime(z[k+'_ref'], errors='raise').dt.normalize()).all():
                raise ValueError(name+': H3 entry/exit clocks differ from Official XNYS/EODHD')
        clock_status = 'EXACT_H3_ENTRY_EXIT_CLOCK_VERIFIED'
    if strict_fee:
        expected = z.gross.to_numpy(float) - REPORT_COST_BP/10000.
        if not np.allclose(z.net.to_numpy(float),expected,atol=1e-9,rtol=0):
            diff=float(np.max(np.abs(z.net.to_numpy(float)-expected)))
            raise ValueError(name+': fee contract is not original 6bp, maximum mismatch='+str(diff))
    return z[['dt', 'phase', 'gross', 'net']].sort_values('dt').reset_index(drop=True), clock_status


def report_expand_study_inputs(roots, ref, include_cube=True, cube_mechanisms=None):
    """Yield complete, validated strategy returns with explicit provenance.

    Fold-level CUBE11 shards are never treated as full OOS; the 26-fold FULL11
    rollup is required. Each candidate is checked before any metric is emitted.
    """
    results = []
    audit = []
    seen = set()
    for root in roots:
        match = re.match(r'^RA_(\d{2})_',root.name)
        if not match:
            continue
        study = match.group(1)
        if study not in ('00',):
            require_official_upstream_h3([root], 'publication '+study)
        if study in ('00','05','08','10','12'):
            continue  # notebook 12 is a cost-scenario report, not a strategy.
        # Explicitly surface full-archive-unexecutable strategies. These are
        # never full OOS returns and MUST NOT be reported as tested successes.
        for excluded_file in sorted(root.glob('*_H3_INELIGIBLE.json')):
            meta=json.loads(excluded_file.read_text())
            audit.append({'study':study,'strategy':meta.get('strategy',excluded_file.stem),
                 'file':str(excluded_file),'status':'EXCLUDED_UNEXECUTABLE_FULL_ARCHIVE',
                 'reason':'H3 price coverage below 98% on '+str(meta.get('n_failed_dates'))+
                    ' archived dates; no complete economic return stream'})
        for f in sorted(root.iterdir()):
            if not f.is_file() or not f.name.lower().endswith('_returns.csv'):
                continue
            if f.name.startswith('CUBE11__') or f.name.startswith('FULL11__'):
                continue
            label = f.name[:-len('_returns.csv')]
            if label in ('00_FROZEN_OURS','00_LOCKED_OURS','FROZEN_OURS','VIX','STANDARD'):
                continue
            key=(study,label)
            if key in seen:
                raise RuntimeError('Duplicate strategy key across attached versions: '+str(key))
            seen.add(key)
            try:
                raw=pd.read_csv(f)
                met=report_strategy_metadata(study,label)
                # Oracle/long-short use different economic contracts, so never
                # silently add them to ordinary long-only 6bp primary inference.
                if not met['economic_comparable']:
                    audit.append({'study':study,'strategy':label,'file':str(f),
                                  'status':'EXCLUDED_NONCOMPARABLE','reason':met['exclusion_reason']})
                    continue
                ret,clock=report_normalize_series(raw,ref,label)
                weightfile=f.with_name(label+'_weights.parquet')
                results.append(dict(study=study,label=label,source=str(f),returns=ret,
                                    weight_file=str(weightfile) if weightfile.is_file() else '',
                                    clock_status=clock,metadata=met,extra={}))
                audit.append({'study':study,'strategy':label,'file':str(f),
                              'status':'COMPLETE_MATCHED_OFFICIAL_H3_6BP','reason':clock})
            except (KeyError,TypeError,ValueError,AssertionError) as exc:
                audit.append({'study':study,'strategy':label,'file':str(f),
                              'status':'EXCLUDED_INVALID_OR_INCOMPLETE','reason':str(exc)[:600]})
        if study=='11' and include_cube:
            cube_files=sorted(root.glob('FULL11__*.parquet'))
            comp=root/'CUBE11_COMPLETENESS_AND_CAVEATS.json'
            declared_count=None
            if comp.is_file():
                declared_count=int(json.loads(comp.read_text()).get('full_oos_combinations',0))
                if declared_count>0 and not cube_files:
                    raise RuntimeError('Notebook11 summary advertises full OOS but no FULL11__*.parquet raw returns are attached')
            for f in cube_files:
                # Read one full combination, then independently validate each method.
                whole=pd.read_parquet(f)
                for field in ('dt','phase','mechanism','gross','net'):
                    if field not in whole.columns:
                        raise AssertionError(f'Notebook11 complete output missing {field}: {f}')
                for mechanism,raw in whole.groupby('mechanism',sort=False):
                    if cube_mechanisms is not None and mechanism not in cube_mechanisms:
                        continue
                    label=f.stem+'__'+str(mechanism)
                    key=(study,label)
                    if key in seen:raise RuntimeError('Duplicate cube policy '+label)
                    seen.add(key)
                    try:
                        forecasts=raw['forecast_id'].unique() if 'forecast_id' in raw else []
                        reliabilities=raw['reliability_model'].unique() if 'reliability_model' in raw else []
                        protocols=raw['protocol'].unique() if 'protocol' in raw else []
                        if len(forecasts)!=1 or len(reliabilities)!=1 or len(protocols)!=1:
                            raise ValueError('Ambiguous cube axis labels')
                        met=report_strategy_metadata('11',label,forecasts[0],reliabilities[0],protocols[0],mechanism)
                        if not met['economic_comparable']:
                            audit.append({'study':'11','strategy':label,'file':str(f),
                                          'status':'EXCLUDED_NONCOMPARABLE','reason':met['exclusion_reason']})
                            continue
                        ret,clock=report_normalize_series(raw,ref,label)
                        extra={}
                        for original,new in [('active_share_vs_vix','mean_active_share_vs_vix_only'),
                                             ('target_rotation_proxy_same_phase','mean_target_rotation_proxy_same_phase'),
                                             ('n_cap','mean_number_at_cap'),('effective_n','mean_effective_number_positions')]:
                            if original in raw.columns:
                                extra[new]=float(pd.to_numeric(raw[original],errors='coerce').mean())
                        results.append(dict(study='11',label=label,source=str(f)+' :: '+str(mechanism),
                                            returns=ret,weight_file='',clock_status=clock,metadata=met,extra=extra))
                        audit.append({'study':'11','strategy':label,'file':str(f),
                                      'status':'COMPLETE_MATCHED_OFFICIAL_H3_6BP','reason':clock})
                    except (KeyError,TypeError,ValueError,AssertionError) as exc:
                        audit.append({'study':'11','strategy':label,'file':str(f),
                                      'status':'EXCLUDED_INVALID_OR_INCOMPLETE','reason':str(exc)[:600]})
            if declared_count is not None and cube_mechanisms is None:
                found=sum(1 for a in audit if a['study']=='11')
                if found!=declared_count:
                    raise RuntimeError('Notebook11 complete output count mismatch: CUBE11 says '+str(declared_count)+
                       ' policies, but only '+str(found)+' policy rows exist in FULL11 files. '+
                       'Please attach a consistent finished Notebook11 Saved Version.')
    return results,pd.DataFrame(audit,columns=['study','strategy','file','status','reason'])


def report_bootstrap_indices(n, block, n_draws, seed):
    """Shared calendar circular blocks: exact same resamples for both baselines."""
    if n_draws<200:raise ValueError('Need >=200 resamples for any CI')
    if block<1 or block>n:raise ValueError('Invalid calendar-block length')
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n,size=(n_draws,int(math.ceil(n/block))),dtype=np.int32)
    return ((starts[:,:,None]+np.arange(block,dtype=np.int32))%n).reshape(n_draws,-1)[:,:n]


def report_sharpe_draws(series,phase,indices,phase_masks=None):
    """Vectorized EXACT ddof=1 mean-of-three-sleeve-Sharpe bootstrap."""
    x=np.asarray(series,float)
    ph=np.asarray(phase,int)
    if len(x)!=len(ph) or not np.isfinite(x).all():raise ValueError('Invalid H3 return vector')
    n_draws=indices.shape[0]
    vals=x[indices]
    px=ph[indices]
    ss=np.zeros(n_draws,float)
    for k in range(3):
        mask=px==k if phase_masks is None else phase_masks[k]
        cnt=np.sum(mask,axis=1)
        if (cnt<12).any():raise ValueError('Bootstrap draw has fewer than 12 periods in a sleeve')
        summ=np.sum(np.where(mask,vals,0.),axis=1)
        summ2=np.sum(np.where(mask,vals*vals,0.),axis=1)
        mean=summ/cnt
        var=np.maximum(0,(summ2-summ*summ/cnt)/(cnt-1))
        std=np.sqrt(var)
        if (std<1e-14).any():raise ValueError('Degenerate bootstrap sleeve')
        ss+=np.sqrt(84.)*mean/std/3.
    return ss


def report_critical_test(sharpe_method,sharpe_ref,method_draws,ref_draws):
    """Exploratory centered paired-bootstrap null, NOT confirmatory p-value."""
    delta=float(sharpe_method-sharpe_ref)
    dd=np.asarray(method_draws,float)-np.asarray(ref_draws,float)
    lo,hi=np.quantile(dd,[.025,.975])
    centered=dd-delta
    p=(1+np.count_nonzero(np.abs(centered)>=abs(delta)))/(len(dd)+1)
    frac=(1+np.count_nonzero(dd<=0))/(len(dd)+1)
    return dict(delta_sr=delta,ci95_low=float(lo),ci95_high=float(hi),
        exploratory_centered_null_p=float(p),bootstrap_fraction_delta_le_zero=float(frac),
        bootstrap_replications=len(dd))


def report_holm(pvals):
    x=np.asarray(pvals,float);out=np.full(len(x),np.nan)
    good=np.where(np.isfinite(x))[0]
    order=good[np.argsort(x[good])]
    current=0.
    for n,i in enumerate(order):
        current=max(current,float(x[i])*(len(order)-n))
        out[i]=min(current,1.)
    return out


def report_weight_stats(weight_path,ref_dates,phase,ours_weights=None,vix_weights=None):
    """Target-weight *rotation proxy*, NOT realized transaction turnover."""
    p=Path(weight_path)
    if not p.is_file():return {}
    q=pd.read_parquet(p,columns=['dt','ticker','weight'])
    for c in ('dt','ticker','weight'):
        if c not in q:raise ValueError(str(p)+' missing weight column '+c)
    q['dt']=pd.to_datetime(q.dt).dt.normalize()
    if q.duplicated(['dt','ticker']).any():raise ValueError('Duplicate target weights '+str(p))
    if set(q.dt)!=set(ref_dates):raise ValueError('Unmatched weighted strategy dates '+str(p))
    wide=q.pivot(index='dt',columns='ticker',values='weight').fillna(0.).sort_index()
    if (wide.sum(axis=1)-1.).abs().max()>1e-4:raise ValueError('Weight budget violation '+str(p))
    calendar=pd.DataFrame({'dt':pd.to_datetime(ref_dates),'phase':np.asarray(phase,int)}).set_index('dt').sort_index()
    calendar['year']=calendar.index.year
    pieces=[]
    for (_, _),rows in calendar.groupby(['year','phase']):
        if len(rows)<2:continue
        w=wide.reindex(rows.index).fillna(0.).to_numpy(float)
        pieces.extend((.5*np.abs(np.diff(w,axis=0)).sum(axis=1)).tolist())
    res={'mean_target_rotation_proxy_same_phase':float(np.mean(pieces)) if pieces else np.nan,
         'mean_effective_number_positions':float(np.mean(1./np.maximum(
             np.square(wide.to_numpy(float)).sum(axis=1),1e-12))),
         'mean_number_at_cap':float(np.mean((wide.to_numpy(float)>.10-1e-5).sum(axis=1)))}
    for tag,baseline in [('ours',ours_weights),('vix_only',vix_weights)]:
        if baseline is not None:
            b=baseline.copy();b['dt']=pd.to_datetime(b.dt).dt.normalize()
            bw=b.pivot(index='dt',columns='ticker',values='weight').fillna(0.)
            both=sorted(set(wide.columns)|set(bw.columns))
            a=wide.reindex(columns=both,fill_value=0.).to_numpy(float)
            c=bw.reindex(index=wide.index,columns=both,fill_value=0.).to_numpy(float)
            res['mean_active_share_vs_'+tag]=float(np.mean(.5*np.abs(a-c).sum(axis=1)))
    return res


def report_final_tables(ref, vix, standard, candidates, number_boots=1500, block=24,
                        primary_family=(), ours_weights=None, vix_weights=None):
    """Calculate all 6bp matched metrics and paired statistical contrasts.

    `primary_family` is an explicit list of strategy IDs 'study::label' chosen
    BEFORE reading any new OOS values; defaults to no confirmatory family.
    """
    # metrics_return is defined in the preceding embedded ra_core.py cell.
    # Keep ref with entry/exit clocks through all three strict joins.
    original_ref_with_clocks=ref.copy()
    ref, _=report_normalize_series(ref,original_ref_with_clocks,'FROZEN_OURS')
    vix, _=report_normalize_series(vix,original_ref_with_clocks,'VIX_ONLY')
    standard, _=report_normalize_series(standard,original_ref_with_clocks,'STANDARD')
    items=[dict(study='REFERENCE',label='FROZEN_OURS',source='frozen previous Kaggle MVO weights',
                returns=ref,weight_file='',clock_status='EXACT_REFERENCE',
                metadata=report_strategy_metadata('REFERENCE','FROZEN_OURS'),extra={}),
           dict(study='REFERENCE',label='VIX_ONLY',source='recomputed matched VIX-only optimizer',
                returns=vix,weight_file='',clock_status='EXACT_REFERENCE',
                metadata=report_strategy_metadata('REFERENCE','VIX_ONLY'),extra={}),
           dict(study='REFERENCE',label='STANDARD',source='recomputed matched Standard optimizer',
                returns=standard,weight_file='',clock_status='EXACT_REFERENCE',
                metadata=report_strategy_metadata('REFERENCE','STANDARD'),extra={})]
    items.extend(candidates)
    declared = set(primary_family)
    available = {e['study']+'::'+e['label'] for e in items}
    if not declared.issubset(available):
        raise AssertionError('Predeclared RA_PRIMARY_FAMILY missing finished complete streams: '+str(sorted(declared-available)))
    ix=report_bootstrap_indices(len(ref),block,number_boots,84210+block)
    ph=ref.phase.to_numpy(int)
    mask={k: ph[ix]==k for k in range(3)}
    ours_sr=metrics_return(ref.net,ph)['sharpe']
    vix_sr=metrics_return(vix.net,ph)['sharpe']
    base_ours=report_sharpe_draws(ref.net,ph,ix,mask)
    base_vix=report_sharpe_draws(vix.net,ph,ix,mask)
    dat=[];ci=[]
    for i,entry in enumerate(items):
        q=entry['returns'];id_=entry['study']+'::'+entry['label']
        m=metrics_return(q.net,ph,cost_bp=REPORT_COST_BP)
        if not np.isfinite(m['sharpe']):raise AssertionError('Invalid H3 performance '+id_)
        draws=report_sharpe_draws(q.net,ph,ix,mask)
        a=report_critical_test(m['sharpe'],ours_sr,draws,base_ours)
        b=report_critical_test(m['sharpe'],vix_sr,draws,base_vix)
        meta=dict(entry['metadata'])
        row={
          'strategy_id':id_, 'study':entry['study'],'method':entry['label'],
          'source_file':entry['source'],'h3_clock_status':entry['clock_status'],
          'n_dates':len(q),'n_folds':26,'roundtrip_cost_bp':REPORT_COST_BP,
          **meta,
          'sharpe':m['sharpe'], 'delta_sr_vs_original_ours':a['delta_sr'],
          'delta_sr_vs_vix_only':b['delta_sr'],
          'ci95_low_delta_sr_vs_ours':a['ci95_low'],'ci95_high_delta_sr_vs_ours':a['ci95_high'],
          'ci95_low_delta_sr_vs_vix':b['ci95_low'],'ci95_high_delta_sr_vs_vix':b['ci95_high'],
          'exploratory_p_delta_sr_vs_ours':a['exploratory_centered_null_p'],
          'exploratory_p_delta_sr_vs_vix':b['exploratory_centered_null_p'],
          'bootstrap_fraction_delta_vs_ours_le_zero':a['bootstrap_fraction_delta_le_zero'],
          'bootstrap_fraction_delta_vs_vix_le_zero':b['bootstrap_fraction_delta_le_zero'],
          'bootstrap_block_dates':block,'bootstrap_replications':number_boots,
          'annual_mean_return_phase':m['annual_mean_return_phase'],
          'annual_volatility_phase':m['annual_volatility_phase'],
          'maxdd_mean_phase':m['maxdd_mean_phase'],
          'maxdd_worst_phase':m['maxdd_worst_phase'],
          'sortino_mean_phase':m['sortino_mean_phase'],
          'expected_shortfall_5pct_h3':m['es5_h3_return'],
          'cvar_5pct_h3':m['es5_h3_return'],
          'certainty_equivalent_gamma2_h3':m['ce_gamma2_period'],
          'certainty_equivalent_gamma5_h3':m['ce_gamma5_period'],
          'mean_h3_return':m['mean_h3_return'],
          'target_rotation_proxy_note':'NOT observed executed turnover; H3 full-liquidation 6bp assumed',
          'statistical_status':'EXPLORATORY_REUSED_2019_2025_OOS'
        }
        row.update(entry.get('extra',{}))
        if entry['weight_file']:
            row.update(report_weight_stats(entry['weight_file'],ref.dt,ref.phase,ours_weights,vix_weights))
        elif entry['study']=='REFERENCE':
            baseline=ours_weights if entry['label']=='FROZEN_OURS' else vix_weights if entry['label']=='VIX_ONLY' else None
            if baseline is not None:
                # In-memory baseline is handled via small diagnostic wrapper below.
                row.update(report_weight_stats_from_frame(baseline,ref.dt,ref.phase,
                                                           ours_weights,vix_weights))
        dat.append(row)
        for benchmark,test in [('ORIGINAL_OURS',a),('VIX_ONLY',b)]:
            ci.append({'strategy_id':id_,'benchmark':benchmark,
                       'block':block,'n_calendar_dates':len(q),
                       **test, 'study':entry['study'],
                       'statistical_status':'EXPLORATORY_REUSED_2019_2025_OOS'})
        if (i+1)%30==0:print('Publication table computed',i+1,'of',len(items),'complete strategies')
    out=pd.DataFrame(dat)
    inf=pd.DataFrame(ci)
    for suffix in ('ours','vix'):
        name='exploratory_p_delta_sr_vs_'+suffix
        adj='holm_exploratory_all_delta_vs_'+suffix
        out[adj]=np.nan
        scope=out.economic_comparable & ~out.original_baseline
        out.loc[scope,adj]=report_holm(out.loc[scope,name].to_numpy(float))
        fam=out.strategy_id.isin(primary_family)
        out['holm_predeclared_family_delta_vs_'+suffix]=np.nan
        if fam.any():
            out.loc[fam,'holm_predeclared_family_delta_vs_'+suffix]=report_holm(out.loc[fam,name].to_numpy(float))
    out['primary_family_predeclared']=out.strategy_id.isin(primary_family)
    out['primary_claim_eligible']=out.economic_comparable & out.primary_family_predeclared
    order=['strategy_id','study','method','forecast_target','reliability_model','decision_mechanism',
           'optimization_protocol','sharpe','delta_sr_vs_original_ours','delta_sr_vs_vix_only',
           'ci95_low_delta_sr_vs_ours','ci95_high_delta_sr_vs_ours',
           'ci95_low_delta_sr_vs_vix','ci95_high_delta_sr_vs_vix',
           'exploratory_p_delta_sr_vs_ours','exploratory_p_delta_sr_vs_vix',
           'holm_exploratory_all_delta_vs_ours','holm_exploratory_all_delta_vs_vix',
           'maxdd_worst_phase','sortino_mean_phase','cvar_5pct_h3',
           'mean_target_rotation_proxy_same_phase','mean_active_share_vs_ours',
           'mean_active_share_vs_vix_only','roundtrip_cost_bp','n_dates','economic_comparable']
    other=[x for x in out if x not in order]
    out=out.reindex(columns=order+other).sort_values(['economic_comparable','sharpe'],ascending=[False,False])
    inf=inf.sort_values(['benchmark','study','strategy_id'])
    return out.reset_index(drop=True),inf.reset_index(drop=True)


def report_weight_stats_from_frame(frame, dates, phase, ours_weights, vix_weights):
    """Same diagnostics as report_weight_stats, without needing a saved parquet."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'baseline_weights.parquet'
        frame.to_parquet(path,index=False)
        return report_weight_stats(path,dates,phase,ours_weights,vix_weights)


def report_table_validation(table,reference_sr=1.0475332395547516,tol=1e-6):
    """Hard-stop publication tables with mixed baselines, missing CIs or duplicates."""
    need=('strategy_id','method','sharpe','n_dates','roundtrip_cost_bp',
          'delta_sr_vs_original_ours','delta_sr_vs_vix_only',
          'ci95_low_delta_sr_vs_ours','ci95_high_delta_sr_vs_ours',
          'ci95_low_delta_sr_vs_vix','ci95_high_delta_sr_vs_vix',
          'exploratory_p_delta_sr_vs_ours','exploratory_p_delta_sr_vs_vix')
    missing=set(need)-set(table)
    if missing:raise AssertionError('Publication table missing '+str(missing))
    if table.strategy_id.duplicated().any():raise AssertionError('Duplicate publication strategy ID')
    if not table.n_dates.eq(int(table.loc[table.strategy_id.eq('REFERENCE::FROZEN_OURS'),'n_dates'].iloc[0])).all():raise AssertionError('Incomplete original archived H3 executed periods')
    if not np.allclose(table.roundtrip_cost_bp,REPORT_COST_BP):raise AssertionError('Mixed cost regimes')
    orig=table[table.strategy_id.eq('REFERENCE::FROZEN_OURS')]
    vix=table[table.strategy_id.eq('REFERENCE::VIX_ONLY')]
    if len(orig)!=1 or len(vix)!=1:raise AssertionError('Missing one of two frozen baselines')
    orig_sr=float(orig.sharpe.iloc[0]);vix_sr=float(vix.sharpe.iloc[0])
    if abs(orig_sr-reference_sr)>tol:raise AssertionError('Official H3 original-weight benchmark Sharpe changed')
    if not np.allclose(table.delta_sr_vs_original_ours.to_numpy(float),
                       table.sharpe.to_numpy(float)-orig_sr,atol=1e-10,rtol=0):
        raise AssertionError('Original Ours deltas do not reproduce')
    if not np.allclose(table.delta_sr_vs_vix_only.to_numpy(float),
                       table.sharpe.to_numpy(float)-vix_sr,atol=1e-10,rtol=0):
        raise AssertionError('VIX-only deltas do not reproduce')
    pcols=['exploratory_p_delta_sr_vs_ours','exploratory_p_delta_sr_vs_vix']
    for p in pcols:
        x=table[p].to_numpy(float)
        if not np.isfinite(x).all() or not np.logical_and(x>=0,x<=1).all():
            raise AssertionError('Invalid centered bootstrap p field '+p)
    for lower,upper in [('ci95_low_delta_sr_vs_ours','ci95_high_delta_sr_vs_ours'),
                        ('ci95_low_delta_sr_vs_vix','ci95_high_delta_sr_vs_vix')]:
        if not np.all(table[lower]<=table[upper]):raise AssertionError('Invalid CI ordering')
    return dict(n_strategies=len(table),n_methods_excluding_baselines=int((~table.original_baseline).sum()),
                original_ours_sharpe=orig_sr,vix_only_sharpe=vix_sr,
                original_minus_vix_delta=orig_sr-vix_sr,n_calendar_dates=int(orig.n_dates.iloc[0]),
                annualization='mean of 3 separate H3 phase Sharpes, sqrt(84)',
                all_inference_exploratory=True)
