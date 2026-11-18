from __future__ import annotations
import os,sys,re,io,gzip,json,math,hashlib,shutil,zipfile,glob,time,warnings
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf, OAS

IS_KAGGLE=Path('/kaggle/input').exists()
INPUT_ROOT=Path('/kaggle/input') if IS_KAGGLE else Path(os.environ.get('AI4TS_INPUT_ROOT','/mnt/data'))
OUT=Path('/kaggle/working/S32_MISSING_PRIMARY_SENSITIVITY' if IS_KAGGLE else os.environ.get('AI4TS_OUTPUT_ROOT','/mnt/data/AI4TS27_R06_COMPLETE_REMAINING_TEST'))
OUT.mkdir(parents=True,exist_ok=True)
CODE_VERSION='2026-11-09-r13-decision-reliability-v1'

# Paths can be set explicitly to avoid resolving ambiguous datasets.
REF_ZIP_OVERRIDE = os.environ.get('AI4TS_REFERENCE_ZIP','')
REF_DIRECTORY_OVERRIDE = os.environ.get('AI4TS_REFERENCE_DIR','')  # Kaggle extracted dataset root; auto-detected when empty
PRICE_PARQUET_OVERRIDE = os.environ.get('AI4TS_PRICE_PARQUET','')
VIX_PIT_CSV_OVERRIDE = os.environ.get('AI4TS_VIX_AUDIT','')  # Prefer ORIGINAL 00B_vix_source_audit.csv
# Fallback raw VIX is DISCOVERY ONLY until precise baseline gate parity passes.
# A new percentile reconstruction is NOT automatically an archival reproduction.
# Alternative: a true daily VIX close series with at least 252 pre-OOS sessions.
VIX_CLOSE_CSV_OVERRIDE = ''
VIX_LOOKBACK_SESSIONS = 252
RUN_NEW_REPLAYS = False
RUN_GROUPS = ('GATE_X_RHO','HIGH_VIX_MULTIPLIER')
# An empty tuple means all 26 folds; any subset is PREVIEW_ONLY and not paper-ready.
_preview=os.environ.get('AI4TS_PREVIEW_FOLDS','').strip()
FOLDS_PREVIEW_ONLY=tuple(int(x) for x in _preview.split(',') if x.strip())

EXPECTED_DATE_START='2019-07-01'
EXPECTED_DATE_END='2025-12-26'
EXPECTED_N_DATES=1566
EXPECTED_N_FOLDS=26
EXPECTED_N_SHARDS=78
SEEDS=(84210,84211,84212)
U_COLS={'SIGMA_A':'sigma_A_return','SIGMA_E':'sigma_E_return',
        'SIGMA_T':'sigma_T_return','U_RET_Q75':'U_ret_q75'}
STAGES=('IN_MVO','SELECT','POST','BOTH')
VIX_POLICIES=(0,1)
CAP=.10
SELECT_K=15
COV_LOOKBACK=126
MIN_COV_OBS=50
COV_HORIZON=3.0
BASE_RHO=.50   # THIS is replay rho, not the older paper's unrelated tau parameter.
BASE_GAMMA=10.0
BASE_VIX=.80
HIGH_VIX_GAMMA_MULT=2.0
ROUNDTRIP_BP=6.0
ONEWAY_BP=3.0
ASSERT_GROSS_TOL=5e-5
ASSERT_WEIGHT_TOL=1e-4


# Optional inputs. Empty values never trigger invented substitutes.
NB06_ARCHIVE_OVERRIDE=os.environ.get('AI4TS_NB06_ARCHIVE','')
HOLDOUT_FORECAST_DIR=os.environ.get('AI4TS_HOLDOUT_FORECAST_DIR','')
HOLDOUT_FREEZE_MANIFEST=os.environ.get('AI4TS_HOLDOUT_FREEZE_MANIFEST','')
EXECUTION_COST_FILE=os.environ.get('AI4TS_EXECUTION_COST_FILE','')
SURVIVORSHIP_MASTER_FILE=os.environ.get('AI4TS_SURVIVORSHIP_MASTER_FILE','')
VERIFIED_LEDGER_OVERRIDE=os.environ.get('AI4TS_VERIFIED_SENSITIVITY_LEDGER','')
R06_BOOTSTRAP_REPS=int(os.environ.get('AI4TS_R06_BOOTSTRAP_REPS','2000'))
R06_BOOTSTRAP_BLOCKS=(12,20,36)

RUN_STATUS={'research_status':'NOT_RUN','replayed_baseline_status':'NOT_VERIFIED',
            'missing_inputs':[],'notes':[],'reference_pack':None,'saved_unified_output':'MISSING',
            'experimental_run_completion':'NOT_RUN'}

def norm_dt(s):return pd.to_datetime(s,errors='raise').dt.normalize()
def must(cond,msg):
    if not bool(cond):raise AssertionError(msg)
def sha_bytes(buf):return hashlib.sha256(buf).hexdigest()
def sha_file(path,chunk=4*1024*1024):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(chunk),b''):h.update(buf)
    return h.hexdigest()
def write_json(path,obj):Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=True,default=str))
def candidates(name,root=INPUT_ROOT):
    # User data only: no automatic network calls, no Kaggle Notebook downloads.
    return sorted(p for p in root.rglob(name) if p.is_file())
def single(name,override='',allow_missing=False):
    if override:
        p=Path(override)
        if p.is_file():return p
        if allow_missing:return None
        raise FileNotFoundError(f'Explicit file missing: {p}')
    paths=candidates(name)
    if not paths:
        if allow_missing:return None
        raise FileNotFoundError(f'Missing file: {name}')
    if len(paths)>1:
        raise RuntimeError(f'Ambiguous file {name}: {[str(x) for x in paths[:12]]}; use *_OVERRIDE')
    return paths[0]

print('Environment:', 'Kaggle' if IS_KAGGLE else 'local validation')
print('Output folder:',OUT)
# Conservative reconstruction options; they never override the frozen 0.80 gate.
AI4TS_ALLOW_FRED_VIX=os.environ.get('AI4TS_ALLOW_FRED_VIX','1')=='1'
AI4TS_VIX_DAILY_SOURCE=os.environ.get('AI4TS_VIX_DAILY_SOURCE','')
AUTO_RECOVERY_LOG=[]

# Independent diagnostic stage: works even with incomplete input datasets.
from collections import Counter
RECOVERY_DIR=OUT/'RECOVERY_DIAGNOSTICS'
RECOVERY_DIR.mkdir(exist_ok=True,parents=True)
required_names=['REFERENCE_PACK_MANIFEST.json','AI4TS_2027_GAUSSIAN_ROBUSTNESS_REFERENCE.zip',
                '00B_vix_source_audit.csv','ROBUSTNESS_FULL_DATED_LEDGER.csv.gz',
                'REFERENCE_0P80_ANCHOR_PARITY.json','REFERENCE_0P80_FULL_OOS_PARITY.json',
                'PIT_VIX_GATE_PARITY.json','REFERENCE_EXTRACTION_INTEGRITY.json','daily.parquet']
found_paths={k:[str(x) for x in candidates(k)] for k in required_names}
old_reports={}
for name in ['REFERENCE_0P80_ANCHOR_PARITY.json','REFERENCE_0P80_FULL_OOS_PARITY.json',
             'PIT_VIX_GATE_PARITY.json','REFERENCE_EXTRACTION_INTEGRITY.json']:
    old_reports[name]=[]
    for p in candidates(name):
        try:
            old_reports[name].append({'path':str(p),'content':json.loads(p.read_text())})
        except Exception as exc:
            old_reports[name].append({'path':str(p),'read_error':str(exc)})
shard_counts={}
for mode in ['H3_RETURN_GAUSSIAN','H3_RANK_GAUSSIAN']:
    fs=sorted(INPUT_ROOT.rglob(f'PRED__{mode}__F*__S*.parquet'))
    shard_counts[mode]={'count':len(fs),'expected':78,'examples':[str(f) for f in fs[:2]]}
known_reference_paths=[]
for r in old_reports.get('REFERENCE_EXTRACTION_INTEGRITY.json',[]):
    p=r.get('content',{}).get('path')
    if p: known_reference_paths.append(p)
old_parity_states={k:[r.get('content',{}).get('status','UNKNOWN') for r in v] for k,v in old_reports.items()}
old_anchor=old_reports.get('REFERENCE_0P80_ANCHOR_PARITY.json',[])
old_full=old_reports.get('REFERENCE_0P80_FULL_OOS_PARITY.json',[])
reusable_ledger=[]
for ledger in candidates('ROBUSTNESS_FULL_DATED_LEDGER.csv.gz'):
    d=ledger.parent
    a=d/'REFERENCE_0P80_ANCHOR_PARITY.json'; f=d/'REFERENCE_0P80_FULL_OOS_PARITY.json'
    if a.is_file() and f.is_file():
        try:
            if json.loads(a.read_text()).get('status')=='PASS' and json.loads(f.read_text()).get('status')=='PASS':
                reusable_ledger.append(str(ledger))
        except Exception:pass
report={'code_version':CODE_VERSION,'available_files':found_paths,'shards':shard_counts,
        'historical_reports':old_reports,'historical_parity_states':old_parity_states,
        'known_previous_reference_paths':known_reference_paths,
        'verified_reusable_ledgers':reusable_ledger,
        'instructions':[
           'Attach your original Kaggle dataset named ai4ts-2027-gaussian-robustness-reference if available.',
           'The old robustness notebook confirms reference data existed in its prior run but it is not attached now.',
           'Previous parity FAIL is not acceptable for scientific claims or reuse.',
           'The PIT VIX gate PASS proves the 0.80 gating reconstruction on 1566 dates, not the full 0.75/0.85 percentile values.',
           'Attach original full-schema 00B VIX audit or inspect original producer output; do not reconstruct unseen percentiles from binary gates.'
        ]}
write_json(RECOVERY_DIR/'R06_RECOVERY_INVENTORY.json',report)
print('=== R06 RECOVERY DIAGNOSTICS ===')
for name,items in found_paths.items():print(f'{name}: {len(items)}')
for k,v in shard_counts.items():print(k,v['count'],'/',v['expected'])
print('Historical parity:',old_parity_states)
print('Verified reusable ledgers:',len(reusable_ledger))
print('Prior reference directory paths:',known_reference_paths)
if not found_paths['REFERENCE_PACK_MANIFEST.json'] and not found_paths['AI4TS_2027_GAUSSIAN_ROBUSTNESS_REFERENCE.zip']:
    print('ACTION: Add Input -> Your Datasets -> ai4ts-2027-gaussian-robustness-reference')
if not found_paths['00B_vix_source_audit.csv']:
    print('ACTION: obtain original 00B full-schema VIX audit; a gate-only parity JSON cannot replace it.')

def _read_reference_directory(root):
    root=Path(root)
    manifest=json.loads((root/'REFERENCE_PACK_MANIFEST.json').read_text())
    # Exact Kaggle unpack mappings established from the user-provided directory listing.
    # This is deliberately not a loose filename-only search: each mapping names its
    # original archive member and its known extracted Kaggle destination.
    extracted_map={
        'ORIGINAL_02_shared_formula_params_by_fold.csv.gz':
            'ORIGINAL_02_shared_formula_params_by_fold.csv/ORIGINAL_02_shared_formula_params_by_fold.csv',
        'ORIGINAL_05_candidate_pool_audit.csv.gz':
            'ORIGINAL_05_candidate_pool_audit.csv/ORIGINAL_05_candidate_pool_audit.csv',
        'ORIGINAL_DUAL_SAVED_DATED_RETURNS.csv.gz':
            'ORIGINAL_DUAL_SAVED_DATED_RETURNS.csv/00_ALL_ORIGINAL_DATED_POLICY_RETURNS.csv',
        'ORIGINAL_DUAL_WEIGHT_ANCHORS.csv.gz':
            'ORIGINAL_DUAL_WEIGHT_ANCHORS.csv',
    }
    def locate(name):
        direct=root/name
        if direct.is_file():
            return direct
        mapped=extracted_map.get(name)
        if mapped and (root/mapped).is_file():
            return root/mapped
        bare=name[:-3] if name.endswith('.gz') else name
        flat=root/bare
        if flat.is_file():
            return flat
        nested=root/bare/Path(bare).name
        if nested.is_file():
            return nested
        # For unusual Kaggle layouts, resolve within the expected extraction
        # folder, not across unrelated datasets or directories.
        folder=root/bare
        if folder.is_dir():
            hits=[p for p in folder.rglob('*.csv') if p.is_file()]
            if len(hits)==1:
                return hits[0]
            if len(hits)>1:
                raise RuntimeError(f'Ambiguous extracted CSVs for {name}: {hits}')
        raise FileNotFoundError(
            f'Reference file missing: {name}; expected archive file {direct} '
            f'or extracted location {root/mapped if mapped else folder}. '
            'Do not add a substitute reference dataset.'
        )
    def decoded(name):
        p=locate(name); raw=p.read_bytes()
        if p.suffix=='.gz':
            expect=manifest['files'][name]['sha256']
            must(sha_bytes(raw)==expect,f'Compressed reference SHA mismatch: {name}')
            return gzip.decompress(raw), 'ORIGINAL_COMPRESSED_SHA256_VERIFIED'
        if name.endswith('.gz'):
            # Do not compare compressed-file checksum to extracted CSV.
            return raw, 'EXTRACTED_CONTENT_ORIGINAL_COMPRESSED_SHA_UNVERIFIABLE'
        expect=manifest['files'][name]['sha256']
        must(sha_bytes(raw)==expect,f'Reference SHA mismatch: {name}')
        return raw, 'RAW_SHA256_VERIFIED'
    status={}
    def filebytes(name):
        data,check=decoded(name);status[name]=check;return data
    prov=json.loads(filebytes('ORIGINAL_DUAL_PROVENANCE.json'))
    clock=pd.read_csv(io.BytesIO(filebytes('ORIGINAL_DUAL_NATIVE_REGIME_CLOCK.csv')))
    frozen=pd.read_csv(io.BytesIO(filebytes('OFFICIAL_CLOCK_AND_FOUR_STATES.csv')))
    pool=pd.read_csv(io.BytesIO(filebytes('ORIGINAL_05_candidate_pool_audit.csv.gz')))
    returns=pd.read_csv(io.BytesIO(filebytes('ORIGINAL_DUAL_SAVED_DATED_RETURNS.csv.gz')))
    weights=pd.read_csv(io.BytesIO(filebytes('ORIGINAL_DUAL_WEIGHT_ANCHORS.csv.gz')))
    return manifest,prov,clock,frozen,pool,returns,weights,status

def _read_reference_zip(path):
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('REFERENCE_PACK_MANIFEST.json'))
        for name,info in manifest['files'].items():
            must(sha_bytes(z.read(name))==info['sha256'],f'Reference SHA mismatch: {name}')
        prov=json.loads(z.read('ORIGINAL_DUAL_PROVENANCE.json'))
        clock=pd.read_csv(io.BytesIO(z.read('ORIGINAL_DUAL_NATIVE_REGIME_CLOCK.csv')))
        frozen=pd.read_csv(io.BytesIO(z.read('OFFICIAL_CLOCK_AND_FOUR_STATES.csv')))
        pool=pd.read_csv(io.BytesIO(z.read('ORIGINAL_05_candidate_pool_audit.csv.gz')),compression='gzip')
        returns=pd.read_csv(io.BytesIO(z.read('ORIGINAL_DUAL_SAVED_DATED_RETURNS.csv.gz')),compression='gzip')
        weights=pd.read_csv(io.BytesIO(z.read('ORIGINAL_DUAL_WEIGHT_ANCHORS.csv.gz')),compression='gzip')
    return manifest,prov,clock,frozen,pool,returns,weights,{name:'ORIGINAL_SHA256_VERIFIED' for name in manifest['files']}

def load_reference_pack():
    root=None
    if REF_DIRECTORY_OVERRIDE:
        root=Path(REF_DIRECTORY_OVERRIDE)
        must((root/'REFERENCE_PACK_MANIFEST.json').is_file(),f'Invalid reference directory {root}')
    else:
        found=candidates('REFERENCE_PACK_MANIFEST.json')
        if len(found)==1:root=found[0].parent
        elif len(found)>1:raise RuntimeError('Ambiguous reference dataset roots; set REF_DIRECTORY_OVERRIDE')
    if root is not None:
        manifest,prov,clock,frozen,pool,returns,weights,checks=_read_reference_directory(root)
        reference_origin=str(root);mode='KAGGLE_EXTRACTED_DIRECTORY'
    else:
        path=single('AI4TS_2027_GAUSSIAN_ROBUSTNESS_REFERENCE.zip',REF_ZIP_OVERRIDE,allow_missing=True)
        if path is None:
            path=single('Gaussian_H3_Reference.zip',allow_missing=True)
        if path is None:
            RUN_STATUS['missing_inputs'].append('REFERENCE_PACK_MANIFEST.json or original reference ZIP')
            return None
        manifest,prov,clock,frozen,pool,returns,weights,checks=_read_reference_zip(path)
        reference_origin=str(path);mode='ORIGINAL_ZIP'
    must(len(prov['source_78_shards'])==EXPECTED_N_SHARDS,'Original forecast manifest incomplete')
    must(clock.dt.nunique()==EXPECTED_N_DATES,'Native clock date count wrong')
    must(returns.dt.nunique()==EXPECTED_N_DATES,'Reference date count wrong')
    must(returns.seed.nunique()==len(SEEDS),'Reference seed count wrong')
    must(returns.fold_id.nunique()==EXPECTED_N_FOLDS,'Reference fold count wrong')
    for data in (clock,frozen,pool,returns,weights):data['dt']=norm_dt(data.dt)
    RUN_STATUS['reference_pack']={'path':reference_origin,'mode':mode,'source_integrity':checks,
            'sha_verified_for_all_original_compressed_bytes':all('UNVERIFIABLE' not in v for v in checks.values()),
            'n_dates':int(clock.dt.nunique()),'n_seeds':int(returns.seed.nunique())}
    write_json(OUT/'REFERENCE_EXTRACTION_INTEGRITY.json',RUN_STATUS['reference_pack'])
    return dict(path=reference_origin,manifest=manifest,provenance=prov,clock=clock,frozen_clock=frozen,
                pool=pool,returns=returns,weight_anchor=weights)

REF=load_reference_pack()
print('Reference pack:', 'FOUND_AND_LOADED' if REF is not None else 'MISSING')

def es5(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if len(x)<20:return np.nan
    q=np.quantile(x,.05)
    return float(np.mean(x[x<=q]))

def three_sleeve_sharpe(df,ret='net_h3_fixed6bp'):
    stats=[]
    for phase in (0,1,2):
        x=df.loc[df.phase==phase,ret].to_numpy(float)
        if len(x)<10 or np.std(x,ddof=1)<1e-12:return np.nan
        stats.append(float(np.mean(x)/np.std(x,ddof=1)*np.sqrt(252/3)))
    return float(np.mean(stats))

def scope_label(dt,reg):
    if pd.Timestamp('2020-02-20')<=dt<=pd.Timestamp('2020-03-24'):return 'COVID_CRASH_20200220_20200324'
    if dt.year==2022:return 'YEAR_2022_FULL'
    return 'NON_COVID_NON_2022'

def saved_turnover_audit(ref):
    if ref is None:return None
    d=ref['returns'].copy()
    d['crisis_scope']=[scope_label(dt,reg) for dt,reg in zip(d.dt,d.native_joint_regime)]
    d['cost_fixed_bp']=(d.gross_h3-d.net_h3_fixed6bp)*1e4
    d['cost_turnover_bp']=(d.gross_h3-d.net_h3_turnover)*1e4
    d['expected_turnover_bp']=ONEWAY_BP*d.turnover_l1
    must(np.max(np.abs(d.cost_fixed_bp-ROUNDTRIP_BP))<1e-5,'Fixed 6bp mismatch')
    must(np.max(np.abs(d.cost_turnover_bp-d.expected_turnover_bp))<1e-5,'Turnover cost formula mismatch')
    groupcols=['arm','definition','placement','vix_policy','crisis_scope']
    rows=[]
    for k,g in d.groupby(groupcols,dropna=False,sort=True):
        u,pl,vi,sco=k[1],k[2],k[3],k[4]
        rows.append(dict(arm=k[0],definition=u,placement=pl,vix_policy=vi,scope=sco,
          n_dates=int(g.dt.nunique()),n_seeds=int(g.seed.nunique()),n_obs=len(g),
          mean_turnover_l1=float(g.turnover_l1.mean()),mean_cost_fixed_bp=float(g.cost_fixed_bp.mean()),
          mean_cost_turnover_bp=float(g.cost_turnover_bp.mean()),
          mean_gross_h3_bp=float(g.gross_h3.mean()*1e4),
          mean_net_fixed_h3_bp=float(g.net_h3_fixed6bp.mean()*1e4),
          mean_net_turnover_h3_bp=float(g.net_h3_turnover.mean()*1e4),
          sharpe_saved_fixed=float(three_sleeve_sharpe(g,'net_h3_fixed6bp')),
          sharpe_saved_turnover=float(three_sleeve_sharpe(g,'net_h3_turnover')),
          es5_fixed=float(es5(g.net_h3_fixed6bp)),es5_turnover=float(es5(g.net_h3_turnover)),
          data_status='SAVED_REAL_LEDGER__MODELED_COST_RULE'))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'SAVED_TURNOVER_COST_BY_CRISIS_AND_POLICY.csv',index=False)
    matched=[]
    for u in tab.itertuples():
        if u.definition=='NONE':continue
        base=tab[(tab.definition=='NONE')&(tab.placement==u.placement)&(tab.vix_policy==u.vix_policy)&(tab.scope==u.scope)]
        must(len(base)==1,f'Stage-matched baseline missing: {u.arm} {u.scope}')
        b=base.iloc[0]
        matched.append({'arm':u.arm,'baseline_arm':b.arm,'scope':u.scope,'n_dates':u.n_dates,
          'delta_net_fixed_bp':u.mean_net_fixed_h3_bp-b.mean_net_fixed_h3_bp,
          'delta_net_turnover_bp':u.mean_net_turnover_h3_bp-b.mean_net_turnover_h3_bp,
          'delta_cost_turnover_bp':u.mean_cost_turnover_bp-b.mean_cost_turnover_bp,
          'delta_turnover_l1':u.mean_turnover_l1-b.mean_turnover_l1,
          'status':'STAGE_MATCHED_SAVED_LEDGER'})
    pd.DataFrame(matched).to_csv(OUT/'SAVED_TURNOVER_STAGE_MATCHED_EFFECTS.csv',index=False)
    RUN_STATUS['recovered_turnover']={'status':'VERIFIED_SAVED_LEDGER','n_rows':len(d),'n_summary':len(tab),
                                      'n_scope':int(tab.scope.nunique()),'date_count':int(d.dt.nunique())}
    return tab

COST_RECOVERED=saved_turnover_audit(REF)
print('Cost replay:', 'VERIFIED_FROM_SAVED_LEDGER' if COST_RECOVERED is not None else 'REFERENCE_MISSING')
if COST_RECOVERED is not None:
    print(COST_RECOVERED[COST_RECOVERED.arm.isin(['SIGMA_E__POST__VIX1','NONE__POST__VIX1'])]
           [['arm','scope','n_dates','mean_turnover_l1','mean_cost_turnover_bp','mean_net_turnover_h3_bp']].to_string(index=False))
# This cell runs after REF=load_reference_pack() and BEFORE the strict existing preflight.
from bisect import bisect_right, insort

_RECOVERY=OUT/'VIX_AUTORECOVERY'
_RECOVERY.mkdir(exist_ok=True,parents=True)
_RECOVERY_AUDIT_PATH=_RECOVERY/'00B_vix_source_audit.csv'
_VIX_ALIASES={'VIX','^VIX','VIX.INDX','VIXCLS','CBOE:VIX','CBOE_VIX','VIX_INDEX'}

def _vix_log(kind,src,status,detail=''):
    AUTO_RECOVERY_LOG.append(dict(kind=kind,source=str(src),status=status,detail=str(detail)[:600]))

def _maybe_col(columns,names):
    mp={str(x).strip().lower():x for x in columns}
    return next((mp[n.lower()] for n in names if n.lower() in mp),None)

def _audit_gate_check(d,tag):
    # Reuse the notebook's archived frozen continuous gate; never accept VIX by name alone.
    try:
        need=['dt','vix_source_date','vix','vix_pit_percentile']
        if any(x not in d for x in need):return None, 'missing required audit schema'
        a=d[need].copy()
        a['dt']=pd.to_datetime(a.dt,errors='raise').dt.normalize()
        a['vix_source_date']=pd.to_datetime(a.vix_source_date,errors='raise').dt.normalize()
        a['vix']=pd.to_numeric(a.vix,errors='coerce')
        a['vix_pit_percentile']=pd.to_numeric(a.vix_pit_percentile,errors='coerce')
        if a.dt.duplicated().any():return None,'duplicate decision dates'
        frozen=REF['frozen_clock'][['dt','actual_stress_gate']].drop_duplicates('dt')
        m=frozen.merge(a,on='dt',how='left',validate='one_to_one')
        age=(m.dt-m.vix_source_date).dt.days
        pct=m.vix_pit_percentile.to_numpy(float)
        if len(m)!=EXPECTED_N_DATES or not np.isfinite(pct).all() or not np.isfinite(m.vix.to_numpy(float)).all():return None,'wrong date coverage/nonfinite VIX'
        if not age.between(0,7).all():return None,'future-dated or stale observation'
        if not ((pct>=0)&(pct<=1)).all():return None,'percentiles outside [0,1]'
        got=np.clip((pct-.8)/.2,0.,1.)
        diff=float(np.max(np.abs(got-m.actual_stress_gate.to_numpy(float))))
        binary=int(np.sum((got>0)!=(m.actual_stress_gate.to_numpy(float)>0)))
        if diff>1e-10 or binary:return None,f'gate mismatch {diff:g}, activations {binary}'
        a=a[a.dt.isin(set(frozen.dt))].sort_values('dt').reset_index(drop=True)
        return a,f'gate parity PASS (max diff {diff:.3g}; {len(a)} dates)'
    except Exception as e:return None,type(e).__name__+': '+str(e)

def _load_vix_full_schema(p):
    # Inspect narrowly; avoid full-table reads of unrelated large prediction parquet files.
    try:
        if p.suffix.lower()=='.csv':
            fields=pd.read_csv(p,nrows=0).columns
        elif p.suffix.lower()=='.parquet':
            import pyarrow.parquet as pq
            fields=pq.ParquetFile(p).schema_arrow.names
        else:return None
        dc=_maybe_col(fields,['dt','date','decision_date'])
        sc=_maybe_col(fields,['vix_source_date','source_date','vix_obs_date'])
        vc=_maybe_col(fields,['vix','vix_close','vixcls','vix_value'])
        pc=_maybe_col(fields,['vix_pit_percentile','vix_pct_pit','vix_percentile_pit'])
        if not all((dc,sc,vc,pc)):return None
        cols=list(dict.fromkeys([dc,sc,vc,pc]))
        a=pd.read_csv(p,usecols=cols) if p.suffix.lower()=='.csv' else pd.read_parquet(p,columns=cols)
        return a.rename(columns={dc:'dt',sc:'vix_source_date',vc:'vix',pc:'vix_pit_percentile'})
    except Exception as e:
        _vix_log('full_schema',p,'READ_FAILED',e);return None

def _vix_close_rows(p):
    # Require actual volatility INDEX, not a VIX ETF, futures contract, or an inferred proxy.
    try:
        if p.suffix.lower()=='.csv':
            fields=pd.read_csv(p,nrows=0).columns
        elif p.suffix.lower()=='.parquet':
            import pyarrow.parquet as pq
            fields=pq.ParquetFile(p).schema_arrow.names
        else:return None
        dc=_maybe_col(fields,['dt','date','Date','observation_date','DATE'])
        cc=_maybe_col(fields,['VIXCLS','vix_close','vix','value'])
        sym=_maybe_col(fields,['ticker','symbol','Symbol'])
        if not dc:return None
        if sym:
            cc=_maybe_col(fields,['adjusted_close','adj_close','close','Close','VIXCLS'])
            if not cc:return None
            cols=list(dict.fromkeys([dc,sym,cc]))
            if p.suffix.lower()=='.parquet':
                import pyarrow.parquet as pq
                # Read selected columns; no automatic universe/model-file scan.
                a=pd.read_parquet(p,columns=cols)
            else:a=pd.read_csv(p,usecols=cols)
            a=a[a[sym].astype(str).str.strip().str.upper().isin(_VIX_ALIASES)]
            if a.empty:return None
        elif cc:
            cols=list(dict.fromkeys([dc,cc]))
            a=pd.read_csv(p,usecols=cols) if p.suffix.lower()=='.csv' else pd.read_parquet(p,columns=cols)
        else:return None
        a=a[[dc,cc]].rename(columns={dc:'source_date',cc:'vix'}).copy()
        a['source_date']=pd.to_datetime(a.source_date,errors='coerce').dt.normalize()
        a['vix']=pd.to_numeric(a.vix,errors='coerce')
        a=a.dropna().sort_values('source_date')
        if not a.empty and a.source_date.duplicated().any():
            g=a.groupby('source_date').vix
            if (g.max()-g.min()).abs().max()>1e-8:return None
            a=a.drop_duplicates('source_date',keep='last')
        return a if len(a)>=252 else None
    except Exception as e:
        _vix_log('raw_close',p,'READ_FAILED',e);return None

def _reconstruct_vix_from_closes(hist):
    h=hist.sort_values('source_date').copy()
    h=h[(h.source_date<=REF['frozen_clock'].dt.max()) & (h.vix>0)]
    if h.empty or h.source_date.min()>pd.Timestamp('2018-01-01'):
        return None,'historical VIX must include at least the 2018 warmup period'
    h=h.drop_duplicates('source_date')
    observed=h.source_date.to_numpy(dtype='datetime64[ns]')
    vals=h.vix.to_numpy(float)
    # Original-producer's declared expanding empirical percentile:
    # bisect_right(sorted observed closes including current source day, current value) / n.
    ordered=[];pct=[]
    for x in vals:
        insort(ordered,float(x));pct.append(bisect_right(ordered,float(x))/len(ordered))
    h['vix_pit_percentile']=pct
    clock=REF['frozen_clock'][['dt']].drop_duplicates('dt').sort_values('dt')
    a=pd.merge_asof(clock,h.rename(columns={'source_date':'vix_source_date'}),left_on='dt',right_on='vix_source_date',direction='backward')
    good,reason=_audit_gate_check(a,'EXPANDING_EMPIRICAL')
    return good,reason

# Priority 1: exact original audit, including explicitly set paths.
_found=[]
if VIX_PIT_CSV_OVERRIDE:
    p=Path(VIX_PIT_CSV_OVERRIDE)
    if p.is_file():_found.append(p)
_found.extend(candidates('00B_vix_source_audit.csv'))
# Priority 2: equivalent full-schema tables, but only if 1,566-day continuous-gate parity passes.
scan=[]
for p in INPUT_ROOT.rglob('*'):
    if not p.is_file():continue
    lo=p.name.lower()
    if p.suffix.lower() in ('.csv','.parquet') and any(z in lo for z in ('vix_source','vix_audit','vix_pit','vix_percentile')):
        scan.append(p)
for p in sorted(set(_found+scan)):
    d=_load_vix_full_schema(p)
    if d is None:continue
    verified,reason=_audit_gate_check(d,str(p))
    _vix_log('full_schema',p,'PASS' if verified is not None else 'REJECTED',reason)
    if verified is not None:
        verified.to_csv(_RECOVERY_AUDIT_PATH,index=False)
        VIX_PIT_CSV_OVERRIDE=str(_RECOVERY_AUDIT_PATH)
        VIX_RECOVERY_MODE='FULL_SCHEMA_GATE_MATCHED'
        VIX_RECOVERY_SOURCE=str(p)
        break

# Priority 3: exact-source raw historical VIX index closes and expanding PIT reconstruction.
if not VIX_PIT_CSV_OVERRIDE:
    raw_paths=[]
    if AI4TS_VIX_DAILY_SOURCE:raw_paths.append(Path(AI4TS_VIX_DAILY_SOURCE))
    # Select predictable inputs; do NOT read thousands of model checkpoint or policy files.
    for p in INPUT_ROOT.rglob('*'):
        if not p.is_file() or p.suffix.lower() not in ('.csv','.parquet'):continue
        low=p.name.lower()
        if (low in ('daily.parquet','vix.csv','vix_daily.csv','vixcls.csv','vix_history.csv','vix_daily.parquet')
            or ('vix' in low and any(z in low for z in ('daily','history','source','close','index')))):
            raw_paths.append(p)
    for p in dict.fromkeys(raw_paths):
        hist=_vix_close_rows(p)
        if hist is None:continue
        d,reason=_reconstruct_vix_from_closes(hist)
        _vix_log('raw_history',p,'PASS' if d is not None else 'REJECTED',reason)
        if d is not None:
            d.to_csv(_RECOVERY_AUDIT_PATH,index=False)
            VIX_PIT_CSV_OVERRIDE=str(_RECOVERY_AUDIT_PATH)
            VIX_RECOVERY_MODE='RECONSTRUCTED_INDEX_CLOSE_GATE_MATCHED_NOT_ARCHIVAL'
            VIX_RECOVERY_SOURCE=str(p)
            break

# Priority 4: optional single best-effort FRED VIXCLS close-history fetch.
if not VIX_PIT_CSV_OVERRIDE and AI4TS_ALLOW_FRED_VIX:
    try:
        import urllib.request
        url='https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS'
        with urllib.request.urlopen(url,timeout=15) as resp: raw=resp.read()
        hist=pd.read_csv(io.BytesIO(raw))
        date=_maybe_col(hist.columns,['observation_date','DATE'])
        val=_maybe_col(hist.columns,['VIXCLS'])
        if date is None or val is None:raise ValueError('Unexpected FRED VIXCLS schema')
        hist=hist.rename(columns={date:'source_date',val:'vix'})[['source_date','vix']]
        hist['source_date']=pd.to_datetime(hist.source_date,errors='coerce').dt.normalize()
        hist['vix']=pd.to_numeric(hist.vix,errors='coerce')
        hist=hist.dropna()
        d,reason=_reconstruct_vix_from_closes(hist)
        _vix_log('FRED_VIXCLS','fred.stlouisfed.org','PASS' if d is not None else 'REJECTED',reason)
        if d is not None:
            d.to_csv(_RECOVERY_AUDIT_PATH,index=False)
            VIX_PIT_CSV_OVERRIDE=str(_RECOVERY_AUDIT_PATH)
            VIX_RECOVERY_MODE='RECONSTRUCTED_FRED_GATE_MATCHED_NOT_ARCHIVAL'
            VIX_RECOVERY_SOURCE='FRED VIXCLS daily close'
    except Exception as e:_vix_log('FRED_VIXCLS','fred.stlouisfed.org','FAILED',repr(e))

if 'VIX_RECOVERY_MODE' not in globals():
    VIX_RECOVERY_MODE='UNRESOLVED'
    VIX_RECOVERY_SOURCE=None

VIX_AUTORECOVERY_STATUS={
    'mode':VIX_RECOVERY_MODE,'source':VIX_RECOVERY_SOURCE,
    'output_audit_path':str(VIX_PIT_CSV_OVERRIDE or ''),
    'archival_origin_unverified':VIX_RECOVERY_MODE.startswith('RECONSTRUCTED'),
    'decision_time_publication_audit_pending':VIX_RECOVERY_MODE.startswith('RECONSTRUCTED'),
    'candidate_log':AUTO_RECOVERY_LOG,
    'scientific_instruction':'Never assert upstream original 00B audit equivalence from gate parity alone; below-.80 percentiles are unidentifiable without source history.'}
write_json(_RECOVERY/'VIX_AUTORECOVERY_STATUS.json',VIX_AUTORECOVERY_STATUS)
print('VIX RECOVERY:',VIX_RECOVERY_MODE)
print('VIX selected path:',VIX_PIT_CSV_OVERRIDE or 'NOT_FOUND')
for item in AUTO_RECOVERY_LOG[-12:]:print(item['kind'],item['status'],item['source'],item['detail'][:180])
if not VIX_PIT_CSV_OVERRIDE:
    print('ACTION: mount original full-schema VIX PIT audit or a historical CBOE VIX index daily-close CSV.')
    print('Option: allow one FRED VIXCLS retrieval by setting AI4TS_ALLOW_FRED_VIX=1 and enabling Kaggle Internet.')

def _audit_candidate(path,ref):
    record={'path':str(path),'sha256':sha_file(path),'status':'REJECTED'}
    try:
        raw=pd.read_csv(path)
        low={str(c).lower():c for c in raw.columns}
        required={'dt','vix_source_date','vix','vix_pit_percentile'}
        if not required.issubset(low):
            record['reason']='SCHEMA_MISSING_'+','.join(sorted(required-set(low)))
            return record,None
        d=raw[[low['dt'],low['vix_source_date'],low['vix'],low['vix_pit_percentile']]].copy()
        d.columns=['dt','vix_source_date','vix','vix_pit_percentile']
        d['dt']=norm_dt(d.dt);d['vix_source_date']=norm_dt(d.vix_source_date)
        d['vix']=pd.to_numeric(d.vix,errors='coerce')
        d['vix_pit_percentile']=pd.to_numeric(d.vix_pit_percentile,errors='coerce')
        if d.dt.duplicated().any():raise AssertionError('duplicate dt')
        clock=ref['frozen_clock'][['dt','actual_stress_gate']].drop_duplicates('dt')
        m=clock.merge(d,on='dt',how='left',validate='one_to_one')
        age=(m.dt-m.vix_source_date).dt.days
        gate=np.clip((m.vix_pit_percentile.to_numpy(float)-BASE_VIX)/(1.-BASE_VIX),0.,1.)
        err=float(np.nanmax(np.abs(gate-m.actual_stress_gate.to_numpy(float))))
        record.update(n_dates=int(m.vix_pit_percentile.notna().sum()),max_abs_gate_error=err,
                      future_source_dates=int((age<0).sum()),stale_dates=int((age>7).sum()))
        ok=(record['n_dates']==EXPECTED_N_DATES and record['future_source_dates']==0 and
            record['stale_dates']==0 and err<=1e-10 and m.vix.notna().all())
        record['status']='EXACT_REFERENCE_GATE_PARITY' if ok else 'REJECTED_PARITY'
        return record,(d if ok else None)
    except Exception as exc:
        record['reason']=type(exc).__name__+': '+str(exc)
        return record,None

def preflight_inputs(ref):
    problems=[];status=[]
    if ref is None:return {'ready':False,'problems':['Reference pack missing'],'status':pd.DataFrame()}
    files=[]
    for entry in ref['provenance']['source_78_shards']:
        name=Path(entry['file']).name;found=candidates(name)
        exact=[p for p in found if sha_file(p)==entry['sha256']]
        if len(exact)==1:
            files.append((exact[0],entry));flag='FOUND_SHA256_VERIFIED';path=str(exact[0])
        else:
            flag='MISSING' if not exact else 'AMBIGUOUS_IDENTICAL_SHA';path=''
            problems.append(f'{name}: {flag}')
        status.append(dict(input_type='GAUSSIAN_SHARD',file=name,status=flag,path=path))
    prices=candidates('daily.parquet') if not PRICE_PARQUET_OVERRIDE else [Path(PRICE_PARQUET_OVERRIDE)]
    expected_price=ref['provenance'].get('prices_sha256')
    price_exact=[p for p in prices if p.is_file() and (not expected_price or sha_file(p)==expected_price)]
    price=price_exact[0] if len(price_exact)==1 else None
    if price is None:problems.append('EODHD daily.parquet missing or SHA256 does not match provenance')
    status.append(dict(input_type='ADJUSTED_PRICES',file='daily.parquet',status='FOUND_SHA256_VERIFIED' if price else 'MISSING_OR_HASH_MISMATCH',path=str(price or '')))
    audits=[Path(VIX_PIT_CSV_OVERRIDE)] if VIX_PIT_CSV_OVERRIDE else candidates('00B_vix_source_audit.csv')
    audit_records=[];accepted=[]
    for p in audits:
        rec,data=_audit_candidate(p,ref);audit_records.append(rec)
        if data is not None:accepted.append((p,data,rec))
    pd.DataFrame(audit_records).to_csv(OUT/'VIX_CANDIDATE_DISCOVERY.csv',index=False)
    audit=None
    if accepted:
        normalized={hashlib.sha256(x[1].sort_values('dt').to_csv(index=False).encode()).hexdigest() for x in accepted}
        if len(normalized)==1:
            accepted.sort(key=lambda x:(0 if 'eodhd_deep_rank_harmonized_v1' in str(x[0]) else 1,str(x[0])))
            audit=accepted[0][0]
        else:problems.append('Multiple non-identical VIX audits pass reference parity')
    if audit is None:problems.append('MISSING exact full-schema 00B_vix_source_audit.csv with continuous gate parity')
    status.append(dict(input_type='ORIGINAL_PIT_VIX_AUDIT',file='00B_vix_source_audit.csv',status='FOUND_EXACT_PARITY' if audit else 'MISSING',path=str(audit or '')))
    pd.DataFrame(status).to_csv(OUT/'PREFLIGHT_REQUIRED_INPUTS.csv',index=False)
    lineage={'code_version':CODE_VERSION,'reference_path':ref['path'],'price_path':str(price or ''),
             'price_sha256':sha_file(price) if price else None,'vix_candidates':audit_records,
             'selected_vix_audit':str(audit or ''),'selected_vix_sha256':sha_file(audit) if audit else None,
             'gaussian_shards_found':len(files),'gaussian_shards_expected':EXPECTED_N_SHARDS}
    write_json(OUT/'INPUT_DISCOVERY_AND_LINEAGE.json',lineage)
    RUN_STATUS['missing_inputs']=problems
    return dict(ready=not problems,problems=problems,shards=files,price=price,vix_pct=audit,raw_vix=None,status=pd.DataFrame(status),lineage=lineage)

PREFLIGHT=preflight_inputs(REF)
print('Frozen Gaussian H3 sweep ready:',PREFLIGHT['ready'])
for msg in PREFLIGHT['problems'][:12]:print(' -',msg)

# Compare the archived producer's per-fold parameterization to the simplistic R06 replay contract.
# This is a hypothesis inventory, not a fix or a causal diagnosis.
PARITY_DESIGN_GAP=[]
if REF is not None:
    for original in ['ORIGINAL_02_shared_formula_params_by_fold.csv',
                     'ORIGINAL_02_shared_formula_params_by_fold.csv.gz']:
        matches=sorted(p for p in INPUT_ROOT.rglob(original) if p.is_file())
        if not matches:continue
        df=pd.read_csv(matches[0]); fields=[x for x in ['alpha_scale','lcb_kappa','vix_gamma',
           'diag_eta','robust_kappa','cap_delta','cash_a','cash_b','cash_rho_min','selection_mode'] if x in df.columns]
        for field in fields:
            values=df[field].dropna().unique().tolist()
            PARITY_DESIGN_GAP.append(dict(field=field,unique_values=len(values),sample_values=str(values[:6]),
                replay_contract='R06 fixed rho=0.5, gamma=10, top-15 capped MVO',
                status='REQUIRES_SOURCE_FORMULA_AUDIT'))
        break
if PARITY_DESIGN_GAP:
    pd.DataFrame(PARITY_DESIGN_GAP).to_csv(OUT/'REFERENCE_POLICY_FORMULA_GAP_AUDIT.csv',index=False)
print('Historical reference-specific policy parameters requiring source comparison:',len(PARITY_DESIGN_GAP))
print('These are evidence of configuration complexity, not proof of the cause of parity failure.')

def _vix_gate(pct,threshold):
    return np.clip((np.asarray(pct,dtype=float)-threshold)/(1.-threshold),0.,1.)

def load_pit_vix(pref,ref):
    dates=ref['frozen_clock'][['dt','actual_stress_gate','vix_regime']].drop_duplicates('dt').sort_values('dt')
    raw=pd.read_csv(pref['vix_pct']);low={str(c).lower():c for c in raw.columns}
    required={'dt','vix_source_date','vix','vix_pit_percentile'}
    must(required.issubset(low),'Selected PIT VIX audit lost required full schema')
    d=raw[[low[x] for x in ('dt','vix_source_date','vix','vix_pit_percentile')]].copy()
    d.columns=['dt','vix_source_date','vix','vix_pct_pit']
    d['dt']=norm_dt(d.dt);d['vix_source_date']=norm_dt(d.vix_source_date)
    d['vix']=pd.to_numeric(d.vix,errors='coerce');d['vix_pct_pit']=pd.to_numeric(d.vix_pct_pit,errors='coerce')
    must(not d.dt.duplicated().any(),'Duplicate VIX audit dates')
    m=dates.merge(d,on='dt',how='left',validate='one_to_one')
    age=(m.dt-m.vix_source_date).dt.days
    must(m[['vix','vix_pct_pit','vix_source_date']].notna().all().all(),'VIX audit lacks an official OOS date')
    must(age.between(0,7).all(),'VIX source date is future-dated or stale')
    observed=_vix_gate(m.vix_pct_pit,BASE_VIX);expected=m.actual_stress_gate.to_numpy(float)
    maximum=float(np.max(np.abs(observed-expected)))
    binary=int(np.sum((observed>0)!=(expected>0)))
    report={'source':'SAVED_POINT_IN_TIME_VIX_AUDIT','path':str(pref['vix_pct']),
            'sha256':sha_file(pref['vix_pct']),'n_dates':len(m),'threshold':BASE_VIX,
            'percentile_algorithm':'archival values; producer uses expanding empirical percentile with bisect_right and includes current observation',
            'max_abs_continuous_gate_error':maximum,'binary_activation_mismatches':binary,
            'exact_continuous_parity':maximum<=1e-10,'future_source_dates':int((age<0).sum()),
            'max_age_days':int(age.max()),'decision_time_note':'same-date daily VIX; exact date lineage is verified, intraday publication-time availability is not independently timestamped'}
    write_json(OUT/'PIT_VIX_GATE_PARITY.json',report)
    m['vix_age_days']=age;m['continuous_gate_0p80']=observed;m['binary_gate_active_0p80']=(observed>0).astype(int)
    m.to_csv(OUT/'PIT_VIX_SOURCE_AUDIT.csv',index=False)
    must(report['exact_continuous_parity'] and binary==0,'Original .80 VIX gate parity failed')
    return m.set_index('dt').vix_pct_pit.to_dict(),report

def load_gaussian_shards(pref,ref):
    out=[]
    valid_dt=ref['clock'][['dt','fold_id']].drop_duplicates()
    must(valid_dt.dt.nunique()==EXPECTED_N_DATES,'Incomplete official fold clock')
    for f,entry in pref['shards']:
        actual=sha_file(f)
        must(actual==entry['sha256'],f'Original 78-shard SHA mismatch: {f}')
        x=pd.read_parquet(f)
        fields=['dt','ticker',entry['columns']['forecast_mu']]+[entry['columns'][k] for k in U_COLS]
        must(set(fields).issubset(x.columns),f'Forecast shard schema mismatch {f}: {fields}')
        x=x[fields].copy()
        x.columns=['dt','ticker','mu_return']+list(U_COLS)
        x['dt']=norm_dt(x.dt)
        x=x.merge(valid_dt[valid_dt.fold_id==entry['fold_id']][['dt']],on='dt',how='inner')
        x['fold_id']=entry['fold_id'];x['seed']=entry['seed'];out.append(x)
    d=pd.concat(out,ignore_index=True)
    must(not d.duplicated(['dt','ticker','seed']).any(),'Duplicate date/ticker/seed forecasts')
    must(set(d.seed.unique())==set(SEEDS),'Original seed IDs changed')
    # Enforce the original frozen per-date 20 candidate tickers (backbone=deep).
    pool=ref['pool'].query("backbone == 'deep'")[['dt','candidate_names']].drop_duplicates('dt')
    pool=pool[pool.dt.isin(set(valid_dt.dt))].copy()
    must(pool.dt.nunique()==EXPECTED_N_DATES,'Deep candidate pool missing official dates after official-clock filter')
    pmap={r.dt: r.candidate_names.split('|') for r in pool.itertuples()}
    must(all(len(v)==20 and len(set(v))==20 for v in pmap.values()),'Not exactly 20 frozen candidates')
    wanted=pd.DataFrame([(dt,t) for dt,ts in pmap.items() for t in ts],columns=['dt','ticker'])
    d=d.merge(wanted,on=['dt','ticker'],how='inner',validate='many_to_one')
    per=d.groupby(['dt','seed']).size()
    must(len(per)==EXPECTED_N_DATES*len(SEEDS) and (per==20).all(),'Missing original candidate forecasts')
    must(len(d)==93960,'Expected exactly 93960 official seed/date/asset forecasts')
    must(np.isfinite(d[['mu_return']+list(U_COLS)].to_numpy(float)).all(),'Nonfinite forecast or U')
    return d,pmap
def load_prices(pref,required_tickers):
    p=Path(pref['price'])
    raw=pd.read_parquet(p)
    # No silent substitutions for adjusted prices. A transparent adjustment from
    # raw open using adjusted_close/close is acceptable only if audited by parity.
    date_col=next((c for c in ('dt','date','Date') if c in raw),None)
    tick_col=next((c for c in ('ticker','symbol','Ticker','Symbol') if c in raw),None)
    ac_col=next((c for c in ('adj_close','adjusted_close','adjustedClose','Adjusted_close') if c in raw),None)
    ao_col=next((c for c in ('adj_open','adjusted_open','adjustedOpen') if c in raw),None)
    must(date_col and tick_col and ac_col,'Price file needs date, ticker, adjusted_close')
    if ao_col is None:
        o_col=next((c for c in ('open','Open') if c in raw),None)
        c_col=next((c for c in ('close','Close') if c in raw),None)
        must(o_col and c_col,'Need adjusted open or original open/close and adjusted close')
        raw['__adj_open__']=raw[o_col].astype(float)*raw[ac_col].astype(float)/raw[c_col].astype(float)
        ao_col='__adj_open__'
        RUN_STATUS['price_adjustment']='OPEN_SCALED_BY_ADJUSTED_CLOSE_OVER_CLOSE__REQUIRES_GROSS_PARITY'
    else:RUN_STATUS['price_adjustment']='SOURCE_HAS_EXPLICIT_ADJUSTED_OPEN'
    d=raw[[date_col,tick_col,ac_col,ao_col]].copy()
    d.columns=['dt','ticker','adj_close','adj_open']
    d['dt']=norm_dt(d.dt)
    d=d[d.ticker.isin(required_tickers)].copy()
    must(not d.duplicated(['dt','ticker']).any(),'Duplicate price date/ticker')
    must(np.isfinite(d[['adj_close','adj_open']].to_numpy(float)).all(),'Missing/invalid adjusted prices')
    must((d[['adj_close','adj_open']]>0).all().all(),'Zero/negative adjusted prices')
    close=d.pivot(index='dt',columns='ticker',values='adj_close').sort_index()
    op=d.pivot(index='dt',columns='ticker',values='adj_open').sort_index()
    must(close.index.min()<pd.Timestamp(EXPECTED_DATE_START),'Missing T-1 lookback prices')
    must(close.index.max()>pd.Timestamp(EXPECTED_DATE_END),'Missing T+3 post-OOS exit prices')
    return close,op
def project_cols(v,caps,iterations=65):
    a=np.asarray(v,float);vector=(a.ndim==1)
    if vector:a=a[:,None]
    cs=np.asarray(caps,float)
    if cs.ndim==1:cs=cs[:,None]
    cs=np.broadcast_to(cs,a.shape)
    must(a.shape==cs.shape and np.all(cs>=0) and np.all(cs.sum(axis=0)>=1-1e-10),'Projection dimensions/capacity')
    lo=np.min(a-cs,axis=0)-1.;hi=np.max(a,axis=0)+1.
    for _ in range(iterations):
        mid=(lo+hi)/2.;w=np.clip(a-mid[None,:],0,cs);big=w.sum(axis=0)>1.;lo=np.where(big,mid,lo);hi=np.where(big,hi,mid)
    w=np.clip(a-((hi+lo)/2.)[None,:],0,cs)
    must(np.max(np.abs(w.sum(axis=0)-1))<1e-7,'Projection sum-to-one failed')
    return w[:,0] if vector else w

def solve_masked_mvo(alpha,cov,gammas,caps,limit=700,tol=2e-7):
    a=np.asarray(alpha,float);cs=np.asarray(caps,float);g=np.asarray(gammas,float)
    must(a.ndim==2 and cs.shape==a.shape and len(g)==a.shape[1],'Optimizer dimensions')
    cv=(cov+cov.T)/2.;ev=np.linalg.eigvalsh(cv)
    if ev.min()<1e-9:cv=cv+np.eye(len(cv))*(1e-9-ev.min())
    step=1./max(2*float(g.max())*float(np.linalg.eigvalsh(cv).max()),1e-9)
    w=project_cols(np.zeros_like(a),cs);z=w.copy();t=1.
    for ix in range(limit):
        new=project_cols(z+step*(a-2*(cv@z)*g[None,:]),cs)
        tt=(1+np.sqrt(1+4*t*t))/2.;z=new+((t-1)/tt)*(new-w);w=new;t=tt
        if (ix+1)%30==0:
            resid=np.linalg.norm(project_cols(w+step*(a-2*(cv@w)*g[None,:]),cs)-w,axis=0)
            if np.max(resid)<tol:break
    resid=np.linalg.norm(project_cols(w+step*(a-2*(cv@w)*g[None,:]),cs)-w,axis=0)
    for j in np.where(resid>max(tol*3,1e-6))[0]:
        mask=cs[:,j]>0;aa=a[mask,j];cc=cv[np.ix_(mask,mask)];gg=float(g[j])
        res=minimize(lambda x:-aa@x+gg*x@cc@x,w[mask,j],jac=lambda x:-aa+2*gg*cc@x,
          method='SLSQP',bounds=[(0,float(q)) for q in cs[mask,j]],
          constraints=[{'type':'eq','fun':lambda x:x.sum()-1.,'jac':lambda x:np.ones(len(x))}],
          options={'ftol':1e-10,'maxiter':250})
        must(res.success and abs(res.x.sum()-1)<3e-5,f'SLSQP failure: {res.message}')
        w[:,j]=0;w[mask,j]=res.x
    must(np.all(w>=-1e-6) and np.all(w<=cs+1e-5) and np.max(abs(w.sum(axis=0)-1))<4e-5,'Optimizer feasibility failure')
    return w

def covariance_pit(close,dt,tickers,method='LedoitWolf'):
    historical=close.index[close.index<pd.Timestamp(dt)]
    z=close.loc[historical[-(COV_LOOKBACK+1):],tickers]
    r=z.pct_change(fill_method=None).iloc[1:].dropna(how='any').to_numpy(float)
    must(len(r)>=MIN_COV_OBS,f'Insufficient PIT covariance: {dt}, n={len(r)}')
    if method=='LedoitWolf':c=LedoitWolf().fit(r).covariance_
    elif method=='OAS':c=OAS().fit(r).covariance_
    elif method=='Sample':c=np.cov(r,rowvar=False,ddof=1)
    elif method=='EWMA':
        decay=.94;ww=decay**np.arange(len(r)-1,-1,-1);ww/=ww.sum();avg=ww@r;dm=r-avg;c=(dm*ww[:,None]).T@dm/(1-(ww*ww).sum())
    else:raise ValueError(method)
    c=np.asarray(c,float)*COV_HORIZON;c=(c+c.T)/2.;ev=np.linalg.eigvalsh(c)
    if ev.min()<1e-10:c+=np.eye(len(c))*(1e-10-ev.min())
    must(np.isfinite(c).all(),'Nonfinite covariance')
    return c,int(len(r))

def all_arms():return [(u,p,v) for v in (0,1) for p in STAGES for u in ('NONE',)+tuple(U_COLS)]

def robust_normalized_uncertainty(x):
    a=np.asarray(x,float);med=float(np.median(a));q1,q3=np.quantile(a,[.25,.75]);scale=max(float(q3-q1),1e-9)
    return np.clip((a-med)/scale,-4.,4.)

def solve_portfolios(mu,udict,cov,gate_active,gamma,rho,high_vix_gamma_mult=HIGH_VIX_GAMMA_MULT):
    mu=np.asarray(mu,float);n=len(mu);must(n==20,'Original portfolio requires 20 assets')
    def arm(u,p,v):return f'{u}__{p}__VIX{v}'
    alpha=[];caps=[];gammas=[];names=[];post=[];default=np.full(n,CAP)
    for v in (0,1):
      gm=gamma*(high_vix_gamma_mult if (v and bool(gate_active)) else 1.)
      for p in STAGES:
       for u in ('NONE',)+tuple(U_COLS):
        name=arm(u,p,v)
        z=np.zeros(n) if u=='NONE' else robust_normalized_uncertainty(udict[u])
        delta=rho*max(float(np.median(np.abs(mu))),1e-4)*z
        if p=='POST':post.append((name,u,v,z));continue
        if p=='IN_MVO':aa=mu-delta;cv=default
        elif p in ('SELECT','BOTH'):
            score=mu-delta;chosen=np.argsort(-score,kind='stable')[:SELECT_K];cv=np.zeros(n);cv[chosen]=CAP;aa=mu if p=='SELECT' else score
        alpha.append(aa);caps.append(cv);gammas.append(gm);names.append(name)
    ww=solve_masked_mvo(np.column_stack(alpha),cov,np.array(gammas),np.column_stack(caps))
    out={nm:ww[:,j] for j,nm in enumerate(names)}
    for name,u,v,z in post:
        base=out[arm('NONE','IN_MVO',v)]
        if u=='NONE':w=base.copy()
        else:
            proposed=base*np.exp(np.clip(-rho*z,-12,12));proposed/=max(float(proposed.sum()),1e-20);w=project_cols(proposed,default)
        out[name]=w
    must(len(out)==40,'Missing strategy arm')
    if rho==0:
        for v in (0,1):
          for u in U_COLS:
           for p in STAGES:must(np.max(np.abs(out[arm(u,p,v)]-out[arm('NONE',p,v)]))<1e-6,'Zero-reliability equivalence failed')
    return out

def local_optimizer_unit_tests():
    # Deterministic mathematical smoke test ONLY; never export fixture returns
    # or treat synthetic arrays as experimental evidence.
    rng=np.random.default_rng(202711)
    mu=rng.normal(.001,.0001,20)
    u={name:rng.uniform(.005,.05,20) for name in U_COLS}
    a=rng.normal(size=(100,20))*.01
    cov=np.cov(a,rowvar=False)*3+np.eye(20)*1e-6
    baseline=solve_portfolios(mu,u,cov,True,10.,0.)
    perturbed=solve_portfolios(mu,u,cov,False,10.,.5)
    assert len(baseline)==len(perturbed)==40
    for result in (baseline,perturbed):
        for name,w in result.items():
            assert abs(sum(w)-1.)<1e-5 and np.min(w)>=-1e-7 and np.max(w)<=CAP+1e-5,name
    for stage in STAGES:
        for vi in (0,1):
            b=baseline[f'NONE__{stage}__VIX{vi}']
            for name in U_COLS:
                assert np.max(abs(baseline[f'{name}__{stage}__VIX{vi}']-b))<1e-6
    assert abs(ONEWAY_BP*1.-3.)<1e-12
    print('PASS deterministic optimizer unit tests; NO empirical results generated')
local_optimizer_unit_tests()
def realized_h3(close,op,dt,tickers):
    ix=close.index
    pos=int(ix.searchsorted(pd.Timestamp(dt)))
    must(pos<len(ix) and ix[pos]==pd.Timestamp(dt),f'Price calendar lacks signal date {dt}')
    must(pos+3<len(ix),f'Not enough future sessions after {dt}')
    buy=op.loc[ix[pos+1],tickers].to_numpy(float)
    sell=close.loc[ix[pos+3],tickers].to_numpy(float)
    must(np.isfinite(buy).all() and np.isfinite(sell).all() and (buy>0).all(),
         f'Missing future adjusted OHLC for {dt}')
    return sell/buy-1.

def prepare_replay_inputs(pref,ref):
    vix_map,vix_source=load_pit_vix(pref,ref)
    forecasts,pmap=load_gaussian_shards(pref,ref)
    tickers=sorted(set(t for ts in pmap.values() for t in ts))
    close,op=load_prices(pref,tickers)
    pred_groups={(dt,int(seed)):g.set_index('ticker') for (dt,seed),g in forecasts.groupby(['dt','seed'],sort=False)}
    return dict(vix_map=vix_map,vix_source=vix_source,forecasts=forecasts,pmap=pmap,
                close=close,op=op,pred_groups=pred_groups)

def one_date_realizations(prep,dt,seed,methods,thresholds=(BASE_VIX,),rho=BASE_RHO,gamma=BASE_GAMMA):
    tickers=prep['pmap'][pd.Timestamp(dt)]
    x=prep['pred_groups'][(pd.Timestamp(dt),int(seed))].reindex(tickers)
    must(not x[['mu_return']+list(U_COLS)].isna().any().any(),f'Missing forecast {dt} {seed}')
    mu=x.mu_return.to_numpy(float)
    all_u={u:x[u].to_numpy(float) for u in U_COLS}
    y=realized_h3(prep['close'],prep['op'],dt,tickers)
    covariance={m:covariance_pit(prep['close'],dt,tickers,m)[0] for m in methods}
    return tickers,mu,all_u,y,covariance

def anchor_parity_check(prep,ref):
    # Original saved 0.80 scenario as full forecast, objective, selection and pricing audit.
    aw=ref['weight_anchor'].copy()
    aw=aw[aw.arm.str.split('__').str[0].isin(('NONE',)+tuple(U_COLS))].copy()
    idx=aw.set_index(['dt','seed','arm','ticker'])['weight']
    days=sorted(aw.dt.unique())
    errors=[];count=0;gross_errors=[];diagnostics=[]
    baseline=ref['returns'].set_index(['dt','seed','arm'])['gross_h3']
    for dt in days:
        for seed in SEEDS:
            t,mu,uu,y,covs=one_date_realizations(prep,dt,seed,['LedoitWolf'])
            gate_strength=float(_vix_gate(prep['vix_map'][pd.Timestamp(dt)],BASE_VIX))
            result=solve_portfolios(mu,uu,covs['LedoitWolf'],gate_strength>0,BASE_GAMMA,BASE_RHO,HIGH_VIX_GAMMA_MULT)
            for arm,w in result.items():
                for ticker,weight in zip(t,w):
                    expected=float(idx.loc[(pd.Timestamp(dt),seed,arm,ticker)])
                    err=abs(weight-expected);errors.append(err)
                    if err>ASSERT_WEIGHT_TOL:diagnostics.append({'kind':'WEIGHT','dt':dt,'seed':seed,'arm':arm,'ticker':ticker,'observed':float(weight),'expected':expected,'abs_error':err})
                expected_gross=float(baseline.loc[(pd.Timestamp(dt),seed,arm)])
                ge=abs(float(w@y)-expected_gross);gross_errors.append(ge)
                if ge>ASSERT_GROSS_TOL:diagnostics.append({'kind':'GROSS_RETURN','dt':dt,'seed':seed,'arm':arm,'ticker':'','observed':float(w@y),'expected':expected_gross,'abs_error':ge})
                count+=1
    maxerr=float(max(errors));maxgross=float(max(gross_errors))
    record=dict(n_anchor_dates=len(days),n_seed_dates=len(days)*len(SEEDS),n_policy_checks=count,
      max_abs_weight_error=maxerr,mean_abs_weight_error=float(np.mean(errors)),
      max_abs_gross_error=maxgross,mean_abs_gross_error=float(np.mean(gross_errors)),
      weight_tolerance=ASSERT_WEIGHT_TOL,gross_tolerance=ASSERT_GROSS_TOL,
      status='PASS' if maxerr<=ASSERT_WEIGHT_TOL and maxgross<=ASSERT_GROSS_TOL else 'FAIL')
    pd.DataFrame(diagnostics,columns=['kind','dt','seed','arm','ticker','observed','expected','abs_error']).to_csv(OUT/'REFERENCE_REPLAY_FAILURE_DIAGNOSTICS.csv',index=False)
    write_json(OUT/'REFERENCE_0P80_ANCHOR_PARITY.json',record)
    must(record['status']=='PASS',
         f'Original saved weights/gross do not match: STOP. See REFERENCE_0P80_ANCHOR_PARITY.json: {record}')
    return record

from scipy.stats import norm, spearmanr
import matplotlib.pyplot as plt

def turnover_weights(current,tickers,old):
    new={k:float(v) for k,v in zip(tickers,current) if abs(v)>1e-12}
    if old is None:return 1.0,new
    keys=set(old)|set(new)
    return float(sum(abs(new.get(k,0.)-old.get(k,0.)) for k in keys)),new


"""Exact capped-simplex projection and identical-draw bootstrap batching."""
import numpy as np

def exact_project(v,caps,iterations=65):
    a=np.asarray(v,float);vector=a.ndim==1
    if vector:a=a[:,None]
    c=np.asarray(caps,float)
    if c.ndim==1:c=c[:,None]
    c=np.broadcast_to(c,a.shape)
    if not(np.isfinite(a).all() and (c>=0).all() and (c.sum(axis=0)>=1-1e-10).all()):raise ValueError('Invalid projection input')
    knots=np.concatenate([a-c,a],axis=0)
    signs=np.concatenate([np.ones_like(a),-np.ones_like(a)],axis=0)
    order=np.argsort(knots,axis=0,kind='stable')
    knots=np.take_along_axis(knots,order,axis=0)
    active=np.cumsum(np.take_along_axis(signs,order,axis=0),axis=0)
    mass=c.sum(axis=0)[None,:]-np.vstack([np.zeros((1,a.shape[1])),np.cumsum(active[:-1]*np.diff(knots,axis=0),axis=0)])
    crossed=mass<=1
    hi=np.argmax(crossed,axis=0);lo=np.maximum(hi-1,0);cols=np.arange(a.shape[1])
    slope=active[lo,cols]
    theta=knots[lo,cols]+np.divide(mass[lo,cols]-1,slope,out=np.zeros(len(cols)),where=slope>0)
    w=np.clip(a-theta,c*0,c)
    if np.max(abs(w.sum(axis=0)-1))>=1e-7:raise AssertionError('Exact projection budget failure')
    return w[:,0] if vector else w


SPEC={'status': 'PREPARED_NOT_SUBMITTED', 'cpu_only': True, 'no_training_or_neural_inference': True, 'missing_outputs': ['Primary unclipped K15 g1 rho0.25/0.75/1.0 paths for four explicitly named original dispersion representatives and four operators', 'Both for all7 scores with verified post-2019-07-01 listings excluded before eligibility and optimization'], 'reused': ['all original rho0.5 portfolios and rho0 controls', 'four-estimator covariance results', 'CEgamma10 evaluation', 'all unaffected listing-restriction dates', 'original78 Gaussian prediction shards; no model rerun'], 'rho_representatives': ['ALEATORIC', 'EPISTEMIC', 'TOTAL', 'CALIBRATED_Q75'], 'four_family_caveat': 'These are the four original registered dispersion/error-calibrated score representatives, not four verified conceptual families. Three conceptual groups and seven operational labels remain distinct concepts. Supervisor intended mapping not independently documented.', 'new_rhos': [0.25, 0.75, 1.0], 'reuse_rhos': [0, 0.5], 'listing_cutoff': '2019-07-01', 'excluded': {'SNOW': {'listing_date': '2020-09-16', 'source': 'https://investors.snowflake.com/files/doc_financials/2023/q4/0d4be772-30ac-4017-a78b-a5eaa081840e.pdf'}, 'ABNB': {'listing_date': '2020-12-10', 'source': 'https://www.sec.gov/Archives/edgar/data/1559720/000155972021000010/airbnb-10k.htm'}}, 'listing_validation': 'All75 primary names must either have positive vendor price history before cutoff, or be one of the two officially documented exclusions. Stop on unresolved names. Not a reconstruction of delisted stocks or a survivorship-free universe.', 'restriction': 'Filter frozen20candidate pool before ranking/covariance/optimization; keepK15,0.10cap, full investment; recompute normalized scores and membership boundary on restricted pool; use original frozen fit-only downside coefficient.', 'source_sha256': {'R21_ALL_DATED_RETURNS.parquet': '6232c2bd7c3b3cd4a49fff77275af085738c2e87d2caede6d803adc6b813024e', 'R21_ALL_STOCK_WEIGHTS.parquet': '32082fa5a9aecba7f6b68b9ec944e997e132471cacb89061ad831b3cac654fb5'}, 'unchanged_tolerances': {'source_price_parity': 5e-10, 'anchor_weight': 0.0001, 'anchor_gross_return': 5e-05, 'solver_iterations': 700, 'solver_residual': 2e-07}, 'cost': 'fixed6bp', 'optimizer_gamma': '10, doubled under original VIXgate', 'evaluation_gamma': [2, 10], 'source_data': 'original adjusted-price SHA verified by original reference preflight; all78 prediction hashes verified', 'maximum_submissions': 1, 'maximum_compact_download_bytes': 10485760, 'scientific_status': 'exploratory sensitivity; existing primary RW inference does not transfer to newly optimized paths'}

START=time.perf_counter();project_cols=exact_project
from scipy.stats import norm
import pyarrow as pa,pyarrow.parquet as pq
PREP=prepare_replay_inputs(PREFLIGHT,REF)
def locked(name):
 ps=[p for p in INPUT_ROOT.rglob(name) if sha_file(p)==SPEC['source_sha256'][name]]
 must(len(ps)==1,'Missing or ambiguous exact frozen source '+name);return ps[0]
rp=locked('R21_ALL_DATED_RETURNS.parquet');wp=locked('R21_ALL_STOCK_WEIGHTS.parquet')
ret=pd.read_parquet(rp,filters=[('target','==','DIRECT_RETURN'),('vix_policy','==',1)])
weights=pd.read_parquet(wp,filters=[('target','==','DIRECT_RETURN'),('vix_policy','==',1),('cell','==','BOTH')])
weights['dt']=norm_dt(weights.dt);ret['dt']=norm_dt(ret.dt)
ret_index=ret.set_index(['dt','seed','measure','cell'])
saved={k:g.set_index('ticker') for k,g in weights.groupby(['dt','seed','measure'])};del weights
clock=REF['clock'][['dt','fold_id','phase','native_joint_regime']].drop_duplicates('dt').sort_values('dt').reset_index(drop=True)
MEAS=['ALEATORIC','EPISTEMIC','TOTAL','CALIBRATED_Q75','MEMBERSHIP_RISK','BOUNDARY_INSTABILITY','DOWNSIDE_OVERPRED_Q75']
ORIGINAL={'ALEATORIC':'SIGMA_A','EPISTEMIC':'SIGMA_E','TOTAL':'SIGMA_T','CALIBRATED_Q75':'U_RET_Q75'}
CELL=['CONTROL','SELECTION_ONLY','ALLOCATION_ONLY','BOTH','POST_ALLOCATION']
N=1566;must(len(clock)==N,'Clock changed')
names=sorted({t for ts in PREP['pmap'].values() for t in ts});must(len(names)==75,'Primary candidate union changed')
listing=[];cut=pd.Timestamp(SPEC['listing_cutoff'])
for t in names:
 hist=PREP['close'].loc[PREP['close'].index<cut,t].dropna();hist=hist[hist>0]
 excluded=t in SPEC['excluded']
 must((len(hist)>0 and not excluded) or (excluded and len(hist)==0),'Unresolved or inconsistent listing coverage '+t)
 listing.append({'ticker':t,'positive_pre_cutoff_price_observations':len(hist),'first_vendor_trading_observation_NOT_IPO':str(PREP['close'][t].first_valid_index()),'excluded':excluded,'official_listing_date':SPEC['excluded'].get(t,{}).get('listing_date','PRE_CUTOFF_TRADING_PROVED_NOT_EXACT_IPO'),'listing_source':SPEC['excluded'].get(t,{}).get('source','Locked adjusted-price history before cutoff')})
pd.DataFrame(listing).to_csv(OUT/'UNIVERSE_POINT_IN_TIME_AUDIT.csv',index=False)

# Reuse the original fit-only coefficient; reading saved predictions is not model inference.
downcoef={}
for p,e in PREFLIGHT['shards']:
 z=pd.read_parquet(p,columns=['split','mu_return','future_ret_3d','sigma_T_return'])
 z=z[z.split.eq('fit')];must(len(z)>100,'Missing frozen downside fit block')
 downcoef[(int(e['fold_id']),int(e['seed']))]=float(np.quantile(np.maximum(z.mu_return-z.future_ret_3d,0)/np.maximum(z.sigma_T_return,1e-8),.75))
def vectors(g,fid,seed):
 mu=g.mu_return.to_numpy(float);se=np.maximum(g['SIGMA_E'].to_numpy(float),1e-12)
 boundary=float(np.partition(mu,-SELECT_K)[-SELECT_K]);p=norm.cdf((mu-boundary)/se)
 u={k:g[v].to_numpy(float) for k,v in ORIGINAL.items()}
 u.update(MEMBERSHIP_RISK=1-p,BOUNDARY_INSTABILITY=1-np.abs(2*p-1),DOWNSIDE_OVERPRED_Q75=np.maximum(g.SIGMA_T.to_numpy(float),0)*downcoef[(fid,seed)])
 return u
def normalize(u):return (u-np.median(u))/max(float(np.quantile(u,.75)-np.quantile(u,.25)),1e-12)
def bundle(mu,u,rho):
 z=normalize(u);aa=mu-rho*max(float(np.median(abs(mu))),1e-4)*z;n=len(mu)
 c0=np.zeros(n);c0[np.argsort(-mu,kind='stable')[:SELECT_K]]=CAP
 c1=np.zeros(n);c1[np.argsort(-aa,kind='stable')[:SELECT_K]]=CAP
 return np.column_stack([mu,mu,aa,aa]),np.column_stack([c0,c1,c0,c1]),z
def solve_bundle(mu,u,rho,cov,gm):
 aa,cp,z=bundle(mu,u,rho);w=solve_masked_mvo(aa,cov,np.full(4,gm),cp)
 v=w[:,0]*np.exp(np.clip(-rho*z,-12,12));v/=v.sum();post=project_cols(v,cp[:,0])
 return np.column_stack([w,post]),z

anchor_dates=set(clock.iloc[[0,255,511,767,1023,1279,1500,1565]].dt)
anchor=pd.read_parquet(wp,filters=[('target','==','DIRECT_RETURN'),('vix_policy','==',1),('dt','in',list(anchor_dates))])
anchor['dt']=norm_dt(anchor.dt);anchor={k:g.set_index('ticker') for k,g in anchor.groupby(['dt','seed','measure','cell'])}
parity=[];rho_rows=[];surv_rows=[];coverage=[];writer=None;pending=[]
def flush():
 global writer
 if not pending:return
 tab=pa.Table.from_pandas(pd.DataFrame(pending),preserve_index=False)
 if writer is None:writer=pq.ParquetWriter(OUT/'SURVIVORSHIP_AFFECTED_WEIGHT_LEDGER.parquet',tab.schema,compression='zstd')
 writer.write_table(tab);pending.clear()
for pos,row in clock.iterrows():
 dt=pd.Timestamp(row['dt']);fid=int(row['fold_id']);phase=int(row['phase']);ts=PREP['pmap'][dt]
 g0=PREP['pred_groups'][(dt,int(SEEDS[0]))].reindex(ts)
 cov=covariance_pit(PREP['close'],dt,ts,'LedoitWolf')[0]
 y=realized_h3(PREP['close'],PREP['op'],dt,ts)
 gm=BASE_GAMMA*(HIGH_VIX_GAMMA_MULT if _vix_gate(PREP['vix_map'][dt],BASE_VIX)>0 else 1)
 restricted=[t for t in ts if t not in SPEC['excluded']];changed=len(restricted)!=len(ts)
 must(SELECT_K<=len(restricted)<=20,'Restricted eligibility infeasible')
 rcov=covariance_pit(PREP['close'],dt,restricted,'LedoitWolf')[0] if changed else cov
 iy=[ts.index(t) for t in restricted];ry=y[iy]
 coverage.append({'dt':dt,'original_candidates':20,'restricted_candidates':len(restricted),'optimizer_replay_needed':changed,'removed_listing_names':'|'.join(t for t in ts if t not in restricted)})
 for seed in SEEDS:
  g=PREP['pred_groups'][(dt,int(seed))].reindex(ts);mu=g.mu_return.to_numpy(float);vv=vectors(g,fid,int(seed))
  if dt in anchor_dates:
   for m in MEAS:
    ww,z=solve_bundle(mu,vv[m],.5,cov,gm)
    for j,c in enumerate(CELL):
     source=anchor[(dt,int(seed),m,c)].reindex(ts)
     err=float(abs(ww[:,j]-source.weight.to_numpy()).max());ge=float(abs((ww[:,j]-source.weight.to_numpy())@y))
     must(err<=ASSERT_WEIGHT_TOL and ge<=ASSERT_GROSS_TOL,'Anchor parity failed; tolerances unchanged')
     must(float(abs(source.realized_h3.to_numpy()-y).max())<5e-10,'Exact source price parity failed')
     parity.append(dict(dt=dt,seed=int(seed),measure=m,cell=c,max_weight_error=err,gross_error=ge))
  # Exact raw-price equality is checked every date/seed before new decisions.
  for m in MEAS:
   old=saved[(dt,int(seed),m)].reindex(ts)
   must(float(abs(old.realized_h3.to_numpy()-y).max())<5e-10,'Daily raw-price parity failed')
   if not changed:w=old.weight.to_numpy();control=old.baseline_weight.to_numpy();st=ts;yy=y;reuse=True
   else:
    gg=g.reindex(restricted);u=vectors(gg,fid,int(seed))[m]
    ww,z=solve_bundle(gg.mu_return.to_numpy(float),u,.5,rcov,gm)
    w=ww[:,3];control=ww[:,0];st=restricted;yy=ry;reuse=False
    for t,a,b,v in zip(st,w,control,yy):pending.append(dict(dt=dt,seed=int(seed),measure=m,ticker=t,weight=float(a),baseline_weight=float(b),realized_h3=float(v)))
   gross=float(w@yy);basegross=float(control@yy)
   if reuse:
    frozen=float(ret_index.loc[(dt,int(seed),m,'BOTH'),'gross_h3']);basefrozen=float(ret_index.loc[(dt,int(seed),m,'CONTROL'),'gross_h3'])
    must(abs(gross-frozen)<5e-10 and abs(basegross-basefrozen)<5e-10,'Unchanged-date path parity failed')
    gross=frozen;basegross=basefrozen
   surv_rows.append(dict(dt=dt,seed=int(seed),phase=phase,regime=str(row.native_joint_regime),measure=m,cell='BOTH',gross_h3=gross,control_gross_h3=basegross,reused_original_bitwise=reuse,n_candidates=len(st),active_share=float(abs(w-control).sum()/2)))
  for m in ORIGINAL:
   for rho in SPEC['new_rhos']:
    ww,z=solve_bundle(mu,vv[m],rho,cov,gm)
    # Original control is the same target/constraints/covariance and does not depend on rho.
    source=saved[(dt,int(seed),m)].reindex(ts);bc=source.baseline_weight.to_numpy()
    post=bc*np.exp(np.clip(-rho*z,-12,12));post/=post.sum();_,cp,_=bundle(mu,vv[m],rho);ww[:,4]=project_cols(post,cp[:,0])
    for j,c in enumerate(CELL[1:],1):rho_rows.append(dict(dt=dt,seed=int(seed),phase=phase,regime=str(row.native_joint_regime),measure=m,cell=c,rho=rho,gross_h3=float(ww[:,j]@y),control_gross_h3=float(bc@y),active_share=float(abs(ww[:,j]-bc).sum()/2)))
 if (pos+1)%25==0:
  flush();write_json(OUT/'PROGRESS.json',{'dates':pos+1,'required':N,'seconds':time.perf_counter()-START});print('Missing decisions',pos+1,'/',N,flush=True)
flush()
if writer is not None:writer.close()
pd.DataFrame(parity).to_csv(OUT/'ANCHOR_WEIGHT_PRICE_PARITY.csv.gz',index=False,compression='gzip')
pd.DataFrame(coverage).to_csv(OUT/'SURVIVORSHIP_CANDIDATE_COVERAGE.csv',index=False)
rho=pd.DataFrame(rho_rows);surv=pd.DataFrame(surv_rows)
rho.to_parquet(OUT/'PRIMARY_MISSING_RHO_DATED_RETURNS.parquet',index=False)
surv.to_parquet(OUT/'SURVIVORSHIP_BOTH_DATED_RETURNS.parquet',index=False)
must(len(rho)==1566*3*4*3*4 and len(surv)==1566*3*7,'New coverage failed')
reuse=ret[ret.measure.isin(ORIGINAL)&ret.cell.ne('CONTROL')].copy();reuse['rho']=.5
cr=ret[ret.cell.eq('CONTROL')][['dt','seed','measure','gross_h3']].rename(columns={'gross_h3':'control_gross_h3'})
reuse=reuse.merge(cr,on=['dt','seed','measure'],how='left',validate='many_to_one');reuse=reuse.rename(columns={'regime':'regime'})
baseline=reuse.copy();baseline['rho']=0.;baseline['gross_h3']=baseline.control_gross_h3;baseline['active_share']=0.
allrho=pd.concat([rho,reuse[rho.columns],baseline[rho.columns]],ignore_index=True)
def stats(x,phase):
 out={'mean_h3':float(x.mean()),'ce_gamma2':float(x.mean()-x.var()),'ce_gamma10':float(x.mean()-5*x.var()),'es5':float(np.sort(x)[:max(1,int(np.ceil(.05*len(x))))].mean())}
 sr=[]
 for ph in sorted(set(phase)):
  a=x[phase==ph];sr.append(np.sqrt(84)*a.mean()/max(a.std(ddof=1),1e-15))
 out['sharpe']=float(np.mean(sr));return out
def summary(frame,keys):
 agg=frame.groupby(keys+['dt','phase','regime'],as_index=False)[['gross_h3','control_gross_h3','active_share']].mean();rows=[]
 for ids,z in agg.groupby(keys):
  ids=ids if isinstance(ids,tuple) else (ids,)
  for scope in ['ALL','LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']:
   zz=z if scope=='ALL' else z[z.regime.eq(scope)];xx=zz.gross_h3.to_numpy()-.0006;bb=zz.control_gross_h3.to_numpy()-.0006
   a=stats(xx,zz.phase.to_numpy());b=stats(bb,zz.phase.to_numpy());r=dict(zip(keys,ids));r.update(scope=scope,n_dates=len(zz),mean_active_share=float(zz.active_share.mean()),**a)
   r.update({k+'_control':v for k,v in b.items()});r.update({'delta_'+k:a[k]-b[k] for k in a});rows.append(r)
 return pd.DataFrame(rows)
summary(allrho,['measure','cell','rho']).to_csv(OUT/'PRIMARY_RHO_FOUR_NAMED_REPRESENTATIVES.csv',index=False)
summary(surv,['measure','cell']).to_csv(OUT/'SURVIVORSHIP_BOTH_PRIMARY_COMPARISON.csv',index=False)
status={'status':'COMPLETED_PENDING_INDEPENDENT_VALIDATION','primary_dates':1566,'seeds':list(SEEDS),'new_rho_dated_rows':len(rho),'survivorship_dated_rows':len(surv),'four_representatives_not_four_verified_conceptual_families':list(ORIGINAL),'reused_existing_rhos':[0,.5],'listing_changed_dates':sum(z['optimizer_replay_needed'] for z in coverage),'unchanged_tolerances':SPEC['unchanged_tolerances'],'max_anchor_weight_error':max(z['max_weight_error'] for z in parity),'max_anchor_gross_error':max(z['gross_error'] for z in parity),'no_new_neural_inference':True,'elapsed_seconds':time.perf_counter()-START,'statistical_scope':'descriptive sensitivity; primary RW significance does not transfer','survivorship_boundary':'Excludes two verified post-cutoff listings; not a delisting-complete historical universe'}
write_json(OUT/'SCIENTIFIC_EXECUTION_STATUS.json',status)
compact=[p for p in OUT.iterdir() if p.suffix in ['.json','.csv','.gz']]
must(sum(p.stat().st_size for p in compact)<=10485760,'Compact collection exceeds10MiB')
write_json(OUT/'COMPACT_DOWNLOAD_MANIFEST.json',[dict(name=p.name,bytes=p.stat().st_size,sha256=sha_file(p)) for p in compact])
print(json.dumps(status,indent=2),flush=True)
