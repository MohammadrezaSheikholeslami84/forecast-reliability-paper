# %% CELL: FULL 26-FOLD NETWORK/RETURN TARGET EXPERIMENTS USING EXISTING KAGGLE INPUTS
# Exactly the original 99 + 78x6 feature manifest. The original baseline is frozen;
# all newly trained arms use the SAME fold segmentation, optimizer and train length.
import gc, time, random, hashlib, zipfile
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_pinball_loss
from sklearn.linear_model import QuantileRegressor
A=load_inputs(strict=True,features=True);E=ResearchEngine(A,strict=True)
OUT=output_dir('06_DIRECT_RETURN_AND_MULTITASK_GPU')
E.reference_gate(n_sample=8,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
meta=json.loads(A.paths['feature_meta'].read_text())
FEATURES=list(meta['sample_feature_columns']);INTRA_RAW=list(meta['intraday_slot_feature_columns'])
assert len(FEATURES)==99 and len(INTRA_RAW)==468,'Expected 99 daily and 78x6 intraday features'
# Reproduce the original notebook's infer_slot_layout EXACTLY, rather than
# silently relying on an arbitrary feature_columns.json ordering.
import re
parsed=[]
for col in INTRA_RAW:
    mm=re.fullmatch(r's(\d{3})_(.+)',str(col))
    if not mm:raise AssertionError('Bad intraday slot column '+str(col))
    parsed.append((int(mm.group(1)),mm.group(2),col))
SLOT_IDS=sorted({slot for slot,_,_ in parsed});SLOT_FEATURE_NAMES=sorted({feat for _,feat,_ in parsed})
assert len(SLOT_IDS)==78 and len(SLOT_FEATURE_NAMES)==6,'Unexpected source 78 x 6 slot grid'
slot_lookup={(slot,feat):col for slot,feat,col in parsed}
if len(slot_lookup)!=len(INTRA_RAW):raise AssertionError('Duplicate intraday slot+feature columns')
INTRA=[slot_lookup[(slot,feat)] for slot in SLOT_IDS for feat in SLOT_FEATURE_NAMES]
ORDER='time_major'
user_order=os.getenv('RA_INTRADAY_ORDER','time_major')
if user_order!='time_major':
    raise AssertionError('Paper reference requires time-major slot ordering; do not override')
print('VERIFIED source-aligned intraday tensor 78x6; sample',INTRA[:6],INTRA[-6:])
MODES=['H1_RETURN_GAUSSIAN','H1_RETURN_HUBER','H1_RETURN_STUDENT',
       'H3_RETURN_GAUSSIAN','H3_RETURN_HUBER','H3_RETURN_STUDENT',
       'H1_MULTITASK','H3_MULTITASK','H1_RANK_GAUSSIAN','H3_RANK_GAUSSIAN']
requested=os.getenv('RA_GPU_MODES','').strip()
if requested:MODES=[x for x in MODES if x in requested.split(',')]
assert MODES
SEEDS=[int(s) for s in os.getenv('RA_GPU_SEEDS','84210,84211,84212').split(',')]
FOLDS=[int(z) for z in os.getenv('RA_GPU_FOLDS',','.join(map(str,range(26)))).split(',')]
assert all(0<=f<=25 for f in FOLDS)
EPOCHS=int(os.getenv('RA_GPU_EPOCHS','12'));PATIENCE=int(os.getenv('RA_GPU_PATIENCE','3'))
BATCH=int(os.getenv('RA_GPU_BATCH','512'));MC=int(os.getenv('RA_GPU_MC','20'))
TRAIN_YEARS=float(os.getenv('RA_GPU_TRAIN_YEARS','3.0'))
MODE_STAGE=os.getenv('RA_GPU_STAGE','all').lower()  # all, train, evaluate
MERGE=[Path(s.strip()) for s in os.getenv('RA_GPU_MERGE_INPUTS','').split(',') if s.strip()]
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Running',len(MODES),'modes',len(SEEDS),'seeds',len(FOLDS),'folds; device',DEVICE)

# %% CELL: LABEL CLOCK, TARGETS AND FEATURE PREPROCESSING
panel=A.panel.copy()
if ORDER=='time_major':pass
else:pass # reshaping is explicitly handled below, not accidentally reordered
panel['target_h1_rank']=panel.groupby('dt').future_ret.rank(pct=True,method='average')-.5
panel['target_h3_rank']=panel.groupby('dt').future_ret_3d.rank(pct=True,method='average')-.5
# Next session maturity date for H1 target; H3 uses EXACT price exit date.
chron=np.array(sorted(panel.dt.unique()),dtype='datetime64[ns]')
nextday={pd.Timestamp(chron[i]):pd.Timestamp(chron[i+1]) for i in range(len(chron)-1)}
panel['h1_maturity']=panel.dt.map(nextday)
panel['h3_maturity']=panel.future_exit_date_3d
assert (panel.loc[panel.h3_maturity.notna(),'h3_maturity']>panel.loc[panel.h3_maturity.notna(),'dt']).all()
X_daily=panel[FEATURES].to_numpy(dtype=np.float32)
X_seq_flat=panel[INTRA].to_numpy(dtype=np.float32)
assert X_daily.shape[1]==99 and X_seq_flat.shape[1]==468
seq_unscaled=X_seq_flat  # INTRA was ordered by (slot, feature) to match original research
panel_key=pd.MultiIndex.from_frame(panel[['dt','ticker']])
lookup=pd.Series(np.arange(len(panel)),index=panel_key)
fold_dates=A.calendar.groupby('fold_id').dt.apply(list).to_dict()
validation_dates=A.val[['fold_id','dt','phase']].drop_duplicates()

# %% CELL: ARCHITECTURE (MATCHED TO PAPER) AND LOSSES
class DualBranchReturn(nn.Module):
    def __init__(self,multitask=False):
        super().__init__();self.multi=multitask
        self.sample=nn.Sequential(nn.Linear(99,192),nn.ReLU(),nn.Dropout(.10),nn.Linear(192,96),nn.ReLU())
        self.conv=nn.ModuleList([nn.Conv1d(6,24,k,padding=k//2) for k in (3,5,9)])
        self.lstm=nn.LSTM(72,64,batch_first=True)
        self.fuse=nn.Sequential(nn.Linear(160,128),nn.ReLU(),nn.Dropout(.10))
        self.return_head=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,2))
        self.rank_head=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)) if multitask else None
    def forward(self,daily,seq):
        a=self.sample(daily)
        x=seq.transpose(1,2)
        h=torch.cat([torch.relu(conv(x)) for conv in self.conv],dim=1).transpose(1,2)
        b=self.lstm(h)[0][:,-1,:]
        shared=self.fuse(torch.cat([a,b],dim=1));ret=self.return_head(shared)
        rank=self.rank_head(shared).squeeze(-1) if self.multi else None
        return ret[:,0],ret[:,1].clamp(-10.,3.),rank

def criterion(mu,logv,rank,yret,yrank,mode):
    if mode.endswith('HUBER'):ret=torch.nn.functional.huber_loss(mu,yret,delta=1.0)
    elif mode.endswith('STUDENT'):
        nu=4.
        ret=torch.mean(.5*logv+.5*(nu+1)*torch.log1p((yret-mu)**2*torch.exp(-logv)/nu))
    else:ret=torch.mean(.5*(logv+(yret-mu)**2*torch.exp(-logv)))
    if 'MULTITASK' in mode:
        assert rank is not None
        ret=.65*ret+.35*torch.nn.functional.huber_loss(rank,yrank,delta=1.0)
    return ret

def seeded(seed):
    random.seed(int(seed));np.random.seed(int(seed));torch.manual_seed(int(seed))
    if torch.cuda.is_available():torch.cuda.manual_seed_all(int(seed))

def fold_indices(fid,target):
    t0=min(fold_dates[fid]);g=validation_dates[validation_dates.fold_id.eq(fid)]
    ca=np.array(sorted(g.loc[g.phase.eq('calib'),'dt'].unique()),dtype='datetime64[ns]')
    se=np.array(sorted(g.loc[g.phase.eq('select'),'dt'].unique()),dtype='datetime64[ns]')
    assert len(ca)>25 and len(se)>20
    b1=pd.Timestamp(ca[int(len(ca)*.40)]);b2=pd.Timestamp(ca[int(len(ca)*.70)]);e0=pd.Timestamp(ca[0])
    assert e0<b1<b2<pd.Timestamp(se[0])<t0
    t_start=(e0-pd.Timedelta(days=int(TRAIN_YEARS*365.25))) if TRAIN_YEARS>0 else panel.dt.min()
    label_col='future_ret_3d' if target=='H3' else 'future_ret'
    mat_col='h3_maturity' if target=='H3' else 'h1_maturity'
    train=np.flatnonzero((panel.dt>=t_start)&(panel.dt<e0)&(panel[mat_col]<e0)&panel[label_col].notna())
    early=np.flatnonzero((panel.dt>=e0)&(panel.dt<b1)&(panel[mat_col]<b1)&panel[label_col].notna())
    fit=np.flatnonzero((panel.dt>=b1)&(panel.dt<b2)&(panel[mat_col]<b2)&panel[label_col].notna())
    adjust=np.flatnonzero((panel.dt>=b2)&(panel.dt<pd.Timestamp(se[0]))&(panel[mat_col]<pd.Timestamp(se[0]))&panel[label_col].notna())
    select=np.flatnonzero((panel.dt.isin(se))&(panel[mat_col]<t0)&panel[label_col].notna())
    test=np.flatnonzero((panel.dt.isin(fold_dates[fid]))&panel[label_col].notna())
    assert len(train)>1000 and len(early)>100 and len(fit)>100 and len(adjust)>100 and len(select)>100 and len(test)>100
    return {'train':train,'early':early,'fit':fit,'adjust':adjust,'select':select,'test':test},label_col

def x_transform(train_idx,idx):
    imp1=SimpleImputer(strategy='median').fit(X_daily[train_idx]);imp2=SimpleImputer(strategy='median').fit(seq_unscaled[train_idx])
    sd=StandardScaler().fit(imp1.transform(X_daily[train_idx]));ss=StandardScaler().fit(imp2.transform(seq_unscaled[train_idx]))
    def process(ii):
        d=np.clip(sd.transform(imp1.transform(X_daily[ii])),-8,8).astype('float32')
        x=np.clip(ss.transform(imp2.transform(seq_unscaled[ii])),-8,8).astype('float32').reshape(-1,78,6)
        return torch.from_numpy(d),torch.from_numpy(x)
    return process

def predict_mc(model,d,seq,mc=MC):
    model.train() # Dropout on; no batchnorm, LSTM has one layer and is unaffected.
    outs=[];alea=[];ranks=[]
    with torch.no_grad():
        for i in range(mc):
            m_parts=[];v_parts=[];r_parts=[]
            for st in range(0,len(d),BATCH*4):
                mu,logvar,rank=model(d[st:st+BATCH*4].to(DEVICE),seq[st:st+BATCH*4].to(DEVICE))
                m_parts.append(mu.cpu().numpy());v_parts.append(np.exp(logvar.cpu().numpy()))
                if rank is not None:r_parts.append(rank.cpu().numpy())
            outs.append(np.concatenate(m_parts));alea.append(np.concatenate(v_parts))
            if r_parts:ranks.append(np.concatenate(r_parts))
    out=np.stack(outs);av=np.mean(np.stack(alea),axis=0);ev=np.var(out,axis=0,ddof=1)
    return out.mean(axis=0),np.sqrt(np.maximum(av,0)),np.sqrt(np.maximum(ev,0)),np.sqrt(np.maximum(av+ev,0)),(np.mean(np.stack(ranks),axis=0) if ranks else None)

# %% CELL: ALL FOLD/SEED/MODE TRAINING WITH DISK CHECKPOINTS
pred_paths=[];training_audit=[]
for mode in MODES:
 target=mode.split('_')[0]  # H1 or H3
 is_rank_model=('_RANK_' in mode)
 for fid in FOLDS:
  groups,ycol=fold_indices(fid,target)
  normalizer=None
  # Train target depends on mode: either actual return or actual cross-sectional rank.
  retcol=ycol
  rankcol='target_h3_rank' if target=='H3' else 'target_h1_rank'
  traincol=rankcol if is_rank_model else retcol
  ytrain=panel[traincol].to_numpy(float)[groups['train']]
  center=(0.0 if is_rank_model else float(np.median(ytrain)))
  std=(.30 if is_rank_model else max(float(np.std(ytrain)),1e-5))
  ynormal=(panel[traincol].to_numpy(float)-center)/std
  ranknormal=panel[rankcol].to_numpy(float)/.3
  # preprocessing fit only train history, shared across modes with same fold
  proc=x_transform(groups['train'],None)
  for seed in SEEDS:
   fn=OUT/f'PRED__{mode}__F{fid:02d}__S{seed}.parquet'
   if fn.exists():
      q=pd.read_parquet(fn)
      assert {'dt','ticker','fold_id','seed','split','model_mode','mu_return','U_ret_q75'}.issubset(q.columns)
      pred_paths.append(fn);continue
   if MODE_STAGE=='evaluate':continue
   seeded(seed);model=DualBranchReturn(multitask=('MULTITASK' in mode)).to(DEVICE)
   opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
   train_idx=groups['train'];d,x=proc(train_idx)
   yd=torch.tensor(ynormal[train_idx],dtype=torch.float32);yr=torch.tensor(ranknormal[train_idx],dtype=torch.float32)
   loader=DataLoader(TensorDataset(d,x,yd,yr),batch_size=BATCH,shuffle=True,drop_last=False)
   ed,ex=proc(groups['early']);ey=torch.tensor(ynormal[groups['early']],dtype=torch.float32);er=torch.tensor(ranknormal[groups['early']],dtype=torch.float32)
   best=np.inf;bestweights=None;patience=0;epochs_run=0
   for epoch in range(EPOCHS):
      model.train()
      for D,X,Y,R in loader:
         D=D.to(DEVICE);X=X.to(DEVICE);Y=Y.to(DEVICE);R=R.to(DEVICE)
         m,lv,rank=model(D,X)
         loss=criterion(m,lv,rank,Y,R,mode)
         if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss '+str((mode,fid,seed)))
         opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
      model.eval();losses=[]
      with torch.no_grad():
         for st in range(0,len(ed),BATCH*4):
            m,lv,r=model(ed[st:st+BATCH*4].to(DEVICE),ex[st:st+BATCH*4].to(DEVICE))
            losses.append(float(criterion(m,lv,r,ey[st:st+BATCH*4].to(DEVICE),er[st:st+BATCH*4].to(DEVICE),mode).item()))
      val_loss=float(np.mean(losses));epochs_run=epoch+1
      if val_loss<best-1e-5:
         best=val_loss;bestweights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};patience=0
      else:
         patience+=1
         if patience>=PATIENCE:break
   model.load_state_dict(bestweights)
   allparts=[]
   for split in ['fit','adjust','select','test']:
      ix=groups[split]
      dd,xx=proc(ix)
      m,sa,se,st,rank=predict_mc(model,dd,xx)
      if mode.endswith('STUDENT'):
          # df=4: predictive variance = nu/(nu-2)*scale^2 = 2*scale^2.
          sa=sa*np.sqrt(2.0);st=np.sqrt(sa**2+se**2)
      if mode.endswith('HUBER'):
          # No heteroskedastic NLL trains logvar under pure Huber loss.
          # Report MC-only epistemic uncertainty; do not invent aleatoric scale.
          sa=np.zeros_like(se);st=se.copy()
      z=panel.iloc[ix][['dt','ticker','future_ret','future_ret_3d','target_h1_rank','target_h3_rank']].copy()
      z['mu_return']=m*std+center
      z['sigma_A_return']=sa*std;z['sigma_E_return']=se*std;z['sigma_T_return']=st*std
      z['student_sigma_form']='predictive_std' if mode.endswith('STUDENT') else 'not_student'
      z['raw_rank_model_mean']=z.mu_return if is_rank_model else np.nan
      z['mu_rank_multitask']=rank*.3 if rank is not None else np.nan
      z['split']=split;z['fold_id']=fid;z['seed']=seed;z['model_mode']=mode
      allparts.append(z)
   z=pd.concat(allparts,ignore_index=True)
   if is_rank_model:
      # All raw rank signals are converted to *expected actual return* via FIT-only
      # calibration. Never interpret rank points as monetary return units.
      fit_pred=z.loc[z.split.eq('fit')]
      y_fit=fit_pred[retcol].to_numpy(float)
      linear=Ridge(alpha=1.0).fit(fit_pred[['raw_rank_model_mean']].to_numpy(float),y_fit)
      coefficient=float(linear.coef_.ravel()[0])
      z['mu_return']=linear.predict(z[['raw_rank_model_mean']].to_numpy(float))
      for colname in ('sigma_A_return','sigma_E_return','sigma_T_return'):
         z[colname]=z[colname].to_numpy(float)*abs(coefficient)
   # Return-specific error q75 fitted on CALIB FIT block, adjusted using later CALIB adjustment block
   fit=z[z.split.eq('fit')];adj=z[z.split.eq('adjust')]
   xfit=fit.sigma_T_return.to_numpy(float)
   yfit=np.abs(fit[retcol].to_numpy(float)-fit.mu_return.to_numpy(float))
   median=float(np.median(xfit));iqr=max(float(np.quantile(xfit,.75)-np.quantile(xfit,.25)),1e-8)
   qr=QuantileRegressor(quantile=.75,alpha=1e-4,solver='highs').fit(((xfit-median)/iqr).reshape(-1,1),yfit)
   q=np.maximum(0,qr.predict(((z.sigma_T_return.to_numpy(float)-median)/iqr).reshape(-1,1)))
   residual=np.abs(adj[retcol].to_numpy(float)-adj.mu_return.to_numpy(float))-q[z.split.eq('adjust').to_numpy()]
   # finite-sample conformal adjustment on disjoint adjustment block
   assert len(residual)>100
   k=min(len(residual)-1,max(0,int(np.ceil((len(residual)+1)*.75))-1))
   shift=float(np.sort(residual)[k]);z['U_ret_q75']=np.maximum(0,q+shift)
   z['ret_error_abs']=np.abs(z[retcol]-z.mu_return)
   z['U_ret_pct']=z.groupby(['split','dt']).U_ret_q75.rank(pct=True,method='average')
   z.to_parquet(fn,index=False);pred_paths.append(fn)
   torch.save({'state_dict':bestweights,'mode':mode,'fid':fid,'seed':seed,'target_scale':std,'target_center':center,
               'features_daily':FEATURES,'features_intraday':INTRA,'intraday_order':ORDER,'split_min_date':str(panel.iloc[train_idx].dt.min()),
               'split_training_last_date':str(panel.iloc[train_idx].dt.max()),'train_years':TRAIN_YEARS},
              OUT/f'CKPT__{mode}__F{fid:02d}__S{seed}.pt')
   training_audit.append({'mode':mode,'fid':fid,'seed':seed,'n_train':len(train_idx),'n_test':len(groups['test']),
                          'epochs':epochs_run,'best_early_loss':best,'ret_target_center':center,'ret_target_std':std,
                          'q75_shift':shift,'q75_slope':float(qr.coef_[0]/iqr)})
   print('COMPLETE GPU',mode,'fold',fid,'seed',seed,'OOS',len(groups['test']))
   del model,loader,opt,d,x,ed,ex;gc.collect()
   if torch.cuda.is_available():torch.cuda.empty_cache()
if training_audit:save(pd.DataFrame(training_audit),OUT,'01_NEW_TRAINING_AUDIT.csv')

# %% CELL: RESUME / MERGE COMPLETE 26 x 3 SHARDS (DO NOT REPORT PILOT AS FULL)
for root in MERGE:
    if not root.exists():raise FileNotFoundError(root)
    for f in root.glob('PRED__*.parquet'):
        target=OUT/f.name
        if not target.exists():target.write_bytes(f.read_bytes())
        elif hashlib.sha256(target.read_bytes()).digest()!=hashlib.sha256(f.read_bytes()).digest():
            raise AssertionError('Conflicting GPU shard '+f.name)

# %% CELL: RETURN FORECAST / RELIABILITY VALIDITY FOR EVERY SEED
available=[];predictive=[];all_scenarios={};all_weights={}
if MODE_STAGE in ('all','evaluate'):
 for mode in MODES:
  for seed in SEEDS:
   required=[OUT/f'PRED__{mode}__F{fid:02d}__S{seed}.parquet' for fid in range(26)]
   if not all(x.exists() for x in required):
      print('INCOMPLETE MODE/SEED, NO OOS REPORT:',mode,seed,'missing',sum(not x.exists() for x in required));continue
   preds=pd.concat([pd.read_parquet(f) for f in required],ignore_index=True)
   o=preds[preds.split.eq('test')].copy();o['dt']=norm(o.dt)
   assert len(o)==STOCK_DATES_EXPECT and o.dt.nunique()==N_EXPECT and not o.duplicated(['dt','ticker']).any()
   phase_dates=A.calendar.set_index('dt').phase
   ycol='future_ret_3d' if mode.startswith('H3') else 'future_ret'
   error=o.ret_error_abs.to_numpy(float)
   coverage=float(np.mean(error<=o.U_ret_q75.to_numpy(float)))
   pb=float(np.mean(np.where(error>=o.U_ret_q75,.75*(error-o.U_ret_q75),-.25*(error-o.U_ret_q75))))
   ric=daily_rank_spearman(o[ycol],o.mu_return,o.dt)
   reliable=daily_rank_spearman(o.ret_error_abs,o.U_ret_q75,o.dt)
   predictive.append({'mode':mode,'seed':seed,'n':len(o),'coverage_q75':coverage,'pinball_q75':pb,
       'daily_return_spearman':ric.spearman.mean(),'daily_uncertainty_error_spearman':reliable.spearman.mean(),
       'mae_return':float(np.mean(error))})
   # Full-universe new predicted return for selection, original Top20 for controlled allocation
   oo=o.set_index(['dt','ticker']);pmap=A.pools
   for poolmode in ['ORIGINAL20','NEW20']:
    for decision in ['VIX','U_PCT','U_MAG','H3_COV']:
     if decision=='H3_COV' and not mode.startswith('H3'):continue
     tag=f'GPU__{mode}__SEED{seed}__{poolmode}__{decision}'
     def maker(ctx, poolmode=poolmode,decision=decision):
        dt=ctx.dt
        day=o[o.dt.eq(dt)].copy()
        if poolmode=='ORIGINAL20':names=ctx.tickers
        else:
          # Predicted return top20; on multi-task, rank head is available but NOT silently substituted.
          chosen=day.sort_values('mu_return',ascending=False)
          good=[]
          for ticker in chosen.ticker:
            if ticker not in A.hist.columns:continue
            nobs=A.hist.loc[A.hist.index<dt,ticker].tail(126).notna().sum()
            if nobs>=20:good.append(ticker)
            if len(good)>=20:break
          if len(good)!=20:raise RuntimeError('GPU-selected candidate pool lacks 20 cov-valid names')
          names=good
        covh='H3' if decision=='H3_COV' else 'H1'
        c=E.context(dt,selection_names=names,horizon=covh)
        ix=pd.MultiIndex.from_product([[dt],c.tickers],names=['dt','ticker'])
        sig=oo.reindex(ix)
        if sig.mu_return.isna().any():raise AssertionError('Missing H1/H3 predicted expected returns')
        mu=sig.mu_return.to_numpy(float)
        mu=mu-mu.mean()  # budget-1 invariance; preserves economically learned distances
        u=sig.U_ret_pct.to_numpy(float);umag=sig.U_ret_q75.to_numpy(float)
        p=c.prm;M=interval_gate(c.vix_pct);lam=10*(1+float(p['vix_gamma'])*M)
        if decision=='VIX':d=np.zeros(len(mu));robust=0.;scale=0.
        elif decision in ('U_PCT','H3_COV'):
           d=penalty(u,.75);scale=max(float(np.std(mu)),1e-6)
           mu=mu-float(p['lcb_kappa'])*scale*M*d;robust=float(p['robust_kappa'])
        else:
           # Dimensionally consistent conservative return haircut: U has return units
           d=umag;scale=1.
           mu=mu-float(p['lcb_kappa'])*M*d;robust=float(p['robust_kappa'])
        w=E.solver.solve(mu,c.C,lam,cap=.10,tail=d,robust=robust,scale=scale,M=M)
        return pd.Series(w,index=c.tickers)
     w,returns=E.run(tag,maker,OUT)
     if returns is not None:all_scenarios[tag]=returns;all_weights[tag]=w
     available.append({'mode':mode,'seed':seed,'pool':poolmode,'decision':decision,'complete':returns is not None})
if predictive:save(pd.DataFrame(predictive),OUT,'02_FULL_RETURN_FORECAST_RELIABILITY_METRICS.csv')
if all_scenarios:
    rr=E.reference_returns()
    rows=[]
    for tag,ret in all_scenarios.items():
        rows.append({'strategy':tag,**decision_summary(E,all_weights[tag],ret)})
    save(pd.DataFrame(rows),OUT,'03_GPU_RETURN_MVO_ECONOMIC_METRICS.csv')
    save(pooled_performance({'FROZEN_OURS':rr,**all_scenarios}),OUT,'04_GPU_RETURN_MVO_STATIC_COSTS.csv')
    print(pd.DataFrame(rows)[['strategy','sharpe','annual_mean_return_phase','maxdd_worst_phase']].to_string(index=False))
if available:save(pd.DataFrame(available),OUT,'05_SCENARIO_COMPLETENESS.csv')
evidence_card('06_gpu_direct_return_multitask',OUT,A,extra={'device':str(DEVICE),'modes':MODES,
 'seeds_requested':SEEDS,'folds_requested':FOLDS,'epochs':EPOCHS,'train_years':TRAIN_YEARS,
 'matched_baseline':'frozen original not independently retrained H1 rank control',
 'must_complete_all_26_folds_before_economic_claim':True,
 'intraday_feature_order_requires_source_confirmation':ORDER})
