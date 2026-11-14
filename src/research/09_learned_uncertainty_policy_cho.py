# %% CELL: CHO-STYLE CONTROL WITH A LEARNED ALPHA HEAD, SAME FROZEN MVO
# This is a controlled neural *return calibration* head, not a full Neural Operator.
# Mean-only, mean+real uncertainty, mean+matched-noise have identical architecture.
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.preprocessing import StandardScaler
A=load_inputs(strict=True);E=ResearchEngine(A,strict=True)
OUT=output_dir('09_LEARNED_UNCERTAINTY_CONTROLS')
E.reference_gate(n_sample=10,atol=1e-4)
E.activate_official_h3(OUT)  # AFTER immutable archival fidelity audit; raw EODHD official execution
SEEDS=[int(x) for x in os.getenv('RA_09_SEEDS','84210,84211,84212').split(',')]
FOLDS=[int(x) for x in os.getenv('RA_09_FOLDS',','.join(map(str,range(26)))).split(',')]
EPOCHS=int(os.getenv('RA_09_EPOCHS','120'));BATCH=512
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Warm-up/calibration, training and early-stop blocks must precede each fold's OOS.
# Strict disjoint calibration: fit q75 only on the *first 40%* of each fold's
# historical CALIB dates, so the learned head can train on a later CALIB block
# without using those same labels to construct its U feature.
qr_models={};qfit_audit=[]
for fid,(ca,sel) in sorted(E.validated_folds.items()):
    dates=np.array(sorted(ca.dt.unique()),dtype='datetime64[ns]')
    cutoff=pd.Timestamp(dates[max(1,int(len(dates)*.40))])
    first=ca[ca.dt<cutoff].dropna(subset=['sigma_T_rank','rank_error_abs'])
    assert len(first)>100 and first.dt.max()<cutoff
    xx=first.sigma_T_rank.to_numpy(float);y=first.rank_error_abs.to_numpy(float)
    med=float(np.median(xx));sc=max(float(np.quantile(xx,.75)-np.quantile(xx,.25)),1e-8)
    model=QuantileRegressor(quantile=.75,alpha=1e-4,solver='highs').fit(((xx-med)/sc).reshape(-1,1),y)
    floor=max(float(np.quantile(y[y>0],.05)),1e-6) if (y>0).any() else 1e-6
    qr_models[fid]=(model,med,sc,floor)
    qfit_audit.append({'fold_id':fid,'n_first_calib':len(first),'last_q_train_date':str(first.dt.max()),
                       'later_learned_head_start':str(cutoff),'q_slope':float(model.coef_[0]/sc)})
save(pd.DataFrame(qfit_audit),OUT,'00_DISJOINT_Q75_CALIBRATION_AUDIT.csv')
q=apply_q75(add_expected_u(E),qr_models)
# add_expected_u(E) already includes both deep_score and future_ret.
# Re-merging them would create _x/_y columns and break the learned head.
# add_expected_u(E) also includes vol_20d and future_ret_3d.
# Preserve the single audited source rather than silently duplicating label columns.
q['u_pct']=q.groupby('dt').U_q75.rank(pct=True,method='average')
q['vol_pct']=q.groupby('dt').vol_20d.rank(pct=True,method='average')
Q={pd.Timestamp(dt):g.set_index('ticker') for dt,g in q.groupby('dt')}
# %% CELL: FIT/PREDICT 3 x 26 x 3 IDENTICAL MLP INPUT-DIMENSION CONTROLS
class TinyReturnHead(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(5,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def raw_features(df,fid,condition,seed,noise=False):
    xx=pd.DataFrame({'score':df.deep_score.astype(float)-.5,
       'u':df.u_pct.astype(float),'vol':df.vol_pct.astype(float),
       'stress':np.clip(df.vix_pct.astype(float),0,1),
       'abs_score':(df.deep_score.astype(float)-.5).abs()})
    if condition=='MEAN_ONLY':xx['u']=.5
    elif condition=='NOISE':
        # Static OOS input noise independent of future labels and reproducible per date
        vals=[]
        for dt,g in df.groupby('dt',sort=False):
            r=np.random.default_rng(seed+fid*10000+int(pd.Timestamp(dt).strftime('%Y%m%d')))
            vals.extend(list(zip(g.index,r.permutation(g.u_pct.to_numpy(float)))))
        series=pd.Series({i:v for i,v in vals});xx.loc[series.index,'u']=series
    elif condition=='REAL_U':pass
    else:raise ValueError(condition)
    return xx[['score','u','vol','stress','abs_score']].to_numpy(dtype=np.float32)

learned_preds=[]
for fid in FOLDS:
    ca,se=E.validated_folds[fid]
    first_test=A.calendar.loc[A.calendar.fold_id.eq(fid),'dt'].min()
    cdates=np.array(sorted(ca.dt.unique()),dtype='datetime64[ns]')
    midpoint=pd.Timestamp(cdates[max(1,int(len(cdates)*.5))])
    # Fold-local training uses 2nd half of CALIB, early stop on SELECT.
    # q75 was fitted on earlier disjoint CALIB history only. No OOS labels used.
    dtr=ca[ca.dt>=midpoint][['dt','ticker','score_rank','future_ret']].copy()
    dte=se[['dt','ticker','score_rank','future_ret']].copy()
    dfull=A.val[A.val.fold_id.eq(fid)][['dt','ticker','score_rank','future_ret']]
    # For validation, prefer fold-local q75 computed from sigma_T_rank (without OOS).
    ml,mcenter,mscale,mfloor=qr_models[fid]
    def expand(z):
      zz=z.copy();zq=A.val[(A.val.fold_id.eq(fid)) & (A.val.dt.isin(zz.dt))]
      zz=zz.merge(zq[['dt','ticker','sigma_T_rank']],on=['dt','ticker'],validate='one_to_one')
      zz['score']=zz.score_rank
      zz['deep_score']=zz.groupby('dt').score_rank.rank(pct=True,method='average')
      zz['U_q75']=np.maximum(ml.predict(((zz.sigma_T_rank-mcenter)/mscale).to_numpy().reshape(-1,1)),mfloor)
      zz['u_pct']=zz.groupby('dt').U_q75.rank(pct=True)
      zz=zz.merge(A.panel[['dt','ticker','vol_20d','future_ret_3d','future_exit_date_3d']],on=['dt','ticker'],how='left',validate='one_to_one')
      zz['vol_pct']=zz.groupby('dt').vol_20d.rank(pct=True)
      zz['vix_pct']=zz.dt.map(E.a.vix_map)
      return zz
    tr=expand(dtr);validation=expand(dte)
    tr=tr[tr.future_exit_date_3d<pd.Timestamp(se.dt.min())].dropna(subset=['future_ret_3d'])
    validation=validation[validation.future_exit_date_3d<first_test].dropna(subset=['future_ret_3d'])
    assert len(tr)>100 and len(validation)>100,'No matured H3 validation for learned head'
    yt=(tr.future_ret_3d-tr.groupby('dt').future_ret_3d.transform('mean')).to_numpy(float)
    yv=(validation.future_ret_3d-validation.groupby('dt').future_ret_3d.transform('mean')).to_numpy(float)
    scale=max(float(np.std(yt)),1e-5)
    for seed in SEEDS:
      for condition in ['REAL_U','MEAN_ONLY','NOISE']:
        outfile=OUT/f'CHO_HEAD__{condition}__F{fid:02d}__S{seed}.parquet'
        if outfile.exists():
          learned_preds.append(outfile);continue
        torch.manual_seed(seed);np.random.seed(seed)
        xtrain=raw_features(tr,fid,condition,seed);xval=raw_features(validation,fid,condition,seed)
        scaler=StandardScaler().fit(xtrain)
        xx=torch.tensor(scaler.transform(xtrain),dtype=torch.float32)
        xv=torch.tensor(scaler.transform(xval),dtype=torch.float32,device=DEVICE)
        yy=torch.tensor(yt/scale,dtype=torch.float32)
        yvv=torch.tensor(yv/scale,dtype=torch.float32,device=DEVICE)
        model=TinyReturnHead().to(DEVICE);optim=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
        dl=DataLoader(TensorDataset(xx,yy),batch_size=BATCH,shuffle=True)
        best=float('inf');state=None;stale=0
        for epoch in range(EPOCHS):
          model.train()
          for xb,yb in dl:
            xb=xb.to(DEVICE);yb=yb.to(DEVICE)
            loss=torch.nn.functional.huber_loss(model(xb),yb)
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
          model.eval()
          with torch.no_grad():v=float(torch.nn.functional.huber_loss(model(xv),yvv).item())
          if v<best-1e-4:
            best=v;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
          else:
            stale+=1
            if stale>=12:break
        model.load_state_dict(state);model.eval()
        sub=q[q.fold_id.eq(fid)].copy()
        sub['vix_pct']=sub.dt.map(E.a.vix_map)
        xx=raw_features(sub,fid,condition,seed)
        x=torch.tensor(scaler.transform(xx),dtype=torch.float32,device=DEVICE)
        with torch.no_grad():pred=model(x).cpu().numpy()*scale
        # Interpretability probe: finite-difference derivative on U feature
        x_shift=xx.copy();x_shift.iloc[:,1]=np.clip(x_shift.iloc[:,1]+.05,0,1)
        with torch.no_grad():perturbed=model(torch.tensor(scaler.transform(x_shift),dtype=torch.float32,device=DEVICE)).cpu().numpy()*scale
        sub['predicted_expected_return']=pred
        sub['delta_forecast_u_plus05']=perturbed-pred
        sub['condition']=condition;sub['seed']=seed;sub['model_fold_id']=fid
        sub[['dt','ticker','fold_id','predicted_expected_return','delta_forecast_u_plus05','condition','seed']].to_parquet(outfile,index=False)
        learned_preds.append(outfile)
        print('Learned alpha head',fid,seed,condition,'val Huber',round(best,5))
# %% CELL: STRICT COMPLETE-ONLY LEARNED-ALPHA VS FROZEN EXPLICIT ALLOCATION
result=[];pred_metrics=[]
for condition in ['REAL_U','MEAN_ONLY','NOISE']:
 for seed in SEEDS:
   wanted=[OUT/f'CHO_HEAD__{condition}__F{fid:02d}__S{seed}.parquet' for fid in range(26)]
   if not all(f.exists() for f in wanted):
     print('NOT FULL:',condition,seed,'missing',sum(not f.exists() for f in wanted));continue
   df=pd.concat([pd.read_parquet(f) for f in wanted],ignore_index=True)
   df['dt']=norm(df.dt)
   assert len(df)==STOCK_DATES_EXPECT and not df.duplicated(['dt','ticker']).any()
   look=df.set_index(['dt','ticker'])
   tag=f'CHO_LEARNED__{condition}__SEED{seed}'
   def alloc(ctx):
       names=ctx.tickers;index=pd.MultiIndex.from_product([[ctx.dt],names],names=['dt','ticker'])
       mu=look.reindex(index).predicted_expected_return.to_numpy(float)
       assert np.isfinite(mu).all()
       mu=mu-mu.mean()
       M=interval_gate(ctx.vix_pct);lam=10*(1+float(ctx.prm['vix_gamma'])*M)
       w=E.solver.solve(mu,ctx.C,lam,cap=.1)
       return pd.Series(w,index=names)
   ww,ret=E.run(tag,alloc,OUT)
   if ret is not None:
       result.append({'strategy':tag,**decision_summary(E,ww,ret)})
       pred_metrics.append({'condition':condition,'seed':seed,
          'mean_abs_u_input_response':float(df.delta_forecast_u_plus05.abs().mean()),
          'mean_signed_u_response':float(df.delta_forecast_u_plus05.mean())})
if result:save(pd.DataFrame(result),OUT,'01_CHO_LEARNED_ALPHA_H3_ECONOMIC_COMPARISON.csv')
if pred_metrics:save(pd.DataFrame(pred_metrics),OUT,'02_CHO_NETWORK_U_INTERVENTION.csv')
evidence_card('09_cho_learned',OUT,A,extra={'matched_network_dimensions':5,'all_OOS_exploratory':True,
 'learned_return_head':'shared 5-feature MLP + unchanged MVO, NOT neural operator',
 'train_labels':'H3 matured from calibration; early stop on select',
 'uncertainty_noise_is_per_date_shuffled':'yes'})
