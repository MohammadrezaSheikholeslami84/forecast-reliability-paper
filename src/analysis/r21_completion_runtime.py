# Appended after the frozen R13 definitions and input preflight.
import hashlib,time
START=time.perf_counter()
OUT=R13_OUT
def locked_source(name):
    found=[]
    for p in INPUT_ROOT.rglob(name):
        if hashlib.sha256(p.read_bytes()).hexdigest()==SOURCE_LOCKS[name]:found.append(p)
    must(len(found)>=1,'Exact saved R13 source missing: '+name)
    return sorted(found)[0]

saved_ret=pd.read_parquet(locked_source('R13_DECISION_MEASURE_DATED_RETURNS.parquet'))
saved_w=pd.read_parquet(locked_source('R13_DECISION_MEASURE_FULL_WEIGHTS.parquet'))
must(len(saved_ret)==112752 and len(saved_w)==2255040,'Saved source coverage differs')
saved_ret['dt']=norm_dt(saved_ret.dt);saved_w['dt']=norm_dt(saved_w.dt)
saved_ret['vix_policy']=0;saved_w['vix_policy']=0
must(saved_ret.groupby(['target','measure','cell','seed']).dt.nunique().eq(1566).all(),'Missing saved dates')
basegroups={k:g.set_index('ticker') for k,g in saved_w[saved_w.cell.eq('CONTROL')].groupby(['dt','seed','target','measure'])}
old_measures={'ALEATORIC':'sigma_A_return','EPISTEMIC':'sigma_E_return','TOTAL':'sigma_T_return','CALIBRATED_Q75':'U_ret_q75'}
ALL_MEASURES=list(MEASURES)+list(old_measures)
STAGES=['CONTROL','SELECTION_ONLY','ALLOCATION_ONLY','BOTH','POST_ALLOCATION']
new_returns=[];new_weights=[];previous={};diagnostics=[];error_rows=[];parity=[]

for number,dt0 in enumerate(sorted(REF['clock'].dt.unique())):
    dt=pd.Timestamp(dt0);m=clock.loc[dt];tickers=PREP['pmap'][dt]
    cov=covariance_pit(PREP['close'],dt,tickers,'LedoitWolf')[0]
    y=realized_h3(PREP['close'],PREP['op'],dt,tickers)
    gate=bool(_vix_gate(PREP['vix_map'][dt],BASE_VIX)>0)
    for seed in SEEDS:
      for target in TARGET_MODES:
        g=groups[target][(dt,seed)].reindex(tickers)
        must(g.mu_return.notna().all(),'Forecast alignment failure')
        mu=g.mu_return.to_numpy(float)
        vectors=decision_vectors(g)
        vectors.update({k:g[v].to_numpy(float) for k,v in old_measures.items()})
        for measure,u in vectors.items():
          must(np.isfinite(u).all(),'Nonfinite score')
          uz=(u-np.median(u))/max(float(np.quantile(u,.75)-np.quantile(u,.25)),1e-12)
          # Record all 20 candidates, not merely the selected holdings.
          abs_error=np.abs(g.future_ret_3d.to_numpy(float)-mu)
          ranks=pd.Series(u).rank(pct=True,method='average').to_numpy()
          realized_top=set(np.argsort(-g.future_ret_3d.to_numpy(float),kind='stable')[:SELECT_K])
          chosen=set(np.argsort(-mu,kind='stable')[:SELECT_K])
          for i,ticker in enumerate(tickers):
            error_rows.append(dict(dt=dt,seed=seed,target=target,measure=measure,ticker=ticker,regime=str(m.native_joint_regime),
              score=float(u[i]),decile=min(10,int(np.ceil(ranks[i]*10))),abs_error=float(abs_error[i]),
              decision_mismatch=int((i in chosen)!=(i in realized_top))))
          for vix_policy in [0,1]:
            gm=BASE_GAMMA*(HIGH_VIX_GAMMA_MULT if vix_policy and gate else 1.)
            penalty=BASE_RHO*max(float(np.median(np.abs(mu))),1e-4)*uz
            s0=np.argsort(-mu,kind='stable')[:SELECT_K];s1=np.argsort(-(mu-penalty),kind='stable')[:SELECT_K]
            c0=np.zeros(20);c0[s0]=CAP;c1=np.zeros(20);c1[s1]=CAP
            reused=measure in MEASURES and vix_policy==0
            if reused:
                b=basegroups[(dt,seed,target,measure)].reindex(tickers)
                must(np.max(np.abs(b.realized_h3.to_numpy(float)-y))<5e-10,'Saved price replay mismatch')
                control=b.weight.to_numpy(float);wmap={}
            else:
                alpha=np.column_stack([mu,mu,mu-penalty,mu-penalty])
                capmat=np.column_stack([c0,c1,c0,c1])
                w=solve_masked_mvo(alpha,cov,np.full(4,gm),capmat)
                wmap={c:w[:,j] for j,c in enumerate(STAGES[:4])};control=w[:,0]
            proposed=control*np.exp(np.clip(-BASE_RHO*uz,-12,12))
            proposed/=max(float(proposed.sum()),1e-20)
            wmap['POST_ALLOCATION']=project_cols(proposed,c0)
            for cell,w in wmap.items():
                must(np.max(w)<=CAP+1e-6 and np.min(w)>=-1e-8 and abs(w.sum()-1)<1e-6,'Weights infeasible')
                key=(target,measure,cell,vix_policy,seed,int(m.phase))
                turn,new=turnover_weights(w,tickers,previous.get(key));previous[key]=new
                gross=float(w@y);base=set(np.flatnonzero(control>1e-10));selected=set(np.flatnonzero(w>1e-10))
                new_returns.append(dict(dt=dt,seed=seed,fold_id=int(m.fold_id),phase=int(m.phase),regime=str(m.native_joint_regime),
                  target=target,measure=measure,cell=cell,vix_policy=vix_policy,gross_h3=gross,
                  net_h3_fixed6bp=gross-ROUNDTRIP_BP/1e4,net_h3_turnover=gross-ONEWAY_BP/1e4*turn,
                  turnover_l1=turn,active_share=.5*float(abs(w-control).sum()),hhi=float(w@w),
                  effective_holdings=1/max(float(w@w),1e-12),selection_overlap=len(selected&base),replacement_count=len(selected-base),
                  uncertainty_exposure=float(w@uz),cap_binding_count=int(sum(w>=CAP-1e-6))))
                for i,ticker in enumerate(tickers):
                    kind='RETAINED' if i in base and i in selected else ('REMOVED' if i in base else ('PROMOTED' if i in selected else 'UNSELECTED'))
                    new_weights.append(dict(dt=dt,seed=seed,fold_id=int(m.fold_id),phase=int(m.phase),regime=str(m.native_joint_regime),
                      target=target,measure=measure,cell=cell,vix_policy=vix_policy,ticker=ticker,weight=float(w[i]),
                      baseline_weight=float(control[i]),delta_weight=float(w[i]-control[i]),reliability_z=float(uz[i]),
                      classification=kind,realized_h3=float(y[i])))
    if (number+1)%100==0:print('R21 missing-scope replay',number+1,'/1566',flush=True)

ret=pd.concat([saved_ret,pd.DataFrame(new_returns)],ignore_index=True)
wgt=pd.concat([saved_w,pd.DataFrame(new_weights)],ignore_index=True)
ID=['target','measure','cell','vix_policy']
must(not ret.duplicated(ID+['seed','dt']).any(),'Duplicate configurations')
must(ret.groupby(ID+['seed']).dt.nunique().eq(1566).all(),'Incomplete dates')
must(ret.groupby(ID).ngroups==140,'Expected 2 targets x 7 definitions x 5 cells x 2 VIX modes')
must(wgt.groupby(ID+['dt','seed']).weight.sum().sub(1).abs().max()<1e-6,'Budget audit')
ret.to_parquet(OUT/'R21_ALL_DATED_RETURNS.parquet',index=False)
wgt.to_parquet(OUT/'R21_ALL_STOCK_WEIGHTS.parquet',index=False)

REGIMES=['LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']
def scopes(z):
    yield 'ALL',z
    for r in REGIMES:yield r,z[z.regime.eq(r)]
    for year in range(2019,2026):yield 'YEAR_'+str(year),z[z.dt.dt.year.eq(year)]
    yield 'COVID_20200220_20200324',z[z.dt.between('2020-02-20','2020-03-24')]
def metrics(z,cost):
    q=z.groupby(['dt','phase'],as_index=False)[cost].mean().sort_values('dt')
    x=q[cost].to_numpy(float);tail=max(1,int(np.ceil(.05*len(x))))
    sharpe=[];sortino=[];dd=[]
    for phase,part in q.groupby('phase'):
        a=part[cost].to_numpy(float);sharpe.append(np.sqrt(84)*a.mean()/max(a.std(ddof=1),1e-15))
        downside=np.sqrt(np.mean(np.minimum(a,0.)**2))
        sortino.append(np.sqrt(84)*a.mean()/downside if downside>0 else np.nan)
        wealth=np.r_[1.,np.cumprod(1+a)];dd.append(float(np.min(wealth/np.maximum.accumulate(wealth)-1)))
    return dict(n_dates=len(x),mean_h3=float(x.mean()),ce_gamma2=float(x.mean()-x.var()),
      es5=float(np.sort(x)[:tail].mean()),var5=float(np.quantile(x,.05)),volatility=float(x.std(ddof=1)),
      sharpe=float(np.mean(sharpe)),sortino=float(np.nanmean(sortino)),
      worst_phase_drawdown=float(min(dd)),
      active_share=float(z.active_share.mean()),turnover_l1=float(z.turnover_l1.mean()),
      hhi=float(z.hhi.mean()),effective_holdings=float(z.effective_holdings.mean()),
      replacement_count=float(z.replacement_count.mean()),cap_binding_count=float(z.cap_binding_count.mean()),
      uncertainty_exposure=float(z.uncertainty_exposure.mean()))

summ=[]
for key,z in ret.groupby(ID):
    for scope,q in scopes(z):
      for cost in ['net_h3_fixed6bp','net_h3_turnover']:
        m=metrics(q,cost)
        if scope in REGIMES:m['worst_phase_drawdown']=np.nan
        summ.append(dict(zip(ID,key),scope=scope,cost_protocol=cost,**m))
summary=pd.DataFrame(summ);summary.to_csv(OUT/'R21_MASTER_ALL_CONFIGURATIONS.csv',index=False)
controls=summary[summary.cell.eq('CONTROL')].drop(columns='cell')
keys=['target','measure','vix_policy','scope','cost_protocol']
matched=summary.merge(controls,on=keys,suffixes=('','_control'),validate='many_to_one')
for name in ['mean_h3','ce_gamma2','es5','sharpe','sortino','volatility','worst_phase_drawdown']:
    matched['delta_'+name]=matched[name]-matched[name+'_control']
matched.to_csv(OUT/'R21_MATCHED_BASELINE_COMPARISONS.csv',index=False)

wgt['pnl_contribution']=wgt.delta_weight*wgt.realized_h3
wgt['abs_delta_weight']=abs(wgt.delta_weight)
wgt['quintile']=(wgt.groupby(ID+['dt','seed']).reliability_z.rank(pct=True)*5).apply(np.ceil).clip(1,5).astype(int)
for kind,by in [('STOCK_ATTRIBUTION',['ticker']),('REMOVED_PROMOTED_RETAINED',['classification']),('UNCERTAINTY_WEIGHT_RESPONSE',['quintile'])]:
    out=wgt.groupby(ID+['regime']+by,as_index=False).agg(observations=('weight','size'),
      mean_delta_weight=('delta_weight','mean'),mean_abs_delta_weight=('abs_delta_weight','mean'),
      mean_realized_h3=('realized_h3','mean'),mean_pnl_contribution=('pnl_contribution','mean'),
      removed_frequency=('classification',lambda x:float(x.eq('REMOVED').mean())))
    out.to_csv(OUT/('R21_'+kind+'.csv'),index=False)

err=pd.DataFrame(error_rows)
err.to_parquet(OUT/'R21_ERROR_SCORE_LEDGER.parquet',index=False)
dec=err.groupby(['target','measure','regime','decile'],as_index=False).agg(n=('abs_error','size'),mae=('abs_error','mean'),decision_mismatch=('decision_mismatch','mean'))
dec.to_csv(OUT/'R21_ERROR_AND_STABILITY_BY_REGIME_DECILE.csv',index=False)
valid=[]
for key,z in err.groupby(['target','measure']):
    for scope,q in scopes(z):
        valid.append(dict(target=key[0],measure=key[1],scope=scope,n=len(q),
          spearman_abs_error=float(spearmanr(q.score,q.abs_error).statistic),
          spearman_decision_mismatch=float(spearmanr(q.score,q.decision_mismatch).statistic)))
pd.DataFrame(valid).to_csv(OUT/'R21_ERROR_STABILITY_VALIDITY.csv',index=False)

# Bootstrap complete calendar first, then select state dates inside each draw.
# This preserves temporal gaps rather than compressing state observations.
B=2000;L=20;inference=[]
def es(x):return np.sort(x)[:max(1,int(np.ceil(.05*len(x))))].mean()
for key,z in ret.groupby(['target','measure','vix_policy']):
  wide=z.groupby(['dt','cell']).net_h3_turnover.mean().unstack().sort_index()
  state=z.drop_duplicates('dt').set_index('dt').regime.reindex(wide.index)
  rng=np.random.default_rng(20261111+sum(map(ord,str(key))))
  for cell in STAGES[1:]:
    a=wide[cell].to_numpy();b=wide.CONTROL.to_numpy();n=len(a)
    for scope in ['ALL']+REGIMES:
      mask=np.ones(n,bool) if scope=='ALL' else state.eq(scope).to_numpy()
      def effect(ix):
        aa=a[ix];bb=b[ix]
        return [(aa-bb).mean(),aa.mean()-aa.var()-bb.mean()+bb.var(),es(aa)-es(bb)]
      point=np.array(effect(np.flatnonzero(mask)));draw=[]
      for _ in range(B):
        starts=rng.integers(0,n,int(np.ceil(n/L)));ix=((starts[:,None]+np.arange(L))%n).ravel()[:n];ix=ix[mask[ix]]
        if len(ix)>=10:draw.append(effect(ix))
      d=np.asarray(draw)
      for j,name in enumerate(['MEAN_H3','CE','ES5']):
        inference.append(dict(zip(['target','measure','vix_policy'],key),cell=cell,scope=scope,metric=name,
          estimate=float(point[j]),ci_low=float(np.quantile(d[:,j],.025)),ci_high=float(np.quantile(d[:,j],.975)),
          p=float((1+sum(abs(d[:,j]-point[j])>=abs(point[j])))/(len(d)+1)),replicates=len(d),block_length=L))
inf=pd.DataFrame(inference);inf['p_holm']=np.nan
for _,ix in inf.groupby('metric').groups.items():
    p=inf.loc[ix,'p'].to_numpy();order=np.argsort(p);adjusted=np.empty(len(p));run=0
    for k,i in enumerate(order):run=max(run,(len(p)-k)*p[i]);adjusted[i]=min(1,run)
    inf.loc[ix,'p_holm']=adjusted
inf.to_csv(OUT/'R21_FULL_CALENDAR_PAIRED_INFERENCE.csv',index=False)

plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.size':9})
for target in TARGET_MODES:
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,regime in zip(axes.flat,REGIMES):
      for measure in ALL_MEASURES:
        q=dec[dec.target.eq(target)&dec.regime.eq(regime)&dec.measure.eq(measure)].sort_values('decile')
        ax.plot(q.decile,q.mae*100,marker='.',label=measure)
      ax.set(title=regime,xlabel='Within-date score decile (higher = less reliable)',ylabel='Mean absolute H3 error (%)')
    axes[0,0].legend(fontsize=6,ncol=2)
    fig.savefig(OUT/f'R21_{target}_ERROR_BY_REGIME.png',dpi=250);plt.close(fig)
    q=matched[matched.target.eq(target)&matched.scope.isin(REGIMES)&matched.cost_protocol.eq('net_h3_turnover')&matched.vix_policy.eq(1)&~matched.cell.eq('CONTROL')]
    grid=q.pivot(index=['measure','cell'],columns='scope',values='delta_ce_gamma2').reindex(columns=REGIMES)*1e4
    fig,ax=plt.subplots(figsize=(10,12),constrained_layout=True);bound=float(np.nanmax(abs(grid.to_numpy())))
    im=ax.imshow(grid,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto')
    ax.set_yticks(range(len(grid)),[' / '.join(k) for k in grid.index],fontsize=7);ax.set_xticks(range(4),REGIMES,rotation=25,ha='right',fontsize=7)
    fig.colorbar(im,ax=ax,label='Matched CE difference (H3 bp)');fig.savefig(OUT/f'R21_{target}_ECONOMIC_ATLAS.png',dpi=250);plt.close(fig)

must(len(summary)==140*13*2,'Expected all configurations x 13 scopes x two costs')
write_json(OUT/'R21_COMPLETENESS.json',dict(expected_policies=140,observed_policies=ret.groupby(ID).ngroups,
 expected_return_rows=140*3*1566,observed_return_rows=len(ret),summary_rows=len(summary),reused_return_rows=len(saved_ret),
 new_return_rows=len(new_returns),publication_gate='CLOSED_PENDING_INDEPENDENT_VALIDATION',elapsed_seconds=time.perf_counter()-START,
 confirmatory=False,independent_holdout=False))
(OUT/'ECONOMIC_REPORT.md').write_text('All seven operational scores, two targets, four decision stages plus their control, two VIX modes and four observed states are reported. Full-calendar paired bootstrap preserves date gaps; Holm family covers all score/target/stage/state/mode contrasts per metric. Standard zero-target Sortino is used. Regime-filtered drawdown is undefined. Post-allocation uses the fixed K=15 candidate pool and must not be pooled with the original K=20 protocol. Error ordering, decision stability, weight changes and economic value answer distinct questions. Rankings are exploratory, not causal or independent holdout findings.',encoding='utf-8')
print('R21 COMPLETE; independent validation still required',flush=True)
