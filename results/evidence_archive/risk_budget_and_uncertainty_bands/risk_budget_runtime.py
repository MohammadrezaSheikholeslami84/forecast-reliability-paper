"""CPU-only risk-budget mechanism diagnostic. No fitting and no outcome-based matching."""
from pathlib import Path
import json,time,os,hashlib
import numpy as np,pandas as pd,cvxpy as cp
POLICIES=[('EPISTEMIC','POST_ALLOCATION'),('TOTAL','BOTH')]
SCOPES=['ALL','LOW_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']

def put(path,x):
 p=Path(path);t=Path(str(p)+'.tmp');t.write_text(json.dumps(x,indent=2,default=str));t.replace(p)

def run_portfolios(input_file,output,max_dates=1566):
 out=Path(output);out.mkdir(parents=True,exist_ok=True);ck=out/'date_checkpoints';ck.mkdir(exist_ok=True)
 data=np.load(input_file,allow_pickle=False);n=len(data['dates']);assert n==1566
 w=cp.Variable(20);a=cp.Parameter((20,20));m=cp.Parameter(20);cap=cp.Parameter(20,nonneg=True)
 problem=cp.Problem(cp.Maximize(m@w),[cp.sum(w)==1,w>=0,w<=cap,cp.norm(a@w,2)<=1])
 assert problem.is_dcp(dpp=True)
 start=time.time()
 for i in range(min(n,max_dates)):
  f=ck/f'date_{i:04d}.npz'
  if f.exists():continue
  cov=data['cov'][i];ev,v=np.linalg.eigh(cov);assert ev.min()>0
  root=np.sqrt(ev)[:,None]*v.T
  weights=np.full((2,3,20),np.nan);risk=np.full((2,3),np.nan);target=np.zeros((2,3));status=np.full((2,3),'NOT_EVALUATED',dtype='U40')
  for j in range(3):
   mu=data['mu'][i,j];caps=np.zeros(20);caps[np.argsort(-mu,kind='stable')[:15]]=.1
   cap.value=caps;m.value=mu/max(float(np.max(abs(mu))),1e-6)
   for k in range(2):
    actual=data['actual_weights'][i,k,j];budget=float(actual@cov@actual);assert budget>0;target[k,j]=budget;a.value=root/np.sqrt(budget)
    try:
     problem.solve(solver='CLARABEL',tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9,max_iter=200,warm_start=False)
    except cp.SolverError:status[k,j]='NUMERICAL_FAILURE';continue
    if problem.status=='infeasible':status[k,j]='INFEASIBLE_RISK_BUDGET';continue
    if problem.status!='optimal':status[k,j]='NUMERICAL_FAILURE';continue
    z=np.asarray(w.value).ravel();variance=float(z@cov@z);risk[k,j]=variance
    if z.min() < -1e-8 or np.max(z-caps)>1e-8 or abs(z.sum()-1)>1e-8 or variance>budget*(1+1e-6)+1e-12:
     status[k,j]='NUMERICAL_FAILURE';continue
    weights[k,j]=z
    status[k,j]='MATCHED' if abs(variance/budget-1)<=.01 else 'RISK_CEILING_NOT_BINDING'
  t=Path(str(f)+'.tmp')
  with t.open('wb') as h:np.savez_compressed(h,weights=weights,ex_ante_variance=risk,target_variance=target,status=status,dt=data['dates'][i])
  t.replace(f)
  if i<2 or (i+1)%100==0:
   put(out/'PROGRESS.json',dict(status='RUNNING',completed_dates=len(list(ck.glob('date_*.npz'))),total_dates=n,elapsed_seconds=time.time()-start,pid=os.getpid()))
   print(f'{i+1}/{n} dates; {time.time()-start:.1f}s',flush=True)
 completed=len(list(ck.glob('date_*.npz')))
 put(out/'PORTFOLIO_STATUS.json',dict(status='COMPLETE_PENDING_VALIDATION' if completed==n else 'PILOT_ONLY',completed_dates=completed,total_dates=n,elapsed_seconds=time.time()-start))

def rw(theta,draws):
 se=draws.std(axis=0,ddof=1);active=se>1e-10
 if np.any((~active)&(abs(theta)>1e-8)):raise ValueError('Nonzero degenerate endpoint')
 observed=np.divide(abs(theta),se,out=np.zeros_like(theta),where=active)
 star=np.divide(abs(draws-theta),se,out=np.zeros_like(draws),where=active)
 order=np.argsort(-observed,kind='stable');p=np.ones(len(theta));previous=0.
 for j,k in enumerate(order):
  if active[k]:previous=max(previous,(1+np.count_nonzero(star[:,order[j:]].max(axis=1)>=observed[k]))/(len(draws)+1));p[k]=previous
 return se,p

def analyze(input_file,output,draws=9999):
 out=Path(output);d=np.load(input_file,allow_pickle=False);n=len(d['dates']);ck=out/'date_checkpoints';assert len(list(ck.glob('date_*.npz')))==n
 control=np.full((n,2,3),np.nan);status=[];matched=np.zeros((n,2),bool);actual=(d['actual_weights']*d['realized'][:,None,None,:]).sum(axis=3).mean(axis=2)-.0006
 for i in range(n):
  z=np.load(ck/f'date_{i:04d}.npz',allow_pickle=False)
  for k,(measure,stage) in enumerate(POLICIES):
   for j in range(3):
    st=str(z['status'][k,j]);risk=float(z['ex_ante_variance'][k,j]);budget=float(z['target_variance'][k,j])
    if st=='MATCHED':
     w=z['weights'][k,j];assert np.isfinite(w).all() and abs(w.sum()-1)<1e-8
     assert abs(risk/budget-1)<=.01
     control[i,k,j]=float(w@d['realized'][i])-.0006
    status.append(dict(dt=str(d['dates'][i]),measure=measure,stage=stage,seed=84210+j,status=st,target_variance=budget,control_variance=risk))
   matched[i,k]=np.isfinite(control[i,k]).all()
 pd.DataFrame(status).to_csv(out/'ALL_9396_CONTROL_STATUSES.csv',index=False)
 ctrl=np.where(matched, np.nan_to_num(control).mean(axis=2),0)
 pd.DataFrame({'dt':d['dates'], 'regime':d['states'],'epistemic_matched':matched[:,0],'total_matched':matched[:,1]}).to_csv(out/'DATE_COVERAGE.csv',index=False)
 np.savez_compressed(out/'PAIRED_DATED_PATHS.npz',actual=actual,control=ctrl,matched=matched,dates=d['dates'],states=d['states'],phase=d['phase'])
 rows=[];theta=[];masks=[];endpoints=[]
 for k,(measure,stage) in enumerate(POLICIES):
  for scope in SCOPES:
   mask=matched[:,k] & (np.ones(n,bool) if scope=='ALL' else d['states']==scope)
   count=int(mask.sum());total=n if scope=='ALL' else int(sum(d['states']==scope))
   for metric in ['ce_gamma2','es5']:
    def calc(x):return float(x.mean()-x.var()) if metric=='ce_gamma2' else float(np.sort(x)[:int(np.ceil(.05*len(x)))].mean())
    value=(calc(actual[mask,k])-calc(ctrl[mask,k]))*1e4 if count else np.nan
    rows.append(dict(measure=measure,stage=stage,scope=scope,metric=metric,n_matched_dates=count,n_original_scope_dates=total,coverage=count/total,delta_bp=value,inference_status='PENDING' if count>=50 else 'NOT_ESTIMABLE_INSUFFICIENT_MATCHES'))
    endpoints.append((k,metric));masks.append(mask);theta.append(value)
 pd.DataFrame(rows).to_csv(out/'ALL_12_ENDPOINTS.csv',index=False)
 # Preserve the complete family; do not silently reduce it if a scope is too small.
 if any(r['inference_status']!='PENDING' for r in rows):
  for r in rows:
   if r['inference_status']=='PENDING':r['inference_status']='NOT_TESTED_FAMILY_GATE_CLOSED'
  pd.DataFrame(rows).to_csv(out/'ALL_12_ENDPOINTS.csv',index=False)
  put(out/'EXPERIMENT_STATUS.json',{'status':'INFERENCE_GATE_CLOSED_COVERAGE','rows':rows});return
 theta=np.array(theta);allrows=[]
 for length in [10,20,40]:
  rng=np.random.default_rng(20261120);boot=np.empty((draws,12));offsets=np.arange(length)
  for b in range(draws):
   ix=((rng.integers(0,n,size=int(np.ceil(n/length)))[:,None]+offsets)%n).ravel()[:n]
   for e,((k,metric),mask) in enumerate(zip(endpoints,masks)):
    use=ix[mask[ix]]
    if not len(use):raise ValueError('Empty matched bootstrap scope; no draw may be discarded')
    x=actual[use,k];y=ctrl[use,k]
    if metric=='ce_gamma2':v=(x.mean()-x.var())-(y.mean()-y.var())
    else:
     tail=int(np.ceil(.05*len(use)));v=np.partition(x,tail-1)[:tail].mean()-np.partition(y,tail-1)[:tail].mean()
    boot[b,e]=v*1e4
  assert np.isfinite(boot).all();se,p=rw(theta,boot);q=np.quantile(boot,[.025,.975],axis=0)
  for e,r in enumerate(rows):allrows.append(dict(r,block_dates=length,pointwise_basic95_low_bp=2*theta[e]-q[1,e],pointwise_basic95_high_bp=2*theta[e]-q[0,e],p_RW12=float(p[e]),inference_status='EXPLORATORY_PAIRED_CIRCULAR_RW12'))
  np.savez_compressed(out/f'BOOTSTRAP_{length}.npz',draws=boot,theta=theta)
 pd.DataFrame(allrows).to_csv(out/'ALL_36_INFERENCE_AND_SENSITIVITY_ROWS.csv',index=False)
 put(out/'EXPERIMENT_STATUS.json',{'status':'COMPLETE_PENDING_INDEPENDENT_VALIDATION','new_draws':draws,'endpoint_family':12,'rows':36,'positive_results_not_selected_for_reporting':True})

if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--input',required=True);a.add_argument('--output',required=True);a.add_argument('--max-dates',type=int,default=1566);a.add_argument('--analyze',action='store_true');args=a.parse_args()
 lock=Path(args.output)/'RUN.lock';lock.parent.mkdir(parents=True,exist_ok=True)
 fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  if args.analyze:analyze(args.input,args.output)
  else:run_portfolios(args.input,args.output,args.max_dates)
 finally:lock.unlink(missing_ok=True)
