import time,json
from pathlib import Path
import numpy as np
from r21_acceleration import exact_project,batched_bootstrap
def old_project(v,caps):
 a=np.asarray(v,float);c=np.broadcast_to(caps,a.shape);lo=np.min(a-c,axis=0)-1;hi=np.max(a,axis=0)+1
 for _ in range(65):
  mid=(lo+hi)/2;big=np.clip(a-mid,0,c).sum(axis=0)>1;lo=np.where(big,mid,lo);hi=np.where(big,hi,mid)
 return np.clip(a-(hi+lo)/2,0,c)
rng=np.random.default_rng(84210);maximum=0
for scale in [.001,1,20]:
 for width in [1,4,128]:
  a=rng.normal(size=(20,width))*scale;c=np.full_like(a,.1);c[:5]=0
  a[:,0]=0 # tied breakpoints, zero-cap coordinates
  diff=np.max(abs(old_project(a,c)-exact_project(a,c)));maximum=max(maximum,float(diff));assert diff<1e-10
a=rng.normal(size=(20,4));c=np.full_like(a,.1)
times={}
for name,fn in [('bisection',old_project),('exact',exact_project)]:
 start=time.perf_counter()
 for _ in range(600):fn(a,c)
 times[name]=time.perf_counter()-start

x=rng.normal(.001,.02,1566);y=x+rng.normal(0,.001,1566);mask=rng.random(1566)<.2
def scalar(seed,reps):
 rng=np.random.default_rng(seed);out=[]
 for _ in range(reps):
  st=rng.integers(0,len(x),int(np.ceil(len(x)/20)));ix=((st[:,None]+np.arange(20))%len(x)).ravel()[:len(x)];ix=ix[mask[ix]]
  a=x[ix];b=y[ix];k=max(1,int(np.ceil(.05*len(ix))))
  out.append([(a-b).mean(),a.mean()-a.var()-b.mean()+b.var(),np.sort(a)[:k].mean()-np.sort(b)[:k].mean()])
 return np.asarray(out)
start=time.perf_counter();expected=scalar(91,512);told=time.perf_counter()-start
start=time.perf_counter();actual=batched_bootstrap(x,y,mask,np.random.default_rng(91),512);tnew=time.perf_counter()-start
bootdiff=float(np.max(abs(expected-actual)));assert bootdiff<1e-12
result={'projection_max_abs_error':maximum,'projection_seconds':times,'projection_speedup':times['bisection']/times['exact'],
 'bootstrap_max_abs_error':bootdiff,'bootstrap_seconds':{'scalar':told,'batch':tnew},'bootstrap_speedup':told/tnew,
 'scope':'local synthetic arithmetic benchmark; not forecast/portfolio science acceptance'}
p=Path(__file__).parent/'kaggle_kernels/r21_reliability_completion_accelerated';p.mkdir(exist_ok=True)
(p/'ACCELERATION_TESTS.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
