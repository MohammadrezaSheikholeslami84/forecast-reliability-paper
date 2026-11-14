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

def batched_bootstrap(a,b,mask,rng,reps=2000,block=20,batch=64):
    n=len(a);out=[];nb=int(np.ceil(n/block))
    for start in range(0,reps,batch):
        count=min(batch,reps-start)
        st=rng.integers(0,n,(count,nb))
        ix=((st[:,:,None]+np.arange(block))%n).reshape(count,-1)[:,:n]
        keep=mask[ix];sizes=keep.sum(axis=1);valid=sizes>=10
        aa=np.where(keep,a[ix],np.nan);bb=np.where(keep,b[ix],np.nan)
        ma=np.nanmean(aa,axis=1);mb=np.nanmean(bb,axis=1)
        mean=np.nanmean(aa-bb,axis=1)
        ce=ma-np.nanvar(aa,axis=1)-mb+np.nanvar(bb,axis=1)
        k=np.maximum(1,np.ceil(.05*sizes).astype(int))
        def es(x):
            sorted_x=np.sort(np.where(np.isfinite(x),x,np.inf),axis=1)
            # Only the largest needed tail prefix is used; padded inf never enters it.
            cum=np.cumsum(sorted_x[:,:int(k.max())],axis=1)
            return cum[np.arange(count),k-1]/k
        tail=es(aa)-es(bb)
        out.append(np.column_stack([mean,ce,tail])[valid])
    return np.concatenate(out,axis=0)
