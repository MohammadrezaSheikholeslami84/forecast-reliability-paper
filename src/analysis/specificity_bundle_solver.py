"""Preserve the accepted four-policy optimizer stopping rule per permutation.

No objective, bounds, iteration limit, projection, or tolerance is changed.
Dropping converged bundles is solely an execution optimization.
"""
def solve_policy_bundles(alpha,cov,gamma,caps,limit=700,tol=2e-7):
    a=np.asarray(alpha,float);cs=np.asarray(caps,float)
    must(a.ndim==3 and a.shape==cs.shape and a.shape[2]==4,'Four policy columns required per permutation')
    n,p,_=a.shape;a=a.reshape(n,p*4);cs=cs.reshape(n,p*4)
    cv=(cov+cov.T)/2.;ev=np.linalg.eigvalsh(cv)
    if ev.min()<1e-9:cv=cv+np.eye(len(cv))*(1e-9-ev.min())
    step=1./max(2*float(gamma)*float(np.linalg.eigvalsh(cv).max()),1e-9)
    w=project_cols(np.zeros_like(a),cs);z=w.copy();t=1.
    active=np.ones(p,bool);stops=np.full(p,limit,int)
    for ix in range(limit):
        columns=np.flatnonzero(np.repeat(active,4))
        if not len(columns):break
        old=w[:,columns]
        new=project_cols(z[:,columns]+step*(a[:,columns]-2*(cv@z[:,columns])*gamma),cs[:,columns])
        tt=(1+np.sqrt(1+4*t*t))/2.
        z[:,columns]=new+((t-1)/tt)*(new-old);w[:,columns]=new;t=tt
        if (ix+1)%30==0:
            ww=w[:,columns]
            resid=np.linalg.norm(project_cols(ww+step*(a[:,columns]-2*(cv@ww)*gamma),cs[:,columns])-ww,axis=0)
            bundle_ids=np.flatnonzero(active)
            done=bundle_ids[np.max(resid.reshape(-1,4),axis=1)<tol]
            active[done]=False;stops[done]=ix+1
    resid=np.linalg.norm(project_cols(w+step*(a-2*(cv@w)*gamma),cs)-w,axis=0)
    for j in np.where(resid>max(tol*3,1e-6))[0]:
        mask=cs[:,j]>0;aa=a[mask,j];cc=cv[np.ix_(mask,mask)];gg=float(gamma)
        res=minimize(lambda x:-aa@x+gg*x@cc@x,w[mask,j],jac=lambda x:-aa+2*gg*cc@x,
          method='SLSQP',bounds=[(0,float(q)) for q in cs[mask,j]],
          constraints=[{'type':'eq','fun':lambda x:x.sum()-1.,'jac':lambda x:np.ones(len(x))}],
          options={'ftol':1e-10,'maxiter':250})
        must(res.success and abs(res.x.sum()-1)<3e-5,f'SLSQP failure: {res.message}')
        w[:,j]=0;w[mask,j]=res.x
    must(np.all(w>=-1e-6) and np.all(w<=cs+1e-5) and np.max(abs(w.sum(axis=0)-1))<4e-5,'Optimizer feasibility failure')
    return w.reshape(n,p,4),stops
