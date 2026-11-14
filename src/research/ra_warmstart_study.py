"""Isolated engineering diagnostic; leaves the registered warm=True unchanged."""
import time,hashlib,json
import numpy as np
import pandas as pd
from pathlib import Path
from ra_core import PortfolioSolver,interval_gate,penalty

def warmstart_study(E,out):
    fixtures=[]
    for fid in (0,12,25):
        cal=E.a.calendar[E.a.calendar.fold_id.eq(fid)]
        for regime,subset in [('NORMAL',cal[cal.vix_pct.le(.8)]),('STRESS',cal[cal.vix_pct.gt(.8)])]:
            if subset.empty:continue
            dt=pd.Timestamp(subset.dt.iloc[0]);c=E.context(dt);u=c.candidate.deep_u_pct.to_numpy(float)
            M=interval_gate(c.vix_pct,.8);d=penalty(u,.75);p=c.prm
            alpha=c.canonical()-float(p['lcb_kappa'])*c.scale*M*d
            lam=10*(1+float(p['vix_gamma'])*M);robust=float(p['robust_kappa'])
            key=f'F{fid:02}_{regime}_{dt.date()}'
            fixtures.append((key,alpha.copy(),c.C.copy(),lam,d.copy(),robust,c.scale,M))
    rows=[];solutions={}
    for warm in (True,False):
        solver=PortfolioSolver()
        for repeat in (0,1):
            for key,alpha,C,lam,d,robust,scale,M in fixtures:
                old=len(solver.cache);start=time.perf_counter();w=solver.solve(alpha,C,lam,cap=.1,tail=d,robust=robust,scale=scale,M=M,warm=warm)
                elapsed=time.perf_counter()-start;prob=solver.cache[len(alpha)][-1]
                r=np.maximum(0,robust*scale*M*d);objective=float(alpha@w-lam*w@C@w-np.linalg.norm(r*w))
                solutions[(warm,repeat,key)]=w.copy()
                rows.append({'fixture':key,'warm_start':warm,'repeat':repeat,'wall_seconds':elapsed,
                    'problem_constructions':len(solver.cache)-old,'dpp':prob.is_dpp(),'solver':prob.solver_stats.solver_name,'status':prob.status,
                    'backend_seconds':prob.solver_stats.solve_time,'iterations':prob.solver_stats.num_iters,'objective':objective,
                    'budget_violation':abs(float(w.sum())-1),'cap_violation':max(0.,float(w.max()-.1)),
                    'alpha_sha256':hashlib.sha256(alpha.tobytes()).hexdigest(),'covariance_sha256':hashlib.sha256(C.tobytes()).hexdigest()})
    differences=[float(np.max(np.abs(solutions[(True,rep,key)]-solutions[(False,rep,key)])))for rep in (0,1) for key,*_ in fixtures]
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'NB11_WARMSTART_STUDY.csv',index=False)
    summary={'scope':'Actual Kaggle CPU native DPP/CLARABEL warm-start diagnostic, separate from registered results',
        'fixtures':len(fixtures),'solver_calls':len(rows),'max_warm_true_false_weight_difference':max(differences),
        'alternative_warm_false_parity_at_1e_6':max(differences)<=1e-6,'registered_default_unchanged':True,
        'warm_true_wall_seconds':sum(r['wall_seconds']for r in rows if r['warm_start']),
        'warm_false_wall_seconds':sum(r['wall_seconds']for r in rows if not r['warm_start']),
        'all_dpp':all(r['dpp']for r in rows),'all_statuses_acceptable':all(r['status']in('optimal','optimal_inaccurate')for r in rows)}
    (out/'NB11_WARMSTART_STUDY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary
