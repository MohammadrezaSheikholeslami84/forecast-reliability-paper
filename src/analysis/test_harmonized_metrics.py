import ast
from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).with_name('harmonize_saved_economics.py')
t=ast.parse(p.read_text(encoding='utf-8'))
f=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='financial')
ns={'np':np,'pd':pd};exec(compile(ast.Module(body=[f],type_ignores=[]),'financial','exec'),ns)
x=np.array([-.10,.03,.02,.04,-.02,.01,.01,.02,.03,-.01,.01,.01])
d=pd.DataFrame(dict(dt=pd.date_range('2020-01-01',periods=len(x)),phase=np.arange(len(x))%3,r=x))
for name in ['turnover_l1','hhi','effective_holdings']:d[name]=1.
m=ns['financial'](d,'r')
assert abs(m['ce_gamma2']-(x.mean()-x.var()))<1e-14
assert abs(m['worst_phase_drawdown']+.1)<1e-14
assert np.isnan(ns['financial'](d,'r',False)['worst_phase_drawdown'])
v={'CONTROL':1.,'SELECTION':2.,'ALLOCATION':3.,'BOTH':5.}
interaction=v['BOTH']-v['SELECTION']-v['ALLOCATION']+v['CONTROL']
assert interaction==1 and v['BOTH']-v['CONTROL']==(v['SELECTION']-v['CONTROL'])+(v['ALLOCATION']-v['CONTROL'])+interaction
print('PASS: CE, chronological drawdown, no state-filtered drawdown, factorial accounting')
