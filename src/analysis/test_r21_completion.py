"""Small independent checks of economic definitions, not a science PASS."""
import ast
from pathlib import Path
import numpy as np,pandas as pd

path=Path(__file__).with_name('r21_completion_runtime.py')
tree=ast.parse(path.read_text(encoding='utf-8'))
fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='metrics')
ns={'np':np,'pd':pd}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'metrics','exec'),ns)
dates=pd.date_range('2020-01-01',periods=12)
x=np.array([-.1,.03,.02,.04,-.02,.01,.01,.02,.03,-.01,.01,.01])
d=pd.DataFrame({'dt':dates,'phase':np.arange(12)%3,'r':x})
for c in ['active_share','turnover_l1','hhi','effective_holdings','replacement_count','cap_binding_count','uncertainty_exposure']:d[c]=0.
m=ns['metrics'](d,'r')
assert abs(m['mean_h3']-x.mean())<1e-14
assert abs(m['ce_gamma2']-(x.mean()-x.var()))<1e-14
assert abs(m['worst_phase_drawdown']+.1)<1e-14, 'Initial loss must contribute to drawdown'
expected=np.mean([np.sqrt(84)*x[p::3].mean()/np.sqrt(np.mean(np.minimum(x[p::3],0)**2)) for p in range(3) if np.any(x[p::3]<0)])
assert abs(m['sortino']-expected)<1e-14
print('PASS: mean, CE, initial-capital drawdown, standard zero-target phase Sortino')
