"""Replot exact primary CE cells without raw data, fitting, optimization, or inference."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'results/COMPACT_112_CELLS_ALL_NINE_METRICS.csv')
measures=['ALEATORIC','EPISTEMIC','TOTAL','CALIBRATED_Q75','BOUNDARY_INSTABILITY','MEMBERSHIP_RISK','DOWNSIDE_OVERPRED_Q75']
stages=['SELECTION_ONLY','ALLOCATION_ONLY','POST_ALLOCATION','BOTH']
scopes=['LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']
labels=['Aleatoric','Epistemic','Total','Calibrated Q75','Boundary instability','Membership risk','Downside Q75']
titles=['Selection','Allocation','Reweighting','Selection + allocation']
assert len(df)==112 and not df.duplicated(['measure','cell','scope']).any()
vmax=float(df.Delta_CE_bp.abs().max())
fig,axes=plt.subplots(1,4,figsize=(12,4.3),sharey=True,constrained_layout=True)
for ax,stage,title in zip(axes,stages,titles):
    a=df[df.cell.eq(stage)].pivot(index='measure',columns='scope',values='Delta_CE_bp').reindex(index=measures,columns=scopes).to_numpy()
    assert np.isfinite(a).all()
    im=ax.imshow(a,cmap='RdBu_r',vmin=-vmax,vmax=vmax,aspect='auto')
    for i in range(7):
        for j in range(4):ax.text(j,i,f'{a[i,j]:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(a[i,j])>.55*vmax else 'black')
    ax.set(xticks=range(4),xticklabels=['L/L','L/H','H/L','H/H'],yticks=range(7),yticklabels=labels,title=title,xlabel='VIX / uncertainty burden')
fig.colorbar(im,ax=axes,label='Matched CE change (H3 bp)')
fig.suptitle('Common K=15; fixed 6-bp fee; VIX risk scaling on\nPoint estimates, not significance or a validated switching policy',fontsize=11)
out=ROOT/'figures/primary_atlas_reproduced.png';fig.savefig(out,dpi=240);fig.savefig(out.with_suffix('.pdf'));print(out.relative_to(ROOT))
