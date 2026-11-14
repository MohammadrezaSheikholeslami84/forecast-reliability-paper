from pathlib import Path
import zipfile,io,shutil
import pandas as pd,matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'ALL_RESEARCH_RESULTS_20261111/15_RELIABILITY_SPECIFICITY';O.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(r'/workspace/Downloads/results (89).zip') as z:
 n=next(x for x in z.namelist() if x.endswith('/R21_ERROR_AND_STABILITY_BY_REGIME_DECILE.csv'))
 d=pd.read_csv(io.BytesIO(z.read(n)))
d.to_csv(O/'ALL_SEVEN_ERROR_AND_DECISION_STABILITY_BY_DECILE.csv',index=False)
N={'ALEATORIC':'Aleatoric','EPISTEMIC':'Epistemic','TOTAL':'Total','CALIBRATED_Q75':'Calibrated Q75','BOUNDARY_INSTABILITY':'Boundary instability','MEMBERSHIP_RISK':'Membership risk','DOWNSIDE_OVERPRED_Q75':'Downside overprediction'}
REGS=['ALL','LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN']
T=['Full OOS','Low VIX / Low burden','Low VIX / High burden','High VIX / Low burden','High VIX / High burden']
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
for target in ['DIRECT_RETURN','DIRECT_RANK']:
 fig,axs=plt.subplots(3,2,figsize=(8.4,8.6),sharex=True,sharey=True)
 x=d[d.target.eq(target)].copy()
 for ax,state,title in zip(axs.flat,REGS,T):
  for j,(m,label) in enumerate(N.items()):
   q=x[x.measure.eq(m)]
   if state=='ALL':
    q=q.assign(total_error=q.mae*q.n).groupby('decile',as_index=False).agg(total_error=('total_error','sum'),n=('n','sum'));q['mae']=q.total_error/q.n
   else:q=q[q.regime.eq(state)].sort_values('decile')
   assert len(q)==10 and q.mae.notna().all(),(target,m,state)
   ax.plot(q.decile,q.mae*1e4,label=label,color=plt.cm.tab10(j),marker=['o','s','^','D','v','x','+'][j],markersize=3,lw=1.4,alpha=.85)
  ax.set_title(title,fontsize=10,weight='bold');ax.set_xticks([1,3,5,7,10]);ax.grid(alpha=.18)
 for ax in axs[:,0]:ax.set_ylabel('Mean absolute H3 error (bp)')
 for ax in axs.flat:
  if ax!=axs[2,1]:ax.set_xlabel('Score decile (1 = lowest score)');ax.tick_params(labelbottom=True)
 h,l=axs[0,0].get_legend_handles_labels();axs[2,1].axis('off');axs[2,1].legend(h,l,loc='center left',frameon=False,fontsize=11)
 fig.suptitle(('Direct Return' if target=='DIRECT_RETURN' else 'Direct Rank with past-only return calibration')+'\nForecast error across all seven operational reliability scores',fontsize=12)
 fig.tight_layout(rect=[0,0,1,.95])
 for ext in ['png','pdf']:fig.savefig(O/f'ERROR_RELIABILITY_ALL_SEVEN_{target}.{ext}',dpi=300)
 plt.close(fig)
 for folder in ['AI4TS27_Main_Overleaf','AI4TS27_Full_Overleaf']:
  shutil.copy2(O/f'ERROR_RELIABILITY_ALL_SEVEN_{target}.png',R/'article_completion_20261111'/folder/'figures')
print('Seven-score diagnostic figures complete for both targets and all four states')
