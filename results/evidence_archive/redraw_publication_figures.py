"""Publication-size figures from verified existing metrics; no experimental reruns."""
from pathlib import Path
import io,zipfile,json
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
O=Path(__file__).resolve().parent;R=O.parents[1];F=O/'publication_figures';F.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.titlesize':10.5,'axes.labelsize':10,'xtick.labelsize':9.8,'ytick.labelsize':9.8,'legend.fontsize':9.7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
atlas=pd.read_csv(R/'outputs/ALL_RESEARCH_RESULTS_20261111/19_INTEGRATED_THREE_AXIS_ATLAS/PRIMARY_ALL_SEVEN_FOUR_PLACEMENTS_FOUR_REGIMES.csv')
cov=pd.read_csv(O/'PRIMARY_HEADLINE_COVARIANCE_SENSITIVITY.csv')
rw=pd.read_csv(O/'PRIMARY_K15_ROMANO_WOLF_RESULTS.csv')
states=['LOW_VIX_LOW_BURDEN','LOW_VIX_HIGH_BURDEN','HIGH_VIX_LOW_BURDEN','HIGH_VIX_HIGH_BURDEN'];state_names=['Low VIX / low burden','Low VIX / high burden','High VIX / low burden','High VIX / high burden']
policies=[('EPISTEMIC','POST_ALLOCATION','Epistemic: reweight','#0072B2','o'),('TOTAL','BOTH','Total: both','#D55E00','D')]
def save(fig,name):
 # Budget type at the actual two-column printed width, not the source canvas.
 # The content and numerical annotations are unchanged.
 for t in fig.findobj(matplotlib.text.Text):
  t.set_fontsize(t.get_fontsize()*1.08)
 for ext in ['pdf','png']:fig.savefig(F/(name+'.'+ext),dpi=250,bbox_inches='tight',pad_inches=.035)
 plt.close(fig)
w=pd.read_csv(O/'PUBLIC_FIGURE_WEIGHT_RESPONSE.csv')
fig,axs=plt.subplots(1,3,figsize=(7.2,2.65),layout='constrained')
for m,c,label,col,mk in policies:
 q=w[w.target.eq('DIRECT_RETURN')&w.vix_policy.eq(1)&w.regime.eq(states[-1])&w.measure.eq(m)&w.cell.eq(c)].sort_values('quintile');assert len(q)==5
 axs[0].plot(q.quintile,q.mean_delta_weight*100,marker=mk,ms=3.3,lw=1.3,label=label.replace(': ','\n'),color=col)
axs[0].set(title='A  Joint-stress weights',xlabel='Uncertainty quintile',ylabel='Weight change (pp)',xticks=[1,3,5]);axs[0].legend(frameon=False,handlelength=.8,loc='upper right',labelspacing=.25)
q=atlas[atlas.measure.eq('TOTAL')&atlas.cell.eq('BOTH')].set_index('scope').reindex(states)
for j,(cat,col,lab) in enumerate([('REMOVED','#b6544d','Removed'),('PROMOTED','#229879','Added'),('RETAINED','#7964a0','Retained')]):axs[1].bar(np.arange(4)+(j-1)*.25,q[cat+'_gross_mean_h3_contribution']*1e4,width=.25,color=col,label=lab)
axs[1].set(title='B  Reinvestment account',ylabel='Gross stock PnL (H3 bp)',xticks=range(4),xticklabels=['L/L','L/H','H/L','H/H']);axs[1].legend(frameon=False,handlelength=.8,loc='upper left',labelspacing=.25)
order=['LedoitWolf','EWMA','OAS','Sample']
for m,c,label,col,mk in policies:
 q=cov[cov.scope.eq('ALL')&cov.measure.eq(m)&cov.cell.eq(c)].set_index('covariance').reindex(order)
 axs[2].plot(range(4),q.delta_ce_gamma2*1e4,marker=mk,color=col,lw=1.3,ms=4)
axs[2].set(title='C  Covariance fragility',ylabel='CE change (H3 bp)',xlabel='Covariance estimator',xticks=range(4),xticklabels=['LW','EWMA','OAS','Sample']);axs[2].tick_params(axis='x',rotation=35)
for ax in axs:ax.axhline(0,color='.45',lw=.65);ax.grid(axis='y',alpha=.16)
save(fig,'MAIN_MECHANISM_AND_FRAGILITY')

measures=['ALEATORIC','EPISTEMIC','TOTAL','CALIBRATED_Q75','MEMBERSHIP_RISK','BOUNDARY_INSTABILITY'];ml=['Aleatoric','Epistemic','Total / Downside','Calibrated Q75','Membership risk','Boundary instability'];stages=['SELECTION_ONLY','ALLOCATION_ONLY','POST_ALLOCATION','BOTH'];sl=['Selection','Allocation','Reweight','Both']
fig,axs=plt.subplots(2,2,figsize=(7.2,4.9),layout='constrained');norm=TwoSlopeNorm(vmin=-6,vcenter=0,vmax=6);annotations=[]
for ax,state,title in zip(axs.flat,states,state_names):
 z=atlas[atlas.scope.eq(state)].pivot(index='measure',columns='cell',values='delta_ce_gamma2').reindex(index=measures,columns=stages)*1e4
 im=ax.imshow(z,cmap='RdBu',norm=norm,aspect='auto');n=int(rw[rw.scope.eq(state)].n_dates.iloc[0]);ax.set_title(title+f'\n{n} dates',weight='bold');ax.set_xticks(range(4),['Selection','Allocation','Reweighting','Both'],fontsize=10.5,rotation=28,ha='right');ax.set_yticks(range(6),ml,fontsize=11);ax.tick_params(length=0,labelleft=state in states[::2])
 ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,6,1),minor=True)
 ax.grid(which='minor',color='white',linewidth=.85);ax.tick_params(which='minor',length=0)
 for i,m in enumerate(measures):
  for j,c in enumerate(stages):
   val=float(z.loc[m,c]);s=f'{val:+.2f}' if abs(val)>=.005 else '0.00';ax.text(j-.035,i,s,ha='center',va='center',fontsize=11.2,color='white' if abs(val)>3.6 else '#132a36')
   es=rw[rw.scope.eq(state)&rw.measure.eq(m)&rw.cell.eq(c)&rw.metric.eq('es5')].iloc[0]
   if bool(es.rw_reject_05):
    xpos=j-.465 if es.estimate_bp>0 else j+.465
    ax.plot([xpos,xpos],[i-.34,i+.34],color='#006d2c' if es.estimate_bp>0 else '#54278f',linewidth=2,linestyle='-' if es.estimate_bp>0 else '--',solid_capstyle='butt')
   annotations.append(dict(state=state,measure=m,cell=c,estimate_bp=val,printed=s,CE_RW_reject=False,ES5_RW_reject=bool(es.rw_reject_05),ES5_estimate_bp=es.estimate_bp))
 # Every CE marker must reflect its own registered test, not an ES5 rejection.
 assert not rw[rw.scope.eq(state)&rw.metric.eq('ce_gamma2')].rw_reject_05.any()
fig.legend(handles=[Line2D([0],[0],color='#006d2c',lw=2,label='Solid edge: supported ES5 benefit'),Line2D([0],[0],color='#54278f',lw=2,linestyle='--',label='Dashed edge: supported ES5 harm')],loc='outside lower center',ncol=2,frameon=False,fontsize=10,handlelength=1.3)
save(fig,'PRIMARY_CE_ATLAS_WITH_TAIL_MARKERS');pd.DataFrame(annotations).to_csv(F/'PRIMARY_CE_ATLAS_ANNOTATIONS.csv',index=False)

# Four readable metric atlases. All nine metrics remain in the lossless CSV;
# this print view selects the economic effects and weight response explicitly.
metrics=[('delta_sortino',1.,'Sortino change'),('delta_es5',1e4,'Worst-5% return change (H3 bp)'),('delta_sharpe',1.,'Sharpe change'),('active_share',100.,'Active Share (%)')]
for stage,stage_name in zip(stages,sl):
 fig,axs=plt.subplots(2,2,figsize=(7.2,3.85),layout='constrained')
 for ki,(ax,(metric,scale,title)) in enumerate(zip(axs.flat,metrics)):
  # Confirm exact input column rather than invent a weight-response synonym.
  col=metric if metric in atlas else {'active_share':'mean_active_share'}[metric]
  a=atlas[atlas.cell.eq(stage)].pivot(index='measure',columns='scope',values=col).reindex(index=measures,columns=states)*scale
  v=max(float(np.nanmax(abs(a.to_numpy()))),1e-8);ax.imshow(a,cmap='RdBu',norm=TwoSlopeNorm(vmin=-v,vcenter=0,vmax=v),aspect='auto')
  ax.set_title(title,fontsize=10.7);ax.set_xticks(range(4),['Low\nLow','Low\nHigh','High\nLow','High\nHigh'],fontsize=10);ax.set_yticks(range(6),ml,fontsize=10.7);ax.tick_params(length=0,labelleft=ki in [0,2])
  ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,6,1),minor=True)
  ax.grid(which='minor',color='white',linewidth=.85);ax.tick_params(which='minor',length=0)
  for i,m in enumerate(measures):
   for j,s in enumerate(states):
    x=float(a.loc[m,s]);fmt=f'{x:+.1f}' if metric=='delta_es5' else (f'{x:.1f}' if metric=='active_share' else f'{x:+.2f}')
    ax.text(j,i,fmt,ha='center',va='center',fontsize=11.2,color='white' if abs(x)>.62*v else '#132a36')
 fig.supxlabel('Column state: VIX stress (top) / uncertainty burden (bottom)',fontsize=10)
 # A native vector outline distinguishes the two stage images when paired
 # on one Appendix page, without changing LaTeX spacing or font settings.
 fig.add_artist(Rectangle((.002,.002),.996,.996,transform=fig.transFigure,fill=False,edgecolor='#8a98a6',linewidth=.7))
 save(fig,'ATLAS_'+stage)
rho_file=O/'PRIMARY_RHO_FOUR_NAMED_REPRESENTATIVES.csv'
if rho_file.exists():
 rho=pd.read_csv(rho_file);fig,axs=plt.subplots(2,4,figsize=(7.2,3.35),layout='constrained')
 stage_colors=['#0072B2','#009E73','#CC79A7','#D55E00'];stage_marks=['o','s','^','D']
 for j,(m,title) in enumerate(zip(['ALEATORIC','EPISTEMIC','TOTAL','CALIBRATED_Q75'],['Aleatoric','Epistemic','Total','Calibrated Q75'])):
  for i,(key,ylabel) in enumerate([('delta_ce_gamma2','CE change\n(H3 bp)'),('delta_es5','ES5 change\n(H3 bp)')]):
   ax=axs[i,j]
   for k,(stage,label) in enumerate(zip(stages,sl)):
    z=rho[rho.measure.eq(m)&rho.cell.eq(stage)&rho.scope.eq('ALL')].sort_values('rho');assert len(z)==5
    ax.plot(z.rho,z[key]*1e4,lw=1.15,marker=stage_marks[k],ms=3,color=stage_colors[k],label=label)
   ax.axhline(0,color='.45',lw=.6);ax.axvline(.5,color='.65',lw=.6,ls=':');ax.set_xticks([0,.5,1]);ax.tick_params(labelsize=9.7);ax.grid(alpha=.12)
   if i==0:ax.set_title(title,fontsize=10)
   else:ax.set_xlabel('Intensity rho',fontsize=9.8)
   if j==0:ax.set_ylabel(ylabel,fontsize=9.8)
 handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False,fontsize=9.8,handlelength=1,columnspacing=.8)
 save(fig,'PRIMARY_RHO_SENSITIVITY')
# Restore a compact, full seven-score error diagnostic from saved decile means.
dec=pd.read_csv(O/'ERROR_UNCERTAINTY_PLOTTED_350_POINTS.csv')
dec=dec[dec.target.eq('DIRECT_RETURN')].copy()
assert len(dec)==350 and dec.groupby(['measure','scope']).size().eq(10).all()
fig,axs=plt.subplots(2,4,figsize=(7.2,2.95),layout='constrained',sharex=True,sharey=True)
err_measures=measures+['DOWNSIDE_OVERPRED_Q75'];err_names=ml[:2]+['Total','Calibrated Q75','Membership risk','Boundary\ninstability','Downside Q75']
scopes=['ALL']+states;colors=['#333333','#0072B2','#009E73','#E69F00','#CC79A7'];labs=['Full out-of-sample','Low VIX / low burden','Low VIX / high burden','High VIX / low burden','High VIX / high burden']
for ax,m,title in zip(axs.flat,err_measures,err_names):
 for scope,col,lab in zip(scopes,colors,labs):
  z=dec[dec.measure.eq(m)&dec.scope.eq(scope)].sort_values('decile')
  ax.plot(z.decile,z.mae_bp,color=col,label=lab,lw=1.25)
 ax.set_title(title,fontsize=10.3);ax.set_xticks([1,5,10]);ax.tick_params(labelsize=10);ax.grid(alpha=.14)
axs[1,3].axis('off');h,l=axs[0,0].get_legend_handles_labels();axs[1,3].legend(h,l,loc='center',frameon=False,fontsize=9.8,handlelength=1)
fig.supylabel('Mean absolute forecast error (H3 bp)',fontsize=10.5);fig.supxlabel('Within-date uncertainty-score decile (1 = lowest)',fontsize=10.5)
save(fig,'ERROR_UNCERTAINTY_ALL_SEVEN_AND_STATES');dec.to_csv(F/'ERROR_UNCERTAINTY_PLOTTED_350_POINTS.csv',index=False)

# Compact new risk-inference atlas; all state cells remain available losslessly.
extra=pd.read_csv(O/'ADDITIONAL_ECONOMIC_616_PRIMARY_INTERVALS.csv')
fig,ax=plt.subplots(figsize=(7.2,1.7),layout='constrained')
cols=[(c,s) for c in stages for s in states];v=np.array([[float(extra[extra.measure.eq(m)&extra.stage.eq(c)&extra.scope.eq(s)&extra.metric.eq('annualized_volatility')].difference.iloc[0]) for c,s in cols] for m in measures])
bound=float(np.abs(v).max());ax.imshow(v,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound),aspect='auto')
ax.set_xticks(range(16),['L/L','L/H','H/L','H/H']*4,fontsize=9.5);ax.set_yticks(range(6),ml,fontsize=9.5);ax.tick_params(length=0)
ax.set_xticks(np.arange(-.5,16,1),minor=True);ax.set_yticks(np.arange(-.5,6,1),minor=True);ax.grid(which='minor',color='white',lw=.7);ax.tick_params(which='minor',length=0)
annotations=[]
for i,m in enumerate(measures):
 for j,(c,s) in enumerate(cols):
  z=extra[extra.measure.eq(m)&extra.stage.eq(c)&extra.scope.eq(s)&extra.metric.eq('annualized_volatility')].iloc[0]
  text='0.0' if abs(v[i,j])<.05 else f'{v[i,j]:.1f}'
  ax.text(j,i,text,ha='center',va='center',fontsize=9.5,color='white' if abs(v[i,j])>.62*bound else '#142b35')
  if z.reject_05:
   ax.plot([j-.23,j+.23],[i-.45,i-.45],color='white',lw=2.5,solid_capstyle='butt')
   ax.plot([j-.23,j+.23],[i-.45,i-.45],color='black',lw=1.15,solid_capstyle='butt')
  annotations.append(dict(measure=m,stage=c,scope=s,delta_volatility_pp=float(v[i,j]),p_rw_616=float(z.p_rw_616),reject=bool(z.reject_05)))
for j,title in enumerate(['Selection','Allocation','Reweighting','Both']):ax.text(j*4+1.5,-.88,title,ha='center',va='center',fontsize=9.5,fontweight='bold')
for pos in [3.5,7.5,11.5]:ax.axvline(pos,color='#788592',lw=.9)
ax.set_ylim(5.5,-1.25)
save(fig,'ADDITIONAL_VOLATILITY_ATLAS');pd.DataFrame(annotations).to_csv(F/'ADDITIONAL_VOL_ATLAS_96_CELLS.csv',index=False)
print('Publication figures redrawn from existing certified results; no new experiments.')
