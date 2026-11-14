from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
O=R/'ALL_RESEARCH_RESULTS_20261111/15_RELIABILITY_SPECIFICITY'
d=pd.read_csv(O/'ALL_SEVEN_ERROR_AND_DECISION_STABILITY_BY_DECILE.csv')
rows=[]
for (target,measure),g in d.groupby(['target','measure']):
 for scope in ['ALL']+sorted(x for x in g.regime.unique() if x!='WARMUP_UNCLASSIFIED'):
  q=g if scope=='ALL' else g[g.regime.eq(scope)]
  q=q.assign(error_sum=q.mae*q.n).groupby('decile').agg(n=('n','sum'),e=('error_sum','sum'))
  rows.append(dict(target=target,measure=measure,scope=scope,decile1_mae_bp=q.loc[1,'e']/q.loc[1,'n']*1e4,decile10_mae_bp=q.loc[10,'e']/q.loc[10,'n']*1e4))
p=pd.DataFrame(rows);p['high_minus_low_error_bp']=p.decile10_mae_bp-p.decile1_mae_bp
p.to_csv(O/'SEVEN_SCORE_ERROR_DECILE_ENDPOINTS.csv',index=False)
full=R/'article_completion_20261111/AI4TS27_Full_Overleaf/main.tex'
t=full.read_text(encoding='utf-8')
addition=r'''
\paragraph{All seven operational scores.}
Figures~\ref{fig:seven_error_return} and~\ref{fig:seven_error_rank} extend the diagnostic to all seven scores and both independently trained targets. Each score is ranked within its own date and seed; the vertical axis is subsequent absolute H3 return error. For Direct Rank, the error uses the frozen past-only rank-to-return calibration, not the numerical difference between a rank and a return. The full-window panel contains all 1,566 dates; the four state panels exclude only the 40 burden warm-up dates. Overlapping curves are retained because a different score formula need not create a different ordering.

The decision-specific scores need not order return-error magnitude monotonically. Boundary instability and membership risk concern sensitivity of selection near its threshold, whereas Gaussian scales concern predictive dispersion. A flat or decreasing error curve therefore limits an interpretation as error-magnitude reliability; it does not by itself invalidate a decision-stability diagnostic. Conversely, an increasing error curve alone does not establish economic benefit or incremental stock-specific information. These are descriptive associations on the previously inspected evaluation period, with shared outcomes across seeds.

\clearpage
\begin{figure*}[p]
\centering
\includegraphics[width=.94\textwidth,height=.86\textheight,keepaspectratio]{figures/ERROR_RELIABILITY_ALL_SEVEN_DIRECT_RETURN.png}
\caption{Direct Return: subsequent absolute H3 error across deciles of all seven operational scores, over the full out-of-sample period and within the four observed VIX--burden states. Larger dispersion/risk scores denote lower operational reliability; decision-stability scores are not assumed to estimate Gaussian return uncertainty. Curves with identical ordering overlap. One basis point is $10^{-4}$ return.}
\label{fig:seven_error_return}
\end{figure*}
\clearpage
\begin{figure*}[p]
\centering
\includegraphics[width=.94\textwidth,height=.86\textheight,keepaspectratio]{figures/ERROR_RELIABILITY_ALL_SEVEN_DIRECT_RANK.png}
\caption{Direct Rank with past-only return calibration: the same seven-score error diagnostic. The response is absolute error in calibrated H3 return units, enabling interpretation of error magnitude without treating ranks as returns. These curves assess predictive ordering, not causal effects or multiplicity-adjusted economic superiority.}
\label{fig:seven_error_rank}
\end{figure*}
\clearpage
'''
if '\\label{fig:seven_error_return}' not in t:
 anchor='\\paragraph{Financial risk responses in observed market states.}'
 assert t.count(anchor)==1
 t=t.replace(anchor,addition+'\n'+anchor)
 full.write_text(t,encoding='utf-8')
main=R/'article_completion_20261111/AI4TS27_Main_Overleaf/main.tex'
t=main.read_text(encoding='utf-8')
anchor='Shared realized outcomes across seeds preclude treating 93,960 records as independent market replicates.'
extra=' The Appendix displays the error-decile curves for all seven scores, both targets and all four market states; decision-stability scores need not monotonically order return-error magnitude.'
if extra not in t:
 assert anchor in t;t=t.replace(anchor,anchor+extra);main.write_text(t,encoding='utf-8')
print(p[p.scope.eq('ALL')].to_string(index=False))
