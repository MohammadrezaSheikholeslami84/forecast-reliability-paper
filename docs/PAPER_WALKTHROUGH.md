# Paper walkthrough and completed work

## 1. Research question and financial time-series motivation

Financial returns contain weak signals, idiosyncratic shocks, heavy tails, clustered volatility and changing dependence across assets. A point forecast alone does not say how much capital should be committed to it. The paper asks: **which definition of reliability matters economically, at which decision stage, and under which observed market conditions?** Reliability estimates cannot remove irreducible shocks. They may help identify fragile forecasts or decisions; whether that improves a portfolio is an empirical question after fees and opportunity costs.

The work separates three links: forecast score → subsequent error; score → changed membership/weights; changed weights → realized economic outcomes. A strong link at the first step need not survive the last step.

## 2. Seven definitions and their intended roles

| Definition | Intended diagnostic | Important qualification |
|---|---|---|
| Aleatoric | Estimated conditional outcome dispersion from the Gaussian variance head | Estimated noise, not a forecast-correctness probability |
| Epistemic | Disagreement of stochastic mean forecasts | Model sensitivity can differ from total return noise |
| Total | Combined aleatoric and epistemic dispersion | Does not identify which source drives a decision |
| Calibrated Q75 | Past-observed absolute-error scale associated with dispersion | Calibration uses matured past outcomes; scaling may preserve stock ordering |
| Membership risk | Weak Gaussian-proxy support for Top-K inclusion | Not an empirically calibrated membership probability |
| Boundary instability | Sensitivity near the selection cutoff | Decision instability need not monotonically order return error |
| Downside-overprediction Q75 | Past positive forecast-minus-outcome error risk | In the implemented normalization, its scale multiplier cancels and produces Total-equivalent decisions |

The exact variance, membership/boundary, normalization, target and optimizer formulas appear in the included paper source. No definition is called superior because of its formula alone. Equivalent normalized weights are checked rather than counted as independent gains.

## 3. Four alternative decision placements

- **Selection:** adjust stock scores to choose K names, then allocate using the conventional forecasts.
- **Allocation:** keep the conventional Top-K names, but change the forecasts entering the optimizer.
- **Reweighting:** adjust conventional optimized weights and project them back to the same constrained simplex.
- **Selection + allocation:** change both eligibility and optimizer inputs.

These are alternative interventions, not four consecutive gates. Their matched controls omit reliability while retaining the relevant execution dates, budget, covariance, cap and VIX policy. The equal-cardinality factorial prevents a smaller selected universe from masquerading as a reliability improvement. Its weight interaction is `w11 - w10 - w01 + w00`; a nonzero norm demonstrates nonadditive mechanics, not automatically significant economic value.

## 4. Why states, years and crises are all evaluated

The four states cross **market-wide VIX stress** with **model-specific uncertainty burden**. They isolate a distinction that a VIX-only classification misses. There are 683/479/109/255 classified dates, with 40 burden warm-up dates retained only in full-window summaries. State definitions are observable at the relevant decision time and are not fitted switching rules.

Calendar 2020 includes the crash and recovery; the nested COVID crash isolates acute stress; 2022 provides prolonged selloff context. Full OOS and annual tables test whether a short-window gain reverses over a longer opportunity set. COVID and 2020 overlap and are not independent replications. Noncontiguous state slices do not define an investable cumulative-return or drawdown path.

## 5. What was completed

| Work package | Evidence retained in this artifact |
|---|---|
| Score/error diagnostics | All seven definitions for Direct Return and calibrated Direct Rank; density, error ordering and state-conditioned views |
| Matched Selection × Allocation | Equal-cardinality controls, signed weight interaction and economic comparisons |
| Seven-definition decision completion | Complete 7 × 4 × 4 primary atlas and expanded financial/mechanism tables |
| Direct Rank versus Direct Return | Matched Top-10 equal-weight target test, plus a separate constrained-MVO target comparison |
| Trading and risk robustness | Fixed/turnover fee conventions, covariance choices, selection depth and one-at-a-time parameter sensitivity |
| Information specificity | Conditional score reassignments and metric-specific, dependence-aware statistical comparisons |
| Stock-level mechanisms | Removed/promoted/retained gross PnL, Active Share, turnover and concentration, CE/risk accounting and named-stock wealth examples |
| Financial context | Same-clock comparisons with conventional portfolio, timing and ETF references across years, states and crises |
| Temporal assessment | A post-selection historical audit; a separate fresh-period input gate that did not evaluate missing outcomes |
| Reproducibility checks | Source/coverage contracts, independent validation sources, all-cell primary table checker and table-only plotting entry point |

Sources are supplied for inspection and conditional reproduction, not as a claim that every historical execution is accepted. No cloud run is started by the release checker. The primary directory contains only 15 principal experiment/reporting/validation notebooks. Historical notebooks are excluded from this repository.

## 6. Economic interpretation of the strongest findings

**Stage matters.** Under the primary common design, Selection's best state-conditioned CE gain across definitions is approximately +0.04 H3 bp. Epistemic Reweight's four CE point estimates are +0.48/+0.69/+0.22/+1.18 bp. Preserving eligibility while changing capital can differ economically from excluding uncertain stocks.

**Market stress alone is insufficient.** Boundary Allocation changes from +0.25 bp CE in high-VIX/low-burden dates to −1.99 bp in high/high dates. This is descriptive heterogeneity, not a validated trading rule or an established omnibus three-way statistical interaction.

**Tail protection has an opportunity cost.** Full-window Total Selection + allocation improves ES5 by 27.78 bp but changes CE by −2.19 bp. In high/high dates, variance relief offsets only about 37% of its mean-return loss. Added names recover only about 61% of gross removed-plus-retained-weight costs. A filter cannot be judged without the destination of released capital.

**The same weight reduction can help or hurt.** PYPL and XOM have similar mean weight cuts in the illustrative 2022 Epistemic Reweight policy, but contribute +0.66 and −0.22 percentage points to the terminal-wealth difference. Dated weight–return products, not average cut size, determine the accounting effect. This is ex-post attribution, not a causal stock-selection explanation.

**Forecast and investment rankings need not agree.** The four Gaussian scales' partial error associations are 0.143/0.051/0.144/0.120. Better error ordering for Total/Aleatoric does not establish better investor utility. Membership/boundary scores address a different notion of reliability.

**The prediction target and decision rule must be separated.** Direct Return slightly exceeds Direct Rank in the matched Top-10 equal-weight study; separate MVO mean/CE intervals span zero under their turnover-cost protocol. An unbalanced historical policy search cannot establish Rank superiority.

**Small gains are not universal superiority.** Epistemic Reweight's positive fixed-fee point estimates do not survive every covariance choice or establish adjusted significance in the conditional specificity families. Baselines answer an opportunity-cost question when they use different forecasts or universes. The paper does not claim every reliability policy beats VIX-only, MVO, or the ETFs.

## 7. What is not established

There is no untouched prospective holdout result in the available outputs. The 2025 audit uses previously inspectable data; the fresh-period gate correctly stopped when point-in-time inputs and mature outcomes were missing. There is also no validated regime-switching strategy, no guarantee that a new score contains new information, and no causal explanation of an individual stock decision. A supporting bootstrap family has an unresolved adjusted-tail-count discrepancy; it is not used to assert a confirmed utility premium.

## 8. Contribution relative to prior research

Prior work already uses uncertainty-aware screening/ranking and mean–variance optimization, reports economic risk/performance, and studies sensitivity and asset-specific uncertainty. Our incremental contribution is the **matched joint definition–stage–state audit**, joined to **stock-level capital-reallocation and opportunity-cost accounting**. The framework can explain negative findings and decision-equivalent definitions, not only highlight a best-performing strategy. The paper provides evidence for interpreting reliability in sequential financial decisions rather than claiming that uncertainty estimation alone ensures profit.

See the paper bibliography for the cited uncertainty-aware portfolio and time-series evaluation literature. This repository does not claim priority over all prior research for every individual diagnostic.
