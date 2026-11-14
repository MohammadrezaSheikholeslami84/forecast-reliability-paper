# Forecast Reliability, Decision Stages, and Market States

Anonymous research artifact for double-blind review. This repository studies **which reliability definition creates economic value, at which portfolio decision stage, and in which observed financial-market state**.

![Research design](figures/research_overview.png)

## What this artifact contributes

1. A matched **definition × decision stage × observed market-state** audit using frozen financial time-series forecasts.
2. Economic accounting that traces changed stock eligibility and weights to removed, promoted, and retained-stock PnL, opportunity costs, risk, and certainty equivalent.
3. Evidence that predictive error ordering, faithful weight response, and economic value are different questions. Neither a new score formula nor reduced tail risk automatically creates a utility premium.

These contributions extend existing uncertainty-aware stock selection and optimization; using uncertainty or reporting economic performance is not claimed as a first. The artifact does **not** establish universal superiority over market-timing or conventional financial baselines.

For the complete motivation, formulas guide, completed-work inventory, economic explanations and contribution boundaries, read the [paper walkthrough](docs/PAPER_WALKTHROUGH.md).

## Main findings

| Matched intervention | Full-window ΔCE (H3 bp) | ΔSharpe | ΔES5 (H3 bp) | Interpretation |
|---|---:|---:|---:|---|
| Epistemic / Reweighting | +0.61 | +0.026 | +3.00 | A small positive utility point estimate, not a confirmed universal premium |
| Total / Selection + allocation | −2.19 | −0.053 | +27.78 | Better tail outcomes can cost mean–variance utility |

In the high-VIX/high-burden state, Epistemic Reweight moves 6.73% of capital and changes CE by +1.18 bp. Total Selection + allocation moves 18.31%, gains 60.75 bp ES5, but loses 4.07 bp CE. Its variance relief offsets only about 37% of the mean-return loss.

![Capital reallocation and economic outcomes](figures/economic_mechanisms.png)

Epistemic Reweight's matched CE point estimates are +0.48/+0.69/+0.22/+1.18 bp in low/low, low/high, high/low, high/high VIX/burden states. Boundary Allocation changes from +0.25 bp in high/low to −1.99 bp in high/high. Observed states are evaluation strata, **not a validated trading switch**. Total and Downside have verified identical normalized decisions; their two labels are retained in numerical tables without counting them as independent evidence.

![Complete definition-stage-state CE comparisons](figures/three_axis_ce.png)

The fixed financial references below share the H3 execution clock and fee convention. They can use different forecasts or candidate universes, so they provide opportunity-cost context rather than matched causal reliability ablations.

![Four-stage equity paths with COVID and 2022 marked](figures/equity_four_stages.png)

### Statistical and temporal interpretation

- Positive or negative point estimates remain visible; significance is not inferred from heatmap colors or bold table entries.
- Conditional score reassignment gives Epistemic Reweight +0.021 Sharpe, +4.20 percentage points cumulative return, and +0.38 bp CE under fixed fees. No contrast in the stated mean/CE/ES5 or extended Sharpe/mean families survives its metric-specific Holm correction.
- Covariance sensitivity can remove the incremental gain: Epistemic Reweight ΔSharpe is approximately +0.0261 under Ledoit–Wolf and −0.0025 under EWMA.
- The matched Top-10 equal-weight Direct Return comparison has Sharpe 0.841 and CE 16.98 bp, versus 0.811 and 16.12 bp for Direct Rank. The separate MVO target comparisons have different inference and must not be pooled with this result.
- The 2025 temporal audit is post-selection on previously inspectable data. The fresh-period holdout input gate did **not** evaluate outcomes because required inputs were unavailable. No untouched-holdout result is claimed.
- A supporting stage-specific bootstrap family has an unresolved discrepancy in adjusted tail-rejection counts; no such count is used to assert a confirmed utility premium.

![Information-specificity diagnostic](figures/specificity.png)

## Frozen economic conventions

| Dimension | Primary common design |
|---|---|
| OOS dates | 1,566 signal dates, July 2019–December 2025 |
| Forecast horizon | H3: next adjusted open to third subsequent adjusted close |
| Chronology | 26 folds; three forecast seeds; shared observed outcomes |
| Candidate budget | 20 candidates, common selection/allocation budget K=15 |
| Portfolio constraints | Fully invested, long-only, 10% cap per stock |
| Definitions | Aleatoric, Epistemic, Total, Calibrated Q75, Membership risk, Boundary instability, Downside-overprediction Q75 |
| Decision placements | Selection, Allocation, Reweighting, Selection + allocation |
| State definitions | Cross of observed VIX stress and past-only model uncertainty burden |
| State counts | 683 / 479 / 109 / 255; 40 warm-up dates enter only full-window summaries |
| Primary fee | Fixed 6-bp round trip |
| Fee sensitivity | Separate 3-bp one-way L1 target-turnover convention |
| CE | Mean H3 return minus H3 return variance; evaluation risk aversion 2 |
| ES5 | Mean of worst 5% H3 returns; higher is favorable |
| Sharpe | Mean phase-wise ratio annualized with sqrt(84), zero risk-free rate |

The separate four-score stage-specific study has its own clipping and candidate budgets. Supporting historical studies use other horizons and models and are not included as notebooks in this repository. **Those results are not silently pooled into the common design.**

## Repository map

```text
notebooks/primary/       Core experiments, input gates, and independent validation sources
src/research/            Research framework and source modules
src/analysis/            Reporting, attribution, and validation implementations
results/                 Complete compact tables, including negative and non-comparable outcomes
figures/                 Main figures displayed in this README
paper/                   Anonymous LaTeX source and compile dependencies
scripts/                 Lightweight artifact checks and table-based plotting
specs/                   Scope and data contracts
```

Only the 15 principal experiment, reporting, and validation notebooks are published here. Historical notebooks are retained outside this repository. The source inventory is in [`docs/NOTEBOOK_MANIFEST.json`](docs/NOTEBOOK_MANIFEST.json). A source notebook's presence is **not** an assertion that every historical run succeeded. Core roles and dependency order are listed in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Quick start: check the artifact and rebuild a result figure

Python 3.11 or newer is recommended for the lightweight review scripts. Install review dependencies into an isolated environment:

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -r requirements-review.txt
python scripts/verify_release.py
python scripts/plot_primary_atlas.py
```

The plotting command rebuilds a seven-definition/four-stage/four-state CE figure from the included **112-cell** table. It does not retrain a model, optimize new portfolios, or substitute software tests for scientific validation. Full financial and stock accounting tables are supplied as compressed CSV; see [`docs/RESULTS.md`](docs/RESULTS.md).

## Running the scientific notebooks

Read [`docs/INPUTS.md`](docs/INPUTS.md) before execution. Frozen predictions, point-in-time prices, VIX, candidate universes, covariance histories, and selected saved ledgers are external inputs. Raw licensed vendor data, authentication credentials, and large historical checkpoints are not redistributed here.

1. Provision the exact required data or a scientifically equivalent authorized input bundle; do not substitute a different date set, target, or horizon.
2. Configure paths and any private source aliases in a **local, untracked** bindings file. Keep credentials in environment variables or the platform secret store.
3. Run only the relevant primary notebook after its input checks pass. Do not treat all notebook entry points as one unconditional pipeline.
4. Retain source/content checks and finite coverage assertions. Missing or mismatched inputs must fail clearly.
5. Use the dependency order in `docs/EXPERIMENTS.md`; report missing evidence as unavailable, never as zero performance.

Anonymization clears all notebook outputs, execution counters, provider metadata, attachments, personal paths and owner handles. Where a private identifier is semantically needed for an original input-lineage assertion, a neutral alias is restored from the user's local bindings at notebook execution time. Numeric code tokens, seeds, horizons, tolerances, and scientific formulas are preserved. Sanitized supporting Python scripts are source references; their historical filesystem layouts are not guaranteed to be executable as a single command.

## Compile the paper

Upload the contents of `paper/` to Overleaf, choose `main.tex`, and use pdfLaTeX + BibTeX. The AAAI 2027 style and bibliography files are unchanged. The complete manuscript has seven scientific pages; references and the optional Appendix follow. No author names or account links are inserted in the manuscript.

## Limitations and responsible interpretation

This is evidence from one repeatedly inspected historical financial sequence, not many independent market experiments. State slices can be noncontiguous; they do not define investable cumulative-return or drawdown paths. COVID overlaps 2020. A named stock's realized accounting contribution is not a causal explanation of why an optimizer selected it. Active Share measures capital moved, not information quality. Compatibility of units after rank-to-return calibration does not prove that forecasting protocols are otherwise matched.

All combinations are reported at the available granularity. `NOT_COMPARABLE`, insufficient-observation statuses and missing-source limitations are explicit. No new 2026 equity data or prospective performance is fabricated.

## Review anonymity and access

This release contains no original Git history. Do not publish local bindings, original provenance maps, credentials or raw output logs. The inspected anonymous review snapshot is available at https://anonymous.4open.science/r/reliability-atlas-2027/. The GitHub owner's identity is not made anonymous merely by renaming this repository. Third-party scholarly attributions and template notices are retained.


## Detailed research narrative

### Why financial time-series reliability is a decision problem

Financial forecasting combines changing volatility, noisy cross-sectional signals and dependence across assets. An error scale can identify forecasts that are harder to trust without identifying stocks that should receive less capital. Excluding such stocks also removes their possible upside, and freed capital must be reinvested. The research therefore follows the complete chain from chronological forecasts to eligibility, constrained weights, realized returns, fees and risk.

The three axes are **reliability definition**, **decision placement**, and **observed market state**. A three-dimensional plot visualizes this design; it does not by itself establish a statistically significant three-way interaction. Selection and Allocation additionally form a matched, equal-cardinality two-factor experiment. Keeping K fixed separates information filtering from simply holding fewer stocks.

### What the seven definitions mean

Aleatoric dispersion represents estimated conditional outcome noise. Epistemic dispersion represents stochastic model disagreement. Total combines both components. Calibrated Q75 maps uncertainty to a past-observed forecast-error scale. Membership risk and Boundary instability address selection fragility rather than promising the same error ordering as a Gaussian return scale. Downside-overprediction Q75 targets optimistic errors using matured past outcomes. The last three are decision-specific alternatives, not automatically superior uncertainty estimators.

Exact formulas, score orientation, normalization, calibration chronology and portfolio constraints are given in the paper and scientific sources. A larger risk score corresponds to lower reliability only under the score's documented orientation. Total and Downside produce identical normalized decisions in the verified common design; they are retained as separate requested labels without treating them as two independent discoveries.

### How an intervention changes the portfolio

Selection changes the chosen stock set before conventional allocation. Allocation changes optimizer inputs while holding conventional membership fixed. Reweighting changes conventional optimized weights and projects back to the same constraints. Selection + allocation changes both membership and optimizer inputs. These are four alternative policies, not four serial layers.

The factorial weight contrast is `I_w = w11 - w10 - w01 + w00`. Its stock components and norms quantify nonadditivity of decisions. Economic comparisons still require the corresponding realized return paths and dependence-aware inference. A large interaction norm, Active Share, or number of replacements is not evidence of positive utility.

### Matched controls and financial references

Each reliability intervention is compared with its same-stage no-reliability control under the same dates, horizon, fee convention, risk overlay, covariance and budget. VIX-on and VIX-off comparisons remain separate. Conventional MVO, GMV, equal weight and ETF references provide financial context. A reference using different forecasts or universes is not a causal reliability ablation, even if its execution clock is harmonized.

Direct Rank and Direct Return refer to separately learned targets. The matched Top-10 equal-weight study isolates one target comparison. The constrained-MVO target study additionally uses past-only rank-to-return calibration so optimizer inputs have return units. Those studies have distinct decision and inference protocols and must be interpreted separately.

### States, chronological windows and compounding

VIX stress measures market-wide conditions; model uncertainty burden measures forecast-system conditions. Crossing them yields low/low, low/high, high/low and high/high states. Their separation allows a high-market-stress date with modest model burden to differ from joint stress. These are evaluation strata, not a learned switching strategy.

Full OOS, individual years, calendar 2020, the nested COVID crash and calendar 2022 answer different temporal questions. Calendar 2020 includes recovery, whereas COVID isolates acute stress. These overlapping windows are not independent replications. State-filtered observations are noncontiguous and cannot support an investable compounded wealth or drawdown path; those quantities retain explicit non-comparable statuses.

## Reading the financial and mechanism outputs

| Output family | What it measures | Interpretation rule |
|---|---|---|
| Mean H3 return and cumulative return | Local payoff and compounded path performance | Keep H3 phase aggregation separate from daily marked-to-market wealth |
| Sharpe and Sortino | Total-risk and downside-risk adjusted performance | Use each table's annualization and minimum-sample rules |
| CE | Mean return after the declared variance penalty | A tail-risk improvement can coexist with lower CE |
| ES5 and drawdown | Worst-return tail and path-dependent loss | Higher ES5 return is favorable; drawdown conventions must be read explicitly |
| Active Share and signed weight changes | Amount and direction of capital moved | Activity is not information quality or profitability |
| Turnover, concentration and holdings | Implementation intensity and diversification | Costs and constraints can change the economic ranking |
| Removed/promoted/retained PnL | Gross accounting channels of changed decisions | Fees, compounding and residuals must reconcile separately |
| Named-stock wealth contributions | Dated stock-level contribution to the wealth gap | Ex-post accounting is not a causal explanation of optimizer intent |

The primary atlas has **112 cells = 7 definitions × 4 stages × 4 states** for its declared target, cost and risk setting. Expanded master tables retain available targets, seeds, years, fees and mechanisms. This count is not a claim that every conceivable Cartesian combination was trained. Missing, insufficient and economically invalid comparisons remain explicit instead of being filled with zeros.

## How to inspect the evidence efficiently

1. Read the primary CE heatmap together with the economic-mechanism figure. Locate the same definition/stage/state in the 112-cell CSV and compare CE with ES5, Sharpe, capital moved and the three PnL channels.
2. Inspect absolute performance and matched differences in the full financial tables. Avoid selecting a policy solely from its highest historical Sharpe.
3. Follow annual and crisis views to check whether an apparent benefit depends on one episode. Use dated stock accounting to distinguish avoided losses from missed gains and reinvestment effects.
4. Inspect cost, covariance and K sensitivity within each declared protocol. A gain that changes sign under a different covariance estimator is conditional, not universal.
5. Read error diagnostics separately from investment outcomes. Useful error ordering does not establish positive incremental CE.
6. Inspect conditional score reassignment and adjusted confidence statements before describing information as stock-specific. Preserve the original statistical families rather than pooling later analyses.
7. Treat the temporal audit as post-selection evidence. The prospective input gate has no evaluated future outcome because required data were unavailable.

## Reproduction boundaries and completed work

The included artifact supports immediate inspection of numerical results, rebuilding a primary heatmap, and static checking of all 15 principal notebook sources. Scientific replay requires external point-in-time prices, frozen predictions, universes, covariance inputs and the notebook-specific saved ledgers. The lightweight checker does not train models or certify new scientific outcomes.

Completed reporting includes score/error diagnostics, matched Selection × Allocation mechanics, the seven-score/stage/state atlas, direct target comparisons, financial reference comparisons, fees and sensitivity, score reassignment, and stock-level economic accounting. The detailed dependency guide distinguishes experiments, reporting extensions, independent validators and the unevaluated prospective gate. These entry points should not be launched indiscriminately as one pipeline.

The main empirical lesson is conditional economic usefulness: some reweighting interventions have small positive point estimates, while stronger filtering may buy tail protection at an opportunity cost. The evidence does not support a universal Sharpe premium, a validated regime-switching strategy, or a claim that the historical sequence is an untouched holdout. Negative findings and equivalent decisions are part of the contribution.


## End-to-end paper pipeline: inputs, decisions, evidence

The pipeline has three different products: **forecasts**, **portfolio decisions**, and **validated economic evidence**. They are not interchangeable. Forecasts are frozen upstream; the principal notebooks reuse them to study reliability and portfolio decisions rather than repeatedly retraining the forecaster.

```text
Point-in-time features, eligible stocks, prices and market observations
    -> chronological Direct Return / Direct Rank forecast outputs
    -> matured-past calibration and seven operational reliability scores
    -> conventional controls + four alternative reliability placements
    -> constrained stock weights, realized H3 returns and transaction costs
    -> full OOS / annual / crisis / observed-state evaluations
    -> signed stock-level reallocation and opportunity-cost accounting
    -> paired statistical tests, reassignment and robustness checks
    -> independent content/arithmetic validation and coverage reconciliation
    -> complete CSV tables, figures, paper and anonymous review artifact
```

The following stages describe the research workflow, not a command that automatically launches all experiments. External inputs and notebook-specific source locks remain necessary.

| Stage | Operation and safeguard | Evidence produced or consumed |
|---|---|---|
| 1. Assemble the historical sequence | Align point-in-time features, eligible stocks, prices and market observations. Retain the exact signal calendar and execution prices. | External frozen input bundles and lineage manifests |
| 2. Freeze forecasts | Use chronological folds and separate Direct Return/Direct Rank target outputs. Preserve seed and fold identity. | Saved forecast/checkpoint evidence; upstream training is not included as extra notebooks in this release |
| 3. Construct reliability | Compute the four uncertainty-derived and three decision-specific scores. Fit calibration only from outcomes already matured at the decision time. | Score/error calibration and decision-specific sources |
| 4. Establish controls | Form the relevant conventional eligibility and allocation policy before applying reliability. Keep VIX overlays, budgets, caps, covariance and fee settings matched. | Same-stage no-reliability control paths |
| 5. Apply a placement | Change Selection, Allocation, Reweighting or Selection + allocation; use equal-cardinality factorial comparisons where specified. | Stock membership, constrained weights and signed weight-interaction contrasts |
| 6. Execute and account | Apply next-open to third-close H3 outcomes and the declared transaction-cost convention. Keep overlapping H3 phases distinct from daily marked-to-market series. | Actual/control return paths and absolute/difference financial metrics |
| 7. Condition on time and state | Evaluate full OOS, years, crises and the four VIX/burden states using the same eligible date masks within each comparison. | Financial tables by year, window and regime; coverage and comparability statuses |
| 8. Explain reallocation | Join signed stock-weight changes to subsequent stock returns; distinguish removed, promoted and retained names. | Active Share, turnover, concentration, gross PnL channels and named-stock wealth examples |
| 9. Challenge the findings | Compare direct targets; vary costs, K, covariance and declared policy parameters; conditionally reassign scores; respect chronological dependence and multiplicity. | Separate robustness and inference families, including negative and insignificant results |
| 10. Validate and report | Reconcile required configurations, saved evidence and reported rows. Read source/content checks separately from software syntax checks. | Independent validation notebooks, complete compact tables, publication figures and paper |

### Principal notebook routes

| Route | Entry points under `notebooks/primary/` | Use and dependency |
|---|---|---|
| Predictive validity | `forecast_error_calibration.ipynb`, `error_uncertainty_by_regime.ipynb` | Relate scores to matured forecast errors overall and by observed state |
| Target and decision design | `direct_rank_return_target_factorial.ipynb`, `decision_specific_reliability.ipynb` | Reuse frozen target outputs and past-only calibration; define compatible decision scores |
| Matched portfolio mechanisms | `equal_cardinality_selection_allocation.ipynb`, `complete_seven_score_stage_regime.ipynb` | Evaluate equal-K mechanics and the complete primary score/stage/state grid |
| Sensitivity | `selection_depth_and_sensitivity.ipynb` | Inspect the declared K, covariance and policy-parameter variations without pooling them |
| Specificity and robustness reporting | `conditional_score_reassignment.ipynb`, `seven_score_shuffle_covariance.ipynb`, `shuffle_sharpe_return_reporting.ipynb` | Reuse validated policy evidence and preserve each registered comparison family |
| Temporal evidence | `post_selection_temporal_audit.ipynb`, `prospective_holdout_input_gate.ipynb` | Separate historical post-selection assessment from an unevaluated fresh-period gate |
| Independent checks | `independent_completion_validation.ipynb`, `independent_seven_score_validation.ipynb`, `independent_specificity_validation.ipynb` | Check exact saved evidence after its corresponding execution; source presence alone is not a scientific PASS |

These routes account for exactly **15 principal notebooks**. Some reporting routes consume results from earlier experiments; running them does not generate missing upstream data. The prospective gate is deliberately included even though future performance was not evaluated: it documents the requirements that prevented an unsupported holdout claim.

### What each evidence layer can establish

1. **Predictive validity:** whether a score orders subsequent forecast error, conditional on its definition and observed state. It does not establish profitability.
2. **Decision faithfulness:** whether stock membership and weights respond as the intervention intends. It does not establish useful new information.
3. **Economic accounting:** whether the realized policy/control paths differ in mean return, CE, ES5, Sharpe, Sortino and implementation intensity; which stock-weight channels contribute to the gap.
4. **Statistical evidence:** whether a paired temporal contrast survives its declared uncertainty and multiplicity treatment. A positive estimate, heatmap cell or bold number alone is insufficient.
5. **Generalization:** whether effects persist across declared sensitivity settings and genuinely new observations. Historical sensitivity is available; untouched prospective performance is not.

### Completed work versus unavailable evidence

| Item | Reporting status and boundary |
|---|---|
| Seven-score × four-placement × four-state primary atlas | Reported: 112 cells under the explicitly labeled common primary setting |
| Financial metrics and matched controls | Reported at available target/seed/cost/year/state granularity in the expanded master tables |
| Direct Rank versus Direct Return | Reported in the matched Top-10 equal-weight study and a separate constrained-MVO study; not a pooled universal target ranking |
| Economic weight interpretation | Reported through signed changes, removed/promoted/retained PnL and named-stock examples; no causal explanation of individual optimizer intent |
| Cost, covariance and parameter robustness | Reported under the settings actually tested; untested Cartesian combinations are not implied |
| Conditional score reassignment | Reported with the corresponding chronological statistical families; adjusted universal economic superiority is not established |
| Supporting adjusted tail-rejection counts | An unresolved discrepancy remains in a supporting family; not used to assert a confirmed utility premium |
| Untouched future holdout | Not evaluated: required point-in-time inputs and matured outcomes were unavailable |
| Full reproduction from this repository alone | Not claimed: raw licensed inputs and large upstream checkpoints are external |

### Result navigation and research questions

Start with `COMPACT_112_CELLS_ALL_NINE_METRICS.csv` for the three-axis economic question. Use the expanded primary table to inspect the same cells at greater detail. Open the compressed economic atlas and absolute financial tables for seed, cost, year and target detail. `STOCK_WEIGHT_PNL_BY_REGIME.csv` and the removed/promoted/retained summary address where capital moved and what followed. The equal-K and weight-interaction tables address nonadditive decision mechanics. Error-decile tables address predictive validity, not portfolio profit.

For the paper's strongest contribution, read these layers together: a reliability score can order errors, change a decision faithfully, reduce downside exposure, and still lower CE because removed or reduced stocks earn returns that replacement capital does not recover. Conversely, a modest reweighting can preserve profitable eligibility while changing risk exposure. Both are empirical accounting explanations, not causal claims or instructions to trade.

The design and interpretation guide is in [the paper walkthrough](docs/PAPER_WALKTHROUGH.md). Input requirements are in [the external-input contract](docs/INPUTS.md), units and signs in [the result guide](docs/RESULTS.md), and exact primary settings in [the common-design specification](specs/common_design.json).


## Reading the heatmaps without confusing objectives

The full primary atlas was checked cell by cell against its 112-row source. Membership Selection is a decision null: Active Share and all matched economic differences are zero across the four states, while its joint metrics equal Allocation alone. A new formula or placement need not create a new investment decision.

Epistemic Reweight has positive CE in all four states, but ES5 changes are -4.25/+0.70/-1.80/+5.35 H3 bp. Its utility benefit is not uniform tail protection. Boundary Reweight in the high/high state has +0.23 bp CE, -29.32 bp ES5 and -0.025 Sharpe: objective choice changes the interpretation even within one heatmap cell. Total joint placement improves ES5 but loses CE in all four states; Total Allocation in high/high instead has +0.94 bp CE and +21.65 bp ES5. Eligibility changes can introduce an opportunity cost that allocation-only adjustments avoid.

These are descriptive point estimates, not a validated regime-selection rule. Rounded zeros are distinguished from exact nulls using the underlying table. Turnover is absolute policy L1 target-weight rotation, whereas Active Share compares policy with control; positive turnover can coexist with zero Active Share. Read exact metrics and the separate inference families before claiming superiority.
