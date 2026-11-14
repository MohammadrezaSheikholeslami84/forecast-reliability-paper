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

The second command rebuilds a seven-definition/four-stage/four-state CE figure from the included **112-cell** table. It does not retrain a model, optimize new portfolios, or substitute software tests for scientific validation. Full financial and stock accounting tables are supplied as compressed CSV; see [`docs/RESULTS.md`](docs/RESULTS.md).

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

This release contains no original Git history. Do not publish local bindings, original provenance maps, credentials or raw output logs. The anonymous review URL must be generated and independently inspected before it is inserted in the paper. The GitHub owner's identity is not made anonymous merely by renaming this repository. Third-party scholarly attributions and template notices are retained.
