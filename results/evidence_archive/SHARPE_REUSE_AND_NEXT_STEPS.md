# Sharpe: existing evidence and defensible next steps

## What was checked

All 176 distinct archived files with notebook extensions were text-inspected for Deflated Sharpe, Probabilistic Sharpe, effective-trial and DSR implementations. Valid JSON files were inspected cell by cell; malformed/non-JSON exports were searched as text and are not certified as executable notebooks. The accompanying JSON records these counts. No matching implementation was found. ZIP_DEFLATED is a compression constant, not a Sharpe statistic; those lexical false positives were excluded. This bounded audit is not a claim that every possible external file or unsupplied run has been searched.

The historical table totals 5,846 nominal configurations: 1,066 Direct Rank H1 configurations, four mapped-score/horizon groups of 1,186 each, and 36 Gaussian H3 configurations from a separate experiment. Their counts, average Sharpe and numbers above MVO do not establish a common comparable trial distribution or an exact selection map to the frozen primary forecaster.

## Results that can already be reused

1. Exact-primary covariance sensitivity reports Epistemic Reweighting DeltaSharpe approximately+0.0261 under Ledoit–Wolf,−0.00249 under EWMA,+0.0233 under OAS and+0.0208 under sample covariance. These are estimator-matched point estimates, not search-deflated significance.
2. The earlier conditional-score-reassignment study reports Epistemic Reweighting Sharpe1.004 and actual-minus-mean-of99-reassignments DeltaSharpe+0.021, with Holm-adjusted p=1.000; cumulative-return difference is+4.20 percentage points. See original T23 and its exact caption/protocol. This is a specificity comparison against reassigned scores, not a comparison with the primary no-reliability control and not a Deflated Sharpe test.
3. The2025 post-selection audit has exploratory paired mean/CE/ES5 inference. Its test family is not a selection-adjusted Sharpe result and2025 is not relabeled as an untouched independent holdout.

## What can be improved without training another forecaster

A paired chronological bootstrap of DeltaSharpe for the original common-K15 policies is computationally feasible from the already saved dated policy/control paths. It should preserve phase assignment, common dates, seed aggregation and state labels, with a declared joint comparison family and time-dependence handling. It would answer uncertainty about matched risk-adjusted differences. It would NOT correct the upstream5846-configuration search. Such a new endpoint family must be predeclared and reported separately from the completed CE/ES5 family; it must not inherit its Romano–Wolf p-values.

A historical DSR requires a defensible trial-performance distribution, a justified selection benchmark/count assumption, selected-path Sharpe/skewness/kurtosis/sample convention, and the relationship between that search and the frozen forecaster. Full cross-trial return paths are useful for dependence/effective-trial estimation, but a literal nominal count alone is insufficient. A sensitivity under explicitly assumed independent trial counts could be labeled hypothetical; it cannot be represented as the recovered empirical correction.

No further experiment was run during this closing source audit. The manuscript uses the supervisor’s explicitly allowed alternative: the reported Sharpe ratios are not deflated and no selection-bias haircut has been applied. Missing historical selection provenance cannot be repaired by retraining or starting another sweep.
