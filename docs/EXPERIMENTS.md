# Core experiment and dependency guide

| Source | Purpose | Required stage |
|---|---|---|
| `forecast_error_calibration.ipynb` | Gaussian error/calibration diagnostics | Frozen forecasts and matured outcomes |
| `equal_cardinality_selection_allocation.ipynb` | Equal-K Selection × Allocation mechanism | Same-date frozen forecasts, prices, covariance and controls |
| `direct_rank_return_target_factorial.ipynb` | Direct Rank/Return comparison | Matched target outputs and past-only calibration |
| `decision_specific_reliability.ipynb` | Membership, boundary and downside definitions | Matched target inputs |
| `complete_seven_score_stage_regime.ipynb` | Common seven-score/stage/state completion | Saved decision-specific outputs plus the same frozen inputs |
| `selection_depth_and_sensitivity.ipynb` | K, covariance and policy-parameter sensitivity | Its declared frozen protocol; do not pool K settings |
| `error_uncertainty_by_regime.ipynb` | Score/error diagnostics by observed state | Frozen predictions and outcomes |
| `conditional_score_reassignment.ipynb` | Information-specificity control | Exact policy replay with its matching covariates |
| `seven_score_shuffle_covariance.ipynb` | Seven-score shuffle/covariance tables | Validated saved policies and frozen statistical families |
| `shuffle_sharpe_return_reporting.ipynb` | Additional absolute/difference reporting | Accepted shuffle results |
| `post_selection_temporal_audit.ipynb` | Frozen historical temporal audit | Existing inspectable data; not independent confirmation |
| `prospective_holdout_input_gate.ipynb` | Fresh-period eligibility gate | **Not evaluated**: required point-in-time inputs were unavailable |
| `independent_*_validation.ipynb` | Independent arithmetic/content validation | Exact saved execution evidence |

Only the principal notebooks above are included. Upstream training and historical exploratory notebooks remain in a separate local archive rather than this submission repository. The required research modules and external-input contracts are supplied. Compare results using the paper's matched-design definitions, not a notebook title.

A clean source file does not itself establish a scientific PASS. Preserve numerical and statistical validation separately. Model training, cloud submission and bulk collection are never launched by this repository's review checker.
