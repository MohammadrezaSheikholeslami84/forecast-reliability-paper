# Decision equivalence audit

Source: immutable primary R21 weights, all1566dates, three seeds, four placements. No models retrained and no portfolios replayed.

At absolute weight tolerance1e-12, six global score groups remain: Aleatoric; Epistemic; Total/DownsideQ75; CalibratedQ75; MembershipRisk; BoundaryInstability. Therefore the unconditional statement seven labels are four decisions is unsupported under exact numerical equivalence.

Exact mathematical equivalence under an operator must be distinguished from finite-tolerance optimizer differences, quantile floors, eligibility ties, positive-weight supports and cross-stage mappings. Original optimizer tolerance1e-4 is not permission to change it to force a desired group count. Membership Selection may preserve eligible order while other placements change weights.

Total versus CalibratedQ75 maximum differences by placement:
| cell            | measure_a   | measure_b      |   max_absolute_weight_difference | numerically_equal_at_1e_12   |
|:----------------|:------------|:---------------|---------------------------------:|:-----------------------------|
| SELECTION_ONLY  | TOTAL       | CALIBRATED_Q75 |                      0           | True                         |
| ALLOCATION_ONLY | TOTAL       | CALIBRATED_Q75 |                      0.000830487 | False                        |
| POST_ALLOCATION | TOTAL       | CALIBRATED_Q75 |                      0.00483763  | False                        |
| BOTH            | TOTAL       | CALIBRATED_Q75 |                      0.000830487 | False                        |

Pending: recover eligible-set identity and positive-support detail from the frozen forecast/candidate ledgers without rerunning the optimizer. The global group count above does not by itself establish six mathematically distinct economic mechanisms.