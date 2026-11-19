# Direct three-axis conditional contrasts

These exploratory analyses use the existing primary K=15, fixed-6-bp, VIX-aware H3 return paths and original state masks. No forecaster training or portfolio reoptimization was performed.

- `all_112_baseline_cells_reconstructed.csv`: all seven scores × four stages × four states, with original CE/ES5 reconstruction.
- `all_140_scope_baseline_cells_reconstructed_long.csv`: 280 endpoint estimates including the full window.
- `all_conditional_contrasts.csv`: 1,344 descriptive conditional comparisons.
- `interactions_full_precision.csv`: 4,032 descriptive two-way/three-way contrasts. These are not 4,032 inferential tests.
- `FOCUSED_HYPOTHESES.csv`: registered contrast definitions for the separate post-inspection family.
- `focused_26_endpoint_inference.csv`: 13 focused comparisons × CE/ES5, paired circular bootstrap with 9,999 common draws and joint two-sided Romano–Wolf stepdown.
- `block_length_sensitivity.csv`: the same 26 endpoints at 10/20/40-date blocks (78 rows).
- `WEIGHT_EQUIVALENCE_BY_STATE.csv` and `equivalence_groups.json`: actual weight-equivalence checks; equivalent labels do not constitute independent confirmations.
- `INDEPENDENT_VALIDATION.json` and `DETERMINISTIC_TESTS.csv`: independent reconstruction checks and numerical tolerances.
- `DATA_PROVENANCE.csv`: input basenames, roles, sizes and hashes; local account paths are omitted.

The direct LL Total Both-minus-Allocation ES5 contrast is +14.9515 H3 bp, pointwise basic 95% interval [8.4064, 21.6520], RW26 p=0.0020. It remains supported at all three block lengths. The CE difference is unresolved. No focused definition/state heterogeneity or interaction endpoint rejects. The targeted three-way CE/ES5 adjusted p-values are 0.7204/0.6041. These results are exploratory on the previously inspected 2019–2025 history, not an independent holdout.

Manuscript mapping: Results paragraph on direct stage comparisons (page 4), error-ordering interpretation (page 5), Conclusion (page 7), Appendix Table 7F (page 17), and Appendix section H (page 13). This directory supplements the existing complete evidence archive; no prior archive file is removed or replaced. Only the existing 15 principal notebooks are retained.
