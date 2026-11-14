# Result tables and units

- `COMPACT_112_CELLS_ALL_NINE_METRICS.csv`: seven definitions × four placements × four VIX/burden states, Direct Return, common K=15, VIX scaling on, fixed 6-bp fees. Contains ΔCE/ΔES5 in H3 bp, ΔSortino, ΔSharpe, Active Share, turnover and three signed gross PnL channels.
- `PRIMARY_ALL_SEVEN_FOUR_PLACEMENTS_FOUR_REGIMES.csv`: expanded primary-cell table.
- `MASTER_RELIABILITY_PLACEMENT_REGIME_ECONOMIC_ATLAS.csv.gz`: complete available target/definition/stage/seed/fee/year/state financial and mechanism atlas.
- `ALL_POLICY_FINANCIAL_METRICS_BY_YEAR_REGIME.csv.gz`: absolute policy/control financial metrics and matched differences, including Sharpe, Sortino, ES5, mean return, volatility, annualized phase return, cumulative return and drawdown.
- Other CSVs preserve harmonized comparisons, K sensitivities, weight interactions, score/error diagnostics and stock PnL summaries.

In the full tables, unprefixed financial columns describe the actual policy; `_control` columns describe its matched control; `delta_*` is actual minus control. Decimal return metrics multiply by 10,000 for H3 bp; cumulative return and drawdown multiply by 100 for percent/percentage-point changes. The compact 112-cell table already uses its labeled bp/percent units. Do not rescale it twice.

Higher ES5 return is favorable; positive-loss CVaR95 is its negative and not independent confirmation. Activity columns do not have a universally favorable direction. Gross stock PnL and net portfolio performance differ by fees and explicit accounting residuals. Noncontiguous state samples have no investable compounded path; preserve their `NOT_COMPARABLE` statuses. Never fill them with synthetic returns or zeros.

The paper can show compact views without printing every repeated row. The machine-readable files retain positive, negative and insufficient/non-comparable results. The original registered robustness and bootstrap families remain separate from later exploratory analyses.
