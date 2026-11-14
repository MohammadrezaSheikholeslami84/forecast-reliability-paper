from __future__ import annotations

import io
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
DELIVERABLES = Path(r"/workspace/Desktop/EODHD-DATA/deliverables")
COLLECTED = ROOT / "outputs/ai4ts27_research_completion/collected"
OUT = ROOT / "outputs/ai4ts27_research_completion/final"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

REGIMES = [
    "LOW_VIX_LOW_BURDEN",
    "LOW_VIX_HIGH_BURDEN",
    "HIGH_VIX_LOW_BURDEN",
    "HIGH_VIX_HIGH_BURDEN",
]
REGIME_SHORT = {
    "LOW_VIX_LOW_BURDEN": "Low VIX / Low burden",
    "LOW_VIX_HIGH_BURDEN": "Low VIX / High burden",
    "HIGH_VIX_LOW_BURDEN": "High VIX / Low burden",
    "HIGH_VIX_HIGH_BURDEN": "High VIX / High burden",
}


def zip_parquet(zip_name: str, member: str, columns: list[str] | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(DELIVERABLES / zip_name) as zf:
        hit = [n for n in zf.namelist() if n.endswith(member)]
        if len(hit) != 1:
            raise RuntimeError(f"Expected one {member} in {zip_name}; found {len(hit)}")
        return pd.read_parquet(io.BytesIO(zf.read(hit[0])), columns=columns)


def save(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / f"{stem}.png", dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def sortino(x: pd.Series) -> float:
    values = x.dropna().to_numpy(float)
    downside = values[values < 0]
    if not len(values) or len(downside) < 2:
        return np.nan
    dd = downside.std(ddof=1)
    return float(values.mean() / dd * np.sqrt(252 / 3)) if dd > 0 else np.nan


def max_drawdown(x: pd.Series) -> float:
    wealth = np.cumprod(1 + x.to_numpy(float))
    if not len(wealth):
        return np.nan
    return float(np.min(wealth / np.maximum.accumulate(wealth) - 1))


sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

# Full stock-level R11 ledger: this is the most complete matched three-dimensional
# mechanism experiment (definition x placement x regime).  We do not duplicate
# the control rows because their delta_weight is exactly zero by construction.
r11w = zip_parquet(
    "results (87).zip",
    "R11_EQUAL_K_FULL_WEIGHT_LEDGER.parquet",
    [
        "dt", "seed", "regime", "definition", "vix_policy", "cell", "ticker",
        "delta_weight", "uncertainty_z", "realized_h3", "classification",
    ],
)
r11w = r11w[r11w.regime.isin(REGIMES) & r11w.cell.ne("S0_A0")].copy()
r11w["pnl_delta"] = r11w.delta_weight * r11w.realized_h3
r11w["abs_delta_weight"] = r11w.delta_weight.abs()

ticker = (
    r11w.groupby(["definition", "cell", "regime", "ticker"], as_index=False)
    .agg(
        observations=("delta_weight", "size"),
        mean_delta_weight=("delta_weight", "mean"),
        mean_abs_delta_weight=("abs_delta_weight", "mean"),
        mean_pnl_delta=("pnl_delta", "mean"),
        total_pnl_delta=("pnl_delta", "sum"),
        mean_realized_h3=("realized_h3", "mean"),
        promoted_frequency=("classification", lambda s: float((s == "PROMOTED").mean())),
        removed_frequency=("classification", lambda s: float((s == "REMOVED").mean())),
    )
)
ticker.to_csv(OUT / "R11_TICKER_WEIGHT_AND_PNL_ATTRIBUTION.csv", index=False)

# Quantile response: lower reliability / higher uncertainty should change both
# error and weights if the measure is decision-relevant.  This is descriptive.
r11w["uncertainty_quintile"] = (
    r11w.groupby(["definition", "cell", "dt", "seed"])["uncertainty_z"]
    .rank(pct=True, method="average").mul(5).clip(upper=4.999999).astype(int).add(1)
)
quant = (
    r11w.groupby(["definition", "cell", "regime", "uncertainty_quintile"], as_index=False)
    .agg(
        mean_delta_weight=("delta_weight", "mean"),
        mean_abs_delta_weight=("abs_delta_weight", "mean"),
        mean_realized_h3=("realized_h3", "mean"),
        removed_frequency=("classification", lambda s: float((s == "REMOVED").mean())),
    )
)
quant.to_csv(OUT / "R11_UNCERTAINTY_QUINTILE_WEIGHT_RESPONSE.csv", index=False)

# Existing compact financial and mechanism summaries.
r11m = pd.read_csv(COLLECTED / "r11/AI4TS27_R11_EQUAL_K_FACTORIAL/R11_FACTORIAL_FINANCIAL_METRICS.csv")
r11p = pd.read_csv(COLLECTED / "r11/AI4TS27_R11_EQUAL_K_FACTORIAL/R11_PNL_ATTRIBUTION_BY_REGIME.csv")
with zipfile.ZipFile(DELIVERABLES / "results (85).zip") as zf:
    r09_member = [n for n in zf.namelist() if n.endswith("GAUSSIAN_ERROR_VALIDITY_AND_SLOPES.csv")]
    if len(r09_member) != 1:
        raise RuntimeError("R09 reliability-validity table is missing or ambiguous")
    r09 = pd.read_csv(zf.open(r09_member[0]))
r14m = pd.read_csv(COLLECTED / "r14v5/AI4TS27_R14_DEPTH_BASELINES_SENSITIVITY/R14_FINANCIAL_METRICS_ALL_REGIMES.csv")
r14a = pd.read_csv(COLLECTED / "r14v5/AI4TS27_R14_DEPTH_BASELINES_SENSITIVITY/R14_REMOVED_PROMOTED_ATTRIBUTION.csv")
r14r = pd.read_parquet(COLLECTED / "r14v5/AI4TS27_R14_DEPTH_BASELINES_SENSITIVITY/R14_DATED_POLICY_RETURNS.parquet")

# Harmonized R14 risk metrics missing from the compact CSV are derived directly
# from the complete dated return path; no model or portfolio is rerun.
r14r["dt"] = pd.to_datetime(r14r.dt)
r14risk = []
for policy, g in r14r.groupby("policy"):
    z = g.groupby(["dt", "phase"], as_index=False).net_h3_turnover.mean().sort_values("dt")
    x = z.net_h3_turnover
    phase_sortino = [sortino(p.net_h3_turnover) for _, p in z.groupby("phase")]
    phase_drawdown = [max_drawdown(p.sort_values("dt").net_h3_turnover) for _, p in z.groupby("phase")]
    r14risk.append(
        {
            "policy": policy,
            "sortino": float(np.nanmean(phase_sortino)),
            "max_drawdown_replayed": float(np.nanmin(phase_drawdown)),
            "var5": float(x.quantile(0.05)),
            "positive_frequency": float((x > 0).mean()),
        }
    )
r14risk = pd.DataFrame(r14risk)
r14risk.to_csv(OUT / "R14_DERIVED_PATH_RISK_METRICS.csv", index=False)

# Figure 1: economic mechanism atlas.
fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))

# A: uncertainty-error validity (paper-style compact bar chart).
ax = axes[0, 0]
valid = r09[r09.group.eq("FULL_OOS_ALL_RECORDS")].copy() if "group" in r09 else r09.copy()
rho_col = next(c for c in valid.columns if "spearman" in c.lower() and "partial" not in c.lower())
name_col = "definition" if "definition" in valid else ("reliability" if "reliability" in valid else ("measure" if "measure" in valid else valid.columns[0]))
vplot = valid.groupby(name_col, as_index=False)[rho_col].mean().sort_values(rho_col)
ax.barh(vplot[name_col], vplot[rho_col], color=sns.color_palette("crest", len(vplot)))
ax.axvline(0, color="black", lw=.8)
ax.set(title="A. Reliability validity", xlabel="Spearman(reliability/uncertainty, |error|)", ylabel="")

# B: uncertainty quintile -> absolute weight response, combined policy.
ax = axes[0, 1]
q = quant[quant.cell.eq("S1_A1")].groupby(["uncertainty_quintile", "regime"], as_index=False).mean(numeric_only=True)
for reg in REGIMES:
    part = q[q.regime.eq(reg)]
    ax.plot(part.uncertainty_quintile, part.mean_abs_delta_weight * 100, marker="o", label=REGIME_SHORT[reg])
ax.set(title="B. Uncertainty → weight response", xlabel="Uncertainty quintile (low → high)", ylabel="Mean |Δ weight| (pp)", xticks=range(1, 6))
ax.legend(fontsize=7, frameon=False)

# C: removal frequency by quintile and regime.
ax = axes[0, 2]
rem = q.pivot(index="regime", columns="uncertainty_quintile", values="removed_frequency").reindex(REGIMES)
sns.heatmap(rem * 100, annot=True, fmt=".1f", cmap="magma", cbar_kws={"label": "Removed (%)"}, ax=ax)
ax.set_yticklabels([REGIME_SHORT[x] for x in rem.index], rotation=0)
ax.set(title="C. Removal rises with uncertainty", xlabel="Uncertainty quintile", ylabel="")

# D: economic contribution from removed/promoted/retained stocks.
ax = axes[1, 0]
p = r11p[r11p.regime.isin(REGIMES)].copy()
p["policy"] = p.definition + "/" + p.cell
best = p.groupby("policy").gross_pnl_contribution.apply(lambda x: float(np.abs(x).sum())).nlargest(10).index
ph = p[p.policy.isin(best)].pivot_table(index="policy", columns="classification", values="gross_pnl_contribution", aggfunc="mean") * 1e4
ph = ph.reindex(columns=[c for c in ["REMOVED", "PROMOTED", "RETAINED"] if c in ph])
sns.heatmap(ph, center=0, cmap="vlag", annot=True, fmt=".2f", cbar_kws={"label": "Mean PnL contribution (bp)"}, ax=ax)
ax.set(title="D. Who created/lost the economic value?", xlabel="Stock class", ylabel="Reliability / placement")

# E: selected R14 policies across a broader risk vocabulary.
ax = axes[1, 1]
all14 = r14m[r14m.regime.eq("ALL")].merge(r14risk, on="policy", how="left")
want = [
    "BASELINE_STANDARD_MVO", "BASELINE_ETCIL_INSPIRED", "DEPTH_K12_EPI_LCB",
    "DEPTH_K15_EPI_LCB", "DEPTH_K15_RETURN_TOPK", "OURS_TOTAL",
]
rh = all14[all14.policy.isin(want)].set_index("policy")
cols = ["sharpe", "sortino", "ce_gamma2", "es5", "drawdown", "volatility"]
z = rh[cols].copy()
for c in ["es5", "drawdown", "volatility"]:
    z[c] = -z[c] if c != "volatility" else -z[c]
z = (z - z.mean()) / z.std(ddof=0).replace(0, np.nan)
z.columns = ["Sharpe", "Sortino", "CE", "Tail safety", "DD safety", "Low vol"]
sns.heatmap(z, center=0, cmap="RdYlGn", annot=True, fmt=".1f", cbar_kws={"label": "Within-metric z-score"}, ax=ax)
ax.set(title="E. Multi-risk profile (higher is better)", xlabel="", ylabel="")

# F: R14 promoted-minus-removed realized return by regime.
ax = axes[1, 2]
a = r14a[r14a.regime.isin(REGIMES) & r14a.classification.isin(["PROMOTED", "REMOVED"])].copy()
aw = a.pivot_table(index=["policy", "regime"], columns="classification", values="mean_realized_h3").reset_index()
aw["promoted_minus_removed_bp"] = (aw.PROMOTED - aw.REMOVED) * 1e4
top_policies = aw.groupby("policy").promoted_minus_removed_bp.apply(lambda x: float(np.abs(x).mean())).nlargest(8).index
ah = aw[aw.policy.isin(top_policies)].pivot(index="policy", columns="regime", values="promoted_minus_removed_bp").reindex(columns=REGIMES)
sns.heatmap(ah, center=0, cmap="vlag", annot=True, fmt=".1f", cbar_kws={"label": "Promoted − removed realized H3 (bp)"}, ax=ax)
ax.set_xticklabels([REGIME_SHORT[x] for x in ah.columns], rotation=30, ha="right")
ax.set(title="F. Opportunity cost varies by regime", xlabel="", ylabel="")

save(fig, "FIG_ECONOMIC_MECHANISM_AND_RISK_ATLAS")

# Figure 2: named-stock weight and PnL atlas.  Ranking is based only on mean
# absolute matched weight response, then every regime is shown for those names.
combined = ticker[ticker.cell.eq("S1_A1")].copy()
top_tickers = combined.groupby("ticker").mean_abs_delta_weight.mean().nlargest(20).index
named = combined[combined.ticker.isin(top_tickers)]
weight_h = named.pivot_table(index="ticker", columns="regime", values="mean_delta_weight", aggfunc="mean").reindex(index=top_tickers, columns=REGIMES)
pnl_h = named.pivot_table(index="ticker", columns="regime", values="mean_pnl_delta", aggfunc="mean").reindex(index=top_tickers, columns=REGIMES)

fig, axes = plt.subplots(1, 2, figsize=(14.5, 9))
sns.heatmap(weight_h * 100, center=0, cmap="vlag", annot=True, fmt=".2f", cbar_kws={"label": "Mean Δ weight (pp)"}, ax=axes[0])
axes[0].set(title="A. Which stocks changed weight?", xlabel="Market regime", ylabel="Ticker")
sns.heatmap(pnl_h * 1e4, center=0, cmap="vlag", annot=True, fmt=".3f", cbar_kws={"label": "Mean matched PnL contribution per observation (bp)"}, ax=axes[1])
axes[1].set(title="B. Economic contribution of those changes", xlabel="Market regime", ylabel="")
for ax in axes:
    ax.set_xticklabels([REGIME_SHORT[x] for x in REGIMES], rotation=35, ha="right")
save(fig, "FIG_NAMED_STOCK_WEIGHT_AND_PNL_ATLAS")

# Figure 3: compact equity-curve comparison across the full OOS period and the
# prespecified stress windows.  The complete dated ledger remains authoritative;
# these five policies are fixed representatives rather than ex-post winners.
representative = [
    "BASELINE_STANDARD_MVO",
    "BASELINE_ETCIL_INSPIRED",
    "DEPTH_K12_EPI_LCB",
    "DEPTH_K15_EPI_LCB",
    "DEPTH_K15_RETURN_TOPK",
]
curves = (
    r14r[r14r.policy.isin(representative)]
    .groupby(["policy", "dt", "phase"], as_index=False).net_h3_turnover.mean()
    .query("phase == 0")
    .sort_values(["policy", "dt"])
)
windows = {
    "A. Full OOS (2019–2025), non-overlapping H3 phase 0": np.ones(len(curves), dtype=bool),
    "B. Calendar year 2020, phase 0": curves.dt.dt.year.eq(2020).to_numpy(),
    "C. COVID crash (2020-02-20 to 2020-03-24), phase 0": curves.dt.between("2020-02-20", "2020-03-24").to_numpy(),
    "D. Calendar year 2022, phase 0": curves.dt.dt.year.eq(2022).to_numpy(),
}
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
for ax, (title, mask) in zip(axes.flat, windows.items()):
    part = curves.loc[mask].copy()
    for policy, g in part.groupby("policy"):
        g = g.sort_values("dt")
        wealth = (1 + g.net_h3_turnover).cumprod()
        ax.plot(g.dt, wealth, lw=1.5, label=policy)
    ax.set(title=title, ylabel="Cumulative wealth")
    ax.legend(fontsize=7, frameon=False)
fig.autofmt_xdate(rotation=25)
save(fig, "FIG_R14_EQUITY_CURVES_FULL_OOS_COVID_2020_2022")

print("WROTE", OUT / "R11_TICKER_WEIGHT_AND_PNL_ATTRIBUTION.csv")
print("WROTE", OUT / "R11_UNCERTAINTY_QUINTILE_WEIGHT_RESPONSE.csv")
print("WROTE", OUT / "R14_DERIVED_PATH_RISK_METRICS.csv")
print("WROTE", FIG / "FIG_ECONOMIC_MECHANISM_AND_RISK_ATLAS.png")
print("WROTE", FIG / "FIG_NAMED_STOCK_WEIGHT_AND_PNL_ATLAS.png")
print("WROTE", FIG / "FIG_R14_EQUITY_CURVES_FULL_OOS_COVID_2020_2022.png")
