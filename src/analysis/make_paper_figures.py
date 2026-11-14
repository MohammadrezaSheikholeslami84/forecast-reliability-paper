from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
COLLECTED = ROOT / "collected"
OUT = ROOT / "final" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def heatmap(ax, values, row_labels, column_labels, title, fmt=".2f", cmap="RdBu_r", center=0):
    array = np.asarray(values, dtype=float)
    bound = np.nanmax(np.abs(array - center))
    image = ax.imshow(array, aspect="auto", cmap=cmap, vmin=center - bound, vmax=center + bound)
    ax.set_xticks(range(len(column_labels)), column_labels, rotation=25, ha="right")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_title(title, loc="left", weight="bold")
    for i in range(array.shape[0]):
        for j in range(array.shape[1]):
            ax.text(j, i, format(array[i, j], fmt), ha="center", va="center", fontsize=8)
    return image


r11 = pd.read_csv(
    COLLECTED / "r11" / "AI4TS27_R11_EQUAL_K_FACTORIAL" / "R11_FACTORIAL_FINANCIAL_METRICS.csv"
)
r12_boot = pd.read_csv(
    COLLECTED / "r12" / "AI4TS27_R12_TARGET_RELIABILITY" / "R12_MATCHED_TARGET_BLOCK_BOOTSTRAP.csv"
)
r14 = pd.read_csv(
    COLLECTED
    / "r14v5"
    / "AI4TS27_R14_DEPTH_BASELINES_SENSITIVITY"
    / "R14_FINANCIAL_METRICS_ALL_REGIMES.csv"
)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)

# A — Reliability definition × placement, matched to the VIX-only control.
definitions = ["SIGMA_A", "SIGMA_E", "SIGMA_T", "U_RET_Q75"]
cells = ["S1_A0", "S0_A1", "S1_A1"]
subset = r11[(r11["scope"] == "FULL_OOS") & (r11["regime"] == "ALL") & (r11["vix_policy"] == 1)]
matrix = []
for definition in definitions:
    group = subset[subset["definition"] == definition].set_index("cell")
    baseline = group.loc["S0_A0", "ce_gamma2"]
    matrix.append([(group.loc[cell, "ce_gamma2"] - baseline) * 1e4 for cell in cells])
image = heatmap(
    axes[0, 0],
    matrix,
    ["Aleatoric", "Epistemic", "Total", "Calibrated Q75"],
    ["Selection", "Allocation", "Both"],
    "A  Reliability × decision stage: ΔCE vs VIX-only (bp)",
)
fig.colorbar(image, ax=axes[0, 0], shrink=0.75, label="ΔCE (bp)")

# B — Rank minus Return, matched block-bootstrap intervals.
placements = ["CONTROL", "SELECTION_ONLY", "ALLOCATION_ONLY", "BOTH"]
metrics = ["MEAN_H3", "CE_GAMMA2", "ES5"]
colors = {"MEAN_H3": "#1f77b4", "CE_GAMMA2": "#2ca02c", "ES5": "#d62728"}
panel = r12_boot[(r12_boot["regime"] == "ALL") & (r12_boot["reliability_class"] == "CALIBRATED_Q75")]
offsets = {"MEAN_H3": -0.18, "CE_GAMMA2": 0.0, "ES5": 0.18}
for metric in metrics:
    group = panel[panel["metric"] == metric].set_index("placement").reindex(placements)
    x = np.arange(len(placements)) + offsets[metric]
    point = group["rank_minus_return"].to_numpy() * 1e4
    low = group["ci_low"].to_numpy() * 1e4
    high = group["ci_high"].to_numpy() * 1e4
    axes[0, 1].errorbar(
        x,
        point,
        yerr=np.vstack([point - low, high - point]),
        fmt="o",
        capsize=3,
        color=colors[metric],
        label=metric.replace("_", " "),
    )
axes[0, 1].axhline(0, color="black", lw=0.8)
axes[0, 1].set_xticks(range(len(placements)), ["Control", "Selection", "Allocation", "Both"])
axes[0, 1].set_ylabel("Rank − Return (bp)")
axes[0, 1].set_title("B  Direct Rank vs Direct Return (95% block-bootstrap CI)", loc="left", weight="bold")
axes[0, 1].legend(frameon=False, ncol=3, fontsize=8)

# C — Full-sample economic frontier across depth and baseline policies.
all_scope = r14[r14["regime"] == "ALL"].copy()
family_colors = {"BASELINE": "#4c78a8", "DEPTH": "#f58518"}
for family, group in all_scope.groupby("family"):
    axes[1, 0].scatter(
        group["es5"] * 1e4,
        group["mean_h3"] * 1e4,
        c=family_colors[family],
        label=family.title(),
        s=30 + 220 * np.clip(group["sharpe"] - 0.9, 0, None),
        alpha=0.75,
        edgecolor="white",
        linewidth=0.5,
    )
labels = [
    "BASELINE_STANDARD_MVO",
    "BASELINE_ETCIL_INSPIRED",
    "DEPTH_K12_LOW_EPI",
    "DEPTH_K15_RETURN_TOPK",
    "BASELINE_OURS_TOTAL",
]
for label in labels:
    row = all_scope[all_scope["policy"] == label].iloc[0]
    short = {
        "BASELINE_STANDARD_MVO": "Standard MVO",
        "BASELINE_ETCIL_INSPIRED": "Etcil-inspired",
        "DEPTH_K12_LOW_EPI": "K12 Low-Epi",
        "DEPTH_K15_RETURN_TOPK": "K15 Return",
        "BASELINE_OURS_TOTAL": "Ours Total",
    }[label]
    axes[1, 0].annotate(short, (row["es5"] * 1e4, row["mean_h3"] * 1e4), xytext=(4, 4), textcoords="offset points", fontsize=8)
axes[1, 0].set_xlabel("ES5 (bp; right is safer)")
axes[1, 0].set_ylabel("Mean H3 return (bp)")
axes[1, 0].set_title("C  Economic frontier: return vs tail risk", loc="left", weight="bold")
axes[1, 0].legend(frameon=False)

# D — Regime dependence for the most relevant matched policies.
regimes = [
    "HIGH_VIX_HIGH_BURDEN",
    "HIGH_VIX_LOW_BURDEN",
    "LOW_VIX_HIGH_BURDEN",
    "LOW_VIX_LOW_BURDEN",
]
policies = [
    "DEPTH_K12_LOW_EPI",
    "DEPTH_K15_RETURN_TOPK",
    "BASELINE_ETCIL_INSPIRED",
    "BASELINE_STANDARD_MVO",
    "BASELINE_OURS_TOTAL",
]
matrix = []
for regime in regimes:
    group = r14[r14["regime"] == regime].set_index("policy")
    matrix.append([group.loc[policy, "sharpe"] for policy in policies])
array = np.asarray(matrix)
image = axes[1, 1].imshow(array, aspect="auto", cmap="viridis")
axes[1, 1].set_xticks(
    range(len(policies)),
    ["K12 Low-Epi", "K15 Return", "Etcil", "Standard MVO", "Ours Total"],
    rotation=25,
    ha="right",
)
axes[1, 1].set_yticks(
    range(len(regimes)),
    ["High VIX / High burden", "High VIX / Low burden", "Low VIX / High burden", "Low VIX / Low burden"],
)
for i in range(array.shape[0]):
    for j in range(array.shape[1]):
        axes[1, 1].text(j, i, f"{array[i, j]:.2f}", ha="center", va="center", color="white" if array[i, j] < 1.25 else "black", fontsize=8)
axes[1, 1].set_title("D  Sharpe is regime-dependent", loc="left", weight="bold")
fig.colorbar(image, ax=axes[1, 1], shrink=0.75, label="Sharpe")

fig.suptitle(
    "Forecast reliability creates conditional risk-management value, not a universal alpha gain",
    fontsize=14,
    weight="bold",
)
fig.savefig(OUT / "FIG_MAIN_PAPER_RELIABILITY_DECISION_REGIME.png", dpi=320, bbox_inches="tight")
fig.savefig(OUT / "FIG_MAIN_PAPER_RELIABILITY_DECISION_REGIME.pdf", bbox_inches="tight")
plt.close(fig)

print(OUT / "FIG_MAIN_PAPER_RELIABILITY_DECISION_REGIME.png")
