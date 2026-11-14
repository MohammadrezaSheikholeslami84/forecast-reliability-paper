from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
COLLECTED = ROOT / "collected"
OUT = ROOT / "final"
OUT.mkdir(parents=True, exist_ok=True)
DELIVERABLES = Path(r"/workspace\Desktop\EODHD-DATA\deliverables")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def es5(values: np.ndarray) -> float:
    ordered = np.sort(np.asarray(values, dtype=float))
    return float(ordered[: max(1, int(np.ceil(0.05 * len(ordered))))].mean())


def financial_metrics(values: np.ndarray, phase: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    phase = np.asarray(phase, dtype=int)
    sharpes: list[float] = []
    sortinos: list[float] = []
    for p in (0, 1, 2):
        sample = values[phase == p]
        sharpes.append(np.sqrt(84) * sample.mean() / max(sample.std(ddof=1), 1e-15))
        downside = sample[sample < 0]
        sortinos.append(
            np.sqrt(84) * sample.mean() / max(downside.std(ddof=1), 1e-15)
            if len(downside) > 1
            else np.nan
        )
    wealth = np.cumprod(1 + values)
    return {
        "n_dates": len(values),
        "mean_h3": float(values.mean()),
        "ce_gamma2": float(values.mean() - values.var()),
        "es5": es5(values),
        "volatility": float(values.std(ddof=1)),
        "sharpe": float(np.mean(sharpes)),
        "sortino": float(np.nanmean(sortinos)),
        "drawdown": float(np.min(wealth / np.maximum.accumulate(wealth) - 1)),
    }


def phase_financial_metrics(values: np.ndarray, phase: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    phase = np.asarray(phase, dtype=int)
    sharpes: list[float] = []
    sortinos: list[float] = []
    drawdowns: list[float] = []
    for p in (0, 1, 2):
        sample = values[phase == p]
        sharpes.append(np.sqrt(84) * sample.mean() / max(sample.std(ddof=1), 1e-15))
        downside = sample[sample < 0]
        sortinos.append(
            np.sqrt(84) * sample.mean() / max(downside.std(ddof=1), 1e-15)
            if len(downside) > 1
            else np.nan
        )
        wealth = np.cumprod(1 + sample)
        drawdowns.append(float(np.min(wealth / np.maximum.accumulate(wealth) - 1)))
    return {
        "n_dates": len(values),
        "mean_h3": float(values.mean()),
        "ce_gamma2": float(values.mean() - values.var()),
        "es5": es5(values),
        "volatility": float(values.std(ddof=1)),
        "sharpe": float(np.mean(sharpes)),
        "sortino": float(np.nanmean(sortinos)),
        "worst_phase_drawdown": float(np.min(drawdowns)),
    }


def read_zip_parquet(zip_path: Path, suffix: str) -> pd.DataFrame:
    with ZipFile(zip_path) as archive:
        member = next(name for name in archive.namelist() if name.endswith(suffix))
        return pd.read_parquet(io.BytesIO(archive.read(member)))


def validate_user_deliverables() -> dict:
    specs = {
        "R11": {
            "zip": DELIVERABLES / "results (87).zip",
            "returns": "R11_EQUAL_K_DATED_RETURNS.parquet",
            "weights": "R11_EQUAL_K_FULL_WEIGHT_LEDGER.parquet",
            "summary": COLLECTED / "r11" / "AI4TS27_R11_EQUAL_K_FACTORIAL" / "R11_FACTORIAL_FINANCIAL_METRICS.csv",
            "expected_returns": 150336,
            "expected_weights": 3006720,
            "group": ["definition", "vix_policy", "cell"],
            "id": ["dt", "seed", "definition", "vix_policy", "cell"],
        },
        "R12": {
            "zip": DELIVERABLES / "results (84).zip",
            "returns": "R12_TARGET_RELIABILITY_DATED_RETURNS.parquet",
            "weights": "R12_TARGET_RELIABILITY_FULL_WEIGHTS.parquet",
            "summary": COLLECTED / "r12" / "AI4TS27_R12_TARGET_RELIABILITY" / "R12_ALL_FINANCIAL_METRICS.csv",
            "expected_returns": 75168,
            "expected_weights": 1503360,
            "group": ["target", "reliability", "placement"],
            "id": ["dt", "seed", "target", "reliability", "placement"],
        },
        "R13": {
            "zip": DELIVERABLES / "results (86).zip",
            "returns": "R13_DECISION_MEASURE_DATED_RETURNS.parquet",
            "weights": "R13_DECISION_MEASURE_FULL_WEIGHTS.parquet",
            "summary": COLLECTED / "r13" / "AI4TS27_R13_DECISION_RELIABILITY" / "R13_FINANCIAL_METRICS_ALL_REGIMES.csv",
            "expected_returns": 112752,
            "expected_weights": 2255040,
            "group": ["target", "measure", "cell"],
            "id": ["dt", "seed", "target", "measure", "cell"],
        },
    }
    results: dict[str, dict] = {}
    for study, spec in specs.items():
        with ZipFile(spec["zip"]) as archive:
            corrupt_member = archive.testzip()
        returns = read_zip_parquet(spec["zip"], spec["returns"])
        weights = read_zip_parquet(spec["zip"], spec["weights"])
        reported = pd.read_csv(spec["summary"])
        replay_rows: list[dict] = []
        for group_keys, group in returns.groupby(spec["group"]):
            group_keys = group_keys if isinstance(group_keys, tuple) else (group_keys,)
            base = dict(zip(spec["group"], group_keys))
            regimes = ["ALL"] + sorted(set(group["regime"]) - {"WARMUP_UNCLASSIFIED"})
            for regime in regimes:
                selected = group if regime == "ALL" else group[group["regime"] == regime]
                daily = selected.groupby(["dt", "phase"], as_index=False)["net_h3_turnover"].mean()
                replay_rows.append(
                    {
                        **base,
                        "regime": regime,
                        **phase_financial_metrics(
                            daily["net_h3_turnover"].to_numpy(), daily["phase"].to_numpy()
                        ),
                    }
                )
        replay = pd.DataFrame(replay_rows)
        if study == "R11":
            replay["scope"] = np.where(replay["regime"].eq("ALL"), "FULL_OOS", "REGIME")
            replay = replay.rename(columns={"n_dates": "n"})
            compare_keys = spec["group"] + ["scope", "regime"]
            count_column = "n"
        else:
            compare_keys = spec["group"] + ["regime"]
            count_column = "n_dates"
        merged = reported.merge(replay, on=compare_keys, suffixes=("_reported", "_replay"), validate="one_to_one")
        numeric = [
            "mean_h3",
            "ce_gamma2",
            "es5",
            "volatility",
            "sharpe",
            "sortino",
            "worst_phase_drawdown",
        ]
        max_errors = {
            column: float(np.max(np.abs(merged[f"{column}_reported"] - merged[f"{column}_replay"])))
            for column in numeric
            if f"{column}_reported" in merged
        }
        group_sums = weights.groupby(spec["id"], sort=False)["weight"].sum()
        max_budget_error = float(np.max(np.abs(group_sums - 1)))
        result = {
            "zip": str(spec["zip"]),
            "zip_sha256": sha256(spec["zip"]),
            "zip_crc_pass": corrupt_member is None,
            "return_rows": len(returns),
            "expected_return_rows": spec["expected_returns"],
            "weight_rows": len(weights),
            "expected_weight_rows": spec["expected_weights"],
            "dates": int(returns["dt"].nunique()),
            "seeds": int(returns["seed"].nunique()),
            "duplicate_return_identity_rows": int(returns.duplicated(spec["id"]).sum()),
            "duplicate_weight_identity_rows": int(weights.duplicated(spec["id"] + ["ticker"]).sum()),
            "max_budget_error": max_budget_error,
            "min_weight": float(weights["weight"].min()),
            "max_weight": float(weights["weight"].max()),
            "reported_summary_rows": len(reported),
            "replayed_summary_rows": len(replay),
            "max_absolute_financial_replay_errors": max_errors,
            "count_max_error": int(np.max(np.abs(merged[f"{count_column}_reported"] - merged[f"{count_column}_replay"]))),
        }
        if study == "R11":
            interaction = read_zip_parquet(spec["zip"], "R11_WEIGHT_INTERACTION_COMPONENTS.parquet")
            pivot_keys = ["dt", "seed", "fold_id", "phase", "regime", "definition", "vix_policy", "ticker"]
            wide = weights.pivot(index=pivot_keys, columns="cell", values="weight")
            reconstructed = wide["S1_A1"] - wide["S1_A0"] - wide["S0_A1"] + wide["S0_A0"]
            saved = interaction.set_index(pivot_keys)["weight_interaction"].reindex(reconstructed.index)
            result["interaction_rows"] = len(interaction)
            result["interaction_max_absolute_error"] = float(np.max(np.abs(reconstructed - saved)))
        tolerance = 1e-12
        result["pass"] = (
            result["zip_crc_pass"]
            and result["return_rows"] == spec["expected_returns"]
            and result["weight_rows"] == spec["expected_weights"]
            and result["dates"] == 1566
            and result["seeds"] == 3
            and result["duplicate_return_identity_rows"] == 0
            and result["duplicate_weight_identity_rows"] == 0
            and result["max_budget_error"] <= tolerance
            and result["min_weight"] >= -tolerance
            and result["max_weight"] <= 0.1001
            and result["reported_summary_rows"] == result["replayed_summary_rows"]
            and result["count_max_error"] == 0
            and max(result["max_absolute_financial_replay_errors"].values()) <= tolerance
            and (study != "R11" or result["interaction_max_absolute_error"] <= tolerance)
        )
        results[study] = result
    return results


def compact_shape_checks() -> dict:
    paths = {
        "R11": COLLECTED / "r11" / "AI4TS27_R11_EQUAL_K_FACTORIAL",
        "R12": COLLECTED / "r12" / "AI4TS27_R12_TARGET_RELIABILITY",
        "R13": COLLECTED / "r13" / "AI4TS27_R13_DECISION_RELIABILITY",
    }
    expected = {
        "R11": {
            "R11_FACTORIAL_FINANCIAL_METRICS.csv": 160,
            "R11_FACTORIAL_MAIN_AND_INTERACTION_EFFECTS.csv": 160,
            "R11_PAIRED_BLOCK_BOOTSTRAP.csv": 480,
            "R11_PNL_ATTRIBUTION_BY_REGIME.csv": 480,
        },
        "R12": {
            "R12_ALL_FINANCIAL_METRICS.csv": 80,
            "R12_MATCHED_TARGET_BLOCK_BOOTSTRAP.csv": 120,
        },
        "R13": {
            "R13_FINANCIAL_METRICS_ALL_REGIMES.csv": 120,
            "R13_PAIRED_BLOCK_BOOTSTRAP.csv": 270,
            # Only observed classification cells are reported. Missing categories are
            # structurally absent rather than fabricated as zero rows.
            "R13_OPPORTUNITY_COST_BY_REGIME.csv": 250,
            "R13_FORECAST_ERROR_VALIDITY.csv": 10,
            "R13_INCREMENTAL_INFORMATION.csv": 2,
        },
    }
    result: dict[str, dict] = {}
    for study, files in expected.items():
        checks = {}
        for name, expected_rows in files.items():
            frame = pd.read_csv(paths[study] / name)
            checks[name] = {
                "observed_rows": len(frame),
                "expected_rows": expected_rows,
                "pass": len(frame) == expected_rows,
            }
        status_path = next(paths[study].glob(f"{study}_SCIENTIFIC_VALIDATION_STATUS.json"))
        status = read_json(status_path)
        result[study] = {
            "provider_compact_status": status.get("status"),
            "files": checks,
            "pass": status.get("status", "").startswith("COMPLETE")
            and all(item["pass"] for item in checks.values()),
        }
    return result


def validate_r14() -> dict:
    folder = COLLECTED / "r14v5" / "AI4TS27_R14_DEPTH_BASELINES_SENSITIVITY"
    ledger_path = folder / "R14_DATED_POLICY_RETURNS.parquet"
    summary_path = folder / "R14_FINANCIAL_METRICS_ALL_REGIMES.csv"
    ledger = pd.read_parquet(ledger_path)
    reported = pd.read_csv(summary_path)

    keys = ["dt", "seed", "policy"]
    duplicate_rows = int(ledger.duplicated(keys).sum())
    observed_policies = int(ledger["policy"].nunique())
    observed_dates = int(ledger["dt"].nunique())
    observed_seeds = int(ledger["seed"].nunique())

    replay_rows: list[dict] = []
    for group_keys, group in ledger.groupby(["policy", "family", "k", "rule"]):
        regimes = ["ALL"] + sorted(set(group["regime"]) - {"WARMUP_UNCLASSIFIED"})
        for regime in regimes:
            selected = group if regime == "ALL" else group[group["regime"] == regime]
            daily = selected.groupby(["dt", "phase"], as_index=False)["net_h3_turnover"].mean()
            replay_rows.append(
                {
                    "policy": group_keys[0],
                    "family": group_keys[1],
                    "k": group_keys[2],
                    "rule": group_keys[3],
                    "regime": regime,
                    **financial_metrics(daily["net_h3_turnover"].to_numpy(), daily["phase"].to_numpy()),
                }
            )
    replay = pd.DataFrame(replay_rows)
    compare_keys = ["policy", "family", "k", "rule", "regime"]
    merged = reported.merge(replay, on=compare_keys, suffixes=("_reported", "_replay"), validate="one_to_one")
    numeric = ["mean_h3", "ce_gamma2", "es5", "volatility", "sharpe", "drawdown"]
    max_errors = {
        column: float(np.max(np.abs(merged[f"{column}_reported"] - merged[f"{column}_replay"])))
        for column in numeric
    }

    manifest = pd.read_csv(folder / "R14_FULL_RUN_FILE_MANIFEST.csv")
    manifest_hashes = dict(zip(manifest["filename"], manifest["sha256"]))
    downloaded_hash_checks = {}
    for path in folder.iterdir():
        if path.is_file() and path.name in manifest_hashes:
            observed = sha256(path)
            downloaded_hash_checks[path.name] = {
                "observed": observed,
                "expected": manifest_hashes[path.name],
                "pass": observed == manifest_hashes[path.name],
            }

    tolerance = 1e-12
    return {
        "source": "PRIVATE_SOURCE_027",
        "provider_status_at_validation": "RUNNING",
        "saved_scientific_status": read_json(folder / "R14_SCIENTIFIC_VALIDATION_STATUS.json")["status"],
        "ledger_rows": len(ledger),
        "expected_ledger_rows": 126846,
        "dates": observed_dates,
        "seeds": observed_seeds,
        "policies": observed_policies,
        "duplicate_date_seed_policy_rows": duplicate_rows,
        "summary_rows_reported": len(reported),
        "summary_rows_replayed": len(replay),
        "max_absolute_replay_errors": max_errors,
        "tolerance": tolerance,
        "downloaded_file_hash_checks": downloaded_hash_checks,
        "full_weight_ledger_downloaded": False,
        "full_weight_ledger_reason": "23.7 MiB file intentionally kept in Kaggle under compact-download constraint",
        "pass_financial_replay": len(ledger) == 126846
        and observed_dates == 1566
        and observed_seeds == 3
        and observed_policies == 27
        and duplicate_rows == 0
        and len(reported) == len(replay) == 135
        and max(max_errors.values()) <= tolerance
        and all(item["pass"] for item in downloaded_hash_checks.values()),
    }


def main() -> None:
    compact = compact_shape_checks()
    user_deliverables = validate_user_deliverables()
    r14 = validate_r14()
    report = {
        "validation_scope": "R11-R13 compact cross-table coverage; R14 independent full dated-return financial replay",
        "R11_R13": compact,
        "R11_R13_user_downloaded_full_ledgers": user_deliverables,
        "R14": r14,
        "pass": all(item["pass"] for item in compact.values())
        and all(item["pass"] for item in user_deliverables.values())
        and r14["pass_financial_replay"],
        "limitations": [
            "R11-R13 full downloaded return and weight ledgers were independently checked; statistical bootstrap streams were not independently regenerated.",
            "R14 full 23.7 MiB weight ledger remains inside Kaggle; financial metrics were independently replayed from the complete dated-return ledger.",
            "Provider execution status must become COMPLETE before R14 is accepted as a durable Kaggle source for the final notebook.",
        ],
    }
    target = OUT / "R11_R14_COMPACT_AND_R14_FINANCIAL_INDEPENDENT_VALIDATION.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
