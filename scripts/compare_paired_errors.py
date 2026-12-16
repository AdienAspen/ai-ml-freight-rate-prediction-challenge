"""Compare CatBoost and polynomial Ridge on the same forward validation loads."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import date, timedelta
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist


FORWARD_FOLDS = [f"forward_fold_{number}" for number in range(1, 5)]
HAC_LAG_DAYS = 7


def mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def diebold_mariano(daily_gains: list[float]) -> dict:
    count = len(daily_gains)
    if count <= HAC_LAG_DAYS:
        raise ValueError("The daily series is too short for the selected lag.")
    average = mean(daily_gains)
    centered = [value - average for value in daily_gains]
    long_run_variance = mean([value**2 for value in centered])
    for lag in range(1, HAC_LAG_DAYS + 1):
        autocovariance = math.fsum(
            today * earlier for today, earlier in zip(centered[lag:], centered[:-lag], strict=True)
        ) / count
        bartlett_weight = 1 - lag / (HAC_LAG_DAYS + 1)
        long_run_variance += 2 * bartlett_weight * autocovariance
    if long_run_variance <= 0:
        raise ValueError("The long-run variance must be positive.")
    standard_error = math.sqrt(long_run_variance / count)
    statistic = average / standard_error
    interval_half_width = NormalDist().inv_cdf(0.975) * standard_error
    return {
        "days": count,
        "hac_lag_days": HAC_LAG_DAYS,
        "mean_daily_mae_gain_usd": average,
        "long_run_variance_usd_squared": long_run_variance,
        "standard_error_usd": standard_error,
        "dm_statistic": statistic,
        "two_sided_p_value": math.erfc(abs(statistic) / math.sqrt(2)),
        "confidence_interval_95_usd": [average - interval_half_width, average + interval_half_width],
    }


def fold_results(pair: list[tuple[float, float]], reference: dict, models: dict) -> dict:
    result = {"loads": len(pair)}
    for index, (family, name) in enumerate(models.items()):
        losses = [item[index] for item in pair]
        mae = mean(losses)
        rmse = math.sqrt(mean([value**2 for value in losses]))
        expected = reference["models"][name]["overall"]
        if len(losses) != expected["loads"] or not (
            math.isclose(mae, expected["mae_usd"], abs_tol=1e-8)
            and math.isclose(rmse, expected["rmse_usd"], abs_tol=1e-8)
        ):
            raise ValueError(f"Paired metrics differ from the saved comparison for {name}.")
        result[family] = {"mae_usd": mae, "rmse_usd": rmse}
    result["catboost_mae_gain_usd"] = mean([ridge - catboost for ridge, catboost in pair])
    return result


def run(project_root: Path, output_dir: Path) -> None:
    outputs = project_root / "outputs"
    prediction_path = outputs / "temporal_model_predictions.csv.gz"
    comparison = json.loads((outputs / "model_comparison.json").read_text(encoding="utf-8"))
    representatives = comparison["family_configurations"]["models"]
    models = {family: representatives[family] for family in ("polynomial_ridge", "catboost")}
    observed_ids = set()
    daily_pairs = defaultdict(list)
    fold_pairs = {fold: [] for fold in FORWARD_FOLDS}

    with gzip.open(prediction_path, "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            fold = row["split"]
            if fold not in fold_pairs:
                continue
            load_id = row["load_id"]
            if load_id in observed_ids:
                raise ValueError("Forward validation load IDs must be unique.")
            observed_ids.add(load_id)
            observed = float(row["posted_rate"])
            ridge_error = abs(float(row[models["polynomial_ridge"]]) - observed)
            catboost_error = abs(float(row[models["catboost"]]) - observed)
            if not (math.isfinite(ridge_error) and math.isfinite(catboost_error)):
                raise ValueError(f"Nonfinite paired errors for {load_id}.")
            fold_pairs[fold].append((ridge_error, catboost_error))
            daily_pairs[row["date"]].append(ridge_error - catboost_error)

    dates = sorted(date.fromisoformat(day) for day in daily_pairs)
    if any(current - previous != timedelta(days=1) for previous, current in zip(dates, dates[1:])):
        raise ValueError("The forward validation dates must be consecutive for daily inference.")
    daily_records = [
        {"date": day.isoformat(), "loads": len(daily_pairs[day.isoformat()]),
         "mean_mae_gain_usd": mean(daily_pairs[day.isoformat()])}
        for day in dates
    ]
    result = {
        "models": models,
        "predictions_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
        "paired_loads": len(observed_ids),
        "first_date": dates[0].isoformat(),
        "last_date": dates[-1].isoformat(),
        "loss_difference": "Polynomial Ridge absolute error minus CatBoost absolute error in dollars.",
        "pooled_mae_gain_per_load_usd": math.fsum(
            gain for gains in daily_pairs.values() for gain in gains
        ) / len(observed_ids),
        "diebold_mariano": diebold_mariano([record["mean_mae_gain_usd"] for record in daily_records]),
        "by_forward_fold": {
            fold: fold_results(pairs, comparison["metrics_by_split"][fold], models)
            for fold, pairs in fold_pairs.items()
        },
        "daily_loss_differences": daily_records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "paired_model_comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(args.project_root, args.output_dir or args.project_root / "outputs")


if __name__ == "__main__":
    main()
