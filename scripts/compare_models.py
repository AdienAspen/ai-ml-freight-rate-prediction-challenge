"""Compare the four freight models without accessing future submission loads."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from freight_models import (
    RATE_FLOOR_USD, SPLIT_NAMES, TARGET, ModelConfig, fit_model, load_development, prepare_features,
)


CORE_CONFIGS = (
    ModelConfig("ridge_alpha_1", "ridge"),
    ModelConfig("ridge_alpha_10", "ridge", alpha=10),
    ModelConfig("polynomial_ridge_alpha_1", "polynomial_ridge"),
    ModelConfig("polynomial_ridge_alpha_10", "polynomial_ridge", alpha=10),
    ModelConfig("gam_5_knots", "gam"),
    ModelConfig("gam_7_knots", "gam", knots=7),
    ModelConfig("catboost_depth_4", "catboost", depth=4),
    ModelConfig("catboost_depth_6", "catboost"),
)
SENSITIVITY_CONFIGS = (
    ModelConfig("ridge_log_distance", "ridge", log_distance=True),
    ModelConfig("ridge_log_target", "ridge", log_target=True),
    ModelConfig("ridge_log_target_duan", "ridge", log_target=True, smearing=True),
)
CONFIGS = CORE_CONFIGS + SENSITIVITY_CONFIGS
BASELINES = ("median_rate", "mean_rate_per_mile")
FAMILIES = ("ridge", "polynomial_ridge", "gam", "catboost")
TUNING_FOLDS = ("forward_fold_1", "forward_fold_2")
ROUTE_GROUPS = ("Known routes and cities", "New routes between known cities", "New cities")


def score(predicted: pd.Series, observed: pd.Series) -> dict:
    row_count = len(observed)
    if row_count == 0:
        return {
            "loads": 0, "mae_usd": None, "rmse_usd": None, "mean_signed_error_usd": None,
            "p95_absolute_error_usd": None, "max_absolute_error_usd": None,
        }
    error = predicted.to_numpy() - observed.to_numpy()
    absolute = np.abs(error)
    return {
        "loads": row_count,
        "mae_usd": float(absolute.mean()),
        "rmse_usd": float(np.sqrt(np.square(error).mean())),
        "mean_signed_error_usd": float(error.mean()),
        "p95_absolute_error_usd": float(np.quantile(absolute, 0.95)),
        "max_absolute_error_usd": float(absolute.max()),
    }


def summarize_predictions(frame: pd.DataFrame, prediction_names: list[str]) -> dict:
    groups = {
        field: {str(group): rows for group, rows in frame.groupby(field, sort=True)}
        for field in ("month", "route_group", "equipment", "weight_status")
    }
    for label in ROUTE_GROUPS:
        groups["route_group"].setdefault(label, frame.iloc[0:0])
    return {
        name: {
            "overall": score(frame[name], frame[TARGET]),
            **{
                f"by_{field}": {group: score(rows[name], rows[TARGET]) for group, rows in groups[field].items()}
                for field in groups
            },
        }
        for name in prediction_names
    }


def coverage_groups(training: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
    columns = ["pickup", "delivery"]
    routes = pd.MultiIndex.from_frame(training[columns])
    known_pairs = pd.MultiIndex.from_frame(validation[columns]).isin(routes)
    known_cities = (
        validation["pickup"].isin(training["pickup"]) & validation["delivery"].isin(training["delivery"])
    )
    return np.select(
        [~known_cities, known_pairs], ["New cities", "Known routes and cities"],
        default="New routes between known cities",
    )


def weight_status(loads: pd.DataFrame) -> np.ndarray:
    return np.select([loads["weight"].isna(), loads["weight"].lt(0)], ["Missing", "Negative"], default="Observed")


def compare_split(
    training: pd.DataFrame, validation: pd.DataFrame, name: str, seed: int, threads: int
) -> tuple[pd.DataFrame, dict]:
    training_inputs = prepare_features(training)
    validation_inputs = prepare_features(validation)
    labels = training[TARGET]
    rows = validation[["load_id", "date", "equipment", TARGET]].copy()
    rows.insert(0, "split", name)
    rows["month"] = rows["date"].str.slice(0, 7)
    rows["route_group"] = coverage_groups(training, validation)
    rows["weight_status"] = weight_status(validation)
    rows["median_rate"] = float(labels.median())
    rows["mean_rate_per_mile"] = validation["distance"] * (labels / training["distance"]).mean()
    details = {}
    for config in CONFIGS:
        fitted = fit_model(training_inputs, labels, config, seed, threads)
        raw_predictions = fitted.predict_rates(validation_inputs)
        rows[config.name] = np.maximum(raw_predictions, RATE_FLOOR_USD)
        details[config.name] = {
            "predictions_below_floor": int(np.count_nonzero(raw_predictions < RATE_FLOOR_USD)),
            "duan_smear_factor": fitted.smear_factor if config.smearing else None,
        }
    names = [*BASELINES, *(config.name for config in CONFIGS)]
    metrics = summarize_predictions(rows, names)
    for config_name, record in details.items():
        metrics[config_name].update(record)
    return rows, {"training_loads": len(training), "validation_loads": len(validation), "models": metrics}


def population_stability(loads: pd.DataFrame) -> dict:
    reference = loads["forward_fold_1"].eq("train")
    features = prepare_features(loads)
    features["weight_status"] = weight_status(loads)
    month = loads["date"].str.slice(0, 7)
    result = {}
    for name in ["distance", "weight", "pickup", "delivery", "equipment", "weight_status"]:
        values = features[name]
        if name in ("distance", "weight"):
            quantiles = values[reference].quantile(np.arange(0.1, 1.0, 0.1))
            cut_points = np.unique(quantiles.to_numpy())
            groups = pd.cut(values, [-np.inf, *cut_points, np.inf], labels=False).fillna(-1).astype(int)
            levels = list(range(len(cut_points) + 1))
            if name == "weight":
                levels.append(-1)
            definition = {"cut_points": cut_points.tolist(), "missing_bin": -1 if name == "weight" else None}
        else:
            groups = values.astype(str)
            levels = sorted(groups[reference].unique())
            groups = groups.where(groups.isin(levels), "Other")
            levels.append("Other")
            definition = {"categories": levels}
        counts = pd.crosstab(month, groups).reindex(columns=levels, fill_value=0)
        base_counts = groups[reference].value_counts().reindex(levels, fill_value=0)
        # A half-count keeps the log ratio finite for empty reference or monthly bins.
        shares = (counts + 0.5).div(counts.sum(axis=1) + 0.5 * len(levels), axis=0)
        baseline = (base_counts + 0.5) / (base_counts.sum() + 0.5 * len(levels))
        index = ((shares - baseline) * np.log(shares / baseline)).sum(axis=1)
        result[name] = {
            **definition,
            "monthly_psi": {period: float(value) for period, value in index.items()},
        }
    return {
        "reference": "January–March 2025",
        "smoothing_count_per_bin": 0.5,
        "features": result,
    }


def roll_up(splits: dict) -> tuple[dict, dict]:
    forward_names = SPLIT_NAMES[1:]
    scores = {}
    for model in splits["main_layer"]["models"]:
        scores[model] = {}
        for metric in ("mae_usd", "rmse_usd"):
            values = np.array([splits[name]["models"][model]["overall"][metric] for name in forward_names])
            scores[model][metric] = {
                "mean": float(values.mean()), "standard_deviation": float(values.std(ddof=1)),
                "min": float(values.min()), "max": float(values.max()),
                "by_fold": dict(zip(forward_names, values.tolist(), strict=True)),
            }
    # These two validation blocks both end within the main layer's training period.
    tuning_mae = {
        config.name: float(np.mean([splits[name]["models"][config.name]["overall"]["mae_usd"] for name in TUNING_FOLDS]))
        for config in CORE_CONFIGS
    }
    families = {
        family: min((config.name for config in CORE_CONFIGS if config.family == family), key=tuning_mae.__getitem__)
        for family in FAMILIES
    }
    return scores, {"models": families, "tuning_folds": list(TUNING_FOLDS), "tuning_mean_mae_usd": tuning_mae}


def run(project_root: Path, output_dir: Path, seed: int, threads: int) -> None:
    loads, fingerprints = load_development(project_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    predictions = []
    for name in SPLIT_NAMES:
        training = loads.loc[loads[name].eq("train")]
        validation = loads.loc[loads[name].eq("validation")]
        print(f"Comparing {name}: {len(training):,} training and {len(validation):,} validation loads.", flush=True)
        rows, summary = compare_split(training, validation, name, seed, threads)
        splits[name] = summary
        predictions.append(rows)
        print(f"Completed {name}.", flush=True)
    fold_scores, family_configurations = roll_up(splits)
    combined = pd.concat(predictions, ignore_index=True)
    combined.to_csv(
        output_dir / "temporal_model_predictions.csv.gz",
        compression={"method": "gzip", "compresslevel": 5, "mtime": 0},
        index=False, lineterminator="\n",
    )
    result = {
        **fingerprints,
        "seed": seed,
        "threads": threads,
        "rate_floor_usd": RATE_FLOOR_USD,
        "catboost_settings": {"iterations": 350, "learning_rate": 0.05},
        "configurations": {config.name: asdict(config) for config in CONFIGS},
        "baselines": list(BASELINES),
        "sensitivity_configurations": [config.name for config in SENSITIVITY_CONFIGS],
        "family_configurations": family_configurations,
        "metrics_by_split": splits,
        "forward_fold_metrics": fold_scores,
        "population_stability": population_stability(loads),
    }
    (output_dir / "model_comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--project-root", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SPOTTER_RANDOM_SEED", "42")))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args.project_root, args.output_dir or args.project_root / "outputs", args.seed, args.threads)


if __name__ == "__main__":
    main()
