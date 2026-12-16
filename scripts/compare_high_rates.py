"""Compare dollar errors on the same high-rate loads for all four models."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


FORWARD_FOLDS = {f"forward_fold_{number}" for number in range(1, 5)}


def load_key(row: dict) -> tuple[str, str]:
    return row["split"], row["load_id"]


def summarize(loads: list[dict], models: dict) -> dict:
    count = len(loads)
    if count == 0:
        raise ValueError("Expected high-rate loads in each comparison group.")
    observed = [float(row["posted_rate"]) for row in loads]
    metrics = {}
    for family, model in models.items():
        errors = [float(row[model]) - rate for row, rate in zip(loads, observed, strict=True)]
        if not all(math.isfinite(error) for error in errors):
            raise ValueError(f"Nonfinite errors for {model}.")
        underquoted = sum(error < 0 for error in errors)
        metrics[family] = {
            "underquoted": underquoted,
            "underquote_share": underquoted / count,
            "overquoted": sum(error > 0 for error in errors),
            "exact": sum(error == 0 for error in errors),
            "mean_signed_error_usd": math.fsum(errors) / count,
            "mae_usd": math.fsum(abs(error) for error in errors) / count,
            "rmse_usd": math.sqrt(math.fsum(error**2 for error in errors) / count),
        }
    return {"loads": count, "models": metrics}


def run(project_root: Path, output_dir: Path) -> None:
    data = project_root / "outputs"
    prediction_path = data / "temporal_model_predictions.csv.gz"
    tail_path = data / "catboost_error_tail_loads.csv"
    comparison = json.loads((data / "model_comparison.json").read_text(encoding="utf-8"))
    tail_record = json.loads((data / "catboost_error_tail_summary.json").read_text(encoding="utf-8"))
    models = comparison["family_configurations"]["models"]
    threshold = tail_record["early_training_rate_thresholds"]["99th_percentile_usd"]
    prediction_hash = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    if prediction_hash != tail_record["predictions_sha256"] or models["catboost"] != tail_record["model"]:
        raise ValueError("The current predictions and CatBoost setting must match the saved tail analysis.")

    with gzip.open(prediction_path, "rt", encoding="utf-8", newline="") as file:
        high_loads = [row for row in csv.DictReader(file) if float(row["posted_rate"]) > threshold]
    with tail_path.open(encoding="utf-8", newline="") as file:
        tail_keys = {load_key(row) for row in csv.DictReader(file) if float(row["posted_rate"]) > threshold}

    if len({load_key(row) for row in high_loads}) != len(high_loads):
        raise ValueError("High-rate loads must be unique within a validation split.")
    if not tail_keys <= {load_key(row) for row in high_loads}:
        raise ValueError("A high-rate tail load could not be matched to the predictions.")

    cohorts = {
        "main_layer": [row for row in high_loads if row["split"] == "main_layer"],
        "forward_folds": [row for row in high_loads if row["split"] in FORWARD_FOLDS],
    }
    layers = {}
    for name, loads in cohorts.items():
        tail_loads = [row for row in loads if load_key(row) in tail_keys]
        prior = next(group for group in tail_record[name]["by_group"]["rate_band"]
                     if group["group"] == "High posted rate")
        if (len(loads), len(tail_loads)) != (prior["all_loads"], prior["tail_loads"]):
            raise ValueError(f"High-rate counts for {name} differ from the saved tail analysis.")
        layers[name] = {
            "all_high_rate_loads": summarize(loads, models),
            "high_rate_loads_in_catboost_tail": summarize(tail_loads, models),
        }

    result = {
        "model_configurations": models,
        "high_rate_threshold_usd": threshold,
        "threshold_reference": "99th percentile of January–March training rates",
        "signed_error_definition": "Predicted rate minus observed rate in dollars.",
        "predictions_sha256": prediction_hash,
        "catboost_tail_loads_sha256": hashlib.sha256(tail_path.read_bytes()).hexdigest(),
        "layers": layers,
        "all_high_rates_by_forward_fold": {
            fold: summarize([row for row in cohorts["forward_folds"] if row["split"] == fold], models)
            for fold in sorted(FORWARD_FOLDS)
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "high_rate_comparison.json").write_text(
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
