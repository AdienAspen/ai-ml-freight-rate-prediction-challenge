"""Describe the largest CatBoost errors in the two temporal validation layers."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd


MODEL = "catboost_depth_4"
FORWARD_FOLDS = [f"forward_fold_{number}" for number in range(1, 5)]
TAIL_FRACTION = 0.01
DIMENSIONS = ["weight_status", "equipment", "month", "rate_band", "route_group", "split"]


def group_summary(loads: pd.DataFrame, tail: pd.DataFrame, dimension: str) -> list[dict]:
    total_counts = loads[dimension].value_counts().sort_index()
    tail_counts = tail[dimension].value_counts()
    underquoted_counts = tail.loc[tail["signed_error_usd"] < 0, dimension].value_counts()
    squared_errors = tail["signed_error_usd"].pow(2)
    squared_by_group = squared_errors.groupby(tail[dimension]).sum()
    total_tail_squared_error = squared_errors.sum()
    rows = []
    for category, count in total_counts.items():
        count = int(count)
        tail_count = int(tail_counts.get(category, 0))
        rows.append({
            "group": str(category),
            "all_loads": count,
            "tail_loads": tail_count,
            "all_load_share": count / len(loads),
            "tail_load_share": tail_count / len(tail),
            "share_in_tail_within_group": tail_count / count,
            "tail_underquoted_loads": int(underquoted_counts.get(category, 0)),
            "share_of_tail_squared_error": float(squared_by_group.get(category, 0) / total_tail_squared_error),
        })
    return rows


def summarize_tail(loads: pd.DataFrame, name: str, upper_fence: float) -> tuple[pd.DataFrame, dict]:
    tail_count = ceil(TAIL_FRACTION * len(loads))
    ranked = loads.sort_values(["absolute_error_usd", "date", "load_id"], ascending=[False, True, True])
    tail = ranked.head(tail_count).copy()
    tail.insert(0, "tail_rank", np.arange(1, tail_count + 1))
    tail.insert(0, "validation_layer", name)

    squared_error = loads["signed_error_usd"].pow(2)
    tail_squared_error = tail["signed_error_usd"].pow(2)
    summary = {
        "loads": len(loads),
        "tail_loads": len(tail),
        "tail_squared_error_share": float(tail_squared_error.sum() / squared_error.sum()),
        "min_tail_absolute_error_usd": float(tail["absolute_error_usd"].min()),
        "max_tail_absolute_error_usd": float(tail["absolute_error_usd"].max()),
        "median_tail_observed_rate_usd": float(tail["posted_rate"].median()),
        "min_tail_observed_rate_usd": float(tail["posted_rate"].min()),
        "max_tail_observed_rate_usd": float(tail["posted_rate"].max()),
        "underquoted_loads_in_tail": int(tail["signed_error_usd"].lt(0).sum()),
        "overquoted_loads_in_tail": int(tail["signed_error_usd"].gt(0).sum()),
        "loads_above_training_upper_iqr_fence": int(loads["posted_rate"].gt(upper_fence).sum()),
        "tail_loads_above_training_upper_iqr_fence": int(tail["posted_rate"].gt(upper_fence).sum()),
        "by_group": {dimension: group_summary(loads, tail, dimension) for dimension in DIMENSIONS},
    }
    return tail, summary


def run(project_root: Path, output_dir: Path) -> None:
    outputs = project_root / "outputs"
    prediction_file = outputs / "temporal_model_predictions.csv.gz"
    audit_file = outputs / "data_audit.json"
    audit = json.loads(audit_file.read_text(encoding="utf-8"))["early_training_eda"]
    lower_rate = audit["summary_statistics"]["posted_rate"]["p01"]
    upper_rate = audit["summary_statistics"]["posted_rate"]["p99"]
    upper_fence = audit["tails"]["posted_rate"]["upper_fence"]

    columns = ["split", "load_id", "date", "month", "equipment", "weight_status", "route_group", "posted_rate", MODEL]
    loads = pd.read_csv(prediction_file, usecols=columns)[columns].rename(columns={MODEL: "predicted_rate"})
    if loads.duplicated(["split", "load_id"]).any() or not loads["split"].isin(["main_layer", *FORWARD_FOLDS]).all():
        raise ValueError("Each prediction must have a unique load ID within a recognized validation split.")
    if not np.isfinite(loads[["posted_rate", "predicted_rate"]]).all().all():
        raise ValueError("The observed and predicted rates must be finite.")
    loads["signed_error_usd"] = loads["predicted_rate"] - loads["posted_rate"]
    loads["absolute_error_usd"] = loads["signed_error_usd"].abs()
    loads["rate_band"] = np.select(
        [loads["posted_rate"].lt(lower_rate), loads["posted_rate"].gt(upper_rate)],
        ["Low posted rate", "High posted rate"],
        default="Middle posted rate",
    )

    main = loads.loc[loads["split"].eq("main_layer")]
    forward = loads.loc[loads["split"].isin(FORWARD_FOLDS)]
    if main.empty or forward.empty or forward["load_id"].duplicated().any():
        raise ValueError("The main layer and pooled forward folds must each contain distinct validation loads.")

    main_tail, main_summary = summarize_tail(main, "Main layer", upper_fence)
    forward_tail, forward_summary = summarize_tail(forward, "Forward folds", upper_fence)
    tables = {
        "model": MODEL,
        "predictions_sha256": hashlib.sha256(prediction_file.read_bytes()).hexdigest(),
        "audit_sha256": hashlib.sha256(audit_file.read_bytes()).hexdigest(),
        "tail_fraction": TAIL_FRACTION,
        "ranking": "Absolute error descending, then date and load ID ascending.",
        "early_training_rate_thresholds": {
            "first_percentile_usd": lower_rate,
            "99th_percentile_usd": upper_rate,
            "upper_iqr_fence_usd": upper_fence,
        },
        "main_layer": main_summary,
        "forward_folds": forward_summary,
        "shared_loads_between_layers": len(set(main["load_id"]) & set(forward["load_id"])),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([main_tail, forward_tail], ignore_index=True).to_csv(
        output_dir / "catboost_error_tail_loads.csv", index=False, lineterminator="\n",
    )
    (output_dir / "catboost_error_tail_summary.json").write_text(
        json.dumps(tables, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(args.project_root, args.output_dir or args.project_root / "outputs")


if __name__ == "__main__":
    main()
