"""Define the main layer and four forward folds from the labeled load dates."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from audit_data import coverage, weight_counts


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HISTORY_START = "2025-01-01"
FORWARD_FOLDS = {
    "forward_fold_1": ("2025-03-31", "2025-05-31"),
    "forward_fold_2": ("2025-05-31", "2025-07-31"),
    "forward_fold_3": ("2025-07-31", "2025-09-30"),
    "forward_fold_4": ("2025-09-30", "2025-10-31"),
}
WINDOWS = {"main_layer": ("2025-08-31", "2025-10-31"), **FORWARD_FOLDS}


def period_summary(loads: pd.DataFrame) -> dict:
    return {
        "start": loads["date"].min().strftime("%Y-%m-%d"),
        "end": loads["date"].max().strftime("%Y-%m-%d"),
        "loads": len(loads),
        "weight_by_equipment": weight_counts(loads, ["equipment"]).to_dict(orient="records"),
    }


def validation_summary(training: pd.DataFrame, validation: pd.DataFrame) -> dict:
    route_columns = ["pickup", "delivery"]
    training_routes = pd.MultiIndex.from_frame(training[route_columns]).drop_duplicates()
    validation_routes = pd.MultiIndex.from_frame(validation[route_columns])
    route_status = np.where(validation_routes.isin(training_routes), "Known route", "New route")
    return {
        **period_summary(validation),
        "coverage": coverage(training, validation),
        "weight_by_route_status": weight_counts(
            validation.assign(route_status=route_status), ["route_status"]
        ).to_dict(orient="records"),
    }


def build_assignments(loads: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    dates = loads["date"]
    assignments = loads[["load_id", "date"]].copy()
    summaries = {}

    for name, (training_end, validation_end) in WINDOWS.items():
        training_mask = dates.le(training_end)
        validation_mask = dates.gt(training_end) & dates.le(validation_end)
        training = loads.loc[training_mask]
        validation = loads.loc[validation_mask]
        validation_start = pd.Timestamp(date.fromisoformat(training_end) + timedelta(days=1))
        observed = (training["date"].max(), validation["date"].min(), validation["date"].max())
        expected = (pd.Timestamp(training_end), validation_start, pd.Timestamp(validation_end))
        if observed != expected:
            raise ValueError(f"Observed dates do not match the boundaries for {name}.")

        assignments[name] = np.select(
            [training_mask, validation_mask], ["train", "validation"], default="outside_window"
        )
        summaries[name] = {
            "training": period_summary(training),
            "validation": validation_summary(training, validation),
            "validation_by_month": {
                month: validation_summary(training, group)
                for month, group in validation.groupby(validation["date"].dt.strftime("%Y-%m"))
            },
        }

    forward_counts = assignments[list(FORWARD_FOLDS)].eq("validation").sum(axis=1)
    if not forward_counts.eq(dates.ge("2025-04-01").astype(int)).all():
        raise ValueError("Each load from April through October must validate in exactly one forward fold.")

    same_late_loads = (
        (assignments["forward_fold_3"].eq("validation") & dates.ge("2025-09-01"))
        | assignments["forward_fold_4"].eq("validation")
    )
    if not assignments["main_layer"].eq("validation").equals(same_late_loads):
        raise ValueError("The September–October cross-check does not contain matching load IDs.")

    return assignments, summaries


def run(project_root: Path, processed_dir: Path, output_dir: Path) -> None:
    source = project_root / "data" / "train-test.csv"
    inputs = ["load_id", "date", "pickup", "delivery", "equipment", "weight"]
    loads = pd.read_csv(source, usecols=inputs, dtype={"load_id": "string"})
    loads["date"] = pd.to_datetime(loads["date"], format="%Y-%m-%d", errors="raise")
    if loads["load_id"].isna().any() or loads["load_id"].duplicated().any():
        raise ValueError("Labeled loads must have unique, nonempty IDs.")
    if loads["date"].isna().any() or not loads["date"].between(HISTORY_START, "2025-10-31").all():
        raise ValueError("Every labeled load must have a date from January through October 2025.")
    if loads["date"].min() != pd.Timestamp(HISTORY_START):
        raise ValueError("The labeled history must start on January 1, 2025.")

    assignments, summaries = build_assignments(loads.sort_values(["date", "load_id"]))
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    assignment_path = processed_dir / "validation_assignments.csv"
    assignments.to_csv(assignment_path, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    summary = {
        "source": {
            "file": "data/train-test.csv",
            "rows": len(loads),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
        "assignments_sha256": hashlib.sha256(assignment_path.read_bytes()).hexdigest(),
        "forward_validation_loads": sum(summaries[name]["validation"]["loads"] for name in FORWARD_FOLDS),
        "main_layer_validation_loads_in_forward_folds": summaries["main_layer"]["validation"]["loads"],
        "windows": summaries,
    }
    (output_dir / "validation_coverage.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(
        args.project_root,
        args.processed_dir or args.project_root / "data" / "processed",
        args.output_dir or args.project_root / "outputs",
    )


if __name__ == "__main__":
    main()
