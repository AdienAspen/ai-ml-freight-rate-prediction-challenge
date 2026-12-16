"""Generate both Spotter prediction files from the verified final model."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from freight_models import RAW_FEATURES, RATE_FLOOR_USD, FittedModel, prepare_features
from refit_final_model import MODEL_FILE, REFIT_RECORD, SELECTED_MODEL


VALIDATION_FILE = "validation_predictions.csv"
DECEMBER_FILE = Path("outputs") / "december_chart_inputs.csv"
PREDICTION_COLUMNS = ["load_id", "predicted_rate"]


def load_final_model(project_root: Path) -> FittedModel:
    outputs = project_root / "outputs"
    record = json.loads((outputs / REFIT_RECORD).read_text(encoding="utf-8"))
    model_bytes = (outputs / MODEL_FILE).read_bytes()
    if (
        record["selected_model"] != SELECTED_MODEL
        or record["raw_features"] != RAW_FEATURES
        or record["rate_floor_usd"] != RATE_FLOOR_USD
        or record["model_sha256"] != hashlib.sha256(model_bytes).hexdigest()
    ):
        raise ValueError("The saved model does not match the final refit record.")
    # Load the local artifact produced by the final refit script.
    model = joblib.load(BytesIO(model_bytes))
    if not isinstance(model, FittedModel) or model.config.name != SELECTED_MODEL:
        raise ValueError("The saved artifact does not contain the selected CatBoost pipeline.")
    return model


def predict_rates(model: FittedModel, loads: pd.DataFrame) -> np.ndarray:
    rates = model.predict_rates(prepare_features(loads))
    below_floor = int(np.count_nonzero(rates < RATE_FLOOR_USD))
    print(f"Predicted {len(loads):,} rates in USD. Rates below the validated floor: {below_floor}.")
    return np.maximum(rates, RATE_FLOOR_USD)


def generate_predictions(project_root: Path, output_dir: Path) -> None:
    model = load_final_model(project_root)
    data = project_root / "data"
    loads = pd.read_csv(data / "validation.csv", usecols=["load_id", *RAW_FEATURES])
    template = pd.read_csv(data / "validation-predictions-template.csv")
    if list(template.columns) != PREDICTION_COLUMNS or len(template) != 12_000:
        raise ValueError("The validation template must contain 12,000 rows and the two submission columns.")

    load_ids = pd.Index(loads["load_id"])
    template_ids = pd.Index(template["load_id"])
    if (
        load_ids.hasnans or template_ids.hasnans
        or not load_ids.is_unique or not template_ids.is_unique
        or not load_ids.sort_values().equals(template_ids.sort_values())
    ):
        raise ValueError("The validation and template load IDs must match one to one.")
    template["predicted_rate"] = template["load_id"].map(
        pd.Series(predict_rates(model, loads), index=load_ids),
    )

    december = pd.read_csv(data / "december-chart-inputs.csv", dtype=str, keep_default_na=False)
    if list(december.columns) != [*RAW_FEATURES, "predicted_rate"] or len(december) != 31:
        raise ValueError("The December template must contain 31 rows and the seven supplied columns.")
    december_inputs = december.assign(
        distance=pd.to_numeric(december["distance"]),
        weight=pd.to_numeric(december["weight"]),
    )
    december["predicted_rate"] = predict_rates(model, december_inputs)

    (output_dir / DECEMBER_FILE.parent).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".predictions-", dir=output_dir) as staging_dir:
        staged = Path(staging_dir)
        for frame, relative_path in ((template, Path(VALIDATION_FILE)), (december, DECEMBER_FILE)):
            frame.to_csv(staged / relative_path.name, index=False, float_format="%.2f", lineterminator="\n")
        (staged / VALIDATION_FILE).replace(output_dir / VALIDATION_FILE)
        (staged / DECEMBER_FILE.name).replace(output_dir / DECEMBER_FILE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    generate_predictions(args.project_root, args.output_dir or args.project_root)


if __name__ == "__main__":
    main()
