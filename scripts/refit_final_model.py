"""Refit the selected freight model and verify unseen-city inference."""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata as importlib_metadata
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from freight_models import (
    CATEGORICAL, NUMERIC, RATE_FLOOR_USD, RAW_FEATURES, TARGET,
    FittedModel, ModelConfig, fit_model, load_development, prepare_features,
)


SELECTED_MODEL = "catboost_depth_4"
MODEL_FILE = "final_catboost.joblib"
REFIT_RECORD = "final_model_refit.json"


def make_city_probes(features: pd.DataFrame) -> pd.DataFrame:
    unseen = "__unseen_city__"
    if features[["pickup", "delivery"]].eq(unseen).any().any():
        raise ValueError("The unseen-city probe value already occurs in the training data.")
    probes = pd.concat([features.iloc[:1]] * 4, ignore_index=True)
    probes.index = ["known_cities", "unseen_pickup", "unseen_delivery", "both_unseen"]
    probes.loc[["unseen_pickup", "both_unseen"], "pickup"] = unseen
    probes.loc[["unseen_delivery", "both_unseen"], "delivery"] = unseen
    return probes


def verify_city_handling(fitted: FittedModel, probes: pd.DataFrame) -> str:
    fitted.predict_rates(probes)
    preprocessor = fitted.pipeline.named_steps["features"]
    if fitted.config.family == "catboost":
        model = fitted.pipeline.named_steps["model"]
        categorical_names = [model.feature_names_[i] for i in model.get_cat_feature_indices()]
        if categorical_names != CATEGORICAL:
            raise ValueError("CatBoost lost the expected categorical inputs.")
        pd.testing.assert_frame_equal(
            preprocessor.transform(probes)[CATEGORICAL], probes[CATEGORICAL],
        )
        return "native_categorical_input"

    encoder = preprocessor.named_transformers_["categorical"]
    encoded = encoder.transform(probes[CATEGORICAL]).toarray()
    offsets = np.cumsum([0, *(len(categories) for categories in encoder.categories_)])
    for field, expected in (("pickup", [1, 0, 1, 0]), ("delivery", [1, 1, 0, 0])):
        index = CATEGORICAL.index(field)
        np.testing.assert_array_equal(
            encoded[:, offsets[index]:offsets[index + 1]].sum(axis=1), expected,
        )
    return "all_zero_block_for_unseen_category"


def refit(project_root: Path, output_dir: Path) -> dict:
    loads, fingerprints = load_development(project_root)
    first_date, last_date = loads["date"].min(), loads["date"].max()
    if (len(loads), first_date, last_date) != (48_000, "2025-01-01", "2025-10-31"):
        raise ValueError("The frozen refit expects 48,000 labeled loads from January through October 2025.")

    comparison = json.loads((project_root / "outputs" / "model_comparison.json").read_text(encoding="utf-8"))
    if any(comparison[key] != fingerprint for key, fingerprint in fingerprints.items()):
        raise ValueError("The data fingerprints do not match the model comparison.")
    candidates = comparison["family_configurations"]["models"]
    if candidates["catboost"] != SELECTED_MODEL:
        raise ValueError("The CatBoost configuration does not match the selection decision.")
    configs = {name: ModelConfig(**comparison["configurations"][name]) for name in candidates.values()}
    config = configs[SELECTED_MODEL]
    if config != ModelConfig(SELECTED_MODEL, "catboost", depth=4):
        raise ValueError("The selected CatBoost configuration has changed.")

    seed, threads = comparison["seed"], comparison["threads"]
    features = prepare_features(loads)
    probe_training = loads["forward_fold_1"].eq("train")
    fold_features = features.loc[probe_training]
    fold_probes = make_city_probes(fold_features)

    with threadpool_limits(limits=threads):
        handling = {}
        for candidate in configs.values():
            print(f"Checking unseen cities with {candidate.name}.", flush=True)
            fitted = fit_model(fold_features, loads.loc[probe_training, TARGET], candidate, seed, threads)
            handling[candidate.name] = verify_city_handling(fitted, fold_probes)
        print(f"Refitting {config.name} on {len(loads):,} labeled loads.", flush=True)
        fitted = fit_model(features, loads[TARGET], config, seed, threads)

    model = fitted.pipeline.named_steps["model"]
    parameters = model.get_all_params()
    if (
        model.tree_count_ != comparison["catboost_settings"]["iterations"]
        or not np.isclose(parameters["learning_rate"], comparison["catboost_settings"]["learning_rate"])
        or parameters["depth"] != config.depth
        or parameters["loss_function"] != "RMSE"
        or parameters["random_seed"] != seed
    ):
        raise ValueError("The fitted CatBoost settings differ from the frozen configuration.")
    final_probes = make_city_probes(features)
    verify_city_handling(fitted, final_probes)
    expected = fitted.predict_rates(final_probes)
    imputer = fitted.pipeline.named_steps["features"].named_transformers_["numeric"]

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".refit-", dir=output_dir) as staging_dir:
        staged_model = Path(staging_dir) / MODEL_FILE
        joblib.dump(fitted, staged_model, compress=3)
        restored = joblib.load(staged_model)
        np.testing.assert_array_equal(restored.predict_rates(final_probes), expected)
        record = {
            "selected_model": config.name,
            "labeled_loads": len(loads),
            "first_date": first_date,
            "last_date": last_date,
            "target": TARGET,
            "raw_features": RAW_FEATURES,
            "numeric_inputs": NUMERIC,
            "categorical_inputs": CATEGORICAL,
            "numeric_imputation": dict(zip(NUMERIC, imputer.statistics_.tolist(), strict=True)),
            "candidate_unseen_city_check": {
                "training_window": "forward_fold_1",
                "training_loads": len(fold_features),
                "probe_cases": list(fold_probes.index),
                "category_handling_by_model": handling,
                "finite_predictions_for_every_case": True,
            },
            "configuration": {
                "depth": config.depth,
                **comparison["catboost_settings"],
                "loss_function": parameters["loss_function"],
                "seed": seed,
                "threads": threads,
            },
            "rate_floor_usd": RATE_FLOOR_USD,
            **fingerprints,
            "python_version": platform.python_version(),
            "package_versions": {
                name: importlib_metadata.version(name)
                for name in ("catboost", "scikit-learn", "joblib", "pandas", "numpy")
            },
            "model_file": MODEL_FILE,
            "model_sha256": hashlib.sha256(staged_model.read_bytes()).hexdigest(),
            "serialized_predictions_match": True,
        }
        staged_record = Path(staging_dir) / REFIT_RECORD
        staged_record.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged_model.replace(output_dir / MODEL_FILE)
        staged_record.replace(output_dir / REFIT_RECORD)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    record = refit(args.project_root, args.output_dir or args.project_root / "outputs")
    print(f"Saved and verified {record['model_file']} and {REFIT_RECORD}.", flush=True)


if __name__ == "__main__":
    main()
