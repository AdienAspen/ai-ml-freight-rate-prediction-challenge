"""Shared freight inputs and fit-time preprocessing for the candidate models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, PolynomialFeatures, SplineTransformer


NUMERIC = ["distance", "weight"]
CATEGORICAL = ["pickup", "delivery", "equipment", "weekday"]
TARGET = "posted_rate"
RAW_FEATURES = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
RATE_FLOOR_USD = 0.01
SPLIT_NAMES = ["main_layer", *(f"forward_fold_{i}" for i in range(1, 5))]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    family: str
    alpha: float = 1.0
    depth: int = 6
    knots: int = 5
    log_distance: bool = False
    log_target: bool = False
    smearing: bool = False


@dataclass
class FittedModel:
    config: ModelConfig
    pipeline: Pipeline
    smear_factor: float = 1.0

    def predict_rates(self, features: pd.DataFrame) -> np.ndarray:
        predictions = np.asarray(self.pipeline.predict(features), dtype=float)
        if self.config.log_target:
            predictions = np.exp(predictions) * self.smear_factor
        if not np.isfinite(predictions).all():
            raise ValueError(f"{self.config.name} produced nonfinite rates.")
        return predictions


def load_development(project_root: Path) -> tuple[pd.DataFrame, dict]:
    source = project_root / "data" / "train-test.csv"
    split_file = project_root / "data" / "processed" / "validation_assignments.csv"
    split_record = json.loads((project_root / "outputs" / "validation_coverage.json").read_text(encoding="utf-8"))
    fingerprints = {
        "labeled_data_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "assignments_sha256": hashlib.sha256(split_file.read_bytes()).hexdigest(),
    }
    if (
        fingerprints["labeled_data_sha256"] != split_record["source"]["sha256"]
        or fingerprints["assignments_sha256"] != split_record["assignments_sha256"]
    ):
        raise ValueError("The labeled data or validation assignments changed since Step 2.")
    loads = pd.read_csv(source, usecols=["load_id", *RAW_FEATURES, TARGET])
    assignments = pd.read_csv(split_file).rename(columns={"date": "assigned_date"})
    development = assignments.merge(loads, on="load_id", how="outer", validate="one_to_one")
    if not development["date"].eq(development["assigned_date"]).all():
        raise ValueError("Load IDs and dates must match the saved validation assignments.")
    if not development[TARGET].gt(0).all() or not np.isfinite(development[TARGET]).all():
        raise ValueError("The observed freight rates must be finite and positive.")
    return development.drop(columns="assigned_date"), fingerprints


def prepare_features(loads: pd.DataFrame) -> pd.DataFrame:
    features = loads[RAW_FEATURES].copy()
    features["weekday"] = pd.to_datetime(features.pop("date"), format="%Y-%m-%d").dt.day_name()
    features["weight"] = features["weight"].where(features["weight"] > 0)
    if not features["distance"].gt(0).all() or not np.isfinite(features["distance"]).all():
        raise ValueError("Distance must be finite and positive.")
    return features[NUMERIC + CATEGORICAL]


def make_pipeline(config: ModelConfig, seed: int, threads: int) -> Pipeline:
    if config.family == "catboost":
        preprocessor = ColumnTransformer(
            [("numeric", SimpleImputer(strategy="median"), NUMERIC)],
            remainder="passthrough",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
        regressor = CatBoostRegressor(
            iterations=350, learning_rate=0.05, depth=config.depth,
            loss_function="RMSE", random_seed=seed, thread_count=threads,
            verbose=False, allow_writing_files=False, cat_features=CATEGORICAL,
        )
    else:
        numeric_steps = [("impute", SimpleImputer(strategy="median"))]
        if config.log_distance:
            preprocessor = ColumnTransformer([
                ("distance", FunctionTransformer(np.log, feature_names_out="one-to-one"), [0]),
                ("weight", "passthrough", [1]),
            ])
            numeric_steps.append(("log_distance", preprocessor))
        numeric_steps.append(("scale", MinMaxScaler()))
        if config.family == "polynomial_ridge":
            numeric_steps.append(("terms", PolynomialFeatures(degree=2, include_bias=False)))
        if config.family == "gam":
            numeric_steps.append(("terms", SplineTransformer(
                n_knots=config.knots, knots="quantile", degree=3,
                extrapolation="linear", include_bias=False,
            )))
        preprocessor = ColumnTransformer([
            ("numeric", Pipeline(numeric_steps), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ], sparse_threshold=1.0)
        regressor = Ridge(alpha=config.alpha, solver="lsqr", tol=1e-6)
    return Pipeline([("features", preprocessor), ("model", regressor)])


def fit_model(
    features: pd.DataFrame,
    labels: pd.Series,
    config: ModelConfig,
    seed: int,
    threads: int,
) -> FittedModel:
    pipeline = make_pipeline(config, seed, threads)
    response = np.log(labels) if config.log_target else labels
    pipeline.fit(features, response)
    factor = float(np.exp(response - pipeline.predict(features)).mean()) if config.smearing else 1.0
    return FittedModel(config, pipeline, factor)
