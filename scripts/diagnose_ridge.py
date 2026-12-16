"""Record Ridge residuals on the first forward fold's training loads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from freight_models import TARGET, ModelConfig, fit_model, load_development, prepare_features


def residual_summary(data: pd.DataFrame, field: str, edges) -> pd.DataFrame:
    bins = pd.cut(data[field], edges, include_lowest=True)
    return data.groupby(bins, observed=True).agg(
        loads=("error", "size"),
        position=(field, "median"),
        mean_error=("error", "mean"),
        median_error=("error", "median"),
        mae=("absolute_error", "mean"),
        median_absolute_error=("absolute_error", "median"),
    ).reset_index().assign(band=lambda frame: frame[field].astype(str)).drop(columns=field)


def run(project_root: Path, output_dir: Path, seed: int, threads: int) -> None:
    loads, fingerprints = load_development(project_root)
    early = loads.loc[loads["forward_fold_1"].eq("train")].copy()
    features = prepare_features(early)
    estimator = fit_model(
        features, early[TARGET], ModelConfig("ridge_residual_reference", "ridge"),
        seed, threads,
    )
    early["fitted_rate"] = estimator.predict_rates(features)
    early["error"] = early["fitted_rate"] - early[TARGET]
    early["absolute_error"] = early["error"].abs()
    by_distance = residual_summary(early, "distance", [0, 250, 500, 1000, 1500, 2000, 2500, 3000, np.inf])
    by_fitted_rate = residual_summary(early, "fitted_rate", [-np.inf, 500, 1000, 2000, 3000, 4000, 5000, np.inf])
    summary = {
        **fingerprints,
        "training_loads": len(early),
        "first_date": early["date"].min(),
        "last_date": early["date"].max(),
        "error_definition": "Predicted rate minus observed rate in dollars.",
        "by_distance": by_distance.to_dict(orient="records"),
        "by_fitted_rate": by_fitted_rate.to_dict(orient="records"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ridge_diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.1), layout="constrained")
    fig.suptitle("Ridge Residual Diagnostics | January–March 2025", fontsize=16, fontweight="bold")
    axes[0].axhline(0, color="#596D77", linestyle="--", linewidth=1)
    axes[0].plot(by_distance["position"], by_distance["median_error"],
                 marker="o", color="#087E8B", label="Median error")
    axes[0].plot(by_distance["position"], by_distance["mean_error"],
                 marker="s", color="#C05A25", label="Mean error")
    axes[0].set(title="Signed error by distance", xlabel="Median distance within band (mi)",
                ylabel="Predicted minus observed rate (USD)")
    axes[1].plot(by_fitted_rate["position"], by_fitted_rate["median_absolute_error"],
                 marker="o", color="#087E8B", label="Median absolute error")
    axes[1].plot(by_fitted_rate["position"], by_fitted_rate["mae"],
                 marker="s", color="#C05A25", label="MAE")
    axes[1].set(title="Absolute error by fitted rate", xlabel="Median fitted rate within band (USD)",
                ylabel="Absolute error (USD)")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
        axis.legend(frameon=False, fontsize="small")
    fig.savefig(output_dir / "ridge_diagnostics.png", dpi=165, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args.project_root, args.output_dir or args.project_root / "outputs", args.seed, args.threads)


if __name__ == "__main__":
    main()
