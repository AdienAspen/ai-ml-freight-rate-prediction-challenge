"""Audit the supplied data and explore rates in the first forward training window."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
LABEL = "posted_rate"
PREDICTION = "predicted_rate"
COORDINATES = {
    "pickup_lat": 90,
    "pickup_lon": 180,
    "delivery_lat": 90,
    "delivery_lon": 180,
}
EQUIPMENT_COLORS = {"Dry Van": "#087E8B", "Flatbed": "#C05A25", "Reefer": "#625AB0"}
DISTANCE_BANDS = [0, 250, 500, 1000, 1500, 2000, 2500, 3000, np.inf]
PERCENTILES = {"p01": 0.01, "p25": 0.25, "median": 0.5, "p75": 0.75, "p99": 0.99}


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype={name: "string" for name in ["load_id", "pickup", "delivery", "equipment", "date"]},
    )


def counts(values: pd.Series) -> dict:
    return {str(key): int(value) for key, value in values.items() if value}


def number_summary(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    quantiles = values.quantile(list(PERCENTILES.values()))
    summary = {"count": int(values.count()), "min": values.min(), "mean": values.mean(),
               "std": values.std(), "max": values.max()}
    summary.update({name: quantiles.loc[percentile] for name, percentile in PERCENTILES.items()})
    return {name: None if pd.isna(value) else float(value) for name, value in summary.items()}


def month_summary(frame: pd.DataFrame) -> list[dict]:
    months = frame["date"].dt.strftime("%Y-%m")
    summaries = []
    for month, group in frame.groupby(months, sort=True):
        weight = group["weight"]
        summaries.append({
            "month": month,
            "loads": len(group),
            "observed_days": int(group["date"].nunique()),
            "routes": group.groupby(["pickup", "delivery"]).ngroups,
            "equipment": counts(group["equipment"].value_counts()),
            "median_distance": float(group["distance"].median()),
            "median_valid_weight": float(weight.where(weight > 0).median()),
            "missing_weight": int(weight.isna().sum()),
            "nonpositive_weight": int(weight.le(0).sum()),
        })
    return summaries


def audit_shipments(raw: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    frame = raw.copy()
    numeric_columns = ["distance", "weight", *COORDINATES, "market_index", "quote_signal", LABEL]
    invalid_numeric = {}
    for column in numeric_columns:
        if column not in frame:
            continue
        raw_series = frame[column]
        parsed = pd.to_numeric(raw_series, errors="coerce")
        invalid = raw_series.notna() & ~np.isfinite(parsed)
        if invalid.any():
            invalid_numeric[column] = int(invalid.sum())
        frame[column] = parsed.where(np.isfinite(parsed))
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")

    categories = ["pickup", "delivery", "equipment"]
    audit = {
        "rows": len(frame),
        "columns": list(frame.columns),
        "missing": counts(raw.isna().sum()),
        "invalid_numeric": invalid_numeric,
        "invalid_or_missing_dates": int(frame["date"].isna().sum()),
        "date_start": str(frame["date"].min().date()),
        "date_end": str(frame["date"].max().date()),
        "dates_sorted": bool(frame["date"].is_monotonic_increasing),
        "duplicate_rows": int(raw.duplicated().sum()),
        "repeated_common_inputs": int(frame.duplicated(subset=INPUTS).sum()),
        "nonpositive": {
            column: int(frame[column].le(0).sum())
            for column in ["distance", "weight", LABEL] if column in frame
        },
        "negative_weight": int(frame["weight"].lt(0).sum()),
        "out_of_range_coordinates": {
            column: int(frame[column].abs().gt(limit).sum())
            for column, limit in COORDINATES.items() if column in frame
        },
        "category_whitespace": {
            column: int(frame[column].ne(frame[column].str.strip()).sum())
            for column in categories
        },
        "category_counts": {column: int(frame[column].nunique()) for column in categories},
        "equipment_counts": counts(frame["equipment"].value_counts()),
        "routes": frame.groupby(["pickup", "delivery"]).ngroups,
        "input_ranges": {name: number_summary(frame[name]) for name in ["distance", "weight"]},
        "months": month_summary(frame),
    }
    if "load_id" in raw:
        ids = raw["load_id"]
        audit.update({
            "unique_ids": int(ids.nunique()),
            "missing_ids": int(ids.isna().sum()),
            "duplicate_ids": int(ids.duplicated().sum()),
        })
    return audit, frame


def coverage(reference: pd.DataFrame, future: pd.DataFrame) -> dict:
    keys = {
        "pickup": ["pickup"],
        "delivery": ["delivery"],
        "equipment": ["equipment"],
        "route": ["pickup", "delivery"],
        "route_and_equipment": ["pickup", "delivery", "equipment"],
    }
    result = {}
    for name, columns in keys.items():
        known = pd.MultiIndex.from_frame(reference[columns]).drop_duplicates()
        observed = pd.MultiIndex.from_frame(future[columns])
        unseen = ~observed.isin(known)
        result[name] = {
            "training_levels": len(known),
            "future_levels": int(observed.nunique()),
            "unseen_levels": int(observed[unseen].nunique()),
            "unseen_loads": int(unseen.sum()),
            "unseen_load_share": float(unseen.mean()),
        }
    return result


def weight_counts(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    quality = frame[columns].assign(
        missing_weight=frame["weight"].isna(),
        negative_weight=frame["weight"].lt(0),
    )
    grouped = quality.groupby(columns, dropna=False).agg(
        loads=("missing_weight", "size"),
        missing=("missing_weight", "sum"),
        negative=("negative_weight", "sum"),
    )
    grouped["affected"] = grouped["missing"] + grouped["negative"]
    return grouped.reset_index()


def weight_quality(train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    route_columns = ["pickup", "delivery"]
    training_routes = pd.MultiIndex.from_frame(train[route_columns])
    validation_routes = pd.MultiIndex.from_frame(validation[route_columns])
    known_routes = validation_routes.isin(training_routes)
    known_cities = validation["pickup"].isin(train["pickup"]) & validation["delivery"].isin(train["delivery"])
    validation_status = validation.assign(
        route_status=np.where(known_routes, "Known route", "New route"),
    )
    routes = weight_counts(validation, route_columns)
    affected_routes = routes.loc[routes["affected"] > 0]
    most_affected = affected_routes.sort_values(
        ["affected", "loads", "pickup", "delivery"], ascending=[False, False, True, True]
    ).head(6)

    return {
        "by_equipment": {
            "train_test": weight_counts(train, ["equipment"]).to_dict(orient="records"),
            "validation": weight_counts(validation, ["equipment"]).to_dict(orient="records"),
        },
        "validation_by_route_status": weight_counts(validation_status, ["route_status"]).to_dict(
            orient="records"
        ),
        "new_route_loads_with_known_pickup_and_delivery": int((~known_routes & known_cities).sum()),
        "new_route_loads_with_new_pickup_or_delivery": int((~known_routes & ~known_cities).sum()),
        "validation_routes_with_affected_weights": len(affected_routes),
        "validation_routes_with_multiple_affected_weights": int(affected_routes["affected"].gt(1).sum()),
        "most_affected_validation_routes": most_affected.to_dict(orient="records"),
    }


def explore_training(train: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # January through March is the common training history of all four forward folds.
    early = train.loc[train["date"].between("2025-01-01", "2025-03-31")].copy()
    early["rate_per_mile"] = early[LABEL].div(early["distance"].where(early["distance"] > 0))
    early["weight"] = early["weight"].where(early["weight"] > 0)
    early["distance_band"] = pd.cut(early["distance"], DISTANCE_BANDS, right=False)
    bands = (early.groupby(["equipment", "distance_band"], observed=True)
             .agg(loads=(LABEL, "size"), median_distance=("distance", "median"),
                  median_rate=(LABEL, "median"), median_rate_per_mile=("rate_per_mile", "median"))
             .reset_index())
    bands["distance_band"] = bands["distance_band"].astype(str)
    monthly = (early.groupby(early["date"].dt.strftime("%Y-%m"))
               .agg(loads=(LABEL, "size"), median_distance=("distance", "median"),
                    median_rate=(LABEL, "median"), median_rate_per_mile=("rate_per_mile", "median"),
                    p25_rate_per_mile=("rate_per_mile", lambda rates: rates.quantile(0.25)),
                    p75_rate_per_mile=("rate_per_mile", lambda rates: rates.quantile(0.75)))
               .reset_index(names="month"))
    equipment = (early.groupby("equipment")
                 .agg(loads=(LABEL, "size"), median_distance=("distance", "median"),
                      median_rate=(LABEL, "median"), median_rate_per_mile=("rate_per_mile", "median"))
                 .reset_index())
    matched = early.loc[
        early["equipment"].eq("Dry Van") & early["distance"].between(500, 1000, inclusive="left")
    ]
    common_routes = (matched.groupby(["pickup", "delivery"])
                     .agg(loads=(LABEL, "size"), median_distance=("distance", "median"),
                          median_rate=(LABEL, "median"))
                     .nlargest(6, "loads").reset_index())
    weekdays = (early.groupby(early["date"].dt.day_name())
                .agg(loads=(LABEL, "size"), median_rate_per_mile=("rate_per_mile", "median"))
                .reset_index(names="weekday"))
    columns = [LABEL, "rate_per_mile", "distance", "weight", "market_index", "quote_signal"]
    stats = {column: number_summary(early[column]) for column in columns}
    tails = {}
    for column in [LABEL, "rate_per_mile", "distance", "weight"]:
        values = early[column].dropna()
        quartiles = values.quantile([0.25, 0.75])
        width = quartiles.loc[0.75] - quartiles.loc[0.25]
        lower = quartiles.loc[0.25] - 1.5 * width
        upper = quartiles.loc[0.75] + 1.5 * width
        tails[column] = {
            "skewness": float(values.skew()),
            "lower_fence": float(lower),
            "upper_fence": float(upper),
            "below_fence": int(values.lt(lower).sum()),
            "above_fence": int(values.gt(upper).sum()),
        }
    summary = {
        "rows": len(early),
        "date_start": str(early["date"].min().date()),
        "date_end": str(early["date"].max().date()),
        "summary_statistics": stats,
        "tails": tails,
        "target_pearson": early[columns].corr()[LABEL].round(4).to_dict(),
        "target_spearman": early[columns].corr(method="spearman")[LABEL].round(4).to_dict(),
        "by_month": monthly.to_dict(orient="records"),
        "by_equipment": equipment.to_dict(orient="records"),
        "by_distance_band_and_equipment": bands.to_dict(orient="records"),
        "common_dry_van_routes_500_to_999_miles": common_routes.to_dict(orient="records"),
        "by_weekday": weekdays.to_dict(orient="records"),
    }
    return summary, early, bands, monthly


def plot_training(early: pd.DataFrame, bands: pd.DataFrame, monthly: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), layout="constrained")
    fig.suptitle("Freight Rate Exploration | January–March 2025", x=0.045, ha="left",
                 fontsize=17, fontweight="bold", color="#173342")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.19)
        ax.set_axisbelow(True)

    ax = axes[0, 0]
    ax.hist(early[LABEL], bins=55, color="#087E8B", log=True)
    ax.axvline(early[LABEL].median(), color="#173342", linestyle="--", label="Median")
    ax.set(title="Posted rates and their upper tail", xlabel="Posted rate (USD)", ylabel="Loads (log scale)")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(frameon=False)

    ax = axes[0, 1]
    central = early.loc[early[LABEL] <= early[LABEL].quantile(0.99)]
    density = ax.hexbin(central["distance"], central[LABEL], gridsize=36, mincnt=1, cmap="Blues")
    fig.colorbar(density, ax=ax, label="Loads")
    ax.set(title="Distance and posted rate through the 99th rate percentile",
           xlabel="Distance (mi)", ylabel="Posted rate (USD)")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    ax = axes[1, 0]
    for equipment, group in bands.groupby("equipment"):
        group = group.loc[group["loads"] >= 20]
        ax.plot(group["median_distance"], group["median_rate_per_mile"],
                color=EQUIPMENT_COLORS.get(equipment), marker="o", label=equipment)
    ax.set(title="Rate per mile by distance and equipment",
           xlabel="Median distance within band (mi)", ylabel="Median rate per mile (USD/mi)")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    ax.fill_between(monthly["month"], monthly["p25_rate_per_mile"],
                    monthly["p75_rate_per_mile"], color="#087E8B", alpha=0.16, label="Middle 50%")
    ax.plot(monthly["month"], monthly["median_rate_per_mile"], color="#087E8B",
            marker="o", label="Median")
    ax.set(title="Rate per mile in the first training months", xlabel="Month", ylabel="Rate per mile (USD/mi)")
    ax.legend(frameon=False)

    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


def run(project_root: Path, output_dir: Path) -> None:
    data = project_root / "data"
    train_path = data / "train-test.csv"
    validation_path = data / "validation.csv"
    template_path = data / "validation-predictions-template.csv"
    december_path = data / "december-chart-inputs.csv"
    train_audit, train = audit_shipments(load_csv(train_path))
    validation_audit, validation = audit_shipments(load_csv(validation_path))
    december_audit, december = audit_shipments(load_csv(december_path))
    template = load_csv(template_path)
    stats, early, bands, monthly = explore_training(train)

    fixed = december[INPUTS].drop(columns="date")
    summary = {
        "files": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [train_path, validation_path, template_path, december_path]
        },
        "train_test": train_audit,
        "validation": validation_audit,
        "december": december_audit,
        "shared_model_inputs": INPUTS,
        "validation_columns_match_training_inputs": (
            validation.columns.tolist() == train.drop(columns=LABEL).columns.tolist()
        ),
        "train_validation_id_overlap": len(set(train["load_id"]) & set(validation["load_id"])),
        "template": {
            "rows": len(template),
            "columns": list(template.columns),
            "missing_ids": int(template["load_id"].isna().sum()),
            "duplicate_ids": int(template["load_id"].duplicated().sum()),
            "predictions_blank": int(template[PREDICTION].isna().sum()),
            "ids_match_validation": set(template["load_id"]) == set(validation["load_id"]),
        },
        "december_scenario": {
            "dates_match_calendar": set(december["date"]) == set(pd.date_range("2025-12-01", "2025-12-31")),
            "duplicate_dates": int(december["date"].duplicated().sum()),
            "fixed_shipment": fixed.iloc[0].to_dict() if len(fixed.drop_duplicates()) == 1 else None,
        },
        "coverage_against_all_labeled_loads": {
            "validation": coverage(train, validation),
            "december": coverage(train, december),
        },
        "weight_quality": weight_quality(train, validation),
        "early_training_eda": stats,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data_audit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot_training(early, bands, monthly, output_dir / "training_eda.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(args.project_root, args.output_dir or args.project_root / "outputs")


if __name__ == "__main__":
    main()
