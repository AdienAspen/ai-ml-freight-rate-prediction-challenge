# Freight Rate Prediction Challenge

Estimate the total posted freight rate in USD for each load. The selected model is depth-4 CatBoost. It was compared with Ridge, degree-2 polynomial Ridge, and a generalized additive model using a main validation layer and four expanding forward folds.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the following commands from the repository root. The lockfile pins the environment to Python 3.12 and the validated dependency versions.

```shell
uv sync --locked
```

On Windows, the bundled `uv.cmd` wrapper is also available. Use `.\uv.cmd` in place of `uv` if you want the project's local cache and Python environment settings.

Place the four CSVs supplied by Spotter in `data/`. Use these filenames, matching the assessment package.

| File | Purpose |
| --- | --- |
| `train-test.csv` | 48,000 labeled development loads from January through October 2025 |
| `validation.csv` | 12,000 November-December loads requiring predictions |
| `validation-predictions-template.csv` | Required validation IDs and submission column order |
| `december-chart-inputs.csv` | The 31 dates and fixed shipment details for the December chart |

Keep supplied data in your local checkout. Submit the requested output files separately.

## Reproduce the analysis

```shell
uv run --locked python scripts/audit_data.py
uv run --locked python scripts/define_validation.py
uv run --locked python scripts/diagnose_ridge.py
uv run --locked python scripts/compare_models.py
uv run --locked python scripts/compare_paired_errors.py
uv run --locked python scripts/analyze_error_tail.py
uv run --locked python scripts/compare_high_rates.py
```

The main layer trains on January-August and validates on September-October. The four forward folds expand the training window and validate on later loads. See [development setup](docs/DEVELOPMENT_SETUP.md) for environment and output locations.

## Refit, predict, and verify

```shell
uv run --locked python scripts/refit_final_model.py
uv run --locked python scripts/generate_predictions.py
uv run --locked python score.py --predictions validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv
```

The final refit uses all 48,000 labeled loads. The prediction script uses that saved pipeline to write `validation_predictions.csv` and `outputs/december_chart_inputs.csv`. Spotter's scorer checks the submissions and creates `scorer_results/candidate_december.png`. The original December template stays in `data/`.

## Submission

- Repository with the solution code, dependencies, and run instructions.
- `validation_predictions.csv` with exactly `load_id,predicted_rate`.
- Analytical PDF with the validation approach and the December chart from the supplied scorer.
- A two- to three-minute Loom with the camera on.
