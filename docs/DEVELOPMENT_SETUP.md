# Development Setup

Use Python 3.12 and uv. The Spotter package remains at its original paths. Keep the provided `requirements.txt` for the scorer. Its three dependency ranges are also included in `pyproject.toml`, alongside the modeling dependencies. The lockfile records the versions used by the project.

## Create the environment

With [uv](https://docs.astral.sh/uv/getting-started/installation/) available, run from the project root.

```shell
uv sync --locked
uv run --locked python score.py --help
```

On Windows, `.\uv.cmd` is an equivalent entry point. It uses the local copy of uv if present and keeps managed Python, the package cache, and Jupyter and Matplotlib settings under `.tools/`. Both entry points use the project `.venv/`.

For optional local settings, copy `.env.example` to `.env`. Pass `--env-file .env` to `uv run` when the settings are needed. The local file is ignored by Git.

## Project layout

- `data/` contains the original Spotter CSVs. Use `data/processed/` for derived data.
- `notebooks/` is for exploration and `scripts/` is for reproducible runs.
- `outputs/` is for generated tables, figures, and models. Save the submission report in `reports/`.
- The [README](../README.md) lists the full reproduction workflow.

With the fitted model saved in `outputs/`, generate both prediction files and run the supplied scorer through the locked environment. The scorer writes `scorer_results/candidate_december.png`.

```shell
uv run --locked python scripts/generate_predictions.py
uv run --locked python score.py --predictions validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv
```
