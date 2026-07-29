"""Deterministic reports for classical direct multi-horizon evaluation."""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Final, Iterable

if "MPLCONFIGDIR" not in os.environ:
    mpl_config_dir = (
        Path(tempfile.gettempdir()) / "energy_classical_forecasting_matplotlib"
    )
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .classical_forecasting import HORIZONS, MODEL_NAMES
from .provenance import CLEAN_WORKING_TREE_STATE

if TYPE_CHECKING:
    from .classical_forecasting import ClassicalForecastingArtifacts


HORIZON_MAE_FIGURE: Final = "horizon_mae_curve.png"
HORIZON_WAPE_FIGURE: Final = "horizon_wape_curve.png"
DEVELOPMENT_PATH_FIGURE: Final = "development_forecast_vs_actual_60d.png"
REUSED_AUDIT_PATH_FIGURE: Final = "reused_audit_forecast_vs_actual_60d.png"
FIGURE_FILENAMES: Final = (
    HORIZON_MAE_FIGURE,
    HORIZON_WAPE_FIGURE,
    DEVELOPMENT_PATH_FIGURE,
    REUSED_AUDIT_PATH_FIGURE,
)

MODEL_LABELS: Final = {
    "previous_day_persistence": "Previous-Day Persistence",
    "weekly_seasonal_persistence": "Weekly Seasonal Persistence",
    "arima": "ARIMA (2, 1, 2)",
    "sarima_weekly": "Weekly SARIMA",
}
MODEL_COLORS: Final = {
    "previous_day_persistence": "#6B7280",
    "weekly_seasonal_persistence": "#D97706",
    "arima": "#2563EB",
    "sarima_weekly": "#15803D",
}
ACTUAL_COLOR: Final = "#111827"

_HORIZON_METRIC_COLUMNS: Final = (
    "evaluation_scope",
    "model",
    "horizon_days",
    "origins_evaluated",
    "prediction_rows",
    "evaluation_start_origin",
    "evaluation_end_origin",
    "mae_raw_unit",
    "rmse_raw_unit",
    "mape_percent",
    "wape_percent",
    "mean_error_raw_unit",
    "r2",
    "mape_rows_used",
    "mape_zero_actual_rows_excluded",
    "negative_prediction_rows",
    "fit_warning_count",
    "nonconverged_fit_count",
)
_REPRESENTATIVE_PATH_COLUMNS: Final = (
    "date",
    "evaluation_scope",
    "forecast_origin_date",
    "forecast_step",
    "actual_consumption_raw_unit",
    *MODEL_NAMES,
)
_ORIGIN_REPORT_COLUMNS: Final = (
    "evaluation_scope",
    "origin_number",
    "forecast_origin_date",
    "training_start_date",
    "training_end_date",
    "training_rows",
    "maximum_target_date",
    "reused_audit_start_date",
)
_FULL_GIT_SHA = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")


def _require_columns(
    frame: pd.DataFrame,
    required: Iterable[str],
    table_name: str,
) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{table_name} is missing required columns: {', '.join(missing)}"
        )


def prepare_horizon_curve_data(
    artifacts: ClassicalForecastingArtifacts,
    metric_column: str,
) -> pd.DataFrame:
    """Return one complete ordered development curve for every fixed model."""
    if metric_column not in {"mae_raw_unit", "wape_percent"}:
        raise ValueError(
            "Horizon curves support only 'mae_raw_unit' and 'wape_percent'"
        )

    metrics = artifacts.horizon_metrics
    _require_columns(
        metrics,
        ("evaluation_scope", "model", "horizon_days", metric_column),
        "Classical horizon metrics",
    )
    development = metrics.loc[
        metrics["evaluation_scope"].eq("development"),
        ["model", "horizon_days", metric_column],
    ].copy()
    if development.empty:
        raise ValueError("Development horizon metrics must not be empty")
    if set(development["model"]) != set(MODEL_NAMES):
        raise ValueError(
            "Development horizon metrics must contain exactly the four fixed models"
        )

    ordered_parts: list[pd.DataFrame] = []
    for model in MODEL_NAMES:
        model_rows = development.loc[development["model"].eq(model)].copy()
        if model_rows["horizon_days"].duplicated().any():
            raise ValueError(
                f"Development horizon metrics contain duplicate rows for {model}"
            )
        if set(model_rows["horizon_days"]) != set(HORIZONS):
            raise ValueError(
                f"Development horizon metrics for {model} must contain every "
                "supported horizon"
            )
        model_rows["horizon_days"] = pd.Categorical(
            model_rows["horizon_days"],
            categories=HORIZONS,
            ordered=True,
        )
        model_rows = model_rows.sort_values("horizon_days").reset_index(drop=True)
        values = pd.to_numeric(model_rows[metric_column], errors="coerce").to_numpy(
            dtype="float64"
        )
        if not np.isfinite(values).all():
            raise ValueError(
                f"Development {metric_column} values for {model} must be finite"
            )
        model_rows["horizon_days"] = model_rows["horizon_days"].astype("int64")
        ordered_parts.append(model_rows)
    return pd.concat(ordered_parts, ignore_index=True)


def _prepare_representative_path(
    artifacts: ClassicalForecastingArtifacts,
    scope: str,
) -> pd.DataFrame:
    paths = artifacts.representative_paths
    _require_columns(
        paths,
        _REPRESENTATIVE_PATH_COLUMNS,
        "Classical representative paths",
    )
    selected = paths.loc[
        paths["evaluation_scope"].eq(scope),
        list(_REPRESENTATIVE_PATH_COLUMNS),
    ].copy()
    if len(selected) != 60:
        raise ValueError(
            f"Representative path for {scope} must contain exactly 60 rows"
        )

    try:
        selected["date"] = pd.to_datetime(selected["date"], errors="raise")
        selected["forecast_origin_date"] = pd.to_datetime(
            selected["forecast_origin_date"], errors="raise"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Representative path dates for {scope} must be valid"
        ) from exc
    if selected["date"].dt.tz is not None:
        raise ValueError(f"Representative path dates for {scope} must be timezone-naive")
    if selected["forecast_origin_date"].dt.tz is not None:
        raise ValueError(
            f"Representative forecast origins for {scope} must be timezone-naive"
        )
    if not selected["date"].eq(selected["date"].dt.normalize()).all():
        raise ValueError(
            f"Representative path dates for {scope} must be calendar dates"
        )
    if not selected["forecast_origin_date"].eq(
        selected["forecast_origin_date"].dt.normalize()
    ).all():
        raise ValueError(
            f"Representative forecast origins for {scope} must be calendar dates"
        )
    if selected["forecast_origin_date"].nunique() != 1:
        raise ValueError(
            f"Representative path for {scope} must use one forecast origin"
        )

    steps = pd.to_numeric(selected["forecast_step"], errors="coerce")
    if not np.array_equal(steps.to_numpy(dtype="float64"), np.arange(1, 61)):
        raise ValueError(
            f"Representative path for {scope} must contain ordered steps 1 through 60"
        )
    origin = selected["forecast_origin_date"].iloc[0]
    expected_dates = pd.Series(
        origin + pd.to_timedelta(np.arange(1, 61), unit="D"),
        index=selected.index,
    )
    if not selected["date"].equals(expected_dates):
        raise ValueError(
            f"Representative path dates for {scope} must equal origin plus step"
        )

    numeric_columns = ("actual_consumption_raw_unit", *MODEL_NAMES)
    numeric = selected.loc[:, numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(numeric.to_numpy(dtype="float64")).all():
        raise ValueError(
            f"Representative path values for {scope} must be complete and finite"
        )
    selected.loc[:, numeric_columns] = numeric
    return selected.reset_index(drop=True)


def _save_horizon_curve(
    data: pd.DataFrame,
    *,
    metric_column: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for model in MODEL_NAMES:
        series = data.loc[data["model"].eq(model)].sort_values("horizon_days")
        values = series[metric_column].to_numpy(dtype="float64")
        if metric_column == "mae_raw_unit":
            values = values / 1_000_000
        ax.plot(
            series["horizon_days"],
            values,
            marker="o",
            markersize=6,
            linewidth=2.1,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
    ax.set_title(title)
    ax.set_xlabel("Forecast horizon (days)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(HORIZONS)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_representative_path(
    path_data: pd.DataFrame,
    *,
    title_prefix: str,
    output_path: Path,
) -> None:
    origin = pd.Timestamp(path_data["forecast_origin_date"].iloc[0]).date()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        path_data["date"],
        path_data["actual_consumption_raw_unit"] / 1_000_000,
        color=ACTUAL_COLOR,
        linewidth=2.6,
        label="Actual",
        zorder=5,
    )
    for model in MODEL_NAMES:
        ax.plot(
            path_data["date"],
            path_data[model] / 1_000_000,
            color=MODEL_COLORS[model],
            linewidth=1.8,
            label=MODEL_LABELS[model],
        )
    ax.set_title(f"{title_prefix}: 60-Day Forecast vs Actual (Origin {origin})")
    ax.set_xlabel("Target date")
    ax.set_ylabel("Daily consumption (million raw units)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_classical_forecasting_figures(
    artifacts: ClassicalForecastingArtifacts,
    output_dir: Path,
) -> dict[str, Path]:
    """Write the four required figures directly under ``output_dir``."""
    mae_data = prepare_horizon_curve_data(artifacts, "mae_raw_unit")
    wape_data = prepare_horizon_curve_data(artifacts, "wape_percent")
    development_path = _prepare_representative_path(artifacts, "development")
    reused_path = _prepare_representative_path(
        artifacts, "reused_historical_audit"
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        HORIZON_MAE_FIGURE: output_dir / HORIZON_MAE_FIGURE,
        HORIZON_WAPE_FIGURE: output_dir / HORIZON_WAPE_FIGURE,
        DEVELOPMENT_PATH_FIGURE: output_dir / DEVELOPMENT_PATH_FIGURE,
        REUSED_AUDIT_PATH_FIGURE: output_dir / REUSED_AUDIT_PATH_FIGURE,
    }
    _save_horizon_curve(
        mae_data,
        metric_column="mae_raw_unit",
        ylabel="MAE (million raw units)",
        title="Development Error by Direct Forecast Horizon",
        output_path=output_paths[HORIZON_MAE_FIGURE],
    )
    _save_horizon_curve(
        wape_data,
        metric_column="wape_percent",
        ylabel="WAPE (%)",
        title="Development WAPE by Direct Forecast Horizon",
        output_path=output_paths[HORIZON_WAPE_FIGURE],
    )
    _save_representative_path(
        development_path,
        title_prefix="Final Development Origin",
        output_path=output_paths[DEVELOPMENT_PATH_FIGURE],
    )
    _save_representative_path(
        reused_path,
        title_prefix="Reused Historical Audit",
        output_path=output_paths[REUSED_AUDIT_PATH_FIGURE],
    )
    return output_paths


def _format_value(value: object) -> str:
    if value is None or value is pd.NA:
        return "NA"
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).date().isoformat()
    if isinstance(value, (tuple, list)):
        return ", ".join(_format_value(item) for item in value)
    if isinstance(value, (float, np.floating)):
        if np.isnan(float(value)):
            return "NA"
        return f"{float(value):,.6g}"
    return str(value)


def _escape_markdown(value: object) -> str:
    return _format_value(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(
    headers: Iterable[str],
    rows: Iterable[Iterable[object]],
) -> str:
    header_values = list(headers)
    lines = ["| " + " | ".join(header_values) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header_values)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_escape_markdown(value) for value in row) + " |")
    return "\n".join(lines)


def _origin_table(origins: pd.DataFrame) -> str:
    _require_columns(origins, _ORIGIN_REPORT_COLUMNS, "Classical origins")
    ordered = origins.loc[:, _ORIGIN_REPORT_COLUMNS].copy()
    scope_order = {"development": 0, "reused_historical_audit": 1}
    ordered["_scope_order"] = ordered["evaluation_scope"].map(scope_order)
    ordered = ordered.sort_values(
        ["_scope_order", "forecast_origin_date"], kind="mergesort"
    )
    headers = (
        "Scope",
        "Origin",
        "Forecast origin",
        "Training start",
        "Training end",
        "Training rows",
        "Maximum target date",
        "Reused-audit start",
    )
    return _markdown_table(
        headers,
        ordered.loc[:, _ORIGIN_REPORT_COLUMNS].itertuples(index=False, name=None),
    )


def _metric_table(horizon_metrics: pd.DataFrame) -> str:
    _require_columns(
        horizon_metrics,
        _HORIZON_METRIC_COLUMNS,
        "Classical horizon metrics",
    )
    ordered = horizon_metrics.copy()
    scope_order = {"development": 0, "reused_historical_audit": 1}
    model_order = {model: index for index, model in enumerate(MODEL_NAMES)}
    horizon_order = {horizon: index for index, horizon in enumerate(HORIZONS)}
    ordered["_scope_order"] = ordered["evaluation_scope"].map(scope_order)
    ordered["_model_order"] = ordered["model"].map(model_order)
    ordered["_horizon_order"] = ordered["horizon_days"].map(horizon_order)
    ordered = ordered.sort_values(
        ["_scope_order", "_model_order", "_horizon_order"], kind="mergesort"
    )

    rows = []
    for row in ordered.itertuples(index=False):
        rows.append(
            (
                row.evaluation_scope,
                MODEL_LABELS.get(row.model, row.model),
                row.horizon_days,
                row.origins_evaluated,
                f"{row.mae_raw_unit / 1_000_000:.3f}",
                f"{row.rmse_raw_unit / 1_000_000:.3f}",
                f"{row.mape_percent:.3f}%",
                f"{row.wape_percent:.3f}%",
                f"{row.mean_error_raw_unit / 1_000_000:.3f}",
                "NA" if pd.isna(row.r2) else f"{row.r2:.4f}",
                row.mape_rows_used,
                row.mape_zero_actual_rows_excluded,
                row.negative_prediction_rows,
                row.fit_warning_count,
                row.nonconverged_fit_count,
            )
        )
    return _markdown_table(
        (
            "Scope",
            "Model",
            "h",
            "Origins",
            "MAE (million)",
            "RMSE (million)",
            "MAPE",
            "WAPE",
            "Mean error (million)",
            "R²",
            "MAPE rows",
            "Zero actuals excluded",
            "Negative predictions",
            "Fit warnings",
            "Nonconverged fits",
        ),
        rows,
    )


def _manifest_table(run_manifest: pd.DataFrame) -> str:
    if len(run_manifest) != 1:
        raise ValueError("Classical run manifest must contain exactly one row")
    return _markdown_table(
        ("Manifest field", "Value"),
        (
            (column, run_manifest.iloc[0][column])
            for column in run_manifest.columns
        ),
    )


def _evaluation_date_text(value: date | str) -> str:
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Evaluation date must be a valid calendar date") from exc
    if parsed.tz is not None or parsed != parsed.normalize():
        raise ValueError("Evaluation date must be a timezone-naive calendar date")
    return parsed.date().isoformat()


def build_classical_experiment_markdown(
    artifacts: ClassicalForecastingArtifacts,
    *,
    git_commit: str,
    source_working_tree_state: str,
    input_filename: str,
    evaluation_date: date | str,
) -> str:
    """Build the tracked experiment report entirely from in-memory artifacts."""
    if source_working_tree_state != CLEAN_WORKING_TREE_STATE:
        raise RuntimeError(
            "Reproducible evaluation reports require a clean working tree."
        )
    if not _FULL_GIT_SHA.fullmatch(git_commit):
        raise RuntimeError("Experiment reports require a valid full Git commit.")
    if not str(input_filename).strip():
        raise ValueError("Input filename must not be empty")
    evaluated_on = _evaluation_date_text(evaluation_date)

    origin_table = _origin_table(artifacts.origins)
    metric_table = _metric_table(artifacts.horizon_metrics)
    manifest_table = _manifest_table(artifacts.run_manifest)
    config = artifacts.config
    reused_fraction = float(config.reused_audit_fraction)
    development_fraction = 1 - reused_fraction

    return f"""# Classical Multi-Horizon Forecast Evaluation

## Experiment Metadata

- Evaluation date: `{evaluated_on}`
- Source commit: `{git_commit.lower()}`
- Source working tree: `{source_working_tree_state}`
- Input file: `{input_filename}`
- Target unit: raw units; the physical meter unit remains unconfirmed

The reported results were produced from the committed source revision shown
above with a Git-verified clean working tree.

## Target and Horizons

At forecast origin **D**, the direct target at horizon **h** is total daily
system consumption on **D+h**. Supported horizons are **{", ".join(str(value) for value in HORIZONS)} days**.
Each model generates one complete 60-day path, and the requested horizon values
are extracted from that path. This is direct daily multi-horizon evaluation,
not a monthly forecast and not the existing rolling next-seven-day total target.

## Fixed Research Models

1. **Previous-Day Persistence:** every step equals the last observation on D.
2. **Weekly Seasonal Persistence:** repeats the completed D-6 through D block;
   h=1 uses D-6, h=7 uses D, and the pattern repeats.
3. **ARIMA:** `order=(2, 1, 2)`, no seasonal component, `trend=None`,
   `enforce_stationarity=False`, and `enforce_invertibility=False`.
4. **Weekly SARIMA:** `order=(1, 1, 1)`,
   `seasonal_order=(1, 0, 1, 7)`, `trend=None`,
   `enforce_stationarity=False`, and `enforce_invertibility=False`.

The classical specifications are fixed for this research phase. There is no
order search, tuning, exogenous regression, or weather input.

## Chronological Evaluation Origins

The ordered daily series uses a {development_fraction:.0%} development period
and a {reused_fraction:.0%} reused historical audit. Development origins are
the final {config.development_origin_count} qualifying month ends, with at least
{config.minimum_training_days} completed training days. Every development
origin requires its D+60 target to remain inside development. Reused-audit
origins begin on or after the chronological audit boundary and also require a
complete D+60 target. Dates are never shuffled.

{origin_table}

## Leakage Controls

- Training ends on D for every origin.
- No observation after D is passed to persistence history or model fitting.
- Each ARIMA/SARIMA model is instantiated and fitted once per origin, then
  forecasts the complete 60-step path.
- The stored horizon-h prediction corresponds exactly to D+h.
- Actual values are joined only after predictions are generated.
- All four models use identical origins and horizons.

## Metrics

- **MAE:** mean absolute forecast error.
- **RMSE:** square root of mean squared forecast error.
- **MAPE:** mean absolute percentage error, excluding only zero actuals and
  recording the excluded-row count.
- **WAPE:** sum of absolute errors divided by the sum of absolute actuals.
- **Mean error:** prediction minus actual; positive values mean overprediction.
- **R²:** `sklearn.metrics.r2_score` for each scope/model/horizon group. R² may
  be negative, and a high R² alone does not prove forecast quality. It can be
  unstable when only a few forecast origins are available.

## Horizon Results

MAE, RMSE, and mean error are shown in million raw units. These tables are
rendered from the in-memory evaluation artifacts.

{metric_table}

## Interpretation

D+1 is the strongest horizon in the aggregate development results. D+3 to D+7
forecasts are progressively less reliable than D+1. They may remain useful as
short-range research estimates, but uncertainty and error increase with
horizon. This does not claim strict monotonic degradation for every model or
every audit origin.

Fixed-origin D+14 to D+60 forecasts are weak. No model dominates every horizon,
and negative long-horizon R-squared results remain visible. These fixed-origin
paths must not be confused with rolling one-day operation.

## Run Manifest

{manifest_table}

## Generated Outputs

- `classical_evaluation_origins.csv`
- `classical_predictions.csv`
- `classical_origin_metrics.csv`
- `classical_horizon_metrics.csv`
- `classical_representative_paths.csv`
- `classical_fit_diagnostics.csv`
- `classical_run_manifest.csv`
- `{HORIZON_MAE_FIGURE}`
- `{HORIZON_WAPE_FIGURE}`
- `{DEVELOPMENT_PATH_FIGURE}`
- `{REUSED_AUDIT_PATH_FIGURE}`

## Limitations

- The physical meter unit remains unconfirmed, so values are labelled raw units.
- Daily targets are reconstructed by allocating cumulative-reading intervals.
- Source ingestion and release timestamps are unavailable.
- ARIMA and SARIMA orders are fixed research specifications, not optimized.
- Weekly seasonality is an assumed research baseline, not a proven mechanism.
- R² can be unstable when calculated from few forecast origins.
- Long-horizon forecast errors are correlated because target dates and training
  histories overlap.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- This retrospective experiment does not create an operational 2025 accuracy
  claim.
"""


def write_classical_experiment_report(
    artifacts: ClassicalForecastingArtifacts,
    report_path: Path,
    *,
    git_commit: str,
    source_working_tree_state: str,
    input_filename: str,
    evaluation_date: date | str,
) -> Path:
    """Write the tracked Markdown only after provenance validation succeeds."""
    markdown = build_classical_experiment_markdown(
        artifacts,
        git_commit=git_commit,
        source_working_tree_state=source_working_tree_state,
        input_filename=input_filename,
        evaluation_date=evaluation_date,
    )
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown, encoding="utf-8")
    return report_path


__all__ = [
    "DEVELOPMENT_PATH_FIGURE",
    "FIGURE_FILENAMES",
    "HORIZON_MAE_FIGURE",
    "HORIZON_WAPE_FIGURE",
    "REUSED_AUDIT_PATH_FIGURE",
    "build_classical_experiment_markdown",
    "prepare_horizon_curve_data",
    "write_classical_experiment_report",
    "write_classical_forecasting_figures",
]
