"""Deterministic reports for the trend-plus-residual boosting experiment."""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Final, Iterable

if "MPLCONFIGDIR" not in os.environ:
    mpl_config_dir = (
        Path(tempfile.gettempdir())
        / "energy_trend_residual_boosting_matplotlib"
    )
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .provenance import CLEAN_WORKING_TREE_STATE
from .trend_residual_boosting import (
    DIRECT_BOOSTING_MODEL,
    LINEAR_REFERENCE_MODEL,
    LOCAL_TREND_7_MODEL,
    LOCAL_TREND_30_MODEL,
    MODEL_LABELS,
    MODEL_ORDER,
    RESIDUAL_BOOSTING_MODEL,
    TREND_BOOSTING_OUTPUT_FILENAMES,
)

if TYPE_CHECKING:
    from .trend_residual_boosting import TrendResidualBoostingArtifacts


DEVELOPMENT_SCOPE: Final = "development"
REUSED_AUDIT_SCOPE: Final = "reused_historical_audit"

MODEL_COLORS: Final = {
    LINEAR_REFERENCE_MODEL: "#2563EB",
    LOCAL_TREND_7_MODEL: "#9CA3AF",
    LOCAL_TREND_30_MODEL: "#6B7280",
    DIRECT_BOOSTING_MODEL: "#D97706",
    RESIDUAL_BOOSTING_MODEL: "#15803D",
}
ACTUAL_COLOR: Final = "#111827"
ZERO_LINE_COLOR: Final = "#4B5563"

REUSED_AUDIT_FORECAST_FIGURE: Final = (
    "trend_boosting_reused_audit_forecast_vs_actual.png"
)
DEVELOPMENT_MAE_FIGURE: Final = (
    "trend_boosting_development_mae_comparison.png"
)
RESIDUAL_COMPARISON_FIGURE: Final = (
    "trend_boosting_residual_comparison.png"
)
FIGURE_FILENAMES: Final = (
    REUSED_AUDIT_FORECAST_FIGURE,
    DEVELOPMENT_MAE_FIGURE,
    RESIDUAL_COMPARISON_FIGURE,
)

_FORECAST_MODELS: Final = (
    LINEAR_REFERENCE_MODEL,
    DIRECT_BOOSTING_MODEL,
    RESIDUAL_BOOSTING_MODEL,
)
_RESIDUAL_MODELS: Final = (
    LINEAR_REFERENCE_MODEL,
    RESIDUAL_BOOSTING_MODEL,
)
_PREDICTION_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    "model",
    "config_id",
    "date",
    "actual_consumption_raw_unit",
    "predicted_consumption_raw_unit",
    "linear_component_raw_unit",
    "residual_correction_raw_unit",
    "error_raw_unit",
    "absolute_error_raw_unit",
    "squared_error_raw_unit_squared",
    "absolute_percentage_error_percent",
    "mape_eligible",
)
_SUMMARY_COLUMNS: Final = (
    "evaluation_scope",
    "model",
    "windows",
    "prediction_rows",
    "mae_raw_unit",
    "rmse_raw_unit",
    "mape_percent",
    "wape_percent",
    "mean_error_raw_unit",
    "r2",
    "mape_rows_used",
    "mape_zero_actual_rows_excluded",
    "negative_prediction_rows",
)
_ACCEPTANCE_COLUMNS: Final = (
    "rule",
    "threshold",
    "observed",
    "passed",
    "development_accepted",
    "audit_safety_passed",
    "conclusion",
)
_ACCEPTANCE_CONCLUSIONS: Final = {
    "residual_challenger_supported",
    "residual_challenger_not_supported",
}
_FULL_GIT_SHA: Final = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")
_SHA256: Final = re.compile(r"[0-9a-f]{64}")
_MANIFEST_SOURCE_COLUMNS: Final = (
    "input_filename",
    "input_sha256",
    "holiday_reference_filename",
    "holiday_reference_sha256",
    "holiday_feature_rows_checked",
    "holiday_feature_mismatch_count",
)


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


def _validated_dates(values: pd.Series, *, table_name: str) -> pd.Series:
    if values.isna().any():
        raise ValueError(f"{table_name} dates must not be missing")
    try:
        parsed = pd.to_datetime(values, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{table_name} dates must be valid") from exc
    if parsed.dt.tz is not None:
        raise ValueError(f"{table_name} dates must be timezone-naive")
    if not parsed.eq(parsed.dt.normalize()).all():
        raise ValueError(f"{table_name} dates must be calendar dates")
    if parsed.duplicated().any():
        raise ValueError(f"{table_name} dates must be unique")
    if not parsed.is_monotonic_increasing:
        raise ValueError(f"{table_name} dates must be strictly increasing")
    if len(parsed) > 1 and not parsed.diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError(f"{table_name} dates must be consecutive")
    return parsed


def _validated_finite_numeric(
    frame: pd.DataFrame,
    columns: Iterable[str],
    *,
    table_name: str,
) -> pd.DataFrame:
    prepared = frame.copy()
    for column in columns:
        if prepared[column].map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).any():
            raise ValueError(
                f"{table_name} column {column!r} must be numeric, not boolean"
            )
        numeric = pd.to_numeric(prepared[column], errors="coerce")
        values = numeric.to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError(
                f"{table_name} column {column!r} must be complete and finite"
            )
        prepared[column] = values
    return prepared


def _prepare_aligned_reused_predictions(
    artifacts: TrendResidualBoostingArtifacts,
    models: tuple[str, ...],
    *,
    value_column: str,
    table_name: str,
) -> pd.DataFrame:
    predictions = artifacts.predictions
    _require_columns(predictions, _PREDICTION_COLUMNS, "Trend-boosting predictions")
    selected = predictions.loc[
        predictions["evaluation_scope"].eq(REUSED_AUDIT_SCOPE)
        & predictions["model"].isin(models),
        list(_PREDICTION_COLUMNS),
    ].copy()
    if selected.empty:
        raise ValueError(f"{table_name} must not be empty")
    if set(selected["model"]) != set(models):
        missing = [model for model in models if model not in set(selected["model"])]
        raise ValueError(
            f"{table_name} is missing required models: {', '.join(missing)}"
        )

    common_dates: pd.Series | None = None
    common_actual: np.ndarray | None = None
    prepared_parts: dict[str, pd.DataFrame] = {}
    for model in models:
        model_rows = selected.loc[selected["model"].eq(model)].reset_index(drop=True)
        model_rows["date"] = _validated_dates(
            model_rows["date"],
            table_name=f"{table_name} {model}",
        )
        model_rows = _validated_finite_numeric(
            model_rows,
            (
                "actual_consumption_raw_unit",
                "predicted_consumption_raw_unit",
                "error_raw_unit",
                value_column,
            ),
            table_name=f"{table_name} {model}",
        )
        expected_error = (
            model_rows["predicted_consumption_raw_unit"].to_numpy()
            - model_rows["actual_consumption_raw_unit"].to_numpy()
        )
        if not np.allclose(
            model_rows["error_raw_unit"].to_numpy(),
            expected_error,
            rtol=0.0,
            atol=1e-6,
        ):
            raise ValueError(
                f"{table_name} {model} errors must equal prediction minus actual"
            )
        dates = model_rows["date"].reset_index(drop=True)
        actual = model_rows["actual_consumption_raw_unit"].to_numpy()
        if common_dates is None:
            common_dates = dates
            common_actual = actual
        else:
            if not dates.equals(common_dates):
                raise ValueError(
                    f"{table_name} models must use identical reused-audit dates"
                )
            if common_actual is None or not np.allclose(
                actual,
                common_actual,
                rtol=0.0,
                atol=1e-6,
            ):
                raise ValueError(
                    f"{table_name} models must use identical actual values"
                )
        prepared_parts[model] = model_rows

    if common_dates is None or common_actual is None:
        raise ValueError(f"{table_name} must not be empty")
    output = pd.DataFrame(
        {
            "date": common_dates,
            "actual_consumption_raw_unit": common_actual,
        }
    )
    for model in models:
        output[model] = prepared_parts[model][value_column].to_numpy()
    return output


def prepare_reused_audit_forecast_data(
    artifacts: TrendResidualBoostingArtifacts,
) -> pd.DataFrame:
    """Return aligned actual and model forecasts for the reused audit."""

    return _prepare_aligned_reused_predictions(
        artifacts,
        _FORECAST_MODELS,
        value_column="predicted_consumption_raw_unit",
        table_name="Reused-audit forecast figure data",
    )


def prepare_development_mae_comparison_data(
    artifacts: TrendResidualBoostingArtifacts,
) -> pd.DataFrame:
    """Return one ordered development-MAE row for each declared model."""

    metrics = artifacts.summary_metrics
    _require_columns(metrics, _SUMMARY_COLUMNS, "Trend-boosting summary metrics")
    selected = metrics.loc[
        metrics["evaluation_scope"].eq(DEVELOPMENT_SCOPE),
        list(_SUMMARY_COLUMNS),
    ].copy()
    if selected.duplicated(["evaluation_scope", "model"]).any():
        raise ValueError("Development summary metrics contain duplicate model rows")
    if set(selected["model"]) != set(MODEL_ORDER) or len(selected) != len(
        MODEL_ORDER
    ):
        raise ValueError(
            "Development summary metrics must contain exactly the five "
            "declared models"
        )
    selected = _validated_finite_numeric(
        selected,
        ("prediction_rows", "mae_raw_unit"),
        table_name="Development summary metrics",
    )
    if (selected["prediction_rows"] <= 0).any():
        raise ValueError("Development prediction counts must be positive")
    if (selected["mae_raw_unit"] < 0).any():
        raise ValueError("Development MAE values must be nonnegative")
    order = {model: index for index, model in enumerate(MODEL_ORDER)}
    selected["_model_order"] = selected["model"].map(order)
    selected = selected.sort_values("_model_order", kind="mergesort")
    selected["model_label"] = selected["model"].map(MODEL_LABELS)
    return selected.loc[
        :,
        ("model", "model_label", "prediction_rows", "mae_raw_unit"),
    ].reset_index(drop=True)


def prepare_reused_audit_residual_data(
    artifacts: TrendResidualBoostingArtifacts,
) -> pd.DataFrame:
    """Return aligned signed errors for Linear and trend-residual models."""

    prepared = _prepare_aligned_reused_predictions(
        artifacts,
        _RESIDUAL_MODELS,
        value_column="error_raw_unit",
        table_name="Reused-audit residual figure data",
    )
    return prepared.drop(columns="actual_consumption_raw_unit")


def _save_reused_audit_forecast_figure(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(12, 6))
    try:
        axis.plot(
            data["date"],
            data["actual_consumption_raw_unit"] / 1_000_000,
            color=ACTUAL_COLOR,
            linewidth=2.4,
            label="Actual",
            zorder=5,
        )
        for model in _FORECAST_MODELS:
            axis.plot(
                data["date"],
                data[model] / 1_000_000,
                color=MODEL_COLORS[model],
                linewidth=1.8,
                label=MODEL_LABELS[model],
            )
        axis.set_title(
            "Rolling One-Day-Ahead Reused Historical Audit: "
            "Forecast vs Actual "
            "(Not a Fresh Unseen Test)"
        )
        axis.set_xlabel("Date")
        axis.set_ylabel("Daily consumption (million raw units)")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False, ncol=2)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
    finally:
        plt.close(fig)


def _save_development_mae_figure(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    values = data["mae_raw_unit"].to_numpy(dtype="float64") / 1_000_000
    fig, axis = plt.subplots(figsize=(11, 6))
    try:
        bars = axis.barh(
            data["model_label"],
            values,
            color=[
                MODEL_COLORS[model]
                if model
                in (
                    LINEAR_REFERENCE_MODEL,
                    RESIDUAL_BOOSTING_MODEL,
                )
                else "#9CA3AF"
                for model in data["model"]
            ],
        )
        axis.bar_label(bars, fmt="%.2f", padding=4)
        axis.invert_yaxis()
        axis.set_title("Development MAE Comparison")
        axis.set_xlabel("MAE (million raw units) - lower is better")
        axis.set_ylabel("")
        axis.grid(axis="x", alpha=0.25)
        maximum = float(values.max()) if len(values) else 0.0
        axis.set_xlim(0, maximum * 1.18 if maximum > 0 else 1)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
    finally:
        plt.close(fig)


def _save_residual_comparison_figure(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(12, 6))
    try:
        for model in _RESIDUAL_MODELS:
            axis.plot(
                data["date"],
                data[model] / 1_000_000,
                color=MODEL_COLORS[model],
                linewidth=1.8,
                label=MODEL_LABELS[model],
            )
        axis.axhline(
            0,
            color=ZERO_LINE_COLOR,
            linewidth=1.1,
            linestyle="--",
            label="Zero error",
        )
        axis.set_title(
            "Reused Historical Audit: Signed Residual Comparison "
            "(Not a Fresh Unseen Test)"
        )
        axis.set_xlabel("Date")
        axis.set_ylabel("Prediction error (million raw units)")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
    finally:
        plt.close(fig)


def write_trend_residual_boosting_figures(
    artifacts: TrendResidualBoostingArtifacts,
    output_dir: Path,
) -> dict[str, Path]:
    """Write exactly three privacy-safe figures directly under ``output_dir``."""

    forecast_data = prepare_reused_audit_forecast_data(artifacts)
    mae_data = prepare_development_mae_comparison_data(artifacts)
    residual_data = prepare_reused_audit_residual_data(artifacts)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        REUSED_AUDIT_FORECAST_FIGURE: (
            destination / REUSED_AUDIT_FORECAST_FIGURE
        ),
        DEVELOPMENT_MAE_FIGURE: destination / DEVELOPMENT_MAE_FIGURE,
        RESIDUAL_COMPARISON_FIGURE: (
            destination / RESIDUAL_COMPARISON_FIGURE
        ),
    }
    _save_reused_audit_forecast_figure(
        forecast_data,
        paths[REUSED_AUDIT_FORECAST_FIGURE],
    )
    _save_development_mae_figure(
        mae_data,
        paths[DEVELOPMENT_MAE_FIGURE],
    )
    _save_residual_comparison_figure(
        residual_data,
        paths[RESIDUAL_COMPARISON_FIGURE],
    )
    return paths


def _format_value(value: object) -> str:
    if value is None or value is pd.NA:
        return "NA"
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).date().isoformat()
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
        lines.append(
            "| "
            + " | ".join(_escape_markdown(value) for value in row)
            + " |"
        )
    return "\n".join(lines)


def _dataframe_markdown(
    frame: pd.DataFrame,
    *,
    table_name: str,
    maximum_rows: int | None = None,
) -> str:
    if frame.empty:
        raise ValueError(f"{table_name} must not be empty")
    displayed = frame if maximum_rows is None else frame.head(maximum_rows)
    return _markdown_table(
        displayed.columns,
        displayed.itertuples(index=False, name=None),
    )


def _format_metric(
    value: object,
    *,
    scale: float = 1.0,
    suffix: str = "",
) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value) / scale:.3f}{suffix}"


def _summary_metric_table(metrics: pd.DataFrame) -> str:
    _require_columns(metrics, _SUMMARY_COLUMNS, "Trend-boosting summary metrics")
    expected = {
        (scope, model)
        for scope in (DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE)
        for model in MODEL_ORDER
    }
    observed = set(
        metrics.loc[:, ["evaluation_scope", "model"]].itertuples(
            index=False,
            name=None,
        )
    )
    if observed != expected or metrics.duplicated(
        ["evaluation_scope", "model"]
    ).any():
        raise ValueError(
            "Summary metrics must contain one row per scope and declared model"
        )
    scope_order = {DEVELOPMENT_SCOPE: 0, REUSED_AUDIT_SCOPE: 1}
    model_order = {model: index for index, model in enumerate(MODEL_ORDER)}
    ordered = metrics.copy()
    ordered["_scope_order"] = ordered["evaluation_scope"].map(scope_order)
    ordered["_model_order"] = ordered["model"].map(model_order)
    ordered = ordered.sort_values(
        ["_scope_order", "_model_order"],
        kind="mergesort",
    )
    rows = (
        (
            row.evaluation_scope,
            MODEL_LABELS[row.model],
            row.prediction_rows,
            _format_metric(row.mae_raw_unit, scale=1_000_000),
            _format_metric(row.rmse_raw_unit, scale=1_000_000),
            _format_metric(row.mape_percent, suffix="%"),
            _format_metric(row.wape_percent, suffix="%"),
            _format_metric(row.mean_error_raw_unit, scale=1_000_000),
            "NA" if pd.isna(row.r2) else f"{float(row.r2):.4f}",
            row.mape_rows_used,
            row.mape_zero_actual_rows_excluded,
            row.negative_prediction_rows,
        )
        for row in ordered.itertuples(index=False)
    )
    return _markdown_table(
        (
            "Scope",
            "Model",
            "Rows",
            "MAE (million)",
            "RMSE (million)",
            "MAPE",
            "WAPE",
            "Mean error (million)",
            "R²",
            "MAPE rows",
            "Zero actuals excluded",
            "Negative predictions",
        ),
        rows,
    )


def _acceptance_table(acceptance: pd.DataFrame) -> str:
    _require_columns(acceptance, _ACCEPTANCE_COLUMNS, "Acceptance table")
    if acceptance.empty:
        raise ValueError("Acceptance table must not be empty")
    if acceptance["conclusion"].isna().any():
        raise ValueError("Every acceptance row must record the conclusion")
    conclusions = set(acceptance["conclusion"].dropna().astype(str))
    if len(conclusions) != 1 or not conclusions.issubset(
        _ACCEPTANCE_CONCLUSIONS
    ):
        raise ValueError(
            "Acceptance conclusion must be one supported research conclusion"
        )
    return _dataframe_markdown(acceptance, table_name="Acceptance table")


def _manifest_table(run_manifest: pd.DataFrame) -> str:
    _manifest_source_metadata(run_manifest)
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
        raise ValueError(
            "Evaluation date must be a timezone-naive calendar date"
        )
    return parsed.date().isoformat()


def _source_filename(value: str, description: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{description} filename must not be empty")
    if (
        Path(text).name != text
        or text in {".", ".."}
        or "/" in text
        or "\\" in text
    ):
        raise ValueError(
            f"{description} must be recorded as a filename, not a path"
        )
    return text


def _manifest_source_metadata(run_manifest: pd.DataFrame) -> dict[str, object]:
    if len(run_manifest) != 1:
        raise ValueError("Trend-boosting run manifest must contain exactly one row")
    _require_columns(
        run_manifest,
        _MANIFEST_SOURCE_COLUMNS,
        "Trend-boosting run manifest",
    )
    row = run_manifest.iloc[0]
    input_filename = _source_filename(row["input_filename"], "Input")
    holiday_filename = _source_filename(
        row["holiday_reference_filename"],
        "Holiday reference",
    )
    input_sha256 = str(row["input_sha256"])
    holiday_sha256 = str(row["holiday_reference_sha256"])
    if not _SHA256.fullmatch(input_sha256):
        raise ValueError(
            "Input SHA-256 must be 64 lowercase hexadecimal characters"
        )
    if not _SHA256.fullmatch(holiday_sha256):
        raise ValueError(
            "Holiday reference SHA-256 must be 64 lowercase hexadecimal "
            "characters"
        )
    rows_checked = row["holiday_feature_rows_checked"]
    if (
        isinstance(rows_checked, (bool, np.bool_))
        or not isinstance(rows_checked, (int, np.integer))
        or int(rows_checked) < 1
    ):
        raise ValueError(
            "Holiday feature rows checked must be a positive integer"
        )
    mismatch_count = row["holiday_feature_mismatch_count"]
    if (
        isinstance(mismatch_count, (bool, np.bool_))
        or not isinstance(mismatch_count, (int, np.integer))
        or int(mismatch_count) != 0
    ):
        raise ValueError(
            "Holiday feature mismatch count must be zero in a successful report"
        )
    return {
        "input_filename": input_filename,
        "input_sha256": input_sha256,
        "holiday_reference_filename": holiday_filename,
        "holiday_reference_sha256": holiday_sha256,
        "holiday_feature_rows_checked": int(rows_checked),
        "holiday_feature_mismatch_count": int(mismatch_count),
    }


def build_trend_residual_boosting_experiment_markdown(
    artifacts: TrendResidualBoostingArtifacts,
    *,
    git_commit: str,
    source_working_tree_state: str,
    evaluation_date: date | str,
) -> str:
    """Build the experiment report entirely from in-memory artifacts."""

    if source_working_tree_state != CLEAN_WORKING_TREE_STATE:
        raise RuntimeError(
            "Reproducible evaluation reports require a clean working tree."
        )
    if not _FULL_GIT_SHA.fullmatch(git_commit):
        raise RuntimeError("Experiment reports require a valid full Git commit.")
    evaluated_on = _evaluation_date_text(evaluation_date)
    source_metadata = _manifest_source_metadata(artifacts.run_manifest)

    # Validate every source used by the three figures even when the caller asks
    # only for Markdown. This keeps the numerical and visual report coherent.
    prepare_reused_audit_forecast_data(artifacts)
    prepare_development_mae_comparison_data(artifacts)
    prepare_reused_audit_residual_data(artifacts)

    summary = _summary_metric_table(artifacts.summary_metrics)
    acceptance = _acceptance_table(artifacts.acceptance)
    windows = _dataframe_markdown(
        artifacts.evaluation_windows,
        table_name="Evaluation windows",
    )
    search_space = _dataframe_markdown(
        artifacts.search_space,
        table_name="Search space",
    )
    outer_choices = _dataframe_markdown(
        artifacts.outer_choices,
        table_name="Outer choices",
    )
    residual_diagnostics = _dataframe_markdown(
        artifacts.residual_diagnostics,
        table_name="Residual diagnostics",
    )
    context_metrics = _dataframe_markdown(
        artifacts.context_metrics,
        table_name="Context metrics",
    )
    permutation_importance = _dataframe_markdown(
        artifacts.permutation_importance,
        table_name="Permutation importance",
        maximum_rows=15,
    )
    manifest = _manifest_table(artifacts.run_manifest)
    outputs = "\n".join(
        f"- `{filename}`"
        for filename in (*TREND_BOOSTING_OUTPUT_FILENAMES, *FIGURE_FILENAMES)
    )

    return f"""# Trend + Residual Gradient Boosting Evaluation

## Experiment Metadata

- Evaluation date: `{evaluated_on}`
- Source commit: `{git_commit.lower()}`
- Source working tree: `{source_working_tree_state}`
- Input file: `{source_metadata["input_filename"]}`
- Input SHA-256: `{source_metadata["input_sha256"]}`
- Holiday reference: `{source_metadata["holiday_reference_filename"]}`
- Holiday reference SHA-256: `{source_metadata["holiday_reference_sha256"]}`
- Holiday feature rows checked: `{source_metadata["holiday_feature_rows_checked"]}`
- Holiday feature mismatches: `{source_metadata["holiday_feature_mismatch_count"]}`
- Target: `total_consumption_raw_unit` one calendar day ahead
- Unit: raw units; the physical meter unit remains unconfirmed
- Status: retrospective research evaluation

The results were produced from the committed revision shown above with a
Git-verified clean working tree.
Before model evaluation, every stored holiday flag was reconstructed from the
reviewed reference and compared across all input dates. The zero mismatch count
and the two streaming SHA-256 fingerprints above are the same verified values
carried in the in-memory run manifest.

## Target and Candidate Models

At the end of date **D**, every candidate predicts total system consumption on
**D+1**. Five fixed research candidates use the same eligible dates:

1. **Linear Regression** (`linear_reference`) is the established weather-free
   reference.
2. **Local Linear Trend - 7 Days** (`local_linear_trend_7`) extrapolates a local
   trend fitted only to the seven completed daily targets through D.
3. **Local Linear Trend - 30 Days** (`local_linear_trend_30`) uses the analogous
   thirty-day completed-history window.
4. **Direct Gradient Boosting** (`direct_gradient_boosting`) predicts the target
   directly from the baseline contract plus five completed-history trend
   predictors.
5. **Trend + Residual Gradient Boosting**
   (`trend_residual_gradient_boosting`) combines the standardized,
   training-fitted Linear reference with a gradient-boosting correction
   learned from its in-sample training residuals.

No weather, consumer identifiers, or target-day actual values are model inputs.
The five appended trend predictors are C(D)-C(D-1), C(D)-C(D-7), the completed
7-day minus 30-day mean, and OLS slopes over the completed 7-day and 30-day
windows. All end on D.
The search space is fixed before evaluation:

{search_space}

## Chronological Evaluation and Leakage Controls

Ordered eligible dates are divided into development and a reused historical
audit as recorded in the manifest. Development uses complete monthly
expanding-window backtests. Every outer training period performs its nested
configuration choice using only earlier complete inner validation months.
Dates are never shuffled.

{windows}

For every fold, the trained Linear and boosting estimators fit only the
training partition. Each fixed local-trend comparator is recalculated for each
rolling one-day-ahead origin using history completed by that origin, so a later
evaluation row may legitimately use an earlier evaluation day's now-completed
actual. Residual targets are constructed only from predictions made by the
training-fitted Linear reference on its training rows. No outer test target or
reused-audit target enters tuning. All candidates use identical evaluation
dates. The reused historical audit has been examined in earlier project phases
and is not a fresh unseen test.

## Nested Development Choices

{outer_choices}

## Summary Metrics

{summary}

MAE is the primary comparison metric. RMSE gives larger misses more weight.
MAPE excludes only zero actual values and reports the exclusions. WAPE is total
absolute error divided by total absolute actual consumption. Mean error is
prediction minus actual, so positive values indicate overprediction. R² may be
negative and does not by itself establish forecast quality.

## Research Acceptance

{acceptance}

The table records development support and reused-audit safety separately. The
final research conclusion is `residual_challenger_supported` only when every
development rule and the audit safety veto pass. The audit cannot retune a
configuration or change any development metric.
This conclusion does not approve deployment. It does not replace the selected
operational model or authorize a model artifact change.

The `deterministic_development_predictions` rule is deliberately a
development-scope rule. Every development residual fit is repeated using that
development window's own selected configuration, and the final locked residual
configuration is additionally repeated on the last development window. The
reused-audit refit is not itself repeated as part of this rule; the audit
contributes only its separate finite-prediction and MAE safety veto.

## Residual and Context Diagnostics

### Residual diagnostics

{residual_diagnostics}

### Context metrics

{context_metrics}

### Permutation importance

{permutation_importance}

Permutation importance describes predictive reliance within this retrospective
experiment. It is not evidence of causality, and correlated predictors may
share or distort importance.

`importance_mean_raw_unit` is the mean across development folds of each fold's
own mean MAE increase. `fold_std_raw_unit` is the sample standard deviation of
those per-fold means across development folds, so it describes how stable a
predictor's measured reliance is from fold to fold. The within-fold
permutation-repeat standard deviation reported by scikit-learn is validated
internally but is not published here, so `repeat_count` records only how many
permutations were drawn inside each fold and is not the source of
`fold_std_raw_unit`.

### Paired block bootstrap

The manifest records a paired seven-day block bootstrap over the development
dates shared by both models. Its orientation is fixed:

`bootstrap_mae_difference_raw_unit` = mean residual-challenger absolute error
minus mean Linear-reference absolute error.

Negative values therefore favour the trend-residual challenger and positive
values favour Linear Regression. The interval is a descriptive uncertainty
diagnostic only: it does not enter tuning, configuration selection, or any
acceptance rule.

## Run Manifest

{manifest}

## Generated Outputs

{outputs}

Under the default report root, the thirteen detailed aggregate CSVs remain
local and ignored by Git. A custom output directory needs its own ignore
review. The three privacy-safe figures may be reviewed and tracked under the
repository reporting convention. This phase produces no model binary.

## Limitations

- The physical meter unit remains unconfirmed, so values are labelled raw units.
- Daily targets are reconstructed by evenly allocating cumulative-reading
  intervals.
- Source ingestion and release timestamps are unavailable.
- This is a retrospective experiment.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- The search space is fixed and deliberately limited rather than exhaustive.
- No deployment artifact or operational prediction command is changed.
- Any forecasting-improvement claim must be supported by the recorded
  development acceptance evidence; it remains retrospective research and is
  not deployment approval.
- Permutation importance is associative and does not establish causality.
"""


def write_trend_residual_boosting_experiment_report(
    artifacts: TrendResidualBoostingArtifacts,
    report_path: Path,
    *,
    git_commit: str,
    source_working_tree_state: str,
    evaluation_date: date | str,
) -> Path:
    """Write Markdown only after provenance and artifact validation succeeds."""

    markdown = build_trend_residual_boosting_experiment_markdown(
        artifacts,
        git_commit=git_commit,
        source_working_tree_state=source_working_tree_state,
        evaluation_date=evaluation_date,
    )
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(markdown, encoding="utf-8")
    return destination


__all__ = [
    "DEVELOPMENT_MAE_FIGURE",
    "FIGURE_FILENAMES",
    "MODEL_LABELS",
    "MODEL_ORDER",
    "RESIDUAL_COMPARISON_FIGURE",
    "REUSED_AUDIT_FORECAST_FIGURE",
    "build_trend_residual_boosting_experiment_markdown",
    "prepare_development_mae_comparison_data",
    "prepare_reused_audit_forecast_data",
    "prepare_reused_audit_residual_data",
    "write_trend_residual_boosting_experiment_report",
    "write_trend_residual_boosting_figures",
]
