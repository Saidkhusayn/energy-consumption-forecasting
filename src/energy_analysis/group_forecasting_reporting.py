"""Deterministic reports for retrospective fixed-segment forecasting."""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Final, Iterable

if "MPLCONFIGDIR" not in os.environ:
    mpl_config_dir = (
        Path(tempfile.gettempdir()) / "energy_group_forecasting_matplotlib"
    )
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .group_forecasting import (
    DEVELOPMENT_SCOPE,
    EVALUATION_WINDOW_COLUMNS,
    GROUP_OUTPUT_FILENAMES,
    GROUP_PREDICTOR_COLUMNS,
    MODEL_LABELS,
    MODEL_ORDER,
    REUSED_AUDIT_SCOPE,
    SERIES_LABELS,
    SERIES_ORDER,
)
from .provenance import CLEAN_WORKING_TREE_STATE

if TYPE_CHECKING:
    from .group_forecasting import GroupForecastingArtifacts


GROUP_REUSED_AUDIT_FIGURE: Final = (
    "group_reused_audit_forecast_vs_actual.png"
)
SYSTEM_REUSED_AUDIT_FIGURE: Final = (
    "system_direct_vs_group_sum_reused_audit.png"
)
SELECTED_SERIES_WAPE_FIGURE: Final = "selected_series_wape_comparison.png"
FIGURE_FILENAMES: Final = (
    GROUP_REUSED_AUDIT_FIGURE,
    SYSTEM_REUSED_AUDIT_FIGURE,
    SELECTED_SERIES_WAPE_FIGURE,
)

GROUP_SERIES_ORDER: Final = SERIES_ORDER[1:]
ACTUAL_COLOR: Final = "#111827"
SELECTED_COLOR: Final = "#15803D"
DIRECT_SYSTEM_COLOR: Final = "#2563EB"
GROUP_SUM_COLOR: Final = "#15803D"
DEVELOPMENT_COLOR: Final = "#2563EB"
REUSED_AUDIT_COLOR: Final = "#D97706"

_SELECTED_PREDICTION_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    "series",
    "series_label",
    "selected_model",
    "date",
    "actual_consumption_raw_unit",
    "predicted_consumption_raw_unit",
    "error_raw_unit",
    "absolute_error_raw_unit",
)
_SELECTED_SERIES_METRIC_COLUMNS: Final = (
    "evaluation_scope",
    "series",
    "series_label",
    "selected_model",
    "prediction_rows",
    "mae_raw_unit",
    "rmse_raw_unit",
    "mape_percent",
    "wape_percent",
    "mean_error_raw_unit",
    "r2",
)
_SYSTEM_COMPARISON_PREDICTION_COLUMNS: Final = (
    "evaluation_scope",
    "window",
    "date",
    "actual_system_consumption_raw_unit",
    "direct_system_prediction_raw_unit",
    "group_sum_prediction_raw_unit",
    "direct_system_error_raw_unit",
    "group_sum_error_raw_unit",
)
_SYSTEM_COMPARISON_METRIC_COLUMNS: Final = (
    "evaluation_scope",
    "forecast_method",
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
_SELECTION_COLUMNS: Final = (
    "series",
    "series_label",
    "model",
    "candidate_role",
    "development_mae_raw_unit",
    "development_wape_percent",
    "development_r2",
    "development_mae_rank",
    "selected_for_series",
    "selection_reason",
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


def _validated_dates(
    values: pd.Series,
    *,
    table_name: str,
) -> pd.Series:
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
    if len(parsed) > 1:
        differences = parsed.diff().dropna()
        if not differences.eq(pd.Timedelta(days=1)).all():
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


def _validated_optional_nonnegative_metric(
    values: pd.Series,
    *,
    column_name: str,
    table_name: str,
) -> pd.Series:
    if values.map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).any():
        raise ValueError(
            f"{table_name} column {column_name!r} must be numeric, not boolean"
        )
    try:
        numeric = pd.to_numeric(values, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{table_name} column {column_name!r} must be numeric or missing"
        ) from exc
    if np.iscomplexobj(numeric.to_numpy()):
        raise ValueError(
            f"{table_name} column {column_name!r} must be real numeric"
        )
    array = numeric.to_numpy(dtype="float64")
    if np.isinf(array).any() or np.any(array[np.isfinite(array)] < 0):
        raise ValueError(
            f"{table_name} column {column_name!r} must be nonnegative or "
            "missing when its denominator is zero"
        )
    return pd.Series(array, index=values.index, name=values.name)


def prepare_reused_group_forecast_data(
    artifacts: GroupForecastingArtifacts,
) -> pd.DataFrame:
    """Return aligned reused-audit actual and selected group forecasts."""

    predictions = artifacts.selected_predictions
    _require_columns(
        predictions,
        _SELECTED_PREDICTION_COLUMNS,
        "Selected group predictions",
    )
    selected = predictions.loc[
        predictions["evaluation_scope"].eq(REUSED_AUDIT_SCOPE)
        & predictions["series"].isin(GROUP_SERIES_ORDER),
        list(_SELECTED_PREDICTION_COLUMNS),
    ].copy()
    if selected.empty:
        raise ValueError(
            "Reused historical audit selected group predictions must not be "
            "empty"
        )
    if set(selected["series"]) != set(GROUP_SERIES_ORDER):
        raise ValueError(
            "Reused historical audit predictions must contain all three "
            "fixed segments"
        )

    common_dates: pd.Series | None = None
    ordered_parts: list[pd.DataFrame] = []
    for series_name in GROUP_SERIES_ORDER:
        series = selected.loc[selected["series"].eq(series_name)].copy()
        if not series["series_label"].eq(SERIES_LABELS[series_name]).all():
            raise ValueError(
                f"Series label does not match {series_name!r}"
            )
        if series["selected_model"].nunique() != 1:
            raise ValueError(
                f"Reused audit series {series_name!r} must use one selected "
                "model"
            )
        model_name = series["selected_model"].iloc[0]
        if model_name not in MODEL_ORDER:
            raise ValueError(
                f"Reused audit series {series_name!r} uses an unsupported model"
            )
        series["date"] = _validated_dates(
            series["date"],
            table_name=f"Reused audit {series_name}",
        )
        series = _validated_finite_numeric(
            series,
            (
                "actual_consumption_raw_unit",
                "predicted_consumption_raw_unit",
            ),
            table_name=f"Reused audit {series_name}",
        )
        dates = series["date"].reset_index(drop=True)
        if common_dates is None:
            common_dates = dates
        elif not dates.equals(common_dates):
            raise ValueError(
                "All three fixed segments must use identical reused-audit "
                "dates"
            )
        ordered_parts.append(series)
    return pd.concat(ordered_parts, ignore_index=True)


def prepare_reused_system_comparison_data(
    artifacts: GroupForecastingArtifacts,
) -> pd.DataFrame:
    """Return aligned reused-audit actual, direct, and group-sum series."""

    comparison = artifacts.system_comparison_predictions
    _require_columns(
        comparison,
        _SYSTEM_COMPARISON_PREDICTION_COLUMNS,
        "System comparison predictions",
    )
    selected = comparison.loc[
        comparison["evaluation_scope"].eq(REUSED_AUDIT_SCOPE),
        list(_SYSTEM_COMPARISON_PREDICTION_COLUMNS),
    ].copy()
    if selected.empty:
        raise ValueError(
            "Reused historical audit system comparison must not be empty"
        )
    selected["date"] = _validated_dates(
        selected["date"],
        table_name="Reused audit system comparison",
    )
    selected = _validated_finite_numeric(
        selected,
        (
            "actual_system_consumption_raw_unit",
            "direct_system_prediction_raw_unit",
            "group_sum_prediction_raw_unit",
        ),
        table_name="Reused audit system comparison",
    )
    return selected.reset_index(drop=True)


def _prepare_selected_series_wape_frame(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    _require_columns(
        metrics,
        _SELECTED_SERIES_METRIC_COLUMNS,
        "Selected series metrics",
    )
    selected = metrics.loc[
        metrics["evaluation_scope"].isin(
            (DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE)
        ),
        list(_SELECTED_SERIES_METRIC_COLUMNS),
    ].copy()
    if selected.duplicated(["evaluation_scope", "series"]).any():
        raise ValueError(
            "Selected series metrics contain duplicate scope/series rows"
        )
    expected = {
        (scope, series_name)
        for scope in (DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE)
        for series_name in SERIES_ORDER
    }
    observed = set(
        selected.loc[:, ["evaluation_scope", "series"]].itertuples(
            index=False,
            name=None,
        )
    )
    if observed != expected:
        raise ValueError(
            "Selected series metrics must contain all four series in both "
            "evaluation scopes"
        )
    for series_name in SERIES_ORDER:
        rows = selected.loc[selected["series"].eq(series_name)]
        if not rows["series_label"].eq(SERIES_LABELS[series_name]).all():
            raise ValueError(
                f"Series label does not match {series_name!r}"
            )
        if not rows["selected_model"].isin(MODEL_ORDER).all():
            raise ValueError(
                f"Selected metrics for {series_name!r} use an unsupported model"
            )
    selected = _validated_finite_numeric(
        selected,
        ("prediction_rows",),
        table_name="Selected series metrics",
    )
    selected["wape_percent"] = _validated_optional_nonnegative_metric(
        selected["wape_percent"],
        column_name="wape_percent",
        table_name="Selected series metrics",
    )
    if (selected["prediction_rows"] <= 0).any():
        raise ValueError("Selected series prediction counts must be positive")
    scope_order = {
        DEVELOPMENT_SCOPE: 0,
        REUSED_AUDIT_SCOPE: 1,
    }
    series_order = {
        series_name: index
        for index, series_name in enumerate(SERIES_ORDER)
    }
    selected["_scope_order"] = selected["evaluation_scope"].map(scope_order)
    selected["_series_order"] = selected["series"].map(series_order)
    return selected.sort_values(
        ["_scope_order", "_series_order"],
        kind="mergesort",
    ).drop(columns=["_scope_order", "_series_order"]).reset_index(drop=True)


def prepare_selected_series_wape_data(
    artifacts: GroupForecastingArtifacts,
) -> pd.DataFrame:
    """Return one ordered WAPE row per scope and selected series."""

    return _prepare_selected_series_wape_frame(
        artifacts.selected_series_metrics
    )


def _save_group_reused_audit_figure(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(
        len(GROUP_SERIES_ORDER),
        1,
        figsize=(12, 10),
        sharex=True,
    )
    for axis, series_name in zip(axes, GROUP_SERIES_ORDER, strict=True):
        series = data.loc[data["series"].eq(series_name)]
        model_name = str(series["selected_model"].iloc[0])
        axis.plot(
            series["date"],
            series["actual_consumption_raw_unit"] / 1_000_000,
            color=ACTUAL_COLOR,
            linewidth=2.2,
            label="Actual",
        )
        axis.plot(
            series["date"],
            series["predicted_consumption_raw_unit"] / 1_000_000,
            color=SELECTED_COLOR,
            linewidth=1.8,
            label=MODEL_LABELS[model_name],
        )
        axis.set_title(SERIES_LABELS[series_name])
        axis.set_ylabel("Million raw units")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False, ncol=2, loc="upper right")
    axes[-1].set_xlabel("Date")
    fig.suptitle(
        "Reused Historical Audit: Retrospective Fixed-Segment Forecasts",
        y=0.995,
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_system_reused_audit_figure(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(12, 6))
    axis.plot(
        data["date"],
        data["actual_system_consumption_raw_unit"] / 1_000_000,
        color=ACTUAL_COLOR,
        linewidth=2.4,
        label="Actual system",
        zorder=4,
    )
    axis.plot(
        data["date"],
        data["direct_system_prediction_raw_unit"] / 1_000_000,
        color=DIRECT_SYSTEM_COLOR,
        linewidth=1.9,
        label="Direct system forecast",
    )
    axis.plot(
        data["date"],
        data["group_sum_prediction_raw_unit"] / 1_000_000,
        color=GROUP_SUM_COLOR,
        linewidth=1.9,
        label="Sum of selected group forecasts",
    )
    axis.set_title(
        "Rolling One-Day-Ahead Reused Historical Audit: "
        "Direct System vs Group-Sum"
    )
    axis.set_xlabel("Date")
    axis.set_ylabel("Daily consumption (million raw units)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_selected_series_wape_figure(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    pivot = data.pivot(
        index="series",
        columns="evaluation_scope",
        values="wape_percent",
    ).reindex(SERIES_ORDER)
    positions = np.arange(len(SERIES_ORDER), dtype="float64")
    width = 0.36
    development_values = pivot[DEVELOPMENT_SCOPE].to_numpy(dtype="float64")
    reused_values = pivot[REUSED_AUDIT_SCOPE].to_numpy(dtype="float64")
    fig, axis = plt.subplots(figsize=(10.5, 6))
    development = axis.bar(
        positions - width / 2,
        np.nan_to_num(development_values, nan=0.0),
        width,
        color=DEVELOPMENT_COLOR,
        label="Development",
    )
    reused = axis.bar(
        positions + width / 2,
        np.nan_to_num(reused_values, nan=0.0),
        width,
        color=REUSED_AUDIT_COLOR,
        label="Reused historical audit",
    )
    axis.bar_label(
        development,
        labels=[
            "NA" if np.isnan(value) else f"{value:.2f}%"
            for value in development_values
        ],
        padding=3,
    )
    axis.bar_label(
        reused,
        labels=[
            "NA" if np.isnan(value) else f"{value:.2f}%"
            for value in reused_values
        ],
        padding=3,
    )
    axis.set_title("Selected Series WAPE by Evaluation Scope")
    axis.set_ylabel("WAPE (%)")
    axis.set_xticks(
        positions,
        [SERIES_LABELS[series_name] for series_name in SERIES_ORDER],
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    finite_values = pivot.to_numpy(dtype="float64")
    finite_values = finite_values[np.isfinite(finite_values)]
    maximum = float(finite_values.max()) if len(finite_values) else 0.0
    axis.set_ylim(0, maximum * 1.18 if maximum > 0 else 1)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_group_forecasting_figures(
    artifacts: GroupForecastingArtifacts,
    output_dir: Path,
) -> dict[str, Path]:
    """Write the three aggregate figures directly under ``output_dir``."""

    group_data = prepare_reused_group_forecast_data(artifacts)
    system_data = prepare_reused_system_comparison_data(artifacts)
    wape_data = prepare_selected_series_wape_data(artifacts)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        GROUP_REUSED_AUDIT_FIGURE: destination
        / GROUP_REUSED_AUDIT_FIGURE,
        SYSTEM_REUSED_AUDIT_FIGURE: destination
        / SYSTEM_REUSED_AUDIT_FIGURE,
        SELECTED_SERIES_WAPE_FIGURE: destination
        / SELECTED_SERIES_WAPE_FIGURE,
    }
    _save_group_reused_audit_figure(
        group_data,
        paths[GROUP_REUSED_AUDIT_FIGURE],
    )
    _save_system_reused_audit_figure(
        system_data,
        paths[SYSTEM_REUSED_AUDIT_FIGURE],
    )
    _save_selected_series_wape_figure(
        wape_data,
        paths[SELECTED_SERIES_WAPE_FIGURE],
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


def _format_metric(
    value: object,
    *,
    scale: float = 1.0,
    suffix: str = "",
) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value) / scale:.3f}{suffix}"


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


def _input_filename(value: str, description: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{description} input filename must not be empty")
    if Path(text).name != text:
        raise ValueError(
            f"{description} input must be recorded as a filename, not a path"
        )
    return text


def _window_table(windows: pd.DataFrame) -> str:
    _require_columns(
        windows,
        EVALUATION_WINDOW_COLUMNS,
        "Group evaluation windows",
    )
    return _markdown_table(
        (
            "Window",
            "Scope",
            "Train start",
            "Train end",
            "Test start",
            "Test end",
            "Training rows",
            "Test rows",
        ),
        windows.loc[:, EVALUATION_WINDOW_COLUMNS].itertuples(
            index=False,
            name=None,
        ),
    )


def _selection_table(selection: pd.DataFrame) -> str:
    _require_columns(selection, _SELECTION_COLUMNS, "Group selection table")
    if selection.empty:
        raise ValueError("Group selection table must not be empty")
    series_order = {
        series_name: index
        for index, series_name in enumerate(SERIES_ORDER)
    }
    model_order = {
        model_name: index
        for index, model_name in enumerate(MODEL_ORDER)
    }
    ordered = selection.copy()
    ordered["_series_order"] = ordered["series"].map(series_order)
    ordered["_model_order"] = ordered["model"].map(model_order)
    if ordered[["_series_order", "_model_order"]].isna().any().any():
        raise ValueError("Group selection contains an unsupported series or model")
    ordered = ordered.sort_values(
        ["_series_order", "_model_order"],
        kind="mergesort",
    )
    rows = (
        (
            row.series_label,
            MODEL_LABELS[row.model],
            row.candidate_role,
            _format_metric(
                row.development_mae_raw_unit,
                scale=1_000_000,
            ),
            _format_metric(
                row.development_wape_percent,
                suffix="%",
            ),
            "NA"
            if pd.isna(row.development_r2)
            else f"{row.development_r2:.4f}",
            row.development_mae_rank,
            "Yes" if row.selected_for_series else "No",
            row.selection_reason,
        )
        for row in ordered.itertuples(index=False)
    )
    return _markdown_table(
        (
            "Series",
            "Candidate",
            "Role",
            "Development MAE (million)",
            "Development WAPE",
            "Development R²",
            "MAE rank",
            "Selected",
            "Selection reason",
        ),
        rows,
    )


def _selected_metric_table(metrics: pd.DataFrame) -> str:
    ordered = _prepare_selected_series_wape_frame(metrics)
    rows = (
        (
            row.evaluation_scope,
            row.series_label,
            MODEL_LABELS[row.selected_model],
            row.prediction_rows,
            _format_metric(row.mae_raw_unit, scale=1_000_000),
            _format_metric(row.rmse_raw_unit, scale=1_000_000),
            _format_metric(row.mape_percent, suffix="%"),
            _format_metric(row.wape_percent, suffix="%"),
            _format_metric(row.mean_error_raw_unit, scale=1_000_000),
            "NA" if pd.isna(row.r2) else f"{row.r2:.4f}",
        )
        for row in ordered.itertuples(index=False)
    )
    return _markdown_table(
        (
            "Scope",
            "Series",
            "Selected model",
            "Rows",
            "MAE (million)",
            "RMSE (million)",
            "MAPE",
            "WAPE",
            "Mean error (million)",
            "R²",
        ),
        rows,
    )


def _prepare_system_metric_frame(metrics: pd.DataFrame) -> pd.DataFrame:
    _require_columns(
        metrics,
        _SYSTEM_COMPARISON_METRIC_COLUMNS,
        "System comparison metrics",
    )
    expected = {
        (scope, method)
        for scope in (DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE)
        for method in ("direct_system", "sum_of_selected_groups")
    }
    observed = set(
        metrics.loc[:, ["evaluation_scope", "forecast_method"]].itertuples(
            index=False,
            name=None,
        )
    )
    if observed != expected or metrics.duplicated(
        ["evaluation_scope", "forecast_method"]
    ).any():
        raise ValueError(
            "System comparison metrics must contain both methods in both "
            "evaluation scopes"
        )
    scope_order = {
        DEVELOPMENT_SCOPE: 0,
        REUSED_AUDIT_SCOPE: 1,
    }
    method_order = {
        "direct_system": 0,
        "sum_of_selected_groups": 1,
    }
    ordered = metrics.copy()
    ordered["_scope_order"] = ordered["evaluation_scope"].map(scope_order)
    ordered["_method_order"] = ordered["forecast_method"].map(method_order)
    ordered = ordered.sort_values(
        ["_scope_order", "_method_order"],
        kind="mergesort",
    )
    ordered = _validated_finite_numeric(
        ordered,
        ("mae_raw_unit",),
        table_name="System comparison metrics",
    )
    if (ordered["mae_raw_unit"] < 0).any():
        raise ValueError("System comparison MAE values must be nonnegative")
    return ordered


def _system_metric_table(metrics: pd.DataFrame) -> str:
    ordered = _prepare_system_metric_frame(metrics)
    labels = {
        "direct_system": "Direct system forecast",
        "sum_of_selected_groups": "Sum of selected group forecasts",
    }
    rows = (
        (
            row.evaluation_scope,
            labels[row.forecast_method],
            row.prediction_rows,
            _format_metric(row.mae_raw_unit, scale=1_000_000),
            _format_metric(row.rmse_raw_unit, scale=1_000_000),
            _format_metric(row.mape_percent, suffix="%"),
            _format_metric(row.wape_percent, suffix="%"),
            _format_metric(row.mean_error_raw_unit, scale=1_000_000),
            "NA" if pd.isna(row.r2) else f"{row.r2:.4f}",
        )
        for row in ordered.itertuples(index=False)
    )
    return _markdown_table(
        (
            "Scope",
            "Forecast method",
            "Rows",
            "MAE (million)",
            "RMSE (million)",
            "MAPE",
            "WAPE",
            "Mean error (million)",
            "R²",
        ),
        rows,
    )


def _system_relative_mae_sentence(
    metrics: pd.DataFrame,
    *,
    scope: str,
    scope_label: str,
) -> str:
    scoped = metrics.loc[metrics["evaluation_scope"].eq(scope)]
    direct_mae = float(
        scoped.loc[
            scoped["forecast_method"].eq("direct_system"),
            "mae_raw_unit",
        ].iloc[0]
    )
    group_sum_mae = float(
        scoped.loc[
            scoped["forecast_method"].eq("sum_of_selected_groups"),
            "mae_raw_unit",
        ].iloc[0]
    )
    if direct_mae <= 0:
        raise ValueError(
            "Direct-system MAE must be positive to calculate a relative "
            "group-sum difference"
        )

    difference_percent = (
        abs(group_sum_mae - direct_mae) / direct_mae * 100
    )
    if group_sum_mae < direct_mae:
        comparison = (
            f"approximately **{difference_percent:.2f}% lower** than"
        )
    elif group_sum_mae > direct_mae:
        comparison = (
            f"approximately **{difference_percent:.2f}% higher** than"
        )
    else:
        return (
            f"In {scope_label}, the group-sum MAE equals the direct-system "
            "MAE (**0.00% relative difference**)."
        )
    return (
        f"In {scope_label}, the group-sum MAE is {comparison} the "
        "direct-system MAE."
    )


def _system_metric_interpretation(metrics: pd.DataFrame) -> str:
    ordered = _prepare_system_metric_frame(metrics)
    development = _system_relative_mae_sentence(
        ordered,
        scope=DEVELOPMENT_SCOPE,
        scope_label="development",
    )
    reused_audit = _system_relative_mae_sentence(
        ordered,
        scope=REUSED_AUDIT_SCOPE,
        scope_label="the reused historical audit",
    )
    return (
        f"{development} {reused_audit}\n\n"
        "These relative differences provide no material aggregate accuracy "
        "improvement. The retrospective groups add diagnostic value only; "
        "this evidence does not justify replacing the direct system forecast. "
        "Because membership uses full-period behaviour, the segmentation is "
        "not operational point-in-time safe."
    )


def _manifest_table(run_manifest: pd.DataFrame) -> str:
    if len(run_manifest) != 1:
        raise ValueError("Group run manifest must contain exactly one row")
    return _markdown_table(
        ("Manifest field", "Value"),
        (
            (column, run_manifest.iloc[0][column])
            for column in run_manifest.columns
        ),
    )


def build_group_forecasting_experiment_markdown(
    artifacts: GroupForecastingArtifacts,
    *,
    git_commit: str,
    source_working_tree_state: str,
    system_input_filename: str,
    segment_input_filename: str,
    evaluation_date: date | str,
) -> str:
    """Build the aggregate report entirely from in-memory artifacts."""

    if source_working_tree_state != CLEAN_WORKING_TREE_STATE:
        raise RuntimeError(
            "Reproducible evaluation reports require a clean working tree."
        )
    if not _FULL_GIT_SHA.fullmatch(git_commit):
        raise RuntimeError("Experiment reports require a valid full Git commit.")
    system_filename = _input_filename(system_input_filename, "System")
    segment_filename = _input_filename(segment_input_filename, "Segment")
    evaluated_on = _evaluation_date_text(evaluation_date)

    windows = _window_table(artifacts.evaluation_windows)
    selection = _selection_table(artifacts.selection_table)
    selected_metrics = _selected_metric_table(
        artifacts.selected_series_metrics
    )
    system_metrics = _system_metric_table(
        artifacts.system_comparison_metrics
    )
    system_interpretation = _system_metric_interpretation(
        artifacts.system_comparison_metrics
    )
    manifest = _manifest_table(artifacts.run_manifest)
    config = artifacts.config

    output_lines = "\n".join(
        f"- `{filename}`"
        for filename in (*GROUP_OUTPUT_FILENAMES, *FIGURE_FILENAMES)
    )
    predictor_lines = "\n".join(
        f"{index}. `{column}`"
        for index, column in enumerate(GROUP_PREDICTOR_COLUMNS, start=1)
    )

    return f"""# Retrospective Fixed-Segment Forecasting Evaluation

## Experiment Metadata

- Evaluation date: `{evaluated_on}`
- Source commit: `{git_commit.lower()}`
- Source working tree: `{source_working_tree_state}`
- System input file: `{system_filename}`
- Fixed-segment input file: `{segment_filename}`
- Target unit: raw units; the physical meter unit remains unconfirmed
- Experiment status: retrospective fixed-segment forecasting experiment

The results were produced from the committed source revision shown above with a
Git-verified clean working tree. Inputs and outputs are aggregate; no consumer,
account, or meter identifiers are included in this report.

## Target and Fixed Segment Definition

At the end of date **D**, each series predicts aggregate daily consumption on
**D+1**. The four evaluated series are the whole system and the fixed
**Low use**, **Medium use**, and **High use** groups.

Segment membership comes from the repository's retrospective full-period
consumer-behaviour quartiles and is held fixed for this experiment. Because
those labels use full-period information, they are descriptive research groups,
not point-in-time-safe operational assignments.

The three group actual totals are checked against the whole-system actual total
on every date. Selected group forecasts are also summed and compared with the
separately selected direct system forecast; no reconciliation constraint forces
the two forecast methods to agree.

## Models, Predictors, and Selection

Every series is evaluated with the same three candidates:

1. **Previous-Day Persistence:** the D+1 forecast equals consumption on D.
2. **Linear Regression:** standardized training data and the fixed past-only
   univariate predictor contract.
3. **Ridge Regression:** the same standardized predictors with fixed
   `alpha=1.0`.

The exact ordered predictor contract is:

{predictor_lines}

These predictors contain only calendar terms and completed-history lags and
rolling statistics. They exclude target-day consumption, observed weather,
consumer identifiers, and full-period segment attributes. Models and scalers
are fitted on training rows only. Selection is performed independently for each
aggregate series using pooled development MAE. When Linear and Ridge MAE differ
by no more than 0.5%, Linear Regression is preferred for simplicity. If
Previous-Day Persistence has the lowest development MAE, the fixed baseline is
retained.

## Chronological Evaluation

The ordered eligible dates use a
{1 - float(config.reused_audit_fraction):.0%} development period and a
{float(config.reused_audit_fraction):.0%} reused historical audit. Development
uses the final {config.seasonal_backtests} complete monthly expanding windows,
with at least {config.minimum_training_days} training dates. All four series and
all three candidates use identical dates. Dates are never shuffled.

{windows}

The reused historical audit is retained for transparent comparison, but it has
already been used by earlier project phases and is not a fresh unseen test.

## Development Selection Results

MAE values are in million raw units. Candidate selection uses development MAE
only; the other metrics are supporting diagnostics.

{selection}

## Selected-Series Results

{selected_metrics}

Raw MAE differs partly because the series have different scales. WAPE and MAPE
are scale-normalized supporting diagnostics. R² is relative to each series'
variance and is not directly commensurate across differently volatile groups.
Segment results remain retrospective because membership uses full-period
consumer behaviour.

## Direct-System vs Group-Sum Results

{system_metrics}

{system_interpretation}

## Metric Definitions

- **MAE:** mean absolute error.
- **RMSE:** square root of mean squared error.
- **MAPE:** mean absolute percentage error, excluding only zero actual values.
- **WAPE:** sum of absolute errors divided by sum of absolute actual values.
- **Mean error:** prediction minus actual; positive means overprediction.
- **R²:** `sklearn.metrics.r2_score`; it may be negative and does not by itself
  prove forecast quality.

## Run Manifest

{manifest}

## Generated Outputs

{output_lines}

The detailed aggregate CSVs are generated locally and remain ignored by Git.
The three privacy-safe figures may be reviewed and tracked under the repository
reporting convention.

## Limitations

- The physical meter unit remains unconfirmed, so values are labelled raw units.
- Daily targets are reconstructed by evenly allocating cumulative-reading
  intervals.
- Source ingestion and release timestamps are unavailable.
- Fixed Low/Medium/High membership is derived from full-period behaviour, so it
  is retrospective and not safe for operational point-in-time assignment.
- Historical point-in-time membership snapshots are unavailable.
- This experiment evaluates aggregate fixed segments only; it does not produce
  or report consumer-level forecasts.
- Raw-unit MAE is scale-dependent, so values are not directly comparable across
  series with materially different consumption scales.
- Independently selected series may use different model families.
- Group membership and forecast differences are associative descriptions, not
  causal or fairness conclusions.
- The direct system forecast and sum of selected group forecasts are not
  constrained to reconcile.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- Weather is excluded, and this retrospective experiment does not establish
  operational future accuracy.
"""


def write_group_forecasting_experiment_report(
    artifacts: GroupForecastingArtifacts,
    report_path: Path,
    *,
    git_commit: str,
    source_working_tree_state: str,
    system_input_filename: str,
    segment_input_filename: str,
    evaluation_date: date | str,
) -> Path:
    """Write Markdown only after provenance and artifact validation succeeds."""

    markdown = build_group_forecasting_experiment_markdown(
        artifacts,
        git_commit=git_commit,
        source_working_tree_state=source_working_tree_state,
        system_input_filename=system_input_filename,
        segment_input_filename=segment_input_filename,
        evaluation_date=evaluation_date,
    )
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(markdown, encoding="utf-8")
    return destination


__all__ = [
    "FIGURE_FILENAMES",
    "GROUP_REUSED_AUDIT_FIGURE",
    "SELECTED_SERIES_WAPE_FIGURE",
    "SYSTEM_REUSED_AUDIT_FIGURE",
    "build_group_forecasting_experiment_markdown",
    "prepare_reused_group_forecast_data",
    "prepare_reused_system_comparison_data",
    "prepare_selected_series_wape_data",
    "write_group_forecasting_experiment_report",
    "write_group_forecasting_figures",
]
