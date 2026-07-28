"""Retrospective fixed-segment one-day-ahead forecasting research."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Final, Iterable

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .classical_forecasting import validate_daily_system_series
from .forecasting import DATE_COLUMN, TARGET_COLUMN
from .modeling import ModelingConfig, build_evaluation_windows


SEGMENT_COLUMN: Final = "consumption_segment"
SEGMENT_ORDER: Final = ("Low use", "Medium use", "High use")
SERIES_ORDER: Final = ("system", "low_use", "medium_use", "high_use")
SERIES_LABELS: Final = {
    "system": "Whole system",
    "low_use": "Low use",
    "medium_use": "Medium use",
    "high_use": "High use",
}
SEGMENT_TO_SERIES: Final = {
    "Low use": "low_use",
    "Medium use": "medium_use",
    "High use": "high_use",
}

SERIES_COLUMN: Final = "series"
SERIES_LABEL_COLUMN: Final = "series_label"
MODELING_TARGET_COLUMN: Final = "target_consumption_raw_unit"
FORECAST_MODE: Final = "rolling_one_day_ahead"
EXPERIMENT_NAME: Final = "retrospective_fixed_segment_forecasting"
RETROSPECTIVE_EXPERIMENT_LABEL: Final = (
    "retrospective fixed-segment forecasting experiment"
)
UNIT_DESCRIPTION: Final = "raw meter units"
DEFAULT_SYSTEM_INPUT_FILENAME: Final = "daily_system_consumption.csv"
DEFAULT_SEGMENT_INPUT_FILENAME: Final = "daily_consumption_by_segment.csv"

DEVELOPMENT_SCOPE: Final = "development"
REUSED_AUDIT_SCOPE: Final = "reused_historical_audit"
MODEL_ORDER: Final = (
    "previous_day_persistence",
    "linear_regression",
    "ridge_regression",
)
MODEL_LABELS: Final = {
    "previous_day_persistence": "Previous-Day Persistence",
    "linear_regression": "Linear Regression",
    "ridge_regression": "Ridge Regression",
}
RIDGE_ALPHA: Final = 1.0
LINEAR_RIDGE_TOLERANCE_FRACTION: Final = 0.005

GROUP_PREDICTOR_COLUMNS: Final = (
    "time_index",
    "annual_sin_1",
    "annual_cos_1",
    "annual_sin_2",
    "annual_cos_2",
    "weekday_tuesday",
    "weekday_wednesday",
    "weekday_thursday",
    "weekday_friday",
    "weekday_saturday",
    "weekday_sunday",
    "consumption_lag_1",
    "consumption_lag_7",
    "consumption_lag_14",
    "consumption_lag_30",
    "consumption_rolling_mean_7",
    "consumption_rolling_std_7",
    "consumption_rolling_mean_30",
    "consumption_rolling_std_30",
)

SYSTEM_REQUIRED_COLUMNS: Final = (DATE_COLUMN, TARGET_COLUMN)
SEGMENT_REQUIRED_COLUMNS: Final = (
    DATE_COLUMN,
    SEGMENT_COLUMN,
    TARGET_COLUMN,
)
MODELING_TABLE_COLUMNS: Final = (
    SERIES_COLUMN,
    SERIES_LABEL_COLUMN,
    DATE_COLUMN,
    MODELING_TARGET_COLUMN,
    *GROUP_PREDICTOR_COLUMNS,
)
EVALUATION_WINDOW_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    "train_start",
    "train_end",
    "test_start",
    "test_end",
    "training_rows",
    "test_rows",
)
PREDICTION_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    SERIES_COLUMN,
    SERIES_LABEL_COLUMN,
    "model",
    "candidate_role",
    DATE_COLUMN,
    "actual_consumption_raw_unit",
    "predicted_consumption_raw_unit",
    "error_raw_unit",
    "absolute_error_raw_unit",
    "squared_error_raw_unit_squared",
    "absolute_percentage_error_percent",
    "mape_eligible",
)
FOLD_METRIC_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    SERIES_COLUMN,
    SERIES_LABEL_COLUMN,
    "model",
    "candidate_role",
    "training_rows",
    "test_rows",
    "train_start",
    "train_end",
    "test_start",
    "test_end",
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
SUMMARY_METRIC_COLUMNS: Final = (
    "evaluation_scope",
    SERIES_COLUMN,
    SERIES_LABEL_COLUMN,
    "model",
    "candidate_role",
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
SELECTION_COLUMNS: Final = (
    SERIES_COLUMN,
    SERIES_LABEL_COLUMN,
    "model",
    "candidate_role",
    "development_mae_raw_unit",
    "development_wape_percent",
    "development_r2",
    "development_mae_rank",
    "selected_for_series",
    "selection_reason",
)
SELECTED_PREDICTION_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    SERIES_COLUMN,
    SERIES_LABEL_COLUMN,
    "selected_model",
    DATE_COLUMN,
    "actual_consumption_raw_unit",
    "predicted_consumption_raw_unit",
    "error_raw_unit",
    "absolute_error_raw_unit",
)
SELECTED_SERIES_METRIC_COLUMNS: Final = (
    "evaluation_scope",
    SERIES_COLUMN,
    SERIES_LABEL_COLUMN,
    "selected_model",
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
SYSTEM_COMPARISON_PREDICTION_COLUMNS: Final = (
    "evaluation_scope",
    "window",
    DATE_COLUMN,
    "actual_system_consumption_raw_unit",
    "direct_system_prediction_raw_unit",
    "group_sum_prediction_raw_unit",
    "direct_system_error_raw_unit",
    "group_sum_error_raw_unit",
)
SYSTEM_COMPARISON_METRIC_COLUMNS: Final = (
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
RUN_MANIFEST_COLUMNS: Final = (
    "experiment_name",
    "experiment_status",
    "system_input_filename",
    "segment_input_filename",
    "target",
    "unit_description",
    "prediction_horizon_days",
    "forecast_mode",
    "segment_definition",
    "segment_labels",
    "series",
    "models",
    "predictors",
    "predictor_count",
    "selection_scope",
    "selection_metric",
    "linear_ridge_tolerance_percent",
    "ridge_alpha",
    "reused_audit_fraction",
    "development_rows",
    "development_end_date",
    "reused_audit_rows",
    "seasonal_backtests",
    "minimum_training_days",
    "eligible_start_date",
    "eligible_end_date",
    "reused_audit_start_date",
    "selected_system_model",
    "selected_low_use_model",
    "selected_medium_use_model",
    "selected_high_use_model",
    "numpy_version",
    "pandas_version",
    "scikit_learn_version",
)

MODELING_TABLE_FILENAME: Final = "group_forecasting_modeling_table.csv"
EVALUATION_WINDOWS_FILENAME: Final = (
    "group_forecasting_evaluation_windows.csv"
)
PREDICTIONS_FILENAME: Final = "group_forecasting_predictions.csv"
FOLD_METRICS_FILENAME: Final = "group_forecasting_fold_metrics.csv"
SUMMARY_METRICS_FILENAME: Final = "group_forecasting_summary_metrics.csv"
SELECTION_FILENAME: Final = "group_forecasting_selection.csv"
SELECTED_PREDICTIONS_FILENAME: Final = (
    "group_forecasting_selected_predictions.csv"
)
SELECTED_SERIES_METRICS_FILENAME: Final = (
    "group_forecasting_selected_series_metrics.csv"
)
SYSTEM_COMPARISON_PREDICTIONS_FILENAME: Final = (
    "group_forecasting_system_comparison_predictions.csv"
)
SYSTEM_COMPARISON_METRICS_FILENAME: Final = (
    "group_forecasting_system_comparison_metrics.csv"
)
RUN_MANIFEST_FILENAME: Final = "group_forecasting_run_manifest.csv"

GROUP_OUTPUT_FILENAMES: Final = (
    MODELING_TABLE_FILENAME,
    EVALUATION_WINDOWS_FILENAME,
    PREDICTIONS_FILENAME,
    FOLD_METRICS_FILENAME,
    SUMMARY_METRICS_FILENAME,
    SELECTION_FILENAME,
    SELECTED_PREDICTIONS_FILENAME,
    SELECTED_SERIES_METRICS_FILENAME,
    SYSTEM_COMPARISON_PREDICTIONS_FILENAME,
    SYSTEM_COMPARISON_METRICS_FILENAME,
    RUN_MANIFEST_FILENAME,
)

SYSTEM_RECONSTRUCTION_RTOL: Final = 1e-9
SYSTEM_RECONSTRUCTION_ATOL: Final = 1e-6


@dataclass(frozen=True)
class GroupForecastingConfig:
    """Predeclared chronological settings for the group experiment."""

    reused_audit_fraction: float = 0.20
    seasonal_backtests: int = 12
    minimum_training_days: int = 365


@dataclass(frozen=True)
class GroupEvaluationWindow:
    """Integer positions for one common expanding evaluation window."""

    name: str
    evaluation_scope: str
    train_start: int
    train_stop: int
    test_start: int
    test_stop: int


@dataclass(frozen=True)
class GroupForecastingArtifacts:
    """All in-memory evidence for one fixed-segment evaluation."""

    validated_system_series: pd.DataFrame
    validated_segment_panel: pd.DataFrame
    modeling_table: pd.DataFrame
    evaluation_windows: pd.DataFrame
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    summary_metrics: pd.DataFrame
    selection_table: pd.DataFrame
    selected_predictions: pd.DataFrame
    selected_series_metrics: pd.DataFrame
    system_comparison_predictions: pd.DataFrame
    system_comparison_metrics: pd.DataFrame
    run_manifest: pd.DataFrame
    config: GroupForecastingConfig


def validate_group_forecasting_config(
    config: GroupForecastingConfig,
) -> None:
    """Validate immutable experiment settings."""

    fraction = config.reused_audit_fraction
    if (
        isinstance(fraction, (bool, np.bool_))
        or not isinstance(fraction, Real)
        or not np.isfinite(float(fraction))
        or not 0 < float(fraction) < 1
    ):
        raise ValueError(
            "reused_audit_fraction must be a finite number between 0 and 1"
        )
    if (
        isinstance(config.seasonal_backtests, (bool, np.bool_))
        or not isinstance(config.seasonal_backtests, Integral)
        or int(config.seasonal_backtests) < 1
    ):
        raise ValueError("seasonal_backtests must be a positive integer")
    if (
        isinstance(config.minimum_training_days, (bool, np.bool_))
        or not isinstance(config.minimum_training_days, Integral)
        or int(config.minimum_training_days) < 2
    ):
        raise ValueError(
            "minimum_training_days must be an integer of at least 2"
        )


def _validate_system_reconstruction(
    *,
    dates: Iterable[pd.Timestamp],
    system_values: np.ndarray,
    segment_totals: np.ndarray,
    error_prefix: str,
) -> None:
    """Fail with one deterministic, date-specific reconstruction diagnostic."""

    close = np.isclose(
        segment_totals,
        system_values,
        rtol=SYSTEM_RECONSTRUCTION_RTOL,
        atol=SYSTEM_RECONSTRUCTION_ATOL,
    )
    if close.all():
        return

    signed_differences = segment_totals - system_values
    absolute_differences = np.abs(signed_differences)
    mismatch_positions = np.flatnonzero(~close)
    largest_position = int(
        mismatch_positions[
            np.argmax(absolute_differences[mismatch_positions])
        ]
    )
    mismatch_date = pd.Timestamp(list(dates)[largest_position]).date().isoformat()
    system_value = float(system_values[largest_position])
    segment_total = float(segment_totals[largest_position])
    signed_difference = float(signed_differences[largest_position])
    absolute_difference = float(absolute_differences[largest_position])
    raise ValueError(
        f"{error_prefix}; largest mismatch: date={mismatch_date}, "
        f"system_actual={system_value:.12g}, "
        f"segment_sum={segment_total:.12g}, "
        "signed_difference_segment_minus_system="
        f"{signed_difference:.12g}, "
        f"absolute_difference={absolute_difference:.12g} raw units"
    )


def _validate_input_basename(filename: str, *, label: str) -> str:
    """Keep source provenance useful without recording local path details."""

    if (
        not isinstance(filename, str)
        or not filename
        or filename != filename.strip()
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
    ):
        raise ValueError(f"{label} input filename must be a basename only")
    return filename


def _numeric_nonnegative(
    values: pd.Series,
    *,
    column_name: str,
    table_name: str,
) -> pd.Series:
    if values.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError(
            f"Column {column_name!r} in {table_name} must be numeric, "
            "not boolean"
        )
    try:
        numeric = pd.to_numeric(values, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Column {column_name!r} in {table_name} must be numeric"
        ) from exc
    if np.iscomplexobj(numeric.to_numpy()):
        raise ValueError(
            f"Column {column_name!r} in {table_name} must be real numeric"
        )
    array = numeric.to_numpy(dtype="float64")
    if not np.isfinite(array).all():
        raise ValueError(
            f"Column {column_name!r} in {table_name} must be complete and finite"
        )
    if np.any(array < 0):
        raise ValueError(
            f"Column {column_name!r} in {table_name} must be nonnegative"
        )
    return pd.Series(array, index=values.index, name=values.name)


def validate_group_forecasting_inputs(
    system_daily: pd.DataFrame,
    segment_daily: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate aggregate system and fixed-segment daily inputs."""

    system = validate_daily_system_series(system_daily)
    missing = [
        column
        for column in SEGMENT_REQUIRED_COLUMNS
        if column not in segment_daily.columns
    ]
    if missing:
        raise ValueError(
            "Segment daily table is missing required columns: "
            + ", ".join(missing)
        )
    if segment_daily.empty:
        raise ValueError("Segment daily table must not be empty")

    panel = segment_daily.loc[:, SEGMENT_REQUIRED_COLUMNS].copy()
    if panel[SEGMENT_COLUMN].isna().any():
        raise ValueError("Segment labels must not be missing")
    labels = panel[SEGMENT_COLUMN].astype("string")
    unsupported = sorted(set(labels.unique()) - set(SEGMENT_ORDER))
    if unsupported:
        raise ValueError(
            "Segment daily table contains unsupported labels: "
            + ", ".join(unsupported)
        )
    observed_order = tuple(labels.drop_duplicates().tolist())
    if observed_order != SEGMENT_ORDER:
        raise ValueError(
            "Segment labels must first appear in the supported deterministic "
            "order: " + ", ".join(SEGMENT_ORDER)
        )
    panel[SEGMENT_COLUMN] = labels
    if panel.duplicated([DATE_COLUMN, SEGMENT_COLUMN]).any():
        raise ValueError(
            "Segment daily table contains duplicate date/segment pairs"
        )

    validated_parts: list[pd.DataFrame] = []
    for segment in SEGMENT_ORDER:
        selected = panel.loc[
            panel[SEGMENT_COLUMN].eq(segment),
            [DATE_COLUMN, TARGET_COLUMN],
        ]
        try:
            validated = validate_daily_system_series(selected)
        except ValueError as exc:
            raise ValueError(
                f"Segment {segment!r} has an invalid daily timeline: {exc}"
            ) from exc
        if not validated[DATE_COLUMN].equals(system[DATE_COLUMN]):
            raise ValueError(
                f"Segment {segment!r} dates must exactly match the system "
                "daily timeline"
            )
        validated[SEGMENT_COLUMN] = segment
        validated_parts.append(
            validated.loc[:, [DATE_COLUMN, SEGMENT_COLUMN, TARGET_COLUMN]]
        )

    validated_panel = pd.concat(validated_parts, ignore_index=True)
    validated_panel[TARGET_COLUMN] = _numeric_nonnegative(
        validated_panel[TARGET_COLUMN],
        column_name=TARGET_COLUMN,
        table_name="segment daily table",
    )
    segment_totals = (
        validated_panel.groupby(DATE_COLUMN, sort=False)[TARGET_COLUMN]
        .sum()
        .to_numpy(dtype="float64")
    )
    system_values = system[TARGET_COLUMN].to_numpy(dtype="float64")
    _validate_system_reconstruction(
        dates=system[DATE_COLUMN],
        system_values=system_values,
        segment_totals=segment_totals,
        error_prefix=(
            "Segment daily totals do not reconstruct the system series "
            "within tolerance"
        ),
    )
    return system, validated_panel


def _series_feature_frame(
    dates: pd.Series,
    target: pd.Series,
    *,
    series_name: str,
) -> pd.DataFrame:
    values = target.astype("float64")
    result = pd.DataFrame(
        {
            SERIES_COLUMN: series_name,
            SERIES_LABEL_COLUMN: SERIES_LABELS[series_name],
            DATE_COLUMN: dates.to_numpy(),
            MODELING_TARGET_COLUMN: values.to_numpy(),
        }
    )
    target_dates = pd.to_datetime(result[DATE_COLUMN])
    result["time_index"] = (
        target_dates - pd.Timestamp(target_dates.iloc[0])
    ).dt.days.astype("int32")
    annual_phase = (
        2 * np.pi * (target_dates.dt.dayofyear - 1) / 365.2425
    )
    result["annual_sin_1"] = np.sin(annual_phase)
    result["annual_cos_1"] = np.cos(annual_phase)
    result["annual_sin_2"] = np.sin(2 * annual_phase)
    result["annual_cos_2"] = np.cos(2 * annual_phase)
    for day_number, day_name in enumerate(
        (
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
        ),
        start=1,
    ):
        result[f"weekday_{day_name}"] = (
            target_dates.dt.dayofweek.eq(day_number).astype("int8")
        )

    for lag in (1, 7, 14, 30):
        result[f"consumption_lag_{lag}"] = values.shift(lag).to_numpy()
    past = values.shift(1)
    for window in (7, 30):
        rolling = past.rolling(window=window, min_periods=window)
        result[f"consumption_rolling_mean_{window}"] = (
            rolling.mean().to_numpy()
        )
        result[f"consumption_rolling_std_{window}"] = (
            rolling.std(ddof=1).to_numpy()
        )
    return result.loc[:, MODELING_TABLE_COLUMNS]


def build_group_forecasting_modeling_table(
    system_daily: pd.DataFrame,
    segment_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Build identical past-only univariate features for all four series."""

    system, panel = validate_group_forecasting_inputs(
        system_daily, segment_daily
    )
    frames = [
        _series_feature_frame(
            system[DATE_COLUMN],
            system[TARGET_COLUMN],
            series_name="system",
        )
    ]
    for segment in SEGMENT_ORDER:
        series_name = SEGMENT_TO_SERIES[segment]
        selected = panel.loc[panel[SEGMENT_COLUMN].eq(segment)]
        frames.append(
            _series_feature_frame(
                selected[DATE_COLUMN].reset_index(drop=True),
                selected[TARGET_COLUMN].reset_index(drop=True),
                series_name=series_name,
            )
        )

    complete_dates: pd.Series | None = None
    eligible_frames: list[pd.DataFrame] = []
    for frame in frames:
        values = frame.loc[:, GROUP_PREDICTOR_COLUMNS].to_numpy(
            dtype="float64"
        )
        eligible = np.isfinite(values).all(axis=1)
        selected = frame.loc[eligible].reset_index(drop=True)
        if complete_dates is None:
            complete_dates = selected[DATE_COLUMN].copy()
        elif not selected[DATE_COLUMN].equals(complete_dates):
            raise ValueError(
                "All four series must have identical eligible forecasting dates"
            )
        eligible_frames.append(selected)
    modeling_table = pd.concat(eligible_frames, ignore_index=True)
    return validate_group_forecasting_modeling_table(modeling_table)


def validate_group_forecasting_modeling_table(
    modeling_table: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the exact long-format modeling contract without repair."""

    if modeling_table.columns.tolist() != list(MODELING_TABLE_COLUMNS):
        raise ValueError(
            "Group forecasting modeling columns must exactly match the "
            "supported contract"
        )
    if modeling_table.empty:
        raise ValueError("Group forecasting modeling table must not be empty")
    if tuple(modeling_table[SERIES_COLUMN].drop_duplicates()) != SERIES_ORDER:
        raise ValueError(
            "Group forecasting series must appear in deterministic order"
        )

    prepared_parts: list[pd.DataFrame] = []
    common_dates: pd.Series | None = None
    for series_name in SERIES_ORDER:
        selected = modeling_table.loc[
            modeling_table[SERIES_COLUMN].eq(series_name)
        ].copy()
        if selected.empty:
            raise ValueError(
                f"Group forecasting modeling table is missing {series_name!r}"
            )
        if not selected[SERIES_LABEL_COLUMN].eq(
            SERIES_LABELS[series_name]
        ).all():
            raise ValueError(
                f"Series label does not match series {series_name!r}"
            )
        if selected.duplicated([SERIES_COLUMN, DATE_COLUMN]).any():
            raise ValueError(
                "Group forecasting modeling table contains duplicate "
                "series/date rows"
            )
        validated_dates = validate_daily_system_series(
            selected.rename(
                columns={MODELING_TARGET_COLUMN: TARGET_COLUMN}
            ).loc[:, [DATE_COLUMN, TARGET_COLUMN]]
        )[DATE_COLUMN]
        selected[DATE_COLUMN] = validated_dates.to_numpy()
        if common_dates is None:
            common_dates = selected[DATE_COLUMN].reset_index(drop=True)
        elif not selected[DATE_COLUMN].reset_index(drop=True).equals(
            common_dates
        ):
            raise ValueError(
                "All four series must have identical eligible dates"
            )

        numeric_columns = (
            MODELING_TARGET_COLUMN,
            *GROUP_PREDICTOR_COLUMNS,
        )
        for column in numeric_columns:
            if selected[column].map(
                lambda value: isinstance(value, (bool, np.bool_))
            ).any():
                raise ValueError(
                    f"Modeling column {column!r} must be numeric, not boolean"
                )
            try:
                numeric = pd.to_numeric(selected[column], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Modeling column {column!r} must be numeric"
                ) from exc
            if np.iscomplexobj(numeric.to_numpy()):
                raise ValueError(
                    f"Modeling column {column!r} must be real numeric"
                )
            values = numeric.to_numpy(dtype="float64")
            if not np.isfinite(values).all():
                raise ValueError(
                    f"Modeling column {column!r} must be complete and finite"
                )
            selected[column] = values
        if selected[MODELING_TARGET_COLUMN].lt(0).any():
            raise ValueError("Modeling targets must be nonnegative")
        prepared_parts.append(selected.loc[:, MODELING_TABLE_COLUMNS])

    prepared = pd.concat(prepared_parts, ignore_index=True)
    target_pivot = prepared.pivot(
        index=DATE_COLUMN,
        columns=SERIES_COLUMN,
        values=MODELING_TARGET_COLUMN,
    )
    group_total = target_pivot[
        ["low_use", "medium_use", "high_use"]
    ].sum(axis=1)
    _validate_system_reconstruction(
        dates=target_pivot.index,
        system_values=target_pivot["system"].to_numpy(dtype="float64"),
        segment_totals=group_total.to_numpy(dtype="float64"),
        error_prefix=(
            "Eligible segment targets do not reconstruct the system target "
            "within tolerance"
        ),
    )
    return prepared


def build_group_evaluation_windows(
    dates: Iterable[pd.Timestamp],
    config: GroupForecastingConfig = GroupForecastingConfig(),
) -> tuple[GroupEvaluationWindow, ...]:
    """Reuse the established daily windows with current audit terminology."""

    validate_group_forecasting_config(config)
    base_windows = build_evaluation_windows(
        pd.Series(list(dates)),
        ModelingConfig(
            final_holdout_fraction=config.reused_audit_fraction,
            seasonal_backtests=config.seasonal_backtests,
            minimum_training_days=config.minimum_training_days,
            ridge_alpha=RIDGE_ALPHA,
        ),
    )
    windows: list[GroupEvaluationWindow] = []
    for index, window in enumerate(base_windows):
        is_audit = index == len(base_windows) - 1
        windows.append(
            GroupEvaluationWindow(
                name=REUSED_AUDIT_SCOPE if is_audit else window.name,
                evaluation_scope=(
                    REUSED_AUDIT_SCOPE if is_audit else DEVELOPMENT_SCOPE
                ),
                train_start=window.train_start,
                train_stop=window.train_stop,
                test_start=window.test_start,
                test_stop=window.test_stop,
            )
        )
    return tuple(windows)


def _evaluation_window_table(
    windows: tuple[GroupEvaluationWindow, ...],
    dates: pd.Series,
) -> pd.DataFrame:
    rows = []
    for window in windows:
        rows.append(
            {
                "window": window.name,
                "evaluation_scope": window.evaluation_scope,
                "train_start": dates.iloc[window.train_start],
                "train_end": dates.iloc[window.train_stop - 1],
                "test_start": dates.iloc[window.test_start],
                "test_end": dates.iloc[window.test_stop - 1],
                "training_rows": window.train_stop - window.train_start,
                "test_rows": window.test_stop - window.test_start,
            }
        )
    return pd.DataFrame(rows, columns=EVALUATION_WINDOW_COLUMNS)


def build_group_estimator(model_name: str):
    """Return the locked trained estimator for one candidate."""

    if model_name == "linear_regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if model_name == "ridge_regression":
        return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    raise ValueError(f"Unsupported trained group model: {model_name}")


def calculate_group_metrics(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> dict[str, float | int]:
    """Calculate the complete zero-aware group metric contract."""

    actual_values = np.asarray(list(actual), dtype="float64")
    predicted_values = np.asarray(list(predicted), dtype="float64")
    if len(actual_values) == 0:
        raise ValueError("Group metrics require at least one prediction")
    if actual_values.shape != predicted_values.shape:
        raise ValueError("Actual and predicted arrays must have the same shape")
    if (
        actual_values.ndim != 1
        or not np.isfinite(actual_values).all()
        or not np.isfinite(predicted_values).all()
    ):
        raise ValueError("Metric inputs must be one-dimensional and finite")

    error = predicted_values - actual_values
    absolute_error = np.abs(error)
    mape_eligible = actual_values != 0
    mape_rows = int(mape_eligible.sum())
    mape_excluded = int((~mape_eligible).sum())
    mape = (
        float(
            np.mean(
                absolute_error[mape_eligible]
                / np.abs(actual_values[mape_eligible])
            )
            * 100
        )
        if mape_rows
        else float("nan")
    )
    wape_denominator = float(np.abs(actual_values).sum())
    wape = (
        float(absolute_error.sum() / wape_denominator * 100)
        if wape_denominator
        else float("nan")
    )
    r2 = (
        float(r2_score(actual_values, predicted_values))
        if len(actual_values) >= 2
        else float("nan")
    )
    return {
        "prediction_rows": len(actual_values),
        "mae_raw_unit": float(absolute_error.mean()),
        "rmse_raw_unit": float(np.sqrt(np.square(error).mean())),
        "mape_percent": mape,
        "wape_percent": wape,
        "mean_error_raw_unit": float(error.mean()),
        "r2": r2,
        "mape_rows_used": mape_rows,
        "mape_zero_actual_rows_excluded": mape_excluded,
        "negative_prediction_rows": int((predicted_values < 0).sum()),
    }


def _candidate_role(model_name: str) -> str:
    return (
        "fixed_baseline"
        if model_name == "previous_day_persistence"
        else "trained_candidate"
    )


def _predict_candidate(
    *,
    model_name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> np.ndarray:
    if model_name == "previous_day_persistence":
        predicted = test["consumption_lag_1"].to_numpy(dtype="float64")
    else:
        estimator = build_group_estimator(model_name)
        estimator.fit(
            train.loc[:, GROUP_PREDICTOR_COLUMNS],
            train[MODELING_TARGET_COLUMN],
        )
        predicted = np.asarray(
            estimator.predict(test.loc[:, GROUP_PREDICTOR_COLUMNS]),
            dtype="float64",
        )
    if predicted.shape != (len(test),) or not np.isfinite(predicted).all():
        raise ValueError(
            f"Model {model_name!r} produced an invalid prediction vector"
        )
    return predicted


def _prediction_frame(
    *,
    window: GroupEvaluationWindow,
    series_name: str,
    model_name: str,
    test: pd.DataFrame,
    predicted: np.ndarray,
) -> pd.DataFrame:
    actual = test[MODELING_TARGET_COLUMN].to_numpy(dtype="float64")
    error = predicted - actual
    eligible = actual != 0
    percentage = np.full(len(actual), np.nan, dtype="float64")
    percentage[eligible] = (
        np.abs(error[eligible]) / np.abs(actual[eligible]) * 100
    )
    return pd.DataFrame(
        {
            "window": window.name,
            "evaluation_scope": window.evaluation_scope,
            SERIES_COLUMN: series_name,
            SERIES_LABEL_COLUMN: SERIES_LABELS[series_name],
            "model": model_name,
            "candidate_role": _candidate_role(model_name),
            DATE_COLUMN: test[DATE_COLUMN].to_numpy(),
            "actual_consumption_raw_unit": actual,
            "predicted_consumption_raw_unit": predicted,
            "error_raw_unit": error,
            "absolute_error_raw_unit": np.abs(error),
            "squared_error_raw_unit_squared": np.square(error),
            "absolute_percentage_error_percent": percentage,
            "mape_eligible": eligible,
        },
        columns=PREDICTION_COLUMNS,
    )


def _evaluate_windows(
    modeling_table: pd.DataFrame,
    windows: tuple[GroupEvaluationWindow, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []
    for window in windows:
        for series_name in SERIES_ORDER:
            series_data = modeling_table.loc[
                modeling_table[SERIES_COLUMN].eq(series_name)
            ].reset_index(drop=True)
            train = series_data.iloc[window.train_start : window.train_stop]
            test = series_data.iloc[window.test_start : window.test_stop]
            if train.empty or test.empty:
                raise ValueError(
                    f"Window {window.name!r} has an empty train or test slice"
                )
            for model_name in MODEL_ORDER:
                predicted = _predict_candidate(
                    model_name=model_name,
                    train=train,
                    test=test,
                )
                prediction_frames.append(
                    _prediction_frame(
                        window=window,
                        series_name=series_name,
                        model_name=model_name,
                        test=test,
                        predicted=predicted,
                    )
                )
                metrics = calculate_group_metrics(
                    test[MODELING_TARGET_COLUMN],
                    predicted,
                )
                metric_rows.append(
                    {
                        "window": window.name,
                        "evaluation_scope": window.evaluation_scope,
                        SERIES_COLUMN: series_name,
                        SERIES_LABEL_COLUMN: SERIES_LABELS[series_name],
                        "model": model_name,
                        "candidate_role": _candidate_role(model_name),
                        "training_rows": len(train),
                        "test_rows": len(test),
                        "train_start": train[DATE_COLUMN].iloc[0],
                        "train_end": train[DATE_COLUMN].iloc[-1],
                        "test_start": test[DATE_COLUMN].iloc[0],
                        "test_end": test[DATE_COLUMN].iloc[-1],
                        **metrics,
                    }
                )
    return (
        pd.concat(prediction_frames, ignore_index=True),
        pd.DataFrame(metric_rows, columns=FOLD_METRIC_COLUMNS),
    )


def _summary_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scope, series_name, model_name), group in predictions.groupby(
        ["evaluation_scope", SERIES_COLUMN, "model"],
        sort=False,
    ):
        rows.append(
            {
                "evaluation_scope": scope,
                SERIES_COLUMN: series_name,
                SERIES_LABEL_COLUMN: SERIES_LABELS[series_name],
                "model": model_name,
                "candidate_role": _candidate_role(model_name),
                "windows": group["window"].nunique(),
                **calculate_group_metrics(
                    group["actual_consumption_raw_unit"],
                    group["predicted_consumption_raw_unit"],
                ),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_METRIC_COLUMNS)


def select_group_models(
    development_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Lock one candidate per series using pooled development MAE only."""

    development = development_summary.loc[
        development_summary["evaluation_scope"].eq(DEVELOPMENT_SCOPE)
    ]
    rows: list[dict[str, object]] = []
    for series_name in SERIES_ORDER:
        candidates = development.loc[
            development[SERIES_COLUMN].eq(series_name)
        ].set_index("model")
        if set(candidates.index) != set(MODEL_ORDER):
            raise ValueError(
                f"Development summary for {series_name!r} must contain "
                "exactly the three supported candidates"
            )
        mae = candidates["mae_raw_unit"].astype(float)
        persistence_mae = float(mae["previous_day_persistence"])
        linear_mae = float(mae["linear_regression"])
        ridge_mae = float(mae["ridge_regression"])

        if persistence_mae <= min(linear_mae, ridge_mae):
            selected_model = "previous_day_persistence"
            reason = (
                "Previous-Day Persistence had the lowest pooled development "
                "MAE, so the fixed baseline was retained."
            )
        else:
            lower_trained_mae = min(linear_mae, ridge_mae)
            relative_difference = (
                0.0
                if linear_mae == ridge_mae == 0.0
                else (
                    float("inf")
                    if lower_trained_mae == 0.0
                    else (
                        abs(linear_mae - ridge_mae)
                        / lower_trained_mae
                    )
                )
            )
            if relative_difference <= LINEAR_RIDGE_TOLERANCE_FRACTION:
                selected_model = "linear_regression"
                reason = (
                    "Linear and Ridge development MAE differed by no more "
                    "than 0.5%; Linear Regression was preferred for simplicity."
                )
            elif linear_mae < ridge_mae:
                selected_model = "linear_regression"
                reason = (
                    "Linear Regression had the lowest pooled development MAE."
                )
            else:
                selected_model = "ridge_regression"
                reason = (
                    "Ridge Regression improved pooled development MAE by "
                    "more than the 0.5% simplicity tolerance."
                )

        ranks = mae.rank(method="min").astype(int)
        for model_name in MODEL_ORDER:
            candidate = candidates.loc[model_name]
            rows.append(
                {
                    SERIES_COLUMN: series_name,
                    SERIES_LABEL_COLUMN: SERIES_LABELS[series_name],
                    "model": model_name,
                    "candidate_role": _candidate_role(model_name),
                    "development_mae_raw_unit": candidate["mae_raw_unit"],
                    "development_wape_percent": candidate["wape_percent"],
                    "development_r2": candidate["r2"],
                    "development_mae_rank": int(ranks.loc[model_name]),
                    "selected_for_series": model_name == selected_model,
                    "selection_reason": (
                        reason if model_name == selected_model else ""
                    ),
                }
            )
    selection = pd.DataFrame(rows, columns=SELECTION_COLUMNS)
    if not selection.groupby(SERIES_COLUMN)["selected_for_series"].sum().eq(1).all():
        raise ValueError("Exactly one model must be selected for every series")
    return selection


def _selected_predictions(
    predictions: pd.DataFrame,
    selection: pd.DataFrame,
) -> pd.DataFrame:
    selected_models = selection.loc[
        selection["selected_for_series"],
        [SERIES_COLUMN, "model"],
    ].rename(columns={"model": "selected_model"})
    selected = predictions.merge(
        selected_models,
        left_on=[SERIES_COLUMN, "model"],
        right_on=[SERIES_COLUMN, "selected_model"],
        how="inner",
        validate="many_to_one",
    )
    selected = selected.rename(
        columns={"model": "_evaluated_model"}
    ).loc[:, SELECTED_PREDICTION_COLUMNS]
    key_columns = [
        "evaluation_scope",
        "window",
        SERIES_COLUMN,
        DATE_COLUMN,
    ]
    if selected.duplicated(key_columns).any():
        raise ValueError(
            "Selected predictions must contain exactly one row per "
            "series/date/scope"
        )
    return selected.reset_index(drop=True)


def _selected_series_metrics(
    selected_predictions: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for (scope, series_name, selected_model), group in (
        selected_predictions.groupby(
            ["evaluation_scope", SERIES_COLUMN, "selected_model"],
            sort=False,
        )
    ):
        metrics = calculate_group_metrics(
            group["actual_consumption_raw_unit"],
            group["predicted_consumption_raw_unit"],
        )
        rows.append(
            {
                "evaluation_scope": scope,
                SERIES_COLUMN: series_name,
                SERIES_LABEL_COLUMN: SERIES_LABELS[series_name],
                "selected_model": selected_model,
                "prediction_rows": metrics["prediction_rows"],
                "mae_raw_unit": metrics["mae_raw_unit"],
                "rmse_raw_unit": metrics["rmse_raw_unit"],
                "mape_percent": metrics["mape_percent"],
                "wape_percent": metrics["wape_percent"],
                "mean_error_raw_unit": metrics["mean_error_raw_unit"],
                "r2": metrics["r2"],
                "mape_rows_used": metrics["mape_rows_used"],
                "mape_zero_actual_rows_excluded": metrics[
                    "mape_zero_actual_rows_excluded"
                ],
                "negative_prediction_rows": metrics[
                    "negative_prediction_rows"
                ],
            }
        )
    return pd.DataFrame(rows, columns=SELECTED_SERIES_METRIC_COLUMNS)


def build_system_group_comparison(
    selected_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare selected direct-system and summed selected-group forecasts."""

    index_columns = ["evaluation_scope", "window", DATE_COLUMN]
    actual = selected_predictions.pivot(
        index=index_columns,
        columns=SERIES_COLUMN,
        values="actual_consumption_raw_unit",
    )
    predicted = selected_predictions.pivot(
        index=index_columns,
        columns=SERIES_COLUMN,
        values="predicted_consumption_raw_unit",
    )
    if set(actual.columns) != set(SERIES_ORDER) or set(
        predicted.columns
    ) != set(SERIES_ORDER):
        raise ValueError(
            "System comparison requires selected predictions for all four series"
        )
    if actual.isna().any().any() or predicted.isna().any().any():
        raise ValueError(
            "System comparison requires one complete selected prediction "
            "for every series and date"
        )
    group_actual = actual[["low_use", "medium_use", "high_use"]].sum(axis=1)
    if not np.allclose(
        group_actual,
        actual["system"],
        rtol=SYSTEM_RECONSTRUCTION_RTOL,
        atol=SYSTEM_RECONSTRUCTION_ATOL,
    ):
        raise ValueError(
            "Selected group actuals do not reconstruct the system actual"
        )

    group_prediction = predicted[
        ["low_use", "medium_use", "high_use"]
    ].sum(axis=1)
    comparison = pd.DataFrame(
        {
            "actual_system_consumption_raw_unit": actual["system"],
            "direct_system_prediction_raw_unit": predicted["system"],
            "group_sum_prediction_raw_unit": group_prediction,
        }
    ).reset_index()
    comparison["direct_system_error_raw_unit"] = (
        comparison["direct_system_prediction_raw_unit"]
        - comparison["actual_system_consumption_raw_unit"]
    )
    comparison["group_sum_error_raw_unit"] = (
        comparison["group_sum_prediction_raw_unit"]
        - comparison["actual_system_consumption_raw_unit"]
    )
    comparison = comparison.loc[
        :, SYSTEM_COMPARISON_PREDICTION_COLUMNS
    ].sort_values(
        ["evaluation_scope", DATE_COLUMN],
        kind="stable",
    ).reset_index(drop=True)

    metric_rows = []
    for scope, scoped in comparison.groupby(
        "evaluation_scope", sort=False
    ):
        actual_values = scoped[
            "actual_system_consumption_raw_unit"
        ].to_numpy(dtype="float64")
        for method, column in (
            ("direct_system", "direct_system_prediction_raw_unit"),
            ("sum_of_selected_groups", "group_sum_prediction_raw_unit"),
        ):
            metric_rows.append(
                {
                    "evaluation_scope": scope,
                    "forecast_method": method,
                    **calculate_group_metrics(
                        actual_values,
                        scoped[column].to_numpy(dtype="float64"),
                    ),
                }
            )
    metrics = pd.DataFrame(
        metric_rows,
        columns=SYSTEM_COMPARISON_METRIC_COLUMNS,
    )
    return comparison, metrics


def _run_manifest(
    *,
    modeling_table: pd.DataFrame,
    windows: tuple[GroupEvaluationWindow, ...],
    selection: pd.DataFrame,
    config: GroupForecastingConfig,
    system_input_filename: str,
    segment_input_filename: str,
) -> pd.DataFrame:
    system_dates = modeling_table.loc[
        modeling_table[SERIES_COLUMN].eq("system"), DATE_COLUMN
    ].reset_index(drop=True)
    audit_window = windows[-1]
    selected = selection.loc[
        selection["selected_for_series"]
    ].set_index(SERIES_COLUMN)["model"]
    return pd.DataFrame(
        [
            {
                "experiment_name": EXPERIMENT_NAME,
                "experiment_status": RETROSPECTIVE_EXPERIMENT_LABEL,
                "system_input_filename": _validate_input_basename(
                    system_input_filename,
                    label="System",
                ),
                "segment_input_filename": _validate_input_basename(
                    segment_input_filename,
                    label="Segment",
                ),
                "target": MODELING_TARGET_COLUMN,
                "unit_description": UNIT_DESCRIPTION,
                "prediction_horizon_days": 1,
                "forecast_mode": FORECAST_MODE,
                "segment_definition": "fixed_full_period_consumer_behavior",
                "segment_labels": ",".join(SEGMENT_ORDER),
                "series": ",".join(SERIES_ORDER),
                "models": ",".join(MODEL_ORDER),
                "predictors": ",".join(GROUP_PREDICTOR_COLUMNS),
                "predictor_count": len(GROUP_PREDICTOR_COLUMNS),
                "selection_scope": "pooled_development_mae_only",
                "selection_metric": "mae_raw_unit",
                "linear_ridge_tolerance_percent": (
                    LINEAR_RIDGE_TOLERANCE_FRACTION * 100
                ),
                "ridge_alpha": RIDGE_ALPHA,
                "reused_audit_fraction": config.reused_audit_fraction,
                "development_rows": audit_window.train_stop,
                "development_end_date": system_dates.iloc[
                    audit_window.train_stop - 1
                ],
                "reused_audit_rows": (
                    audit_window.test_stop - audit_window.test_start
                ),
                "seasonal_backtests": config.seasonal_backtests,
                "minimum_training_days": config.minimum_training_days,
                "eligible_start_date": system_dates.iloc[0],
                "eligible_end_date": system_dates.iloc[-1],
                "reused_audit_start_date": system_dates.iloc[
                    audit_window.test_start
                ],
                "selected_system_model": selected["system"],
                "selected_low_use_model": selected["low_use"],
                "selected_medium_use_model": selected["medium_use"],
                "selected_high_use_model": selected["high_use"],
                "numpy_version": np.__version__,
                "pandas_version": pd.__version__,
                "scikit_learn_version": sklearn.__version__,
            }
        ],
        columns=RUN_MANIFEST_COLUMNS,
    )


def evaluate_group_forecasts(
    system_daily: pd.DataFrame,
    segment_daily: pd.DataFrame,
    config: GroupForecastingConfig = GroupForecastingConfig(),
    *,
    system_input_filename: str = DEFAULT_SYSTEM_INPUT_FILENAME,
    segment_input_filename: str = DEFAULT_SEGMENT_INPUT_FILENAME,
) -> GroupForecastingArtifacts:
    """Evaluate and compare fixed retrospective aggregate series."""

    validate_group_forecasting_config(config)
    system_input_filename = _validate_input_basename(
        system_input_filename,
        label="System",
    )
    segment_input_filename = _validate_input_basename(
        segment_input_filename,
        label="Segment",
    )
    validated_system, validated_segments = (
        validate_group_forecasting_inputs(system_daily, segment_daily)
    )
    modeling_table = build_group_forecasting_modeling_table(
        validated_system,
        validated_segments,
    )
    common_dates = modeling_table.loc[
        modeling_table[SERIES_COLUMN].eq("system"), DATE_COLUMN
    ].reset_index(drop=True)
    windows = build_group_evaluation_windows(common_dates, config)
    development_windows = tuple(
        window
        for window in windows
        if window.evaluation_scope == DEVELOPMENT_SCOPE
    )
    audit_windows = tuple(
        window
        for window in windows
        if window.evaluation_scope == REUSED_AUDIT_SCOPE
    )
    if len(audit_windows) != 1:
        raise ValueError("Exactly one reused historical audit window is required")

    development_predictions, development_fold_metrics = _evaluate_windows(
        modeling_table,
        development_windows,
    )
    development_summary = _summary_metrics(development_predictions)
    selection = select_group_models(development_summary)

    audit_predictions, audit_fold_metrics = _evaluate_windows(
        modeling_table,
        audit_windows,
    )
    predictions = pd.concat(
        [development_predictions, audit_predictions],
        ignore_index=True,
    )
    fold_metrics = pd.concat(
        [development_fold_metrics, audit_fold_metrics],
        ignore_index=True,
    )
    summary_metrics = _summary_metrics(predictions)
    selected_predictions = _selected_predictions(predictions, selection)
    selected_series_metrics = _selected_series_metrics(
        selected_predictions
    )
    comparison_predictions, comparison_metrics = (
        build_system_group_comparison(selected_predictions)
    )
    return GroupForecastingArtifacts(
        validated_system_series=validated_system,
        validated_segment_panel=validated_segments,
        modeling_table=modeling_table,
        evaluation_windows=_evaluation_window_table(windows, common_dates),
        predictions=predictions.loc[:, PREDICTION_COLUMNS],
        fold_metrics=fold_metrics.loc[:, FOLD_METRIC_COLUMNS],
        summary_metrics=summary_metrics.loc[:, SUMMARY_METRIC_COLUMNS],
        selection_table=selection,
        selected_predictions=selected_predictions,
        selected_series_metrics=selected_series_metrics,
        system_comparison_predictions=comparison_predictions,
        system_comparison_metrics=comparison_metrics,
        run_manifest=_run_manifest(
            modeling_table=modeling_table,
            windows=windows,
            selection=selection,
            config=config,
            system_input_filename=system_input_filename,
            segment_input_filename=segment_input_filename,
        ),
        config=config,
    )


def write_group_forecasting_outputs(
    artifacts: GroupForecastingArtifacts,
    output_dir: Path,
) -> dict[str, Path]:
    """Write the eleven deterministic aggregate CSV artifacts."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    frames = {
        MODELING_TABLE_FILENAME: artifacts.modeling_table,
        EVALUATION_WINDOWS_FILENAME: artifacts.evaluation_windows,
        PREDICTIONS_FILENAME: artifacts.predictions,
        FOLD_METRICS_FILENAME: artifacts.fold_metrics,
        SUMMARY_METRICS_FILENAME: artifacts.summary_metrics,
        SELECTION_FILENAME: artifacts.selection_table,
        SELECTED_PREDICTIONS_FILENAME: artifacts.selected_predictions,
        SELECTED_SERIES_METRICS_FILENAME: artifacts.selected_series_metrics,
        SYSTEM_COMPARISON_PREDICTIONS_FILENAME: (
            artifacts.system_comparison_predictions
        ),
        SYSTEM_COMPARISON_METRICS_FILENAME: (
            artifacts.system_comparison_metrics
        ),
        RUN_MANIFEST_FILENAME: artifacts.run_manifest,
    }
    paths: dict[str, Path] = {}
    for filename in GROUP_OUTPUT_FILENAMES:
        path = destination / filename
        frames[filename].to_csv(
            path,
            index=False,
            date_format="%Y-%m-%d",
        )
        paths[filename] = path
    return paths


__all__ = [
    "DEFAULT_SEGMENT_INPUT_FILENAME",
    "DEFAULT_SYSTEM_INPUT_FILENAME",
    "DEVELOPMENT_SCOPE",
    "EVALUATION_WINDOW_COLUMNS",
    "EXPERIMENT_NAME",
    "FOLD_METRIC_COLUMNS",
    "GROUP_OUTPUT_FILENAMES",
    "GROUP_PREDICTOR_COLUMNS",
    "GroupEvaluationWindow",
    "GroupForecastingArtifacts",
    "GroupForecastingConfig",
    "LINEAR_RIDGE_TOLERANCE_FRACTION",
    "MODELING_TABLE_COLUMNS",
    "MODEL_LABELS",
    "MODEL_ORDER",
    "PREDICTION_COLUMNS",
    "RETROSPECTIVE_EXPERIMENT_LABEL",
    "REUSED_AUDIT_SCOPE",
    "RIDGE_ALPHA",
    "RUN_MANIFEST_COLUMNS",
    "SEGMENT_ORDER",
    "SELECTED_PREDICTION_COLUMNS",
    "SELECTED_SERIES_METRIC_COLUMNS",
    "SELECTION_COLUMNS",
    "SERIES_LABELS",
    "SERIES_ORDER",
    "SUMMARY_METRIC_COLUMNS",
    "SYSTEM_COMPARISON_METRIC_COLUMNS",
    "SYSTEM_COMPARISON_PREDICTION_COLUMNS",
    "build_group_estimator",
    "build_group_evaluation_windows",
    "build_group_forecasting_modeling_table",
    "build_system_group_comparison",
    "calculate_group_metrics",
    "evaluate_group_forecasts",
    "select_group_models",
    "validate_group_forecasting_config",
    "validate_group_forecasting_inputs",
    "validate_group_forecasting_modeling_table",
    "write_group_forecasting_outputs",
]
