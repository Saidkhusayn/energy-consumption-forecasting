"""Leakage-safe evaluation of fixed next-seven-day total baselines."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import floor
from numbers import Integral, Real
from pathlib import Path
from typing import Final, Iterable

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from .weekly_forecasting import (
    FORECAST_ORIGIN_COLUMN,
    TARGET_END_COLUMN,
    TARGET_START_COLUMN,
    WEEKLY_BASELINE_RULE_COLUMNS,
    WEEKLY_DATASET_COLUMNS,
    WEEKLY_TARGET_COLUMN,
)


EXPERIMENT_NAME: Final = "weekly_baseline_evaluation"
UNIT_DESCRIPTION: Final = "raw meter units"
FORECAST_MODE: Final = "rolling_next_7_day_total"

BASELINE_RULE_COLUMNS: Final = WEEKLY_BASELINE_RULE_COLUMNS
BASELINE_RULE_NAMES: Final = tuple(rule for rule, _ in BASELINE_RULE_COLUMNS)
WEEKLY_INPUT_COLUMNS: Final = WEEKLY_DATASET_COLUMNS

DEFAULT_REUSED_AUDIT_FRACTION: Final = 0.20
DEFAULT_SEASONAL_BACKTESTS: Final = 12
DEFAULT_MINIMUM_TRAINING_ORIGINS: Final = 365
DEFAULT_HORIZON_DAYS: Final = 7

WEEKLY_DATASET_FILENAME: Final = "weekly_forecasting_dataset.csv"
EVALUATION_WINDOWS_FILENAME: Final = "weekly_baseline_evaluation_windows.csv"
PREDICTIONS_FILENAME: Final = "weekly_baseline_predictions.csv"
FOLD_METRICS_FILENAME: Final = "weekly_baseline_fold_metrics.csv"
SUMMARY_METRICS_FILENAME: Final = "weekly_baseline_summary_metrics.csv"
RUN_MANIFEST_FILENAME: Final = "weekly_baseline_run_manifest.csv"

PREDICTION_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    "baseline_rule",
    FORECAST_ORIGIN_COLUMN,
    TARGET_START_COLUMN,
    TARGET_END_COLUMN,
    "actual_7_day_total_raw_unit",
    "predicted_7_day_total_raw_unit",
    "error_raw_unit",
    "absolute_error_raw_unit",
    "squared_error_raw_unit_squared",
    "absolute_percentage_error_percent",
    "mape_eligible",
)
WINDOW_TABLE_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    "train_start_origin",
    "train_end_origin",
    "last_training_target_end",
    "embargo_start_origin",
    "embargo_end_origin",
    "test_start_origin",
    "test_end_origin",
    "training_rows",
    "embargo_rows",
    "test_rows",
)
FOLD_METRIC_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    "baseline_rule",
    "evaluation_start_origin",
    "evaluation_end_origin",
    "rows_evaluated",
    "mae_raw_unit",
    "rmse_raw_unit",
    "mape_percent",
    "wape_percent",
    "mape_rows_used",
    "mape_zero_actual_rows_excluded",
)
SUMMARY_METRIC_COLUMNS: Final = (
    "evaluation_scope",
    "baseline_rule",
    "windows_evaluated",
    "evaluation_start_origin",
    "evaluation_end_origin",
    "rows_evaluated",
    "mae_raw_unit",
    "rmse_raw_unit",
    "mape_percent",
    "wape_percent",
    "mape_rows_used",
    "mape_zero_actual_rows_excluded",
)
MANIFEST_COLUMNS: Final = (
    "target",
    "prediction_horizon_days",
    "forecast_mode",
    "overlapping_targets",
    "development_rows",
    "reused_audit_rows",
    "seasonal_backtests",
    "minimum_training_origins",
    "embargo_rows",
    "eligible_start_origin",
    "eligible_end_origin",
    "reused_audit_start_origin",
    "reused_audit_end_origin",
)


@dataclass(frozen=True)
class WeeklyEvaluationConfig:
    """Settings fixed before evaluating weekly baseline performance."""

    reused_audit_fraction: float = DEFAULT_REUSED_AUDIT_FRACTION
    seasonal_backtests: int = DEFAULT_SEASONAL_BACKTESTS
    minimum_training_origins: int = DEFAULT_MINIMUM_TRAINING_ORIGINS
    horizon_days: int = DEFAULT_HORIZON_DAYS


@dataclass(frozen=True)
class WeeklyEvaluationWindow:
    """Integer positions for one embargoed expanding-window evaluation."""

    name: str
    evaluation_scope: str
    train_start: int
    train_stop: int
    embargo_start: int
    embargo_stop: int
    test_start: int
    test_stop: int


@dataclass(frozen=True)
class WeeklyEvaluationArtifacts:
    """All in-memory artifacts from one weekly baseline evaluation."""

    config: WeeklyEvaluationConfig
    weekly_dataset: pd.DataFrame
    windows: tuple[WeeklyEvaluationWindow, ...]
    evaluation_windows: pd.DataFrame
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    summary_metrics: pd.DataFrame
    run_manifest: pd.DataFrame


def _validate_config(config: WeeklyEvaluationConfig) -> None:
    fraction = config.reused_audit_fraction
    if isinstance(fraction, bool) or not isinstance(fraction, Real):
        raise ValueError("Reused audit fraction must be a finite number.")
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Reused audit fraction must be between 0 and 1.")
    if isinstance(config.seasonal_backtests, bool) or not isinstance(
        config.seasonal_backtests, Integral
    ):
        raise ValueError("Seasonal backtests must be a positive integer.")
    if config.seasonal_backtests < 1:
        raise ValueError("Seasonal backtests must be a positive integer.")
    if isinstance(config.minimum_training_origins, bool) or not isinstance(
        config.minimum_training_origins, Integral
    ):
        raise ValueError("Minimum training origins must be a positive integer.")
    if config.minimum_training_origins < 1:
        raise ValueError("Minimum training origins must be a positive integer.")
    if isinstance(config.horizon_days, bool) or not isinstance(
        config.horizon_days, Integral
    ):
        raise ValueError("Weekly horizon must be exactly 7 days.")
    if config.horizon_days != DEFAULT_HORIZON_DAYS:
        raise ValueError("Weekly horizon must be exactly 7 days.")


def _parse_date_column(values: pd.Series, column: str) -> pd.Series:
    if values.isna().any():
        raise ValueError(f"Weekly evaluation column {column!r} must not be missing.")
    for value in values:
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError):
            continue
        if timestamp.tzinfo is not None:
            raise ValueError("Weekly evaluation dates must be timezone-naive.")
    try:
        parsed = pd.to_datetime(values, errors="raise", format="mixed")
    except (TypeError, ValueError) as exc:
        if "timezone" in str(exc).lower():
            raise ValueError("Weekly evaluation dates must be timezone-naive.") from exc
        raise ValueError(
            f"Weekly evaluation column {column!r} must contain valid dates."
        ) from exc
    if parsed.isna().any():
        raise ValueError(f"Weekly evaluation column {column!r} must not be missing.")
    if not is_datetime64_any_dtype(parsed.dtype) or parsed.dt.tz is not None:
        raise ValueError("Weekly evaluation dates must be timezone-naive.")
    if not parsed.eq(parsed.dt.normalize()).all():
        raise ValueError("Weekly evaluation dates must not include time-of-day values.")
    return parsed


def validate_weekly_evaluation_input(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the exact weekly dataset contract without sorting or repairing it."""

    if data.columns.tolist() != list(WEEKLY_INPUT_COLUMNS):
        raise ValueError(
            "Weekly evaluation input columns must exactly match the supported "
            "seven-column contract."
        )
    if data.empty:
        raise ValueError("Weekly evaluation input must not be empty.")

    validated = data.copy()
    for column in (
        FORECAST_ORIGIN_COLUMN,
        TARGET_START_COLUMN,
        TARGET_END_COLUMN,
    ):
        validated[column] = _parse_date_column(validated[column], column)

    origins = validated[FORECAST_ORIGIN_COLUMN]
    if origins.duplicated().any():
        raise ValueError("Forecast origins must not contain duplicates.")
    if not origins.is_monotonic_increasing:
        raise ValueError("Forecast origins must already be strictly ascending.")
    if not origins.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError("Forecast origins must be consecutive calendar days.")
    if not validated[TARGET_START_COLUMN].eq(
        origins + pd.Timedelta(days=1)
    ).all():
        raise ValueError(
            "Every target start must be exactly one day after its forecast origin."
        )
    if not validated[TARGET_END_COLUMN].eq(
        origins + pd.Timedelta(days=DEFAULT_HORIZON_DAYS)
    ).all():
        raise ValueError(
            "Every target end must be exactly seven days after its forecast origin."
        )

    for column in WEEKLY_INPUT_COLUMNS[3:]:
        if validated[column].map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).any():
            raise ValueError(
                f"Weekly evaluation column {column!r} must contain numeric values."
            )
        try:
            numeric = pd.to_numeric(validated[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Weekly evaluation column {column!r} must contain numeric values."
            ) from exc
        numeric_array = numeric.to_numpy(dtype=float)
        if not np.isfinite(numeric_array).all():
            raise ValueError(
                f"Weekly evaluation column {column!r} must contain only finite values."
            )
        validated[column] = numeric_array
    return validated.reset_index(drop=True)


def _window(
    *,
    name: str,
    evaluation_scope: str,
    test_start: int,
    test_stop: int,
    config: WeeklyEvaluationConfig,
) -> WeeklyEvaluationWindow:
    embargo_rows = config.horizon_days - 1
    train_stop = test_start - embargo_rows
    if train_stop < config.minimum_training_origins:
        raise ValueError(
            f"Window {name!r} has fewer than "
            f"{config.minimum_training_origins} training origins after embargo."
        )
    return WeeklyEvaluationWindow(
        name=name,
        evaluation_scope=evaluation_scope,
        train_start=0,
        train_stop=train_stop,
        embargo_start=train_stop,
        embargo_stop=test_start,
        test_start=test_start,
        test_stop=test_stop,
    )


def _assert_window_safety(
    window: WeeklyEvaluationWindow, weekly_dataset: pd.DataFrame
) -> None:
    if window.train_stop <= window.train_start:
        raise ValueError(f"Window {window.name!r} has no training origins.")
    if window.embargo_start != window.train_stop:
        raise ValueError(f"Window {window.name!r} has an invalid embargo start.")
    if window.embargo_stop != window.test_start:
        raise ValueError(f"Window {window.name!r} has an invalid embargo stop.")
    if window.embargo_stop - window.embargo_start != DEFAULT_HORIZON_DAYS - 1:
        raise ValueError(f"Window {window.name!r} must embargo exactly six origins.")
    if window.test_stop <= window.test_start:
        raise ValueError(f"Window {window.name!r} has no evaluation origins.")
    last_training_target_end = weekly_dataset[TARGET_END_COLUMN].iloc[
        window.train_stop - 1
    ]
    first_test_origin = weekly_dataset[FORECAST_ORIGIN_COLUMN].iloc[
        window.test_start
    ]
    if last_training_target_end > first_test_origin:
        raise ValueError(
            f"Window {window.name!r} leaks a training target beyond the first "
            "evaluation origin."
        )


def build_weekly_evaluation_windows(
    weekly_dataset: pd.DataFrame,
    config: WeeklyEvaluationConfig = WeeklyEvaluationConfig(),
) -> tuple[WeeklyEvaluationWindow, ...]:
    """Build twelve complete monthly backtests plus a reused historical audit."""

    _validate_config(config)
    validated = validate_weekly_evaluation_input(weekly_dataset)
    row_count = len(validated)
    development_rows = floor(row_count * (1 - config.reused_audit_fraction))
    reused_audit_rows = row_count - development_rows
    if development_rows <= 0:
        raise ValueError("The weekly development period must not be empty.")
    if reused_audit_rows <= 0:
        raise ValueError("The reused historical audit must not be empty.")

    development_origins = validated[FORECAST_ORIGIN_COLUMN].iloc[
        :development_rows
    ]
    positions = pd.Series(
        np.arange(development_rows, dtype=int),
        index=pd.DatetimeIndex(development_origins),
    )
    complete_months: list[tuple[pd.Period, int, int]] = []
    for month, month_positions in positions.groupby(positions.index.to_period("M")):
        first_origin = month_positions.index[0]
        last_origin = month_positions.index[-1]
        test_start = int(month_positions.iloc[0])
        test_stop = int(month_positions.iloc[-1]) + 1
        train_stop = test_start - (config.horizon_days - 1)
        if (
            first_origin.day == 1
            and last_origin == month.end_time.normalize()
            and train_stop >= config.minimum_training_origins
        ):
            complete_months.append((month, test_start, test_stop))
    if len(complete_months) < config.seasonal_backtests:
        raise ValueError(
            "Not enough complete forecast-origin months inside development for "
            "the requested weekly seasonal backtests and minimum training history."
        )

    selected_months = complete_months[-config.seasonal_backtests :]
    windows = [
        _window(
            name=f"monthly_backtest_{month}",
            evaluation_scope="seasonal_backtest",
            test_start=test_start,
            test_stop=test_stop,
            config=config,
        )
        for month, test_start, test_stop in selected_months
    ]
    windows.append(
        _window(
            name="reused_historical_audit",
            evaluation_scope="reused_historical_audit",
            test_start=development_rows,
            test_stop=row_count,
            config=config,
        )
    )
    for window in windows:
        _assert_window_safety(window, validated)
    return tuple(windows)


def calculate_weekly_metrics(
    actual: Iterable[float], predicted: Iterable[float]
) -> dict[str, float | int]:
    """Calculate MAE, RMSE, zero-safe MAPE, and zero-safe WAPE."""

    actual_array = np.asarray(list(actual), dtype=float)
    predicted_array = np.asarray(list(predicted), dtype=float)
    if len(actual_array) == 0:
        raise ValueError("Weekly metrics require at least one evaluated row.")
    if actual_array.shape != predicted_array.shape:
        raise ValueError("Actual and predicted weekly values must have the same shape.")
    if not np.isfinite(actual_array).all() or not np.isfinite(
        predicted_array
    ).all():
        raise ValueError("Weekly metric inputs must contain only finite values.")

    error = predicted_array - actual_array
    absolute_error = np.abs(error)
    mape_eligible = actual_array != 0
    mape_rows_used = int(mape_eligible.sum())
    zero_actual_rows = int((~mape_eligible).sum())
    mape_percent = (
        float(
            np.mean(
                absolute_error[mape_eligible] / np.abs(actual_array[mape_eligible])
            )
            * 100
        )
        if mape_rows_used
        else float("nan")
    )
    wape_denominator = float(np.abs(actual_array).sum())
    if wape_denominator == 0:
        raise ValueError("WAPE is undefined when every actual target is zero.")
    wape_percent = float(absolute_error.sum() / wape_denominator * 100)
    return {
        "mae_raw_unit": float(np.mean(absolute_error)),
        "rmse_raw_unit": float(np.sqrt(np.mean(np.square(error)))),
        "mape_percent": mape_percent,
        "wape_percent": wape_percent,
        "mape_rows_used": mape_rows_used,
        "mape_zero_actual_rows_excluded": zero_actual_rows,
    }


def _prediction_rows(
    weekly_dataset: pd.DataFrame, window: WeeklyEvaluationWindow
) -> pd.DataFrame:
    evaluation_rows = weekly_dataset.iloc[window.test_start : window.test_stop]
    rule_count = len(BASELINE_RULE_COLUMNS)
    actual = np.repeat(
        evaluation_rows[WEEKLY_TARGET_COLUMN].to_numpy(dtype=float), rule_count
    )
    predicted = evaluation_rows.loc[
        :, [column for _, column in BASELINE_RULE_COLUMNS]
    ].to_numpy(dtype=float).reshape(-1)
    error = predicted - actual
    mape_eligible = actual != 0
    absolute_percentage_error = np.full(len(actual), np.nan, dtype=float)
    absolute_percentage_error[mape_eligible] = (
        np.abs(error[mape_eligible]) / np.abs(actual[mape_eligible]) * 100
    )
    return pd.DataFrame(
        {
            "window": window.name,
            "evaluation_scope": window.evaluation_scope,
            "baseline_rule": np.tile(BASELINE_RULE_NAMES, len(evaluation_rows)),
            FORECAST_ORIGIN_COLUMN: np.repeat(
                evaluation_rows[FORECAST_ORIGIN_COLUMN].to_numpy(), rule_count
            ),
            TARGET_START_COLUMN: np.repeat(
                evaluation_rows[TARGET_START_COLUMN].to_numpy(), rule_count
            ),
            TARGET_END_COLUMN: np.repeat(
                evaluation_rows[TARGET_END_COLUMN].to_numpy(), rule_count
            ),
            "actual_7_day_total_raw_unit": actual,
            "predicted_7_day_total_raw_unit": predicted,
            "error_raw_unit": error,
            "absolute_error_raw_unit": np.abs(error),
            "squared_error_raw_unit_squared": np.square(error),
            "absolute_percentage_error_percent": absolute_percentage_error,
            "mape_eligible": mape_eligible,
        },
        columns=PREDICTION_COLUMNS,
    )


def _metric_row(
    predictions: pd.DataFrame,
    *,
    window: str | None,
    evaluation_scope: str,
    baseline_rule: str,
    windows_evaluated: int | None,
) -> dict[str, object]:
    metrics = calculate_weekly_metrics(
        predictions["actual_7_day_total_raw_unit"],
        predictions["predicted_7_day_total_raw_unit"],
    )
    common = {
        "evaluation_scope": evaluation_scope,
        "baseline_rule": baseline_rule,
        "evaluation_start_origin": predictions[FORECAST_ORIGIN_COLUMN].iloc[0],
        "evaluation_end_origin": predictions[FORECAST_ORIGIN_COLUMN].iloc[-1],
        "rows_evaluated": len(predictions),
        **metrics,
    }
    if window is not None:
        return {"window": window, **common}
    return {"windows_evaluated": windows_evaluated, **common}


def _build_fold_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for window in predictions["window"].drop_duplicates():
        window_predictions = predictions.loc[predictions["window"].eq(window)]
        scope = str(window_predictions["evaluation_scope"].iloc[0])
        for rule in BASELINE_RULE_NAMES:
            rule_predictions = window_predictions.loc[
                window_predictions["baseline_rule"].eq(rule)
            ]
            rows.append(
                _metric_row(
                    rule_predictions,
                    window=str(window),
                    evaluation_scope=scope,
                    baseline_rule=rule,
                    windows_evaluated=None,
                )
            )
    return pd.DataFrame(rows, columns=FOLD_METRIC_COLUMNS)


def _build_summary_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scope in ("seasonal_backtest", "reused_historical_audit"):
        scope_predictions = predictions.loc[
            predictions["evaluation_scope"].eq(scope)
        ]
        for rule in BASELINE_RULE_NAMES:
            rule_predictions = scope_predictions.loc[
                scope_predictions["baseline_rule"].eq(rule)
            ]
            rows.append(
                _metric_row(
                    rule_predictions,
                    window=None,
                    evaluation_scope=scope,
                    baseline_rule=rule,
                    windows_evaluated=int(rule_predictions["window"].nunique()),
                )
            )
    return pd.DataFrame(rows, columns=SUMMARY_METRIC_COLUMNS)


def _build_window_table(
    windows: tuple[WeeklyEvaluationWindow, ...], weekly_dataset: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for window in windows:
        rows.append(
            {
                "window": window.name,
                "evaluation_scope": window.evaluation_scope,
                "train_start_origin": weekly_dataset[FORECAST_ORIGIN_COLUMN].iloc[
                    window.train_start
                ],
                "train_end_origin": weekly_dataset[FORECAST_ORIGIN_COLUMN].iloc[
                    window.train_stop - 1
                ],
                "last_training_target_end": weekly_dataset[TARGET_END_COLUMN].iloc[
                    window.train_stop - 1
                ],
                "embargo_start_origin": weekly_dataset[
                    FORECAST_ORIGIN_COLUMN
                ].iloc[window.embargo_start],
                "embargo_end_origin": weekly_dataset[
                    FORECAST_ORIGIN_COLUMN
                ].iloc[window.embargo_stop - 1],
                "test_start_origin": weekly_dataset[FORECAST_ORIGIN_COLUMN].iloc[
                    window.test_start
                ],
                "test_end_origin": weekly_dataset[FORECAST_ORIGIN_COLUMN].iloc[
                    window.test_stop - 1
                ],
                "training_rows": window.train_stop - window.train_start,
                "embargo_rows": window.embargo_stop - window.embargo_start,
                "test_rows": window.test_stop - window.test_start,
            }
        )
    return pd.DataFrame(rows, columns=WINDOW_TABLE_COLUMNS)


def _build_manifest(
    weekly_dataset: pd.DataFrame,
    windows: tuple[WeeklyEvaluationWindow, ...],
    config: WeeklyEvaluationConfig,
) -> pd.DataFrame:
    audit = windows[-1]
    development_rows = audit.test_start
    return pd.DataFrame(
        [
            {
                "target": WEEKLY_TARGET_COLUMN,
                "prediction_horizon_days": config.horizon_days,
                "forecast_mode": FORECAST_MODE,
                "overlapping_targets": True,
                "development_rows": development_rows,
                "reused_audit_rows": len(weekly_dataset) - development_rows,
                "seasonal_backtests": config.seasonal_backtests,
                "minimum_training_origins": config.minimum_training_origins,
                "embargo_rows": config.horizon_days - 1,
                "eligible_start_origin": weekly_dataset[
                    FORECAST_ORIGIN_COLUMN
                ].iloc[0],
                "eligible_end_origin": weekly_dataset[
                    FORECAST_ORIGIN_COLUMN
                ].iloc[-1],
                "reused_audit_start_origin": weekly_dataset[
                    FORECAST_ORIGIN_COLUMN
                ].iloc[audit.test_start],
                "reused_audit_end_origin": weekly_dataset[
                    FORECAST_ORIGIN_COLUMN
                ].iloc[audit.test_stop - 1],
            }
        ],
        columns=MANIFEST_COLUMNS,
    )


def evaluate_weekly_baselines(
    weekly_dataset: pd.DataFrame,
    config: WeeklyEvaluationConfig = WeeklyEvaluationConfig(),
) -> WeeklyEvaluationArtifacts:
    """Evaluate the three fixed next-seven-day total rules chronologically."""

    _validate_config(config)
    validated = validate_weekly_evaluation_input(weekly_dataset)
    windows = build_weekly_evaluation_windows(validated, config)
    predictions = pd.concat(
        [_prediction_rows(validated, window) for window in windows],
        ignore_index=True,
    ).loc[:, PREDICTION_COLUMNS]
    return WeeklyEvaluationArtifacts(
        config=config,
        weekly_dataset=validated,
        windows=windows,
        evaluation_windows=_build_window_table(windows, validated),
        predictions=predictions,
        fold_metrics=_build_fold_metrics(predictions),
        summary_metrics=_build_summary_metrics(predictions),
        run_manifest=_build_manifest(validated, windows, config),
    )


def write_weekly_evaluation_outputs(
    artifacts: WeeklyEvaluationArtifacts, output_dir: Path
) -> dict[str, Path]:
    """Write the six stable weekly evaluation CSV artifacts."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "weekly_dataset": (WEEKLY_DATASET_FILENAME, artifacts.weekly_dataset),
        "evaluation_windows": (
            EVALUATION_WINDOWS_FILENAME,
            artifacts.evaluation_windows,
        ),
        "predictions": (PREDICTIONS_FILENAME, artifacts.predictions),
        "fold_metrics": (FOLD_METRICS_FILENAME, artifacts.fold_metrics),
        "summary_metrics": (SUMMARY_METRICS_FILENAME, artifacts.summary_metrics),
        "run_manifest": (RUN_MANIFEST_FILENAME, artifacts.run_manifest),
    }
    paths: dict[str, Path] = {}
    for key, (filename, frame) in outputs.items():
        path = output_dir / filename
        frame.to_csv(path, index=False, date_format="%Y-%m-%d")
        paths[key] = path
    return paths


def _markdown_table(
    headers: Iterable[str], rows: Iterable[Iterable[object]]
) -> str:
    header_values = [str(header) for header in headers]
    lines = [
        "| " + " | ".join(header_values) + " |",
        "| " + " | ".join("---" for _ in header_values) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |" for row in rows
    )
    return "\n".join(lines)


def _format_report_value(value: object) -> str:
    if pd.isna(value):
        return "NA"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6f}"
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    return str(value)


def build_weekly_experiment_markdown(
    artifacts: WeeklyEvaluationArtifacts,
    *,
    git_commit: str,
    source_working_tree_state: str,
    input_filename: str | Path,
    evaluation_date: date,
) -> str:
    """Render the tracked report from the same weekly evaluation artifacts."""

    if not git_commit.strip():
        raise ValueError("Git commit must not be blank.")
    if source_working_tree_state != "clean":
        raise ValueError(
            "The weekly experiment report requires a Git-verified clean tree."
        )

    manifest = artifacts.run_manifest.iloc[0]
    rule_rows = [
        (
            "previous_7_day_total",
            "Sum from origin - 6 through origin.",
        ),
        (
            "previous_14_to_8_day_total",
            "Sum from target start - 14 through target start - 8.",
        ),
        (
            "previous_4_week_mean_total",
            "Mean of target-start offsets -7:-1, -14:-8, -21:-15, and -28:-22.",
        ),
    ]
    window_rows = (
        artifacts.evaluation_windows.loc[
            :,
            [
                "window",
                "evaluation_scope",
                "train_start_origin",
                "train_end_origin",
                "last_training_target_end",
                "embargo_start_origin",
                "embargo_end_origin",
                "test_start_origin",
                "test_end_origin",
                "training_rows",
                "embargo_rows",
                "test_rows",
            ],
        ]
        .map(_format_report_value)
        .itertuples(index=False, name=None)
    )
    metric_rows = (
        artifacts.summary_metrics.map(_format_report_value).itertuples(
            index=False, name=None
        )
    )
    fold_metric_rows = (
        artifacts.fold_metrics.map(_format_report_value).itertuples(
            index=False, name=None
        )
    )
    filenames = (
        WEEKLY_DATASET_FILENAME,
        EVALUATION_WINDOWS_FILENAME,
        PREDICTIONS_FILENAME,
        FOLD_METRICS_FILENAME,
        SUMMARY_METRICS_FILENAME,
        RUN_MANIFEST_FILENAME,
    )
    return f"""# Weekly Baseline Evaluation

## Experiment metadata

- Experiment name: `{EXPERIMENT_NAME}`
- Evaluation date: `{evaluation_date.isoformat()}`
- Git commit: `{git_commit}`
- Source working tree: `{source_working_tree_state}`
- Input filename: `{Path(input_filename).name}`
- Target: `{WEEKLY_TARGET_COLUMN}`
- Unit description: {UNIT_DESCRIPTION}
- Forecast horizon: next 7 calendar days
- Forecast mode: `{FORECAST_MODE}`
- Eligible forecast-origin range: {pd.Timestamp(manifest['eligible_start_origin']).date()} through {pd.Timestamp(manifest['eligible_end_origin']).date()}
- Eligible origins: {len(artifacts.weekly_dataset)}

Git verified the source working tree as `{source_working_tree_state}` before any
official outputs were written, so the commit above identifies the implementation
used for these results.

## Target and fixed baseline rules

Forecast origin D is the latest completed daily record when the forecast is
issued. The target is total system consumption from D + 1 through D + 7.
Adjacent forecast origins therefore have overlapping seven-day targets. The
rules are fixed benchmarks and fit no machine-learning model.

{_markdown_table(("Baseline rule", "Definition"), rule_rows)}

## Chronological evaluation

The first
`floor(N * (1 - {artifacts.config.reused_audit_fraction:.6g}))` origins form
development and the remainder are the `reused_historical_audit`. The final
{artifacts.config.seasonal_backtests} complete forecast-origin months wholly
inside development are evaluated as expanding monthly backtests. Every window
removes six origins between training and evaluation. Consequently, the last
training target ends no later than the first evaluation origin.

With the default reused-audit fraction of 0.20, this is an ordered 80%
development and 20% reused-audit protocol. Dates are never shuffled.

{_markdown_table(WINDOW_TABLE_COLUMNS, window_rows)}

## Results

MAE is `mean(abs(prediction - actual))`, and RMSE is
`sqrt(mean((prediction - actual) ** 2))`; both use every row. MAPE is
`100 * mean(abs(prediction - actual) / abs(actual))` over nonzero actuals only
and is missing when none are eligible. WAPE is
`100 * sum(abs(prediction - actual)) / sum(abs(actual))`; evaluation is
rejected when every actual in its scope is zero.

### Per-window metrics

{_markdown_table(FOLD_METRIC_COLUMNS, fold_metric_rows)}

### Pooled seasonal and reused-audit metrics

{_markdown_table(SUMMARY_METRIC_COLUMNS, metric_rows)}

## Generated outputs

{chr(10).join(f'- `{filename}`' for filename in filenames)}

## Known limitations

- The physical meter unit is unconfirmed, so values remain labelled as raw meter units.
- Daily targets were reconstructed from cumulative meter readings.
- Source ingestion and release timestamps are unavailable.
- The evaluation is retrospective.
- Adjacent-origin seven-day targets overlap, so their errors are correlated.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 target data is available.
- Phase W1 contains no trained model and no weather comparison.
"""


def write_weekly_experiment_report(
    artifacts: WeeklyEvaluationArtifacts,
    report_path: Path,
    *,
    git_commit: str,
    source_working_tree_state: str,
    input_filename: str | Path,
    evaluation_date: date,
) -> Path:
    """Write the tracked weekly report generated from the evaluation artifacts."""

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        build_weekly_experiment_markdown(
            artifacts,
            git_commit=git_commit,
            source_working_tree_state=source_working_tree_state,
            input_filename=input_filename,
            evaluation_date=evaluation_date,
        ),
        encoding="utf-8",
    )
    return report_path


__all__ = [
    "BASELINE_RULE_COLUMNS",
    "BASELINE_RULE_NAMES",
    "DEFAULT_HORIZON_DAYS",
    "DEFAULT_MINIMUM_TRAINING_ORIGINS",
    "DEFAULT_REUSED_AUDIT_FRACTION",
    "DEFAULT_SEASONAL_BACKTESTS",
    "EVALUATION_WINDOWS_FILENAME",
    "EXPERIMENT_NAME",
    "FOLD_METRIC_COLUMNS",
    "FOLD_METRICS_FILENAME",
    "FORECAST_MODE",
    "FORECAST_ORIGIN_COLUMN",
    "MANIFEST_COLUMNS",
    "PREDICTION_COLUMNS",
    "PREDICTIONS_FILENAME",
    "RUN_MANIFEST_FILENAME",
    "SUMMARY_METRIC_COLUMNS",
    "SUMMARY_METRICS_FILENAME",
    "TARGET_END_COLUMN",
    "TARGET_START_COLUMN",
    "WEEKLY_DATASET_FILENAME",
    "WEEKLY_INPUT_COLUMNS",
    "WEEKLY_TARGET_COLUMN",
    "WINDOW_TABLE_COLUMNS",
    "WeeklyEvaluationArtifacts",
    "WeeklyEvaluationConfig",
    "WeeklyEvaluationWindow",
    "build_weekly_evaluation_windows",
    "build_weekly_experiment_markdown",
    "calculate_weekly_metrics",
    "evaluate_weekly_baselines",
    "validate_weekly_evaluation_input",
    "write_weekly_evaluation_outputs",
    "write_weekly_experiment_report",
]
