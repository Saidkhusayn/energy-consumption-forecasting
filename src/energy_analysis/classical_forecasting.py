"""Classical direct multi-horizon forecasting for the daily system series."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor
from numbers import Integral, Real
from pathlib import Path
from typing import Final, Iterable
import warnings

import numpy as np
import pandas as pd
import statsmodels
from pandas.api.types import is_datetime64_any_dtype
from sklearn.metrics import r2_score
from statsmodels.tsa.arima.model import ARIMA

from .forecasting import DATE_COLUMN, TARGET_COLUMN


HORIZONS: Final = (1, 3, 6, 7, 14, 30, 60)
MAX_HORIZON_DAYS: Final = max(HORIZONS)
MODEL_NAMES: Final = (
    "previous_day_persistence",
    "weekly_seasonal_persistence",
    "arima",
    "sarima_weekly",
)
DEVELOPMENT_SCOPE: Final = "development"
REUSED_AUDIT_SCOPE: Final = "reused_historical_audit"
FORECAST_MODE: Final = "direct_multi_horizon_daily"
UNIT_DESCRIPTION: Final = "raw meter units"
EXPERIMENT_NAME: Final = "classical_multi_horizon_evaluation"

ARIMA_ORDER: Final = (2, 1, 2)
ARIMA_SEASONAL_ORDER: Final = (0, 0, 0, 0)
SARIMA_WEEKLY_ORDER: Final = (1, 1, 1)
SARIMA_WEEKLY_SEASONAL_ORDER: Final = (1, 0, 1, 7)

DEFAULT_REUSED_AUDIT_FRACTION: Final = 0.20
DEFAULT_DEVELOPMENT_ORIGIN_COUNT: Final = 12
DEFAULT_MINIMUM_TRAINING_DAYS: Final = 365

ORIGINS_FILENAME: Final = "classical_evaluation_origins.csv"
PREDICTIONS_FILENAME: Final = "classical_predictions.csv"
ORIGIN_METRICS_FILENAME: Final = "classical_origin_metrics.csv"
HORIZON_METRICS_FILENAME: Final = "classical_horizon_metrics.csv"
REPRESENTATIVE_PATHS_FILENAME: Final = "classical_representative_paths.csv"
FIT_DIAGNOSTICS_FILENAME: Final = "classical_fit_diagnostics.csv"
RUN_MANIFEST_FILENAME: Final = "classical_run_manifest.csv"

REQUIRED_INPUT_COLUMNS: Final = (DATE_COLUMN, TARGET_COLUMN)
ORIGIN_COLUMNS: Final = (
    "evaluation_scope",
    "origin_number",
    "forecast_origin_date",
    "training_start_date",
    "training_end_date",
    "training_rows",
    "maximum_target_date",
    "horizons",
    "reused_audit_start_date",
)
PREDICTION_COLUMNS: Final = (
    "evaluation_scope",
    "forecast_origin_date",
    "model",
    "horizon_days",
    "target_date",
    "actual_consumption_raw_unit",
    "predicted_consumption_raw_unit",
    "error_raw_unit",
    "absolute_error_raw_unit",
    "squared_error_raw_unit_squared",
    "absolute_percentage_error_percent",
    "mape_eligible",
)
ORIGIN_METRIC_COLUMNS: Final = (
    "evaluation_scope",
    "forecast_origin_date",
    "model",
    "horizons_evaluated",
    "prediction_rows",
    "evaluation_start_target_date",
    "evaluation_end_target_date",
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
HORIZON_METRIC_COLUMNS: Final = (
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
REPRESENTATIVE_PATH_COLUMNS: Final = (
    "date",
    "evaluation_scope",
    "forecast_origin_date",
    "forecast_step",
    "actual_consumption_raw_unit",
    *MODEL_NAMES,
)
FIT_DIAGNOSTIC_COLUMNS: Final = (
    "evaluation_scope",
    "forecast_origin_date",
    "model",
    "training_rows",
    "forecast_steps",
    "warning_count",
    "warning_categories",
    "warning_messages",
    "converged",
    "negative_forecast_steps",
)
MANIFEST_COLUMNS: Final = (
    "target",
    "unit_description",
    "forecast_mode",
    "horizons",
    "maximum_horizon_days",
    "reused_audit_fraction",
    "development_rows",
    "reused_audit_rows",
    "development_origin_count",
    "reused_audit_origin_count",
    "minimum_training_days",
    "data_start_date",
    "data_end_date",
    "development_end_date",
    "reused_audit_start_date",
    "representative_development_origin",
    "representative_reused_audit_origin",
    "models",
    "arima_order",
    "sarima_weekly_order",
    "statsmodels_version",
)


@dataclass(frozen=True)
class ClassicalForecastingConfig:
    """Settings fixed before the classical research evaluation."""

    reused_audit_fraction: float = DEFAULT_REUSED_AUDIT_FRACTION
    development_origin_count: int = DEFAULT_DEVELOPMENT_ORIGIN_COUNT
    minimum_training_days: int = DEFAULT_MINIMUM_TRAINING_DAYS
    horizons: tuple[int, ...] = HORIZONS


@dataclass(frozen=True)
class ForecastPathResult:
    """One complete forecast path plus recorded fit diagnostics."""

    values: np.ndarray
    warning_categories: tuple[str, ...] = ()
    warning_messages: tuple[str, ...] = ()
    converged: bool | None = None


@dataclass(frozen=True)
class ClassicalForecastingArtifacts:
    """All deterministic tables from one classical evaluation run."""

    config: ClassicalForecastingConfig
    daily_series: pd.DataFrame
    origins: pd.DataFrame
    predictions: pd.DataFrame
    origin_metrics: pd.DataFrame
    horizon_metrics: pd.DataFrame
    representative_paths: pd.DataFrame
    fit_diagnostics: pd.DataFrame
    run_manifest: pd.DataFrame


def validate_classical_config(config: ClassicalForecastingConfig) -> None:
    """Validate the predeclared evaluation settings."""

    fraction = config.reused_audit_fraction
    if isinstance(fraction, bool) or not isinstance(fraction, Real):
        raise ValueError("Reused audit fraction must be a finite number.")
    if not np.isfinite(fraction) or not 0 < float(fraction) < 1:
        raise ValueError("Reused audit fraction must be between 0 and 1.")

    if isinstance(config.development_origin_count, bool) or not isinstance(
        config.development_origin_count, Integral
    ):
        raise ValueError("Development origin count must be a positive integer.")
    if config.development_origin_count < 1:
        raise ValueError("Development origin count must be a positive integer.")

    if isinstance(config.minimum_training_days, bool) or not isinstance(
        config.minimum_training_days, Integral
    ):
        raise ValueError("Minimum training days must be an integer of at least 7.")
    if config.minimum_training_days < 7:
        raise ValueError("Minimum training days must be an integer of at least 7.")

    try:
        configured_horizons = tuple(config.horizons)
    except TypeError as exc:
        raise ValueError(
            "Classical horizons must be exactly 1, 3, 6, 7, 14, 30, and 60 days."
        ) from exc
    if configured_horizons != HORIZONS:
        raise ValueError(
            "Classical horizons must be exactly 1, 3, 6, 7, 14, 30, and 60 days."
        )


def _parse_calendar_dates(values: pd.Series) -> pd.Series:
    if values.isna().any():
        raise ValueError("Daily system dates must not be missing.")

    for value in values:
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError):
            continue
        if timestamp.tzinfo is not None:
            raise ValueError(
                "Daily system dates must be timezone-naive calendar dates."
            )

    try:
        parsed = pd.to_datetime(values, errors="raise", format="mixed")
    except (TypeError, ValueError) as exc:
        if "timezone" in str(exc).lower():
            raise ValueError(
                "Daily system dates must be timezone-naive calendar dates."
            ) from exc
        raise ValueError("Daily system dates must be valid calendar dates.") from exc

    if parsed.isna().any():
        raise ValueError("Daily system dates must not be missing.")
    if not is_datetime64_any_dtype(parsed.dtype) or parsed.dt.tz is not None:
        raise ValueError(
            "Daily system dates must be timezone-naive calendar dates."
        )
    if not parsed.eq(parsed.dt.normalize()).all():
        raise ValueError("Daily system dates must not include time-of-day values.")
    if parsed.duplicated().any():
        raise ValueError("Daily system dates must not contain duplicates.")
    if not parsed.is_monotonic_increasing:
        raise ValueError(
            "Daily system dates must already be in strictly ascending order."
        )
    if not parsed.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError(
            "Daily system dates must form a complete consecutive daily timeline."
        )
    return parsed


def validate_daily_system_series(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and return only the explicit system-series input contract."""

    missing = [
        column for column in REQUIRED_INPUT_COLUMNS if column not in data.columns
    ]
    if missing:
        raise ValueError(
            "Daily system series is missing required columns: "
            + ", ".join(missing)
        )
    if data.empty:
        raise ValueError("Daily system series must not be empty.")

    validated = data.loc[:, REQUIRED_INPUT_COLUMNS].copy()
    validated[DATE_COLUMN] = _parse_calendar_dates(validated[DATE_COLUMN])

    if validated[TARGET_COLUMN].map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).any():
        raise ValueError(
            f"Column {TARGET_COLUMN!r} must contain numeric values, not booleans."
        )
    try:
        numeric = pd.to_numeric(validated[TARGET_COLUMN], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Column {TARGET_COLUMN!r} must contain numeric values."
        ) from exc
    if np.iscomplexobj(numeric.to_numpy()):
        raise ValueError(
            f"Column {TARGET_COLUMN!r} must contain real numeric values."
        )
    target = numeric.to_numpy(dtype="float64")
    if not np.isfinite(target).all():
        raise ValueError(
            f"Column {TARGET_COLUMN!r} must contain complete finite values."
        )
    if np.any(target < 0):
        raise ValueError(
            f"Column {TARGET_COLUMN!r} must contain nonnegative values."
        )
    validated[TARGET_COLUMN] = target
    return validated.reset_index(drop=True)


def build_classical_evaluation_origins(
    daily_series: pd.DataFrame,
    config: ClassicalForecastingConfig = ClassicalForecastingConfig(),
) -> pd.DataFrame:
    """Select final development and all eligible reused-audit month-end origins."""

    validate_classical_config(config)
    validated = validate_daily_system_series(daily_series)
    row_count = len(validated)
    development_rows = floor(row_count * (1 - config.reused_audit_fraction))
    reused_audit_rows = row_count - development_rows
    if development_rows <= 0:
        raise ValueError("The development period must not be empty.")
    if reused_audit_rows <= 0:
        raise ValueError("The reused historical audit must not be empty.")

    dates = validated[DATE_COLUMN]
    development_end_date = dates.iloc[development_rows - 1]
    reused_audit_start_date = dates.iloc[development_rows]
    positions = np.arange(row_count, dtype=int)
    month_end = dates.dt.is_month_end.to_numpy(dtype=bool)
    training_rows = positions + 1
    target_available = positions + MAX_HORIZON_DAYS < row_count

    development_positions = positions[
        month_end
        & (positions < development_rows)
        & (training_rows >= config.minimum_training_days)
        & (positions + MAX_HORIZON_DAYS < development_rows)
    ]
    if len(development_positions) < config.development_origin_count:
        raise ValueError(
            "Fewer than the requested development month-end origins have the "
            "minimum training history and complete 60-day targets before the "
            "reused historical audit."
        )
    development_positions = development_positions[
        -config.development_origin_count :
    ]

    reused_positions = positions[
        month_end & (positions >= development_rows) & target_available
    ]
    if len(reused_positions) == 0:
        raise ValueError(
            "No reused historical audit month-end origin has a complete "
            "60-day target path."
        )

    rows: list[dict[str, object]] = []
    horizons_label = ",".join(str(value) for value in HORIZONS)
    for scope, selected_positions in (
        (DEVELOPMENT_SCOPE, development_positions),
        (REUSED_AUDIT_SCOPE, reused_positions),
    ):
        for origin_number, position in enumerate(selected_positions, start=1):
            origin_date = dates.iloc[int(position)]
            maximum_target_date = dates.iloc[
                int(position) + MAX_HORIZON_DAYS
            ]
            rows.append(
                {
                    "evaluation_scope": scope,
                    "origin_number": origin_number,
                    "forecast_origin_date": origin_date,
                    "training_start_date": dates.iloc[0],
                    "training_end_date": origin_date,
                    "training_rows": int(position) + 1,
                    "maximum_target_date": maximum_target_date,
                    "horizons": horizons_label,
                    "reused_audit_start_date": reused_audit_start_date,
                }
            )

    origins = pd.DataFrame(rows, columns=ORIGIN_COLUMNS)
    for scope in (DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE):
        scoped = origins.loc[origins["evaluation_scope"].eq(scope)]
        dates_in_scope = scoped["forecast_origin_date"]
        if dates_in_scope.duplicated().any() or not dates_in_scope.is_monotonic_increasing:
            raise ValueError(
                f"Forecast origins in {scope!r} must be unique and increasing."
            )

    development = origins.loc[
        origins["evaluation_scope"].eq(DEVELOPMENT_SCOPE)
    ]
    if not development["maximum_target_date"].le(development_end_date).all():
        raise ValueError(
            "A development 60-day target crosses into the reused historical audit."
        )
    reused = origins.loc[origins["evaluation_scope"].eq(REUSED_AUDIT_SCOPE)]
    if not reused["forecast_origin_date"].ge(reused_audit_start_date).all():
        raise ValueError(
            "A reused historical audit origin precedes the audit boundary."
        )
    if not origins["maximum_target_date"].le(dates.iloc[-1]).all():
        raise ValueError("A forecast origin is missing a supported target date.")
    return origins


def _previous_day_path(training_values: np.ndarray, steps: int) -> np.ndarray:
    if len(training_values) < 1:
        raise ValueError("Previous-day persistence requires completed history.")
    return np.repeat(float(training_values[-1]), steps)


def _weekly_seasonal_path(
    training_values: np.ndarray, steps: int
) -> np.ndarray:
    if len(training_values) < 7:
        raise ValueError(
            "Weekly seasonal persistence requires seven completed history days."
        )
    last_week = np.asarray(training_values[-7:], dtype="float64")
    repeats = int(np.ceil(steps / len(last_week)))
    return np.tile(last_week, repeats)[:steps]


def _normalized_warning_message(message: object) -> str:
    return " ".join(str(message).split())


def _statsmodels_forecast(
    model_name: str,
    training_values: np.ndarray,
    steps: int,
) -> ForecastPathResult:
    if model_name == "arima":
        order = ARIMA_ORDER
        seasonal_order = ARIMA_SEASONAL_ORDER
    elif model_name == "sarima_weekly":
        order = SARIMA_WEEKLY_ORDER
        seasonal_order = SARIMA_WEEKLY_SEASONAL_ORDER
    else:
        raise ValueError(f"Unsupported Statsmodels model: {model_name}")

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        fitted = ARIMA(
            np.asarray(training_values, dtype="float64"),
            order=order,
            seasonal_order=seasonal_order,
            trend=None,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit()
        forecast = np.asarray(fitted.forecast(steps=steps), dtype="float64")

    mle_retvals = getattr(fitted, "mle_retvals", None)
    converged: bool | None = None
    if isinstance(mle_retvals, dict) and "converged" in mle_retvals:
        converged = bool(mle_retvals["converged"])
    return ForecastPathResult(
        values=forecast,
        warning_categories=tuple(
            warning.category.__name__ for warning in recorded
        ),
        warning_messages=tuple(
            _normalized_warning_message(warning.message) for warning in recorded
        ),
        converged=converged,
    )


def forecast_model_path(
    model_name: str,
    training_values: Iterable[float],
    *,
    steps: int = MAX_HORIZON_DAYS,
) -> ForecastPathResult:
    """Generate one complete path using only observations through the origin."""

    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
        raise ValueError("Forecast steps must be a positive integer.")
    training = np.asarray(list(training_values), dtype="float64")
    if training.ndim != 1 or len(training) == 0:
        raise ValueError("Forecasting requires a nonempty one-dimensional history.")
    if not np.isfinite(training).all():
        raise ValueError("Forecasting history must contain only finite values.")

    if model_name == "previous_day_persistence":
        return ForecastPathResult(_previous_day_path(training, int(steps)))
    if model_name == "weekly_seasonal_persistence":
        return ForecastPathResult(_weekly_seasonal_path(training, int(steps)))
    if model_name in {"arima", "sarima_weekly"}:
        return _statsmodels_forecast(model_name, training, int(steps))
    raise ValueError(f"Unsupported classical forecast model: {model_name}")


def _validated_forecast_values(
    result: ForecastPathResult,
    *,
    model_name: str,
    origin: pd.Timestamp,
    expected_steps: int,
) -> np.ndarray:
    origin_label = pd.Timestamp(origin).date().isoformat()
    try:
        values = np.asarray(result.values, dtype="float64")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Model {model_name!r} at origin {origin_label} returned "
            "nonnumeric forecast values."
        ) from exc
    if values.ndim != 1:
        raise ValueError(
            f"Model {model_name!r} at origin {origin_label} returned "
            f"forecast shape {values.shape}; expected a one-dimensional "
            f"path of length {expected_steps}."
        )
    if len(values) != expected_steps:
        raise ValueError(
            f"Model {model_name!r} at origin {origin_label} returned "
            f"{len(values)} forecast values; expected {expected_steps}."
        )
    if not np.isfinite(values).all():
        raise ValueError(
            f"Model {model_name!r} at origin {origin_label} returned "
            "missing or nonfinite forecast values."
        )
    return values


def calculate_classical_metrics(
    actual: Iterable[float], predicted: Iterable[float]
) -> dict[str, float | int]:
    """Calculate the complete classical metric contract."""

    actual_values = np.asarray(list(actual), dtype="float64")
    predicted_values = np.asarray(list(predicted), dtype="float64")
    if len(actual_values) == 0:
        raise ValueError("Classical metrics require at least one prediction row.")
    if actual_values.shape != predicted_values.shape:
        raise ValueError("Actual and predicted values must have the same shape.")
    if not np.isfinite(actual_values).all() or not np.isfinite(
        predicted_values
    ).all():
        raise ValueError("Classical metric inputs must be complete and finite.")

    error = predicted_values - actual_values
    absolute_error = np.abs(error)
    mape_eligible = actual_values != 0
    mape_rows_used = int(mape_eligible.sum())
    excluded_rows = int((~mape_eligible).sum())
    if mape_rows_used == 0:
        raise ValueError(
            "MAPE and WAPE are undefined when every actual value is zero."
        )
    mape_percent = float(
        np.mean(
            absolute_error[mape_eligible]
            / np.abs(actual_values[mape_eligible])
        )
        * 100
    )
    wape_denominator = float(np.abs(actual_values).sum())
    if wape_denominator == 0:
        raise ValueError("WAPE is undefined when every actual value is zero.")
    r2 = (
        float(r2_score(actual_values, predicted_values))
        if len(actual_values) >= 2
        else float("nan")
    )
    return {
        "mae_raw_unit": float(np.mean(absolute_error)),
        "rmse_raw_unit": float(np.sqrt(np.mean(np.square(error)))),
        "mape_percent": mape_percent,
        "wape_percent": float(
            absolute_error.sum() / wape_denominator * 100
        ),
        "mean_error_raw_unit": float(np.mean(error)),
        "r2": r2,
        "mape_rows_used": mape_rows_used,
        "mape_zero_actual_rows_excluded": excluded_rows,
    }


def _prediction_rows_for_path(
    *,
    evaluation_scope: str,
    origin: pd.Timestamp,
    model_name: str,
    dates: pd.Series,
    actual_path: np.ndarray,
    predicted_path: np.ndarray,
    origin_position: int,
) -> pd.DataFrame:
    actual = np.asarray(
        [actual_path[horizon - 1] for horizon in HORIZONS],
        dtype="float64",
    )
    predicted = np.asarray(
        [predicted_path[horizon - 1] for horizon in HORIZONS],
        dtype="float64",
    )
    error = predicted - actual
    mape_eligible = actual != 0
    absolute_percentage_error = np.full(len(HORIZONS), np.nan, dtype="float64")
    absolute_percentage_error[mape_eligible] = (
        np.abs(error[mape_eligible]) / np.abs(actual[mape_eligible]) * 100
    )
    return pd.DataFrame(
        {
            "evaluation_scope": evaluation_scope,
            "forecast_origin_date": origin,
            "model": model_name,
            "horizon_days": HORIZONS,
            "target_date": [
                dates.iloc[origin_position + horizon] for horizon in HORIZONS
            ],
            "actual_consumption_raw_unit": actual,
            "predicted_consumption_raw_unit": predicted,
            "error_raw_unit": error,
            "absolute_error_raw_unit": np.abs(error),
            "squared_error_raw_unit_squared": np.square(error),
            "absolute_percentage_error_percent": absolute_percentage_error,
            "mape_eligible": mape_eligible,
        },
        columns=PREDICTION_COLUMNS,
    )


def _diagnostic_row(
    *,
    evaluation_scope: str,
    origin: pd.Timestamp,
    model_name: str,
    training_rows: int,
    result: ForecastPathResult,
    forecast_values: np.ndarray,
) -> dict[str, object]:
    return {
        "evaluation_scope": evaluation_scope,
        "forecast_origin_date": origin,
        "model": model_name,
        "training_rows": training_rows,
        "forecast_steps": len(forecast_values),
        "warning_count": len(result.warning_messages),
        "warning_categories": " | ".join(result.warning_categories),
        "warning_messages": " | ".join(result.warning_messages),
        "converged": (
            pd.NA if result.converged is None else bool(result.converged)
        ),
        "negative_forecast_steps": int((forecast_values < 0).sum()),
    }


def _fit_diagnostic_counts(
    diagnostics: pd.DataFrame,
    *,
    evaluation_scope: str,
    model_name: str,
    origin: pd.Timestamp | None = None,
) -> tuple[int, int]:
    selected = diagnostics.loc[
        diagnostics["evaluation_scope"].eq(evaluation_scope)
        & diagnostics["model"].eq(model_name)
    ]
    if origin is not None:
        selected = selected.loc[
            selected["forecast_origin_date"].eq(origin)
        ]
    warning_count = int(selected["warning_count"].sum())
    nonconverged = int(selected["converged"].eq(False).sum())
    return warning_count, nonconverged


def _build_origin_metrics(
    predictions: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scope in (DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE):
        scope_origins = predictions.loc[
            predictions["evaluation_scope"].eq(scope),
            "forecast_origin_date",
        ].drop_duplicates()
        for origin in scope_origins:
            for model_name in MODEL_NAMES:
                group = predictions.loc[
                    predictions["evaluation_scope"].eq(scope)
                    & predictions["forecast_origin_date"].eq(origin)
                    & predictions["model"].eq(model_name)
                ]
                metrics = calculate_classical_metrics(
                    group["actual_consumption_raw_unit"],
                    group["predicted_consumption_raw_unit"],
                )
                warning_count, nonconverged = _fit_diagnostic_counts(
                    diagnostics,
                    evaluation_scope=scope,
                    model_name=model_name,
                    origin=pd.Timestamp(origin),
                )
                rows.append(
                    {
                        "evaluation_scope": scope,
                        "forecast_origin_date": origin,
                        "model": model_name,
                        "horizons_evaluated": len(HORIZONS),
                        "prediction_rows": len(group),
                        "evaluation_start_target_date": group[
                            "target_date"
                        ].iloc[0],
                        "evaluation_end_target_date": group[
                            "target_date"
                        ].iloc[-1],
                        **metrics,
                        "negative_prediction_rows": int(
                            group["predicted_consumption_raw_unit"].lt(0).sum()
                        ),
                        "fit_warning_count": warning_count,
                        "nonconverged_fit_count": nonconverged,
                    }
                )
    return pd.DataFrame(rows, columns=ORIGIN_METRIC_COLUMNS)


def _build_horizon_metrics(
    predictions: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scope in (DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE):
        for model_name in MODEL_NAMES:
            warning_count, nonconverged = _fit_diagnostic_counts(
                diagnostics,
                evaluation_scope=scope,
                model_name=model_name,
            )
            for horizon in HORIZONS:
                group = predictions.loc[
                    predictions["evaluation_scope"].eq(scope)
                    & predictions["model"].eq(model_name)
                    & predictions["horizon_days"].eq(horizon)
                ]
                metrics = calculate_classical_metrics(
                    group["actual_consumption_raw_unit"],
                    group["predicted_consumption_raw_unit"],
                )
                rows.append(
                    {
                        "evaluation_scope": scope,
                        "model": model_name,
                        "horizon_days": horizon,
                        "origins_evaluated": group[
                            "forecast_origin_date"
                        ].nunique(),
                        "prediction_rows": len(group),
                        "evaluation_start_origin": group[
                            "forecast_origin_date"
                        ].iloc[0],
                        "evaluation_end_origin": group[
                            "forecast_origin_date"
                        ].iloc[-1],
                        **metrics,
                        "negative_prediction_rows": int(
                            group["predicted_consumption_raw_unit"].lt(0).sum()
                        ),
                        "fit_warning_count": warning_count,
                        "nonconverged_fit_count": nonconverged,
                    }
                )
    return pd.DataFrame(rows, columns=HORIZON_METRIC_COLUMNS)


def _representative_path_rows(
    *,
    evaluation_scope: str,
    origin: pd.Timestamp,
    origin_position: int,
    dates: pd.Series,
    actual_path: np.ndarray,
    model_paths: dict[str, np.ndarray],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": dates.iloc[
                origin_position + 1 : origin_position + MAX_HORIZON_DAYS + 1
            ].to_numpy(),
            "evaluation_scope": evaluation_scope,
            "forecast_origin_date": origin,
            "forecast_step": np.arange(1, MAX_HORIZON_DAYS + 1),
            "actual_consumption_raw_unit": actual_path,
            **{model: model_paths[model] for model in MODEL_NAMES},
        },
        columns=REPRESENTATIVE_PATH_COLUMNS,
    )


def _build_run_manifest(
    *,
    daily_series: pd.DataFrame,
    origins: pd.DataFrame,
    config: ClassicalForecastingConfig,
) -> pd.DataFrame:
    row_count = len(daily_series)
    development_rows = floor(row_count * (1 - config.reused_audit_fraction))
    development = origins.loc[
        origins["evaluation_scope"].eq(DEVELOPMENT_SCOPE)
    ]
    reused = origins.loc[
        origins["evaluation_scope"].eq(REUSED_AUDIT_SCOPE)
    ]
    return pd.DataFrame(
        [
            {
                "target": TARGET_COLUMN,
                "unit_description": UNIT_DESCRIPTION,
                "forecast_mode": FORECAST_MODE,
                "horizons": ",".join(str(value) for value in HORIZONS),
                "maximum_horizon_days": MAX_HORIZON_DAYS,
                "reused_audit_fraction": config.reused_audit_fraction,
                "development_rows": development_rows,
                "reused_audit_rows": row_count - development_rows,
                "development_origin_count": len(development),
                "reused_audit_origin_count": len(reused),
                "minimum_training_days": config.minimum_training_days,
                "data_start_date": daily_series[DATE_COLUMN].iloc[0],
                "data_end_date": daily_series[DATE_COLUMN].iloc[-1],
                "development_end_date": daily_series[DATE_COLUMN].iloc[
                    development_rows - 1
                ],
                "reused_audit_start_date": daily_series[DATE_COLUMN].iloc[
                    development_rows
                ],
                "representative_development_origin": development[
                    "forecast_origin_date"
                ].iloc[-1],
                "representative_reused_audit_origin": reused[
                    "forecast_origin_date"
                ].iloc[-1],
                "models": ",".join(MODEL_NAMES),
                "arima_order": str(ARIMA_ORDER),
                "sarima_weekly_order": (
                    f"{SARIMA_WEEKLY_ORDER} x "
                    f"{SARIMA_WEEKLY_SEASONAL_ORDER}"
                ),
                "statsmodels_version": statsmodels.__version__,
            }
        ],
        columns=MANIFEST_COLUMNS,
    )


def evaluate_classical_forecasts(
    daily_series: pd.DataFrame,
    config: ClassicalForecastingConfig = ClassicalForecastingConfig(),
) -> ClassicalForecastingArtifacts:
    """Evaluate four fixed 60-step paths at shared chronological origins."""

    validate_classical_config(config)
    validated = validate_daily_system_series(daily_series)
    origins = build_classical_evaluation_origins(validated, config)
    dates = validated[DATE_COLUMN]
    target = validated[TARGET_COLUMN].to_numpy(dtype="float64")
    position_by_date = {
        pd.Timestamp(value): index for index, value in enumerate(dates)
    }
    representative_origins = {
        scope: pd.Timestamp(
            origins.loc[
                origins["evaluation_scope"].eq(scope),
                "forecast_origin_date",
            ].iloc[-1]
        )
        for scope in (DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE)
    }

    prediction_frames: list[pd.DataFrame] = []
    diagnostic_rows: list[dict[str, object]] = []
    representative_frames: list[pd.DataFrame] = []

    for origin_row in origins.itertuples(index=False):
        scope = str(origin_row.evaluation_scope)
        origin = pd.Timestamp(origin_row.forecast_origin_date)
        origin_position = position_by_date[origin]
        training = target[: origin_position + 1].copy()

        model_paths: dict[str, np.ndarray] = {}
        for model_name in MODEL_NAMES:
            try:
                result = forecast_model_path(
                    model_name,
                    training,
                    steps=MAX_HORIZON_DAYS,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to fit or forecast model {model_name!r} at origin "
                    f"{origin.date().isoformat()}."
                ) from exc
            forecast_values = _validated_forecast_values(
                result,
                model_name=model_name,
                origin=origin,
                expected_steps=MAX_HORIZON_DAYS,
            )
            model_paths[model_name] = forecast_values
            diagnostic_rows.append(
                _diagnostic_row(
                    evaluation_scope=scope,
                    origin=origin,
                    model_name=model_name,
                    training_rows=len(training),
                    result=result,
                    forecast_values=forecast_values,
                )
            )

        # Target values after the origin are read only after every forecast path
        # has been generated from the completed training slice.
        actual_path = target[
            origin_position + 1 : origin_position + MAX_HORIZON_DAYS + 1
        ].copy()
        if len(actual_path) != MAX_HORIZON_DAYS:
            raise ValueError(
                f"Origin {origin.date().isoformat()} is missing its 60-day "
                "actual path."
            )
        for model_name in MODEL_NAMES:
            prediction_frames.append(
                _prediction_rows_for_path(
                    evaluation_scope=scope,
                    origin=origin,
                    model_name=model_name,
                    dates=dates,
                    actual_path=actual_path,
                    predicted_path=model_paths[model_name],
                    origin_position=origin_position,
                )
            )

        if origin == representative_origins[scope]:
            representative_frames.append(
                _representative_path_rows(
                    evaluation_scope=scope,
                    origin=origin,
                    origin_position=origin_position,
                    dates=dates,
                    actual_path=actual_path,
                    model_paths=model_paths,
                )
            )

    predictions = pd.concat(prediction_frames, ignore_index=True).loc[
        :, PREDICTION_COLUMNS
    ]
    diagnostics = pd.DataFrame(
        diagnostic_rows, columns=FIT_DIAGNOSTIC_COLUMNS
    )
    representative_paths = pd.concat(
        representative_frames, ignore_index=True
    ).loc[:, REPRESENTATIVE_PATH_COLUMNS]
    return ClassicalForecastingArtifacts(
        config=config,
        daily_series=validated,
        origins=origins,
        predictions=predictions,
        origin_metrics=_build_origin_metrics(predictions, diagnostics),
        horizon_metrics=_build_horizon_metrics(predictions, diagnostics),
        representative_paths=representative_paths,
        fit_diagnostics=diagnostics,
        run_manifest=_build_run_manifest(
            daily_series=validated,
            origins=origins,
            config=config,
        ),
    )


def write_classical_forecasting_outputs(
    artifacts: ClassicalForecastingArtifacts,
    output_dir: Path,
) -> dict[str, Path]:
    """Write the seven stable classical evaluation CSV artifacts."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "origins": (ORIGINS_FILENAME, artifacts.origins),
        "predictions": (PREDICTIONS_FILENAME, artifacts.predictions),
        "origin_metrics": (
            ORIGIN_METRICS_FILENAME,
            artifacts.origin_metrics,
        ),
        "horizon_metrics": (
            HORIZON_METRICS_FILENAME,
            artifacts.horizon_metrics,
        ),
        "representative_paths": (
            REPRESENTATIVE_PATHS_FILENAME,
            artifacts.representative_paths,
        ),
        "fit_diagnostics": (
            FIT_DIAGNOSTICS_FILENAME,
            artifacts.fit_diagnostics,
        ),
        "run_manifest": (RUN_MANIFEST_FILENAME, artifacts.run_manifest),
    }
    paths: dict[str, Path] = {}
    for key, (filename, frame) in outputs.items():
        output_path = output_dir / filename
        frame.to_csv(output_path, index=False, date_format="%Y-%m-%d")
        paths[key] = output_path
    return paths


__all__ = [
    "ARIMA_ORDER",
    "ARIMA_SEASONAL_ORDER",
    "ClassicalForecastingArtifacts",
    "ClassicalForecastingConfig",
    "DEFAULT_DEVELOPMENT_ORIGIN_COUNT",
    "DEFAULT_MINIMUM_TRAINING_DAYS",
    "DEFAULT_REUSED_AUDIT_FRACTION",
    "DEVELOPMENT_SCOPE",
    "EXPERIMENT_NAME",
    "FIT_DIAGNOSTIC_COLUMNS",
    "FIT_DIAGNOSTICS_FILENAME",
    "FORECAST_MODE",
    "ForecastPathResult",
    "HORIZON_METRIC_COLUMNS",
    "HORIZON_METRICS_FILENAME",
    "HORIZONS",
    "MANIFEST_COLUMNS",
    "MAX_HORIZON_DAYS",
    "MODEL_NAMES",
    "ORIGIN_COLUMNS",
    "ORIGIN_METRIC_COLUMNS",
    "ORIGIN_METRICS_FILENAME",
    "ORIGINS_FILENAME",
    "PREDICTION_COLUMNS",
    "PREDICTIONS_FILENAME",
    "REPRESENTATIVE_PATH_COLUMNS",
    "REPRESENTATIVE_PATHS_FILENAME",
    "REUSED_AUDIT_SCOPE",
    "RUN_MANIFEST_FILENAME",
    "SARIMA_WEEKLY_ORDER",
    "SARIMA_WEEKLY_SEASONAL_ORDER",
    "UNIT_DESCRIPTION",
    "build_classical_evaluation_origins",
    "calculate_classical_metrics",
    "evaluate_classical_forecasts",
    "forecast_model_path",
    "validate_classical_config",
    "validate_daily_system_series",
    "write_classical_forecasting_outputs",
]
