"""Build leakage-safe weekly targets and naive predictions from daily data."""

from __future__ import annotations

from numbers import Real
from typing import Final

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype


DATE_COLUMN: Final = "date"
DAILY_TARGET_COLUMN: Final = "total_consumption_raw_unit"
BASELINE_AVAILABILITY_COLUMN: Final = "has_complete_baseline_features"

FORECAST_ORIGIN_COLUMN: Final = "forecast_origin_date"
TARGET_START_COLUMN: Final = "target_start_date"
TARGET_END_COLUMN: Final = "target_end_date"
WEEKLY_TARGET_COLUMN: Final = "target_7_day_total_raw_unit"

WEEKLY_BASELINE_RULE_COLUMNS: Final = (
    ("previous_7_day_total", "previous_7_day_total_raw_unit"),
    ("previous_14_to_8_day_total", "previous_14_to_8_day_total_raw_unit"),
    ("previous_4_week_mean_total", "previous_4_week_mean_total_raw_unit"),
)

REQUIRED_INPUT_COLUMNS: Final = (
    DATE_COLUMN,
    DAILY_TARGET_COLUMN,
    BASELINE_AVAILABILITY_COLUMN,
)
WEEKLY_DATASET_COLUMNS: Final = (
    FORECAST_ORIGIN_COLUMN,
    TARGET_START_COLUMN,
    TARGET_END_COLUMN,
    WEEKLY_TARGET_COLUMN,
    *(column for _, column in WEEKLY_BASELINE_RULE_COLUMNS),
)

WEEKLY_HORIZON_DAYS: Final = 7
WEEKLY_HISTORY_BLOCK_COUNT: Final = 4


def _coerce_availability_flag(series: pd.Series) -> pd.Series:
    """Coerce explicit boolean representations without making strings truthy."""

    if series.isna().any():
        raise ValueError(
            f"Column '{BASELINE_AVAILABILITY_COLUMN}' contains missing values"
        )

    coerced: list[bool] = []
    for value in series:
        if isinstance(value, (bool, np.bool_)):
            coerced.append(bool(value))
            continue
        if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
            if np.isfinite(value) and value in (0, 1):
                coerced.append(bool(value))
                continue
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1"}:
                coerced.append(True)
                continue
            if normalized in {"false", "0"}:
                coerced.append(False)
                continue
        raise ValueError(
            f"Column '{BASELINE_AVAILABILITY_COLUMN}' contains invalid boolean "
            f"value: {value!r}"
        )
    return pd.Series(coerced, index=series.index, dtype=bool)


def validate_weekly_forecasting_input(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the full daily spine without sorting or repairing input rows."""

    missing_columns = [
        column for column in REQUIRED_INPUT_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Weekly forecasting input is missing required columns: "
            + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("Weekly forecasting input must contain at least one row")

    validated = data.loc[:, REQUIRED_INPUT_COLUMNS].copy()
    if validated[DATE_COLUMN].isna().any():
        raise ValueError("Weekly forecasting dates must not be missing")

    for value in validated[DATE_COLUMN]:
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError):
            continue
        if timestamp.tzinfo is not None:
            raise ValueError(
                "Weekly forecasting dates must be timezone-naive calendar dates"
            )

    try:
        parsed_dates = pd.to_datetime(
            validated[DATE_COLUMN],
            errors="raise",
            format="mixed",
        )
    except (TypeError, ValueError) as exc:
        if "timezone" in str(exc).lower():
            raise ValueError(
                "Weekly forecasting dates must be timezone-naive calendar dates"
            ) from exc
        raise ValueError(
            "Weekly forecasting dates must be valid calendar dates"
        ) from exc

    if parsed_dates.isna().any():
        raise ValueError("Weekly forecasting dates must not be missing")
    if (
        not is_datetime64_any_dtype(parsed_dates.dtype)
        or parsed_dates.dt.tz is not None
    ):
        raise ValueError(
            "Weekly forecasting dates must be timezone-naive calendar dates"
        )
    if not parsed_dates.eq(parsed_dates.dt.normalize()).all():
        raise ValueError(
            "Weekly forecasting dates must not include time-of-day values"
        )
    if parsed_dates.duplicated().any():
        raise ValueError("Weekly forecasting dates must not contain duplicates")
    if not parsed_dates.is_monotonic_increasing:
        raise ValueError(
            "Weekly forecasting dates must already be in strictly ascending order"
        )
    if not parsed_dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError(
            "Weekly forecasting dates must be consecutive calendar days"
        )
    validated[DATE_COLUMN] = parsed_dates

    if validated[DAILY_TARGET_COLUMN].map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).any():
        raise ValueError(
            f"Column '{DAILY_TARGET_COLUMN}' must contain numeric values"
        )
    try:
        numeric_target = pd.to_numeric(
            validated[DAILY_TARGET_COLUMN],
            errors="raise",
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Column '{DAILY_TARGET_COLUMN}' must contain numeric values"
        ) from exc
    target_values = numeric_target.to_numpy(dtype="float64")
    if not np.isfinite(target_values).all():
        raise ValueError(
            f"Column '{DAILY_TARGET_COLUMN}' must contain only finite values"
        )
    validated[DAILY_TARGET_COLUMN] = target_values
    validated[BASELINE_AVAILABILITY_COLUMN] = _coerce_availability_flag(
        validated[BASELINE_AVAILABILITY_COLUMN]
    )
    return validated.reset_index(drop=True)


def _require_consecutive_eligible_origins(dataset: pd.DataFrame) -> None:
    origins = dataset[FORECAST_ORIGIN_COLUMN]
    if origins.duplicated().any():
        raise ValueError("Eligible weekly forecast origins must be unique")
    if not origins.is_monotonic_increasing:
        raise ValueError(
            "Eligible weekly forecast origins must be strictly ascending"
        )
    if not origins.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError(
            "Eligible weekly forecast origins must be consecutive calendar days"
        )


def build_weekly_forecasting_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Construct eligible next-seven-day totals and three past-only baselines.

    A row whose target starts on date S has forecast origin S - 1, target dates
    S through S + 6, and predictions using only observations through S - 1.
    All shifts and rolling windows are calculated on the validated complete
    daily spine before the availability flag is applied.
    """

    validated = validate_weekly_forecasting_input(data)
    dates = validated[DATE_COLUMN]
    target = validated[DAILY_TARGET_COLUMN]

    previous_7_day_total = target.shift(1).rolling(
        WEEKLY_HORIZON_DAYS,
        min_periods=WEEKLY_HORIZON_DAYS,
    ).sum()
    historical_week_totals = pd.concat(
        [
            previous_7_day_total.shift(
                block_number * WEEKLY_HORIZON_DAYS
            )
            for block_number in range(WEEKLY_HISTORY_BLOCK_COUNT)
        ],
        axis=1,
    )

    dataset = pd.DataFrame(
        {
            FORECAST_ORIGIN_COLUMN: dates - pd.Timedelta(days=1),
            TARGET_START_COLUMN: dates,
            TARGET_END_COLUMN: dates
            + pd.Timedelta(days=WEEKLY_HORIZON_DAYS - 1),
            WEEKLY_TARGET_COLUMN: target.rolling(
                WEEKLY_HORIZON_DAYS,
                min_periods=WEEKLY_HORIZON_DAYS,
            )
            .sum()
            .shift(-(WEEKLY_HORIZON_DAYS - 1)),
            WEEKLY_BASELINE_RULE_COLUMNS[0][1]: previous_7_day_total,
            WEEKLY_BASELINE_RULE_COLUMNS[1][1]: previous_7_day_total.shift(
                WEEKLY_HORIZON_DAYS
            ),
            WEEKLY_BASELINE_RULE_COLUMNS[2][1]: historical_week_totals.mean(
                axis=1,
                skipna=False,
            ),
        },
        columns=WEEKLY_DATASET_COLUMNS,
    )

    numeric_columns = [
        WEEKLY_TARGET_COLUMN,
        *(column for _, column in WEEKLY_BASELINE_RULE_COLUMNS),
    ]
    numeric_values = dataset.loc[:, numeric_columns].to_numpy(dtype="float64")
    complete_and_finite = (
        dataset.loc[:, numeric_columns].notna().all(axis=1)
        & np.isfinite(numeric_values).all(axis=1)
    )
    eligible = (
        validated[BASELINE_AVAILABILITY_COLUMN].astype(bool)
        & complete_and_finite
    )
    result = dataset.loc[eligible, list(WEEKLY_DATASET_COLUMNS)].reset_index(
        drop=True
    )
    if result.empty:
        raise ValueError(
            "No eligible weekly forecast origins have complete finite targets "
            "and predictions"
        )

    _require_consecutive_eligible_origins(result)
    return result
