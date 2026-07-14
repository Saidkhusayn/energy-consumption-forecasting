"""Build past-only forecasting features from the daily system series.

This module accepts the canonical daily table produced by ``consumption.py``.
The supported pipeline does not pass the EDA-enriched table: current-inclusive
rolling averages, centered anomaly fields, and full-period consumer segments
are descriptive fields rather than same-day forecasting predictors.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


DATE_COLUMN = "date"
TARGET_COLUMN = "total_consumption_raw_unit"
REPORTING_COLUMN = "raw_reporting_consumers"

QUALITY_COUNT_COLUMNS = (
    "negative_delta_count",
    "duplicate_key_rows",
    "long_gap_gt_7_count",
)
LOW_REPORTING_FLAG_COLUMN = "low_reporting_coverage_flag"

CALENDAR_COLUMNS = (
    "year",
    "quarter",
    "month",
    "day_of_month",
    "day_of_week",
    "day_of_year",
    "week_of_year",
    "is_weekend",
)
TARGET_LAG_COLUMNS = (
    "consumption_lag_1",
    "consumption_lag_7",
    "consumption_lag_14",
    "consumption_lag_30",
    "consumption_lag_365",
)
TARGET_ROLLING_COLUMNS = (
    "consumption_rolling_mean_7",
    "consumption_rolling_mean_30",
    "consumption_rolling_std_7",
    "consumption_rolling_std_30",
)
REPORTING_FEATURE_COLUMNS = (
    "reporting_consumers_lag_1",
    "reporting_consumers_lag_7",
    "reporting_consumers_rolling_mean_7",
    "reporting_consumers_rolling_mean_30",
)
DERIVED_QUALITY_COLUMNS = (
    "has_negative_delta",
    "has_duplicate_key",
    "has_long_gap_gt_7",
    "has_low_reporting_coverage",
)
AVAILABILITY_COLUMNS = (
    "has_complete_short_term_features",
    "has_complete_yearly_features",
)

SHORT_TERM_FEATURE_COLUMNS = (
    "consumption_lag_1",
    "consumption_lag_7",
    "consumption_lag_14",
    "consumption_lag_30",
    *TARGET_ROLLING_COLUMNS,
    *REPORTING_FEATURE_COLUMNS,
)

# This explicit predictor contract excludes the same-day target, reporting and
# quality fields that remain in the output for filtering and diagnostic context.
LEAKAGE_SAFE_PREDICTOR_COLUMNS = (
    *CALENDAR_COLUMNS,
    *TARGET_LAG_COLUMNS,
    *TARGET_ROLLING_COLUMNS,
    *REPORTING_FEATURE_COLUMNS,
)


def _coerce_boolean_flag(series: pd.Series, column_name: str) -> pd.Series:
    """Coerce common boolean representations without making strings truthy."""
    if series.isna().any():
        raise ValueError(f"Column '{column_name}' contains missing boolean values")

    if is_bool_dtype(series.dtype):
        return series.astype(bool)

    if is_numeric_dtype(series.dtype):
        if not series.isin([0, 1]).all():
            raise ValueError(
                f"Column '{column_name}' must contain only boolean or 0/1 values"
            )
        return series.astype("int8").astype(bool)

    normalized = series.astype("string").str.strip().str.lower()
    mapped = normalized.map({"true": True, "false": False, "1": True, "0": False})
    if mapped.isna().any():
        invalid = sorted(normalized.loc[mapped.isna()].dropna().unique().tolist())
        raise ValueError(
            f"Column '{column_name}' contains invalid boolean values: {invalid}"
        )
    return mapped.astype(bool)


def _validate_daily_data(daily: pd.DataFrame) -> pd.DataFrame:
    """Validate the dense daily spine required for calendar-day shifts."""
    if daily.empty:
        raise ValueError("Cannot build forecasting features from an empty dataset")

    required = {
        DATE_COLUMN,
        TARGET_COLUMN,
        REPORTING_COLUMN,
        *QUALITY_COUNT_COLUMNS,
        LOW_REPORTING_FLAG_COLUMN,
    }
    missing = sorted(required - set(daily.columns))
    if missing:
        raise ValueError(
            "Daily consumption data is missing columns: " + ", ".join(missing)
        )

    validated = daily.copy()
    try:
        validated[DATE_COLUMN] = pd.to_datetime(
            validated[DATE_COLUMN], errors="raise"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Column 'date' contains values that cannot be parsed") from exc

    if validated[DATE_COLUMN].isna().any():
        raise ValueError("Column 'date' contains missing dates")
    if not validated[DATE_COLUMN].dt.normalize().eq(validated[DATE_COLUMN]).all():
        raise ValueError("Column 'date' must not contain time-of-day values")

    validated = validated.sort_values(DATE_COLUMN, kind="mergesort").reset_index(
        drop=True
    )
    duplicate_mask = validated[DATE_COLUMN].duplicated(keep=False)
    if duplicate_mask.any():
        duplicate_dates = (
            validated.loc[duplicate_mask, DATE_COLUMN]
            .dt.strftime("%Y-%m-%d")
            .drop_duplicates()
            .head(10)
        )
        raise ValueError(
            "Daily consumption data contains duplicate dates: "
            + ", ".join(duplicate_dates)
        )

    actual_dates = pd.DatetimeIndex(validated[DATE_COLUMN])
    complete_dates = pd.date_range(actual_dates[0], actual_dates[-1], freq="D")
    if not actual_dates.equals(complete_dates):
        missing_dates = complete_dates.difference(actual_dates)
        preview = ", ".join(date.strftime("%Y-%m-%d") for date in missing_dates[:10])
        suffix = ", ..." if len(missing_dates) > 10 else ""
        raise ValueError(
            f"Daily consumption data has missing calendar dates: {preview}{suffix}"
        )

    numeric_columns = (TARGET_COLUMN, REPORTING_COLUMN, *QUALITY_COUNT_COLUMNS)
    for column in numeric_columns:
        try:
            validated[column] = pd.to_numeric(validated[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column '{column}' must contain numeric values") from exc

    if validated[TARGET_COLUMN].isna().any():
        raise ValueError(f"Column '{TARGET_COLUMN}' must not contain missing values")
    if not np.isfinite(validated[TARGET_COLUMN].to_numpy(dtype="float64")).all():
        raise ValueError(f"Column '{TARGET_COLUMN}' must contain only finite values")

    if (
        validated[REPORTING_COLUMN].isna().any()
        or validated[REPORTING_COLUMN].lt(0).any()
    ):
        raise ValueError(
            f"Column '{REPORTING_COLUMN}' must contain non-negative, non-missing counts"
        )
    for column in QUALITY_COUNT_COLUMNS:
        if validated[column].isna().any() or validated[column].lt(0).any():
            raise ValueError(
                f"Column '{column}' must contain non-negative, non-missing counts"
            )

    validated[LOW_REPORTING_FLAG_COLUMN] = _coerce_boolean_flag(
        validated[LOW_REPORTING_FLAG_COLUMN], LOW_REPORTING_FLAG_COLUMN
    )
    return validated


def build_forecasting_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and past-only features while preserving the daily timeline."""
    features = _validate_daily_data(daily)
    target = features[TARGET_COLUMN].astype("float64")
    reporting_consumers = features[REPORTING_COLUMN].astype("float64")

    dates = features[DATE_COLUMN].dt
    features["year"] = dates.year.astype("int16")
    features["quarter"] = dates.quarter.astype("int8")
    features["month"] = dates.month.astype("int8")
    features["day_of_month"] = dates.day.astype("int8")
    features["day_of_week"] = dates.dayofweek.astype("int8")
    features["day_of_year"] = dates.dayofyear.astype("int16")
    features["week_of_year"] = dates.isocalendar().week.astype("int8")
    features["is_weekend"] = dates.dayofweek.ge(5).astype(bool)

    for lag_days in (1, 7, 14, 30, 365):
        features[f"consumption_lag_{lag_days}"] = target.shift(lag_days)

    past_consumption = target.shift(1)
    for window_days in (7, 30):
        rolling = past_consumption.rolling(
            window=window_days, min_periods=window_days
        )
        features[f"consumption_rolling_mean_{window_days}"] = rolling.mean()
        features[f"consumption_rolling_std_{window_days}"] = rolling.std()

    features["reporting_consumers_lag_1"] = reporting_consumers.shift(1)
    features["reporting_consumers_lag_7"] = reporting_consumers.shift(7)
    past_reporting_consumers = reporting_consumers.shift(1)
    for window_days in (7, 30):
        features[f"reporting_consumers_rolling_mean_{window_days}"] = (
            past_reporting_consumers.rolling(
                window=window_days, min_periods=window_days
            ).mean()
        )

    features["has_negative_delta"] = features["negative_delta_count"].gt(0)
    features["has_duplicate_key"] = features["duplicate_key_rows"].gt(0)
    features["has_long_gap_gt_7"] = features["long_gap_gt_7_count"].gt(0)
    features["has_low_reporting_coverage"] = features[
        LOW_REPORTING_FLAG_COLUMN
    ].astype(bool)

    features["has_complete_short_term_features"] = features[
        list(SHORT_TERM_FEATURE_COLUMNS)
    ].notna().all(axis=1)
    features["has_complete_yearly_features"] = (
        features["has_complete_short_term_features"]
        & features["consumption_lag_365"].notna()
    )
    return features


def write_forecasting_features(features: pd.DataFrame, output_dir: Path) -> None:
    """Write the daily forecasting table alongside other processed outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(
        output_dir / "daily_forecasting_features.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
