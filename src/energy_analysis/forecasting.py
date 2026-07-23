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

from .holidays import prepare_public_holidays, require_complete_holiday_year
from .weather import build_temperature_sensitivity_features, prepare_daily_weather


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
CALENDAR_ENCODING_COLUMNS = (
    "time_index",
    "day_of_year_sin",
    "day_of_year_cos",
    "day_of_year_sin_2",
    "day_of_year_cos_2",
    "is_tuesday",
    "is_wednesday",
    "is_thursday",
    "is_friday",
    "is_saturday",
    "is_sunday",
)
HOLIDAY_FEATURE_COLUMNS = (
    "is_public_holiday",
    "is_religious_holiday",
    "is_day_before_public_holiday",
    "is_day_after_public_holiday",
)
TARGET_LAG_COLUMNS = (
    "consumption_lag_1",
    "consumption_lag_2",
    "consumption_lag_3",
    "consumption_lag_7",
    "consumption_lag_14",
    "consumption_lag_28",
    "consumption_lag_30",
    "consumption_lag_365",
)
TARGET_ROLLING_COLUMNS = (
    "consumption_rolling_mean_7",
    "consumption_rolling_mean_30",
    "consumption_rolling_std_7",
    "consumption_rolling_std_30",
    "consumption_rolling_median_7",
    "consumption_rolling_median_30",
    "consumption_rolling_min_7",
    "consumption_rolling_min_30",
    "consumption_rolling_max_7",
    "consumption_rolling_max_30",
)
TARGET_TREND_COLUMNS = (
    "consumption_change_1d",
    "consumption_same_week_change",
    "consumption_recent_trend",
)
REPORTING_FEATURE_COLUMNS = (
    "reporting_consumers_lag_1",
    "reporting_consumers_lag_7",
    "reporting_consumers_rolling_mean_7",
    "reporting_consumers_rolling_mean_30",
    "reporting_consumers_recent_trend",
)
PAST_WEATHER_FEATURE_COLUMNS = (
    "temperature_avg_lag_1_c",
    "temperature_avg_lag_7_c",
    "heating_degree_lag_1_c",
    "cooling_degree_lag_1_c",
    "temperature_extreme_intensity_lag_1_c",
    "temperature_extreme_intensity_lag_7_c",
    "temperature_extreme_intensity_rolling_mean_7_c",
)
PAST_WEATHER_AVAILABILITY_COLUMN = "has_complete_past_weather_features"
DERIVED_QUALITY_COLUMNS = (
    "has_negative_delta",
    "has_duplicate_key",
    "has_long_gap_gt_7",
    "has_low_reporting_coverage",
)
AVAILABILITY_COLUMNS = (
    "has_complete_short_term_features",
    "has_complete_baseline_features",
    "has_complete_yearly_features",
    PAST_WEATHER_AVAILABILITY_COLUMN,
)

SHORT_TERM_FEATURE_COLUMNS = (
    "consumption_lag_1",
    "consumption_lag_2",
    "consumption_lag_3",
    "consumption_lag_7",
    "consumption_lag_14",
    "consumption_lag_28",
    "consumption_lag_30",
    *TARGET_ROLLING_COLUMNS,
    *TARGET_TREND_COLUMNS,
    *REPORTING_FEATURE_COLUMNS,
)

# This explicit predictor contract excludes the same-day target, reporting and
# quality fields that remain in the output for filtering and diagnostic context.
LEAKAGE_SAFE_PREDICTOR_COLUMNS = (
    *CALENDAR_COLUMNS,
    *CALENDAR_ENCODING_COLUMNS,
    *HOLIDAY_FEATURE_COLUMNS,
    *TARGET_LAG_COLUMNS,
    *TARGET_ROLLING_COLUMNS,
    *TARGET_TREND_COLUMNS,
    *REPORTING_FEATURE_COLUMNS,
    *PAST_WEATHER_FEATURE_COLUMNS,
)

# A conservative numeric contract for a first linear-regression baseline. Raw
# ordinal calendar fields and highly correlated optional history features remain
# available in the full table but are intentionally omitted here.
BASELINE_PREDICTOR_COLUMNS = (
    *CALENDAR_ENCODING_COLUMNS,
    *HOLIDAY_FEATURE_COLUMNS,
    "consumption_lag_1",
    "consumption_lag_7",
    "consumption_lag_14",
    "consumption_lag_28",
    "consumption_rolling_mean_7",
    "consumption_rolling_mean_30",
    "consumption_rolling_std_7",
    "consumption_rolling_std_30",
    "consumption_rolling_median_7",
    "consumption_rolling_median_30",
    *TARGET_TREND_COLUMNS,
    *REPORTING_FEATURE_COLUMNS,
)

BASELINE_TRAINING_COLUMNS = (
    DATE_COLUMN,
    TARGET_COLUMN,
    *BASELINE_PREDICTOR_COLUMNS,
)

WEATHER_AUGMENTED_PREDICTOR_COLUMNS = (
    *BASELINE_PREDICTOR_COLUMNS,
    *PAST_WEATHER_FEATURE_COLUMNS,
)

WEATHER_AUGMENTED_TRAINING_COLUMNS = (
    DATE_COLUMN,
    TARGET_COLUMN,
    *WEATHER_AUGMENTED_PREDICTOR_COLUMNS,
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


def _add_holiday_features(
    features: pd.DataFrame, holidays: pd.DataFrame | None
) -> None:
    """Add calendar-known holiday flags with a stable output schema."""
    for column in HOLIDAY_FEATURE_COLUMNS:
        features[column] = False
    if holidays is None or holidays.empty:
        return

    prepared = prepare_public_holidays(holidays)
    holiday_dates = pd.DatetimeIndex(prepared[DATE_COLUMN])
    religious_dates = pd.DatetimeIndex(
        prepared.loc[
            prepared["holiday_type"].eq("religious_variable_date"), DATE_COLUMN
        ]
    )
    dates = features[DATE_COLUMN]
    features["is_public_holiday"] = dates.isin(holiday_dates)
    features["is_religious_holiday"] = dates.isin(religious_dates)
    features["is_day_before_public_holiday"] = dates.add(
        pd.Timedelta(days=1)
    ).isin(holiday_dates)
    features["is_day_after_public_holiday"] = dates.sub(
        pd.Timedelta(days=1)
    ).isin(holiday_dates)


def _add_calendar_features(
    features: pd.DataFrame,
    holidays: pd.DataFrame | None,
    *,
    time_index_start: int = 0,
) -> None:
    """Add calendar-known predictors with a configurable timeline origin."""
    dates = features[DATE_COLUMN].dt
    features["year"] = dates.year.astype("int16")
    features["quarter"] = dates.quarter.astype("int8")
    features["month"] = dates.month.astype("int8")
    features["day_of_month"] = dates.day.astype("int8")
    features["day_of_week"] = dates.dayofweek.astype("int8")
    features["day_of_year"] = dates.dayofyear.astype("int16")
    features["week_of_year"] = dates.isocalendar().week.astype("int8")
    features["is_weekend"] = dates.dayofweek.ge(5).astype(bool)

    features["time_index"] = np.arange(
        time_index_start,
        time_index_start + len(features),
        dtype="int32",
    )
    annual_phase = 2 * np.pi * (dates.dayofyear - 1) / 365.2425
    features["day_of_year_sin"] = np.sin(annual_phase)
    features["day_of_year_cos"] = np.cos(annual_phase)
    features["day_of_year_sin_2"] = np.sin(2 * annual_phase)
    features["day_of_year_cos_2"] = np.cos(2 * annual_phase)
    weekday_names = (
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    )
    for day_number, day_name in enumerate(weekday_names, start=1):
        features[f"is_{day_name}"] = dates.dayofweek.eq(day_number)
    _add_holiday_features(features, holidays)


def add_past_weather_features(
    features: pd.DataFrame, weather: pd.DataFrame | None
) -> pd.DataFrame:
    """Add observed-weather history without exposing same-day observations."""
    if DATE_COLUMN not in features:
        raise ValueError("Forecasting features are missing column: date")
    if features.empty:
        raise ValueError("Cannot add weather history to an empty forecasting table")

    augmented = features.copy()
    for column in PAST_WEATHER_FEATURE_COLUMNS:
        augmented[column] = np.nan
    augmented[PAST_WEATHER_AVAILABILITY_COLUMN] = False

    try:
        dates = pd.to_datetime(augmented[DATE_COLUMN], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Column 'date' contains values that cannot be parsed") from exc
    if not dates.eq(dates.dt.normalize()).all():
        raise ValueError("Forecasting feature dates must be normalized to midnight")
    date_index = pd.DatetimeIndex(dates)
    complete_dates = pd.date_range(date_index[0], date_index[-1], freq="D")
    if not date_index.equals(complete_dates):
        raise ValueError(
            "Forecasting features must have unique, ascending, complete daily dates"
        )
    if weather is None or weather.empty:
        return augmented

    prepared_weather = prepare_daily_weather(weather)
    temperature_by_date = prepared_weather.set_index(DATE_COLUMN)[
        "temperature_avg_c"
    ]
    temperature = dates.map(temperature_by_date).astype("float64")
    sensitivity = build_temperature_sensitivity_features(temperature)
    intensity = sensitivity["temperature_extreme_intensity_c"]

    augmented["temperature_avg_lag_1_c"] = temperature.shift(1)
    augmented["temperature_avg_lag_7_c"] = temperature.shift(7)
    augmented["heating_degree_lag_1_c"] = sensitivity["heating_degree_c"].shift(1)
    augmented["cooling_degree_lag_1_c"] = sensitivity["cooling_degree_c"].shift(1)
    augmented["temperature_extreme_intensity_lag_1_c"] = intensity.shift(1)
    augmented["temperature_extreme_intensity_lag_7_c"] = intensity.shift(7)
    augmented["temperature_extreme_intensity_rolling_mean_7_c"] = (
        intensity.shift(1).rolling(window=7, min_periods=7).mean()
    )
    augmented[PAST_WEATHER_AVAILABILITY_COLUMN] = augmented[
        list(PAST_WEATHER_FEATURE_COLUMNS)
    ].notna().all(axis=1)
    return augmented


def build_forecasting_features(
    daily: pd.DataFrame, holidays: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Add calendar and past-only features while preserving the daily timeline."""
    features = _validate_daily_data(daily)
    target = features[TARGET_COLUMN].astype("float64")
    reporting_consumers = features[REPORTING_COLUMN].astype("float64")

    _add_calendar_features(features, holidays)

    for lag_days in (1, 2, 3, 7, 14, 28, 30, 365):
        features[f"consumption_lag_{lag_days}"] = target.shift(lag_days)

    past_consumption = target.shift(1)
    for window_days in (7, 30):
        rolling = past_consumption.rolling(
            window=window_days, min_periods=window_days
        )
        features[f"consumption_rolling_mean_{window_days}"] = rolling.mean()
        features[f"consumption_rolling_std_{window_days}"] = rolling.std()
        features[f"consumption_rolling_median_{window_days}"] = rolling.median()
        features[f"consumption_rolling_min_{window_days}"] = rolling.min()
        features[f"consumption_rolling_max_{window_days}"] = rolling.max()

    features["consumption_change_1d"] = (
        features["consumption_lag_1"] - features["consumption_lag_2"]
    )
    features["consumption_same_week_change"] = (
        features["consumption_lag_7"] - features["consumption_lag_14"]
    )
    features["consumption_recent_trend"] = (
        features["consumption_rolling_mean_7"]
        - features["consumption_rolling_mean_30"]
    )

    features["reporting_consumers_lag_1"] = reporting_consumers.shift(1)
    features["reporting_consumers_lag_7"] = reporting_consumers.shift(7)
    past_reporting_consumers = reporting_consumers.shift(1)
    for window_days in (7, 30):
        features[f"reporting_consumers_rolling_mean_{window_days}"] = (
            past_reporting_consumers.rolling(
                window=window_days, min_periods=window_days
            ).mean()
        )
    features["reporting_consumers_recent_trend"] = (
        features["reporting_consumers_rolling_mean_7"]
        - features["reporting_consumers_rolling_mean_30"]
    )

    for column in PAST_WEATHER_FEATURE_COLUMNS:
        features[column] = np.nan
    features[PAST_WEATHER_AVAILABILITY_COLUMN] = False

    features["has_negative_delta"] = features["negative_delta_count"].gt(0)
    features["has_duplicate_key"] = features["duplicate_key_rows"].gt(0)
    features["has_long_gap_gt_7"] = features["long_gap_gt_7_count"].gt(0)
    features["has_low_reporting_coverage"] = features[
        LOW_REPORTING_FLAG_COLUMN
    ].astype(bool)

    features["has_complete_short_term_features"] = features[
        list(SHORT_TERM_FEATURE_COLUMNS)
    ].notna().all(axis=1)
    features["has_complete_baseline_features"] = features[
        list(BASELINE_PREDICTOR_COLUMNS)
    ].notna().all(axis=1)
    features["has_complete_yearly_features"] = (
        features["has_complete_baseline_features"]
        & features["consumption_lag_365"].notna()
    )
    return features


def build_next_day_baseline_features(
    daily_history: pd.DataFrame,
    holidays: pd.DataFrame,
) -> pd.DataFrame:
    """Build the exact weather-free predictor row for the next calendar day."""
    history = _validate_daily_data(daily_history)
    if len(history) < 30:
        raise ValueError("At least 30 complete history days are required")

    target_date = history[DATE_COLUMN].iloc[-1] + pd.Timedelta(days=1)
    prepared_holidays = require_complete_holiday_year(
        holidays,
        int(target_date.year),
    )
    row = pd.DataFrame({DATE_COLUMN: [target_date]})
    _add_calendar_features(
        row,
        prepared_holidays,
        time_index_start=len(history),
    )

    consumption = history[TARGET_COLUMN].astype("float64")
    reporting = history[REPORTING_COLUMN].astype("float64")
    for lag_days in (1, 2, 7, 14, 28):
        row[f"consumption_lag_{lag_days}"] = consumption.iloc[-lag_days]

    for window_days in (7, 30):
        consumption_window = consumption.iloc[-window_days:]
        row[f"consumption_rolling_mean_{window_days}"] = (
            consumption_window.mean()
        )
        row[f"consumption_rolling_std_{window_days}"] = consumption_window.std()
        row[f"consumption_rolling_median_{window_days}"] = (
            consumption_window.median()
        )

    row["consumption_change_1d"] = (
        row["consumption_lag_1"] - row["consumption_lag_2"]
    )
    row["consumption_same_week_change"] = (
        row["consumption_lag_7"] - row["consumption_lag_14"]
    )
    row["consumption_recent_trend"] = (
        row["consumption_rolling_mean_7"]
        - row["consumption_rolling_mean_30"]
    )

    row["reporting_consumers_lag_1"] = reporting.iloc[-1]
    row["reporting_consumers_lag_7"] = reporting.iloc[-7]
    row["reporting_consumers_rolling_mean_7"] = reporting.iloc[-7:].mean()
    row["reporting_consumers_rolling_mean_30"] = reporting.iloc[-30:].mean()
    row["reporting_consumers_recent_trend"] = (
        row["reporting_consumers_rolling_mean_7"]
        - row["reporting_consumers_rolling_mean_30"]
    )

    predictors = row.loc[:, [DATE_COLUMN, *BASELINE_PREDICTOR_COLUMNS]].copy()
    values = predictors.loc[:, BASELINE_PREDICTOR_COLUMNS].to_numpy(
        dtype="float64"
    )
    if not np.isfinite(values).all():
        raise ValueError("Next-day baseline predictors must be complete and finite")
    return predictors


def build_baseline_training_dataset(features: pd.DataFrame) -> pd.DataFrame:
    """Select complete rows and the explicit linear-baseline column contract."""
    required = {*BASELINE_TRAINING_COLUMNS, "has_complete_baseline_features"}
    missing = sorted(required - set(features.columns))
    if missing:
        raise ValueError(
            "Forecasting features are missing baseline columns: " + ", ".join(missing)
        )

    eligible = _coerce_boolean_flag(
        features["has_complete_baseline_features"],
        "has_complete_baseline_features",
    )
    training = features.loc[eligible, list(BASELINE_TRAINING_COLUMNS)].copy()
    if training.drop(columns=[DATE_COLUMN]).isna().any().any():
        raise ValueError("Baseline training dataset contains missing numeric values")
    return training.reset_index(drop=True)


def build_weather_augmented_training_dataset(
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Select complete rows for a controlled baseline-plus-weather experiment."""
    availability_columns = (
        "has_complete_baseline_features",
        PAST_WEATHER_AVAILABILITY_COLUMN,
    )
    required = {*WEATHER_AUGMENTED_TRAINING_COLUMNS, *availability_columns}
    missing = sorted(required - set(features.columns))
    if missing:
        raise ValueError(
            "Forecasting features are missing weather-training columns: "
            + ", ".join(missing)
        )

    eligible = pd.Series(True, index=features.index)
    for column in availability_columns:
        eligible &= _coerce_boolean_flag(features[column], column)
    training = features.loc[
        eligible, list(WEATHER_AUGMENTED_TRAINING_COLUMNS)
    ].copy()
    if training.drop(columns=[DATE_COLUMN]).isna().any().any():
        raise ValueError(
            "Weather-augmented training dataset contains missing numeric values"
        )
    return training.reset_index(drop=True)


def write_forecasting_features(features: pd.DataFrame, output_dir: Path) -> None:
    """Write full, baseline, and baseline-plus-weather training tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(
        output_dir / "daily_forecasting_features.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    build_baseline_training_dataset(features).to_csv(
        output_dir / "baseline_training_dataset.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    build_weather_augmented_training_dataset(features).to_csv(
        output_dir / "weather_augmented_training_dataset.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
