"""Build leakage-safe daily forecasting features from the daily system series.

The canonical target remains in the unconfirmed raw reading unit. The two
current-day reporting ratios created here are descriptive EDA fields only:
``raw_reporting_consumers`` counts consumers supplying a raw reading that day,
not a proven active-consumer population. Those current-day fields must not be
used to predict the same day's target.

All generated flags use the boolean dtype. Target and reporting rolling
features are shifted by one day so a row never uses its own target or future
information.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "consumption_results" / "daily_system_consumption_v1.csv"
OUTPUT_PATH = BASE_DIR / "consumption_results" / "daily_features_v1.csv"

DATE_COLUMN = "date"
BASE_TARGET_COLUMN = "total_consumption_raw_unit"
REPORTING_COLUMN = "raw_reporting_consumers"

ANOMALY_COUNT_COLUMNS = (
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
EDA_COLUMNS = (
    "consumption_per_reporting_consumer",
    "reporting_coverage_index",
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
DERIVED_ANOMALY_COLUMNS = (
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
    "consumption_rolling_mean_7",
    "consumption_rolling_mean_30",
    "consumption_rolling_std_7",
    "consumption_rolling_std_30",
    "reporting_consumers_lag_1",
    "reporting_consumers_lag_7",
    "reporting_consumers_rolling_mean_7",
    "reporting_consumers_rolling_mean_30",
)

GENERATED_COLUMNS = (
    "target_consumption",
    *CALENDAR_COLUMNS,
    *EDA_COLUMNS,
    *TARGET_LAG_COLUMNS,
    *TARGET_ROLLING_COLUMNS,
    *REPORTING_FEATURE_COLUMNS,
    *DERIVED_ANOMALY_COLUMNS,
    *AVAILABILITY_COLUMNS,
)

KNOWN_QUALITY_COLUMNS = (
    "intervals_contributing",
    "zero_delta_intervals_contributing",
    "raw_reading_rows",
    REPORTING_COLUMN,
    *ANOMALY_COUNT_COLUMNS,
    LOW_REPORTING_FLAG_COLUMN,
)


def _coerce_boolean_flag(series: pd.Series, column_name: str) -> pd.Series:
    """Return a strict boolean series without treating the string 'False' as true."""
    if series.isna().any():
        raise ValueError(f"Column '{column_name}' contains missing boolean values.")

    if is_bool_dtype(series.dtype):
        return series.astype(bool)

    if is_numeric_dtype(series.dtype):
        if not series.isin([0, 1]).all():
            raise ValueError(
                f"Column '{column_name}' must contain only boolean or 0/1 values."
            )
        return series.astype("int8").astype(bool)

    normalized = series.astype("string").str.strip().str.lower()
    mapped = normalized.map({"true": True, "false": False, "1": True, "0": False})
    if mapped.isna().any():
        invalid_values = sorted(normalized[mapped.isna()].dropna().unique().tolist())
        raise ValueError(
            f"Column '{column_name}' contains invalid boolean values: {invalid_values}."
        )
    return mapped.astype(bool)


def _validate_daily_data(daily: pd.DataFrame) -> pd.DataFrame:
    """Validate, parse, and chronologically sort a daily input DataFrame."""
    if daily.empty:
        raise ValueError("Input daily data is empty.")

    required_columns = (
        DATE_COLUMN,
        BASE_TARGET_COLUMN,
        REPORTING_COLUMN,
        *ANOMALY_COUNT_COLUMNS,
        LOW_REPORTING_FLAG_COLUMN,
    )
    missing_columns = [column for column in required_columns if column not in daily.columns]
    if missing_columns:
        raise ValueError(
            "Input daily data is missing required columns: "
            + ", ".join(missing_columns)
        )

    validated = daily.copy()
    try:
        validated[DATE_COLUMN] = pd.to_datetime(validated[DATE_COLUMN], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Column 'date' contains values that cannot be parsed as dates.") from exc

    if validated[DATE_COLUMN].isna().any():
        raise ValueError("Column 'date' contains missing dates.")
    if not validated[DATE_COLUMN].dt.normalize().equals(validated[DATE_COLUMN]):
        raise ValueError("Column 'date' must contain calendar dates without time-of-day values.")

    validated = validated.sort_values(DATE_COLUMN, kind="mergesort").reset_index(drop=True)

    duplicate_mask = validated[DATE_COLUMN].duplicated(keep=False)
    if duplicate_mask.any():
        duplicate_dates = (
            validated.loc[duplicate_mask, DATE_COLUMN]
            .dt.strftime("%Y-%m-%d")
            .drop_duplicates()
            .tolist()
        )
        preview = ", ".join(duplicate_dates[:10])
        raise ValueError(f"Input daily data contains duplicate dates: {preview}.")

    date_differences = validated[DATE_COLUMN].diff().dropna()
    if not date_differences.gt(pd.Timedelta(0)).all():
        raise ValueError("Input dates must be strictly increasing after chronological sorting.")

    complete_daily_index = pd.date_range(
        start=validated[DATE_COLUMN].iloc[0],
        end=validated[DATE_COLUMN].iloc[-1],
        freq="D",
    )
    actual_dates = pd.DatetimeIndex(validated[DATE_COLUMN])
    if len(actual_dates) != len(complete_daily_index) or not actual_dates.equals(
        complete_daily_index
    ):
        missing_dates = complete_daily_index.difference(actual_dates)
        missing_preview = ", ".join(
            timestamp.strftime("%Y-%m-%d") for timestamp in missing_dates[:10]
        )
        suffix = "" if len(missing_dates) <= 10 else ", ..."
        raise ValueError(
            "Input daily data has missing calendar dates: "
            f"{missing_preview}{suffix}. Target values will not be filled automatically."
        )

    numeric_columns = (BASE_TARGET_COLUMN, REPORTING_COLUMN, *ANOMALY_COUNT_COLUMNS)
    for column in numeric_columns:
        try:
            validated[column] = pd.to_numeric(validated[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column '{column}' must contain numeric values.") from exc

    non_null_reporting = validated[REPORTING_COLUMN].dropna()
    if non_null_reporting.lt(0).any():
        raise ValueError(f"Column '{REPORTING_COLUMN}' cannot contain negative counts.")

    for column in ANOMALY_COUNT_COLUMNS:
        if validated[column].isna().any() or validated[column].lt(0).any():
            raise ValueError(
                f"Column '{column}' must contain non-negative, non-missing counts."
            )

    validated[LOW_REPORTING_FLAG_COLUMN] = _coerce_boolean_flag(
        validated[LOW_REPORTING_FLAG_COLUMN], LOW_REPORTING_FLAG_COLUMN
    )
    return validated


def load_and_validate_daily_data(input_path: Path = INPUT_PATH) -> pd.DataFrame:
    """Load the existing daily system CSV and validate its continuous timeline."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing input CSV: {input_path}")

    try:
        daily = pd.read_csv(input_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Input CSV is empty: {input_path}") from exc

    return _validate_daily_data(daily)


def _ordered_feature_columns(
    original_columns: list[str],
    feature_columns: list[str],
) -> list[str]:
    """Return the required logical column order without duplicates."""
    ordered: list[str] = []

    def append_existing(columns: tuple[str, ...] | list[str]) -> None:
        for column in columns:
            if column in feature_columns and column not in ordered:
                ordered.append(column)

    append_existing(
        [
            DATE_COLUMN,
            "target_consumption",
            BASE_TARGET_COLUMN,
            "total_consumption_kwh_if_raw_is_wh",
        ]
    )
    append_existing(list(CALENDAR_COLUMNS))
    append_existing(list(EDA_COLUMNS))
    append_existing(list(TARGET_LAG_COLUMNS))
    append_existing(list(TARGET_ROLLING_COLUMNS))
    append_existing(list(REPORTING_FEATURE_COLUMNS))
    append_existing(list(KNOWN_QUALITY_COLUMNS))

    # Unknown source columns remain intact and retain their original relative order.
    append_existing([column for column in original_columns if column not in ordered])
    append_existing(list(DERIVED_ANOMALY_COLUMNS))
    append_existing(list(AVAILABILITY_COLUMNS))

    if len(ordered) != len(feature_columns):
        append_existing(feature_columns)
    return ordered


def build_daily_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Create enhanced daily features while preserving every input row and column."""
    validated = _validate_daily_data(daily)
    original_columns = validated.columns.tolist()

    collisions = [column for column in GENERATED_COLUMNS if column in original_columns]
    if collisions:
        raise ValueError(
            "Input daily data already contains generated feature columns: "
            + ", ".join(collisions)
        )

    features = validated.copy()
    target = validated[BASE_TARGET_COLUMN].astype("float64")
    reporting_consumers = validated[REPORTING_COLUMN].astype("float64")
    features["target_consumption"] = target.copy()

    dates = features[DATE_COLUMN].dt
    features["year"] = dates.year.astype("int16")
    features["quarter"] = dates.quarter.astype("int8")
    features["month"] = dates.month.astype("int8")
    features["day_of_month"] = dates.day.astype("int8")
    features["day_of_week"] = dates.dayofweek.astype("int8")
    features["day_of_year"] = dates.dayofyear.astype("int16")
    features["week_of_year"] = dates.isocalendar().week.astype("int8")
    features["is_weekend"] = dates.dayofweek.ge(5).astype(bool)

    # These current-day ratios describe reporting activity for EDA only. Raw
    # reporters are not confirmed active consumers, and these fields would leak
    # current-day information if used to predict the same day's target.
    safe_reporting_denominator = reporting_consumers.mask(reporting_consumers.eq(0))
    features["consumption_per_reporting_consumer"] = target.div(
        safe_reporting_denominator
    ).astype("float64")

    median_reporting_consumers = reporting_consumers.median()
    if pd.isna(median_reporting_consumers) or median_reporting_consumers == 0:
        features["reporting_coverage_index"] = pd.Series(
            np.nan, index=features.index, dtype="float64"
        )
    else:
        features["reporting_coverage_index"] = reporting_consumers.div(
            float(median_reporting_consumers)
        ).astype("float64")

    for lag_days in (1, 7, 14, 30, 365):
        features[f"consumption_lag_{lag_days}"] = target.shift(lag_days).astype(
            "float64"
        )

    past_consumption = target.shift(1)
    for window_days in (7, 30):
        rolling_consumption = past_consumption.rolling(
            window=window_days,
            min_periods=window_days,
        )
        features[f"consumption_rolling_mean_{window_days}"] = (
            rolling_consumption.mean().astype("float64")
        )
        features[f"consumption_rolling_std_{window_days}"] = (
            rolling_consumption.std().astype("float64")
        )

    features["reporting_consumers_lag_1"] = reporting_consumers.shift(1).astype(
        "float64"
    )
    features["reporting_consumers_lag_7"] = reporting_consumers.shift(7).astype(
        "float64"
    )
    past_reporting_consumers = reporting_consumers.shift(1)
    for window_days in (7, 30):
        features[f"reporting_consumers_rolling_mean_{window_days}"] = (
            past_reporting_consumers.rolling(
                window=window_days,
                min_periods=window_days,
            )
            .mean()
            .astype("float64")
        )

    features["has_negative_delta"] = features["negative_delta_count"].gt(0).astype(bool)
    features["has_duplicate_key"] = features["duplicate_key_rows"].gt(0).astype(bool)
    features["has_long_gap_gt_7"] = features["long_gap_gt_7_count"].gt(0).astype(bool)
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

    ordered_columns = _ordered_feature_columns(original_columns, features.columns.tolist())
    return features.loc[:, ordered_columns]


def print_build_summary(
    input_path: Path,
    output_path: Path,
    original_columns: list[str],
    features: pd.DataFrame,
) -> None:
    """Print a concise summary of the generated feature dataset."""
    generated_column_count = sum(
        column not in original_columns for column in features.columns
    )
    short_term_count = int(features["has_complete_short_term_features"].sum())
    yearly_count = int(features["has_complete_yearly_features"].sum())
    yearly_ready_dates = features.loc[
        features["has_complete_yearly_features"], DATE_COLUMN
    ]
    first_ready_date = (
        yearly_ready_dates.iloc[0].strftime("%Y-%m-%d")
        if not yearly_ready_dates.empty
        else "None"
    )

    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Rows: {len(features):,}")
    print(
        "Date range: "
        f"{features[DATE_COLUMN].iloc[0]:%Y-%m-%d} to "
        f"{features[DATE_COLUMN].iloc[-1]:%Y-%m-%d}"
    )
    print(f"Generated columns: {generated_column_count}")
    print(f"Rows with complete short-term lag/rolling features: {short_term_count:,}")
    print(f"Rows with complete yearly features: {yearly_count:,}")
    print(
        "First date with all required forecasting features "
        f"(including lag 365): {first_ready_date}"
    )


def main() -> None:
    """Build and save the enhanced daily feature dataset."""
    daily = load_and_validate_daily_data(INPUT_PATH)
    features = build_daily_features(daily)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d")
    print_build_summary(INPUT_PATH, OUTPUT_PATH, daily.columns.tolist(), features)


if __name__ == "__main__":
    main()
