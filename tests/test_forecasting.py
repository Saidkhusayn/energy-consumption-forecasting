from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_analysis.forecasting import (
    BASELINE_PREDICTOR_COLUMNS,
    BASELINE_TRAINING_COLUMNS,
    CALENDAR_COLUMNS,
    CALENDAR_ENCODING_COLUMNS,
    DERIVED_QUALITY_COLUMNS,
    HOLIDAY_FEATURE_COLUMNS,
    LEAKAGE_SAFE_PREDICTOR_COLUMNS,
    PAST_WEATHER_AVAILABILITY_COLUMN,
    PAST_WEATHER_FEATURE_COLUMNS,
    REPORTING_FEATURE_COLUMNS,
    SHORT_TERM_FEATURE_COLUMNS,
    TARGET_LAG_COLUMNS,
    TARGET_ROLLING_COLUMNS,
    TARGET_TREND_COLUMNS,
    WEATHER_AUGMENTED_PREDICTOR_COLUMNS,
    WEATHER_AUGMENTED_TRAINING_COLUMNS,
    add_past_weather_features,
    build_baseline_training_dataset,
    build_forecasting_features,
    build_next_day_baseline_features,
    build_weather_augmented_training_dataset,
    write_forecasting_features,
)


EXPECTED_CALENDAR_COLUMNS = (
    "year",
    "quarter",
    "month",
    "day_of_month",
    "day_of_week",
    "day_of_year",
    "week_of_year",
    "is_weekend",
)
EXPECTED_CALENDAR_ENCODING_COLUMNS = (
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
EXPECTED_HOLIDAY_FEATURE_COLUMNS = (
    "is_public_holiday",
    "is_religious_holiday",
    "is_day_before_public_holiday",
    "is_day_after_public_holiday",
)
EXPECTED_TARGET_LAG_COLUMNS = (
    "consumption_lag_1",
    "consumption_lag_2",
    "consumption_lag_3",
    "consumption_lag_7",
    "consumption_lag_14",
    "consumption_lag_28",
    "consumption_lag_30",
    "consumption_lag_365",
)
EXPECTED_TARGET_ROLLING_COLUMNS = (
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
EXPECTED_TARGET_TREND_COLUMNS = (
    "consumption_change_1d",
    "consumption_same_week_change",
    "consumption_recent_trend",
)
EXPECTED_REPORTING_FEATURE_COLUMNS = (
    "reporting_consumers_lag_1",
    "reporting_consumers_lag_7",
    "reporting_consumers_rolling_mean_7",
    "reporting_consumers_rolling_mean_30",
    "reporting_consumers_recent_trend",
)
EXPECTED_PAST_WEATHER_FEATURE_COLUMNS = (
    "temperature_avg_lag_1_c",
    "temperature_avg_lag_7_c",
    "heating_degree_lag_1_c",
    "cooling_degree_lag_1_c",
    "temperature_extreme_intensity_lag_1_c",
    "temperature_extreme_intensity_lag_7_c",
    "temperature_extreme_intensity_rolling_mean_7_c",
)
EXPECTED_SHORT_TERM_FEATURE_COLUMNS = (
    "consumption_lag_1",
    "consumption_lag_2",
    "consumption_lag_3",
    "consumption_lag_7",
    "consumption_lag_14",
    "consumption_lag_28",
    "consumption_lag_30",
    *EXPECTED_TARGET_ROLLING_COLUMNS,
    *EXPECTED_TARGET_TREND_COLUMNS,
    *EXPECTED_REPORTING_FEATURE_COLUMNS,
)
EXPECTED_PREDICTOR_COLUMNS = (
    *EXPECTED_CALENDAR_COLUMNS,
    *EXPECTED_CALENDAR_ENCODING_COLUMNS,
    *EXPECTED_HOLIDAY_FEATURE_COLUMNS,
    *EXPECTED_TARGET_LAG_COLUMNS,
    *EXPECTED_TARGET_ROLLING_COLUMNS,
    *EXPECTED_TARGET_TREND_COLUMNS,
    *EXPECTED_REPORTING_FEATURE_COLUMNS,
    *EXPECTED_PAST_WEATHER_FEATURE_COLUMNS,
)
EXPECTED_BASELINE_PREDICTOR_COLUMNS = (
    *EXPECTED_CALENDAR_ENCODING_COLUMNS,
    *EXPECTED_HOLIDAY_FEATURE_COLUMNS,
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
    *EXPECTED_TARGET_TREND_COLUMNS,
    *EXPECTED_REPORTING_FEATURE_COLUMNS,
)
EXPECTED_WEATHER_AUGMENTED_PREDICTOR_COLUMNS = (
    *EXPECTED_BASELINE_PREDICTOR_COLUMNS,
    *EXPECTED_PAST_WEATHER_FEATURE_COLUMNS,
)


def sample_daily(periods: int = 400) -> pd.DataFrame:
    row_numbers = np.arange(periods, dtype="int64")
    return pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=periods, freq="D"),
            "total_consumption_raw_unit": np.square(row_numbers + 1).astype(
                "float64"
            ),
            "intervals_contributing": row_numbers + 500,
            "zero_delta_intervals_contributing": row_numbers % 11,
            "raw_reading_rows": row_numbers + 1_000,
            "raw_reporting_consumers": np.square(row_numbers % 29) + 100,
            "negative_delta_count": np.zeros(periods, dtype="int64"),
            "duplicate_key_rows": np.zeros(periods, dtype="int64"),
            "long_gap_gt_7_count": np.zeros(periods, dtype="int64"),
            "low_reporting_coverage_flag": np.zeros(periods, dtype=bool),
            "custom_source_value": row_numbers * 3,
        }
    )


def sample_holidays() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2023-01-10", "2023-01-20"],
            "holiday_key": ["fixed_example", "religious_example"],
            "holiday_name": ["Fixed Example", "Religious Example"],
            "holiday_type": ["fixed_date", "religious_variable_date"],
            "source_url": ["https://example.test/fixed", "https://example.test/religious"],
        }
    )


def complete_holiday_year(year: int) -> pd.DataFrame:
    keys = [
        "new_year",
        "international_womens_day",
        "navruz",
        "eid_al_fitr",
        "memory_and_honor_day",
        "eid_al_adha",
        "independence_day",
        "teachers_and_mentors_day",
        "constitution_day",
    ]
    dates = pd.date_range(f"{year}-01-01", periods=len(keys), freq="30D")
    return pd.DataFrame(
        {
            "date": dates,
            "holiday_key": keys,
            "holiday_name": [key.replace("_", " ").title() for key in keys],
            "holiday_type": [
                "religious_variable_date" if key.startswith("eid_") else "fixed_date"
                for key in keys
            ],
            "source_url": [f"https://example.test/{key}" for key in keys],
        }
    )


def sample_weather(periods: int = 400) -> pd.DataFrame:
    temperature = np.resize(np.array([0.0, 10.0, 20.0, 30.0]), periods)
    return pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=periods, freq="D"),
            "tavg": temperature,
            "tmin": temperature - 5,
            "tmax": temperature + 5,
            "source_file": ["weather.csv"] * periods,
        }
    )


def test_next_day_features_match_historical_feature_construction() -> None:
    daily = sample_daily()
    holidays = complete_holiday_year(2024)
    historical = build_forecasting_features(daily, holidays=holidays).loc[
        [len(daily) - 1],
        ["date", *BASELINE_PREDICTOR_COLUMNS],
    ].reset_index(drop=True)

    next_day = build_next_day_baseline_features(
        daily.iloc[:-1],
        holidays,
    )

    pd.testing.assert_frame_equal(next_day, historical, check_dtype=False)


def test_next_day_features_require_complete_holiday_year() -> None:
    daily = sample_daily()
    incomplete_holidays = complete_holiday_year(2024).iloc[:-1]

    with pytest.raises(ValueError, match="incomplete for 2024"):
        build_next_day_baseline_features(daily.iloc[:-1], incomplete_holidays)


def test_calendar_features_use_calendar_and_iso_definitions() -> None:
    features = build_forecasting_features(sample_daily())
    assert CALENDAR_COLUMNS == EXPECTED_CALENDAR_COLUMNS

    sunday = features.loc[features["date"].eq(pd.Timestamp("2023-01-01"))].iloc[0]
    assert sunday[
        ["year", "quarter", "month", "day_of_month", "day_of_week", "day_of_year"]
    ].tolist() == [2023, 1, 1, 1, 6, 1]
    assert sunday["week_of_year"] == 52
    assert sunday["is_weekend"]

    monday = features.loc[features["date"].eq(pd.Timestamp("2023-01-02"))].iloc[0]
    assert monday["day_of_week"] == 0
    assert monday["week_of_year"] == 1
    assert not monday["is_weekend"]
    assert features["is_weekend"].dtype == bool


def test_calendar_encodings_are_linear_model_ready() -> None:
    features = build_forecasting_features(sample_daily())
    assert CALENDAR_ENCODING_COLUMNS == EXPECTED_CALENDAR_ENCODING_COLUMNS

    sunday = features.iloc[0]
    assert sunday["time_index"] == 0
    assert sunday["day_of_year_sin"] == pytest.approx(0.0)
    assert sunday["day_of_year_cos"] == pytest.approx(1.0)
    assert sunday["day_of_year_sin_2"] == pytest.approx(0.0)
    assert sunday["day_of_year_cos_2"] == pytest.approx(1.0)
    assert sunday["is_sunday"]

    monday = features.iloc[1]
    assert monday["time_index"] == 1
    assert not monday[list(EXPECTED_CALENDAR_ENCODING_COLUMNS[5:])].any()


def test_holiday_and_adjacent_day_flags_use_known_calendar_dates() -> None:
    features = build_forecasting_features(sample_daily(), holidays=sample_holidays())
    assert HOLIDAY_FEATURE_COLUMNS == EXPECTED_HOLIDAY_FEATURE_COLUMNS
    by_date = features.set_index("date")

    assert by_date.loc["2023-01-09", "is_day_before_public_holiday"]
    assert by_date.loc["2023-01-10", "is_public_holiday"]
    assert not by_date.loc["2023-01-10", "is_religious_holiday"]
    assert by_date.loc["2023-01-11", "is_day_after_public_holiday"]
    assert by_date.loc["2023-01-20", "is_religious_holiday"]

    without_holidays = build_forecasting_features(sample_daily())
    assert not without_holidays[list(HOLIDAY_FEATURE_COLUMNS)].any().any()


def test_existing_calendar_columns_are_recomputed_without_duplicates() -> None:
    daily = sample_daily()
    for column in CALENDAR_COLUMNS:
        daily[column] = -1

    features = build_forecasting_features(daily)
    expected = build_forecasting_features(sample_daily())

    for column in CALENDAR_COLUMNS:
        assert features.columns.tolist().count(column) == 1
        pd.testing.assert_series_equal(features[column], expected[column])


@pytest.mark.parametrize("lag_days", [1, 2, 3, 7, 14, 28, 30, 365])
def test_target_lags_use_prior_calendar_days(lag_days: int) -> None:
    daily = sample_daily()
    features = build_forecasting_features(daily)
    expected = daily["total_consumption_raw_unit"].shift(lag_days)
    assert TARGET_LAG_COLUMNS == EXPECTED_TARGET_LAG_COLUMNS

    pd.testing.assert_series_equal(
        features[f"consumption_lag_{lag_days}"], expected, check_names=False
    )


@pytest.mark.parametrize("window_days", [7, 30])
def test_target_rolling_features_use_shifted_full_windows(window_days: int) -> None:
    daily = sample_daily()
    features = build_forecasting_features(daily)
    target = daily["total_consumption_raw_unit"]
    expected_rolling = target.shift(1).rolling(
        window_days, min_periods=window_days
    )
    assert TARGET_ROLLING_COLUMNS == EXPECTED_TARGET_ROLLING_COLUMNS

    pd.testing.assert_series_equal(
        features[f"consumption_rolling_mean_{window_days}"],
        expected_rolling.mean(),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features[f"consumption_rolling_median_{window_days}"],
        expected_rolling.median(),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features[f"consumption_rolling_min_{window_days}"],
        expected_rolling.min(),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features[f"consumption_rolling_max_{window_days}"],
        expected_rolling.max(),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features[f"consumption_rolling_std_{window_days}"],
        expected_rolling.std(),
        check_names=False,
    )
    assert pd.isna(
        features.loc[window_days - 1, f"consumption_rolling_mean_{window_days}"]
    )
    assert features.loc[
        window_days, f"consumption_rolling_mean_{window_days}"
    ] == pytest.approx(target.iloc[:window_days].mean())
    assert features.loc[
        window_days, f"consumption_rolling_mean_{window_days}"
    ] != pytest.approx(
        target.rolling(window_days, min_periods=window_days)
        .mean()
        .iloc[window_days]
    )


def test_target_change_and_trend_features_use_only_prior_values() -> None:
    features = build_forecasting_features(sample_daily())
    assert TARGET_TREND_COLUMNS == EXPECTED_TARGET_TREND_COLUMNS

    pd.testing.assert_series_equal(
        features["consumption_change_1d"],
        features["consumption_lag_1"] - features["consumption_lag_2"],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["consumption_same_week_change"],
        features["consumption_lag_7"] - features["consumption_lag_14"],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["consumption_recent_trend"],
        features["consumption_rolling_mean_7"]
        - features["consumption_rolling_mean_30"],
        check_names=False,
    )


def test_reporting_features_use_shifted_full_windows() -> None:
    daily = sample_daily()
    features = build_forecasting_features(daily)
    reporting = daily["raw_reporting_consumers"].astype("float64")
    assert REPORTING_FEATURE_COLUMNS == EXPECTED_REPORTING_FEATURE_COLUMNS

    pd.testing.assert_series_equal(
        features["reporting_consumers_lag_1"],
        reporting.shift(1),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["reporting_consumers_lag_7"],
        reporting.shift(7),
        check_names=False,
    )
    for window_days in (7, 30):
        expected = reporting.shift(1).rolling(
            window_days, min_periods=window_days
        ).mean()
        pd.testing.assert_series_equal(
            features[f"reporting_consumers_rolling_mean_{window_days}"],
            expected,
            check_names=False,
        )
    pd.testing.assert_series_equal(
        features["reporting_consumers_recent_trend"],
        features["reporting_consumers_rolling_mean_7"]
        - features["reporting_consumers_rolling_mean_30"],
        check_names=False,
    )


def test_past_weather_features_use_calendar_lags_and_shifted_full_window() -> None:
    periods = 16
    weather = sample_weather(periods)
    features = add_past_weather_features(
        build_forecasting_features(sample_daily(periods)), weather
    )
    temperature = weather["tavg"].astype("float64")
    heating = (18.0 - temperature).clip(lower=0)
    cooling = (temperature - 22.0).clip(lower=0)
    intensity = heating + cooling

    assert PAST_WEATHER_FEATURE_COLUMNS == EXPECTED_PAST_WEATHER_FEATURE_COLUMNS
    pd.testing.assert_series_equal(
        features["temperature_avg_lag_1_c"],
        temperature.shift(1),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["temperature_avg_lag_7_c"],
        temperature.shift(7),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["heating_degree_lag_1_c"],
        heating.shift(1),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["cooling_degree_lag_1_c"],
        cooling.shift(1),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["temperature_extreme_intensity_lag_1_c"],
        intensity.shift(1),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["temperature_extreme_intensity_lag_7_c"],
        intensity.shift(7),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["temperature_extreme_intensity_rolling_mean_7_c"],
        intensity.shift(1).rolling(7, min_periods=7).mean(),
        check_names=False,
    )
    assert features.loc[
        7, "temperature_extreme_intensity_rolling_mean_7_c"
    ] == pytest.approx(intensity.iloc[:7].mean())
    expected_available = features[list(PAST_WEATHER_FEATURE_COLUMNS)].notna().all(
        axis=1
    )
    pd.testing.assert_series_equal(
        features[PAST_WEATHER_AVAILABILITY_COLUMN],
        expected_available,
        check_names=False,
    )


def test_same_day_observed_weather_does_not_change_same_day_predictors() -> None:
    periods = 20
    row_index = 8
    base_features = build_forecasting_features(sample_daily(periods))
    weather = sample_weather(periods)
    original = add_past_weather_features(base_features, weather)

    changed_weather = weather.copy()
    changed_weather.loc[row_index, "tavg"] = 30.0
    rebuilt = add_past_weather_features(base_features, changed_weather)

    weather_output_columns = [
        *PAST_WEATHER_FEATURE_COLUMNS,
        PAST_WEATHER_AVAILABILITY_COLUMN,
    ]
    pd.testing.assert_frame_equal(
        original.loc[:row_index, weather_output_columns],
        rebuilt.loc[:row_index, weather_output_columns],
    )
    assert (
        original.loc[row_index + 1, "temperature_avg_lag_1_c"]
        != rebuilt.loc[row_index + 1, "temperature_avg_lag_1_c"]
    )
    assert (
        original.loc[
            row_index + 1, "temperature_extreme_intensity_lag_1_c"
        ]
        != rebuilt.loc[
            row_index + 1, "temperature_extreme_intensity_lag_1_c"
        ]
    )
    assert (
        original.loc[row_index + 7, "temperature_avg_lag_7_c"]
        != rebuilt.loc[row_index + 7, "temperature_avg_lag_7_c"]
    )
    assert (
        original.loc[row_index + 7, "temperature_extreme_intensity_lag_7_c"]
        != rebuilt.loc[row_index + 7, "temperature_extreme_intensity_lag_7_c"]
    )
    rolling_column = "temperature_extreme_intensity_rolling_mean_7_c"
    assert original.loc[row_index + 1 : row_index + 7, rolling_column].ne(
        rebuilt.loc[row_index + 1 : row_index + 7, rolling_column]
    ).all()
    assert (
        original.loc[row_index + 8, rolling_column]
        == rebuilt.loc[row_index + 8, rolling_column]
    )


def test_missing_weather_dates_and_values_preserve_forecasting_timeline() -> None:
    periods = 20
    base_features = build_forecasting_features(sample_daily(periods))
    weather = sample_weather(periods).drop(index=3).reset_index(drop=True)
    weather.loc[
        weather["date"].isin([pd.Timestamp("2023-01-06"), pd.Timestamp("2023-01-11")]),
        "tavg",
    ] = np.nan

    augmented = add_past_weather_features(base_features, weather)

    assert len(augmented) == len(base_features)
    pd.testing.assert_series_equal(augmented["date"], base_features["date"])
    assert pd.isna(augmented.loc[4, "temperature_avg_lag_1_c"])
    assert pd.isna(augmented.loc[6, "temperature_avg_lag_1_c"])
    assert pd.isna(
        augmented.loc[17, "temperature_extreme_intensity_rolling_mean_7_c"]
    )
    assert pd.notna(
        augmented.loc[18, "temperature_extreme_intensity_rolling_mean_7_c"]
    )
    assert not augmented.loc[17, PAST_WEATHER_AVAILABILITY_COLUMN]
    assert augmented.loc[18, PAST_WEATHER_AVAILABILITY_COLUMN]


def test_unsorted_weather_aligns_by_date_not_row_position() -> None:
    base_features = build_forecasting_features(sample_daily(periods=20))
    weather = sample_weather(periods=20)
    expected = add_past_weather_features(base_features, weather)
    shuffled = weather.sample(frac=1.0, random_state=42).reset_index(drop=True)

    actual = add_past_weather_features(base_features, shuffled)

    columns = [*PAST_WEATHER_FEATURE_COLUMNS, PAST_WEATHER_AVAILABILITY_COLUMN]
    pd.testing.assert_frame_equal(actual[columns], expected[columns])


def test_missing_temperature_min_and_max_do_not_hide_average_based_history() -> None:
    base_features = build_forecasting_features(sample_daily(periods=20))
    weather = sample_weather(periods=20)
    expected = add_past_weather_features(base_features, weather)
    weather.loc[[3, 8], ["tmin", "tmax"]] = np.nan

    actual = add_past_weather_features(base_features, weather)

    columns = [*PAST_WEATHER_FEATURE_COLUMNS, PAST_WEATHER_AVAILABILITY_COLUMN]
    pd.testing.assert_frame_equal(actual[columns], expected[columns])


@pytest.mark.parametrize("offset_days", [-40, 40])
def test_weather_outside_consumption_range_does_not_fill_history(
    offset_days: int,
) -> None:
    base_features = build_forecasting_features(sample_daily(periods=10))
    weather = sample_weather(periods=10)
    weather["date"] = weather["date"] + pd.Timedelta(days=offset_days)

    augmented = add_past_weather_features(base_features, weather)

    assert len(augmented) == len(base_features)
    pd.testing.assert_series_equal(augmented["date"], base_features["date"])
    assert augmented[list(PAST_WEATHER_FEATURE_COLUMNS)].isna().all().all()
    assert not augmented[PAST_WEATHER_AVAILABILITY_COLUMN].any()


def test_partial_weather_coverage_preserves_dates_and_recovers_readiness() -> None:
    base_features = build_forecasting_features(sample_daily(periods=20))
    weather = sample_weather(periods=20).iloc[3:17]

    augmented = add_past_weather_features(base_features, weather)

    assert len(augmented) == len(base_features)
    pd.testing.assert_series_equal(augmented["date"], base_features["date"])
    assert augmented.loc[:3, list(PAST_WEATHER_FEATURE_COLUMNS)].isna().all().all()
    assert augmented.loc[10, PAST_WEATHER_AVAILABILITY_COLUMN]
    assert augmented.loc[17, PAST_WEATHER_AVAILABILITY_COLUMN]
    assert not augmented.loc[18, PAST_WEATHER_AVAILABILITY_COLUMN]


def test_no_weather_preserves_base_training_contract_and_rows() -> None:
    features = build_forecasting_features(sample_daily(periods=40))
    training = build_baseline_training_dataset(features)

    assert features[list(PAST_WEATHER_FEATURE_COLUMNS)].isna().all().all()
    assert not features[PAST_WEATHER_AVAILABILITY_COLUMN].any()
    assert len(features) == 40
    assert len(training) == 10
    assert set(PAST_WEATHER_FEATURE_COLUMNS).isdisjoint(training.columns)


def test_weather_augmenter_rejects_time_of_day_in_forecasting_spine() -> None:
    features = build_forecasting_features(sample_daily(periods=10))
    features.loc[3, "date"] = features.loc[3, "date"] + pd.Timedelta(hours=12)

    with pytest.raises(ValueError, match="normalized to midnight"):
        add_past_weather_features(features, sample_weather(periods=10))


def test_same_day_target_and_reporting_changes_do_not_change_predictors() -> None:
    daily = sample_daily()
    row_index = 370
    original = build_forecasting_features(daily)

    changed = daily.copy()
    changed.loc[row_index, "total_consumption_raw_unit"] *= 100
    changed.loc[row_index, "raw_reporting_consumers"] *= 10
    rebuilt = build_forecasting_features(changed)

    past_only_columns = [
        *TARGET_LAG_COLUMNS,
        *TARGET_ROLLING_COLUMNS,
        *TARGET_TREND_COLUMNS,
        *REPORTING_FEATURE_COLUMNS,
    ]
    pd.testing.assert_series_equal(
        original.loc[row_index, past_only_columns],
        rebuilt.loc[row_index, past_only_columns],
    )
    assert (
        original.loc[row_index + 1, "consumption_lag_1"]
        != rebuilt.loc[row_index + 1, "consumption_lag_1"]
    )
    assert (
        original.loc[row_index + 1, "reporting_consumers_lag_1"]
        != rebuilt.loc[row_index + 1, "reporting_consumers_lag_1"]
    )


def test_feature_availability_flags_retain_early_rows() -> None:
    features = build_forecasting_features(sample_daily())
    assert SHORT_TERM_FEATURE_COLUMNS == EXPECTED_SHORT_TERM_FEATURE_COLUMNS
    expected_short_term = features[
        list(EXPECTED_SHORT_TERM_FEATURE_COLUMNS)
    ].notna().all(axis=1)
    expected_yearly = expected_short_term & features["consumption_lag_365"].notna()
    expected_baseline = features[
        list(EXPECTED_BASELINE_PREDICTOR_COLUMNS)
    ].notna().all(axis=1)

    pd.testing.assert_series_equal(
        features["has_complete_short_term_features"],
        expected_short_term,
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["has_complete_baseline_features"],
        expected_baseline,
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["has_complete_yearly_features"],
        expected_yearly,
        check_names=False,
    )
    assert len(features) == 400
    assert not features.loc[29, "has_complete_short_term_features"]
    assert features.loc[30, "has_complete_short_term_features"]
    assert features["has_complete_short_term_features"].sum() == 370
    assert features["has_complete_baseline_features"].sum() == 370
    assert not features.loc[364, "has_complete_yearly_features"]
    assert features.loc[365, "has_complete_yearly_features"]
    assert features["has_complete_yearly_features"].sum() == 35


def test_missing_and_duplicate_dates_are_rejected() -> None:
    daily = sample_daily()

    with pytest.raises(ValueError, match="missing calendar dates"):
        build_forecasting_features(daily.drop(index=10))

    duplicated = daily.copy()
    duplicated.loc[10, "date"] = duplicated.loc[9, "date"]
    with pytest.raises(ValueError, match="duplicate dates"):
        build_forecasting_features(duplicated)


def test_missing_target_is_rejected() -> None:
    daily = sample_daily()
    daily.loc[10, "total_consumption_raw_unit"] = np.nan

    with pytest.raises(ValueError, match="must not contain missing values"):
        build_forecasting_features(daily)


@pytest.mark.parametrize("infinite_target", [np.inf, -np.inf])
def test_infinite_target_is_rejected(infinite_target: float) -> None:
    daily = sample_daily()
    daily.loc[10, "total_consumption_raw_unit"] = infinite_target

    with pytest.raises(ValueError, match="must contain only finite values"):
        build_forecasting_features(daily)


def test_rows_date_range_and_source_columns_are_preserved_after_sorting() -> None:
    daily = sample_daily()
    shuffled = daily.sample(frac=1.0, random_state=42).reset_index(drop=True)
    features = build_forecasting_features(shuffled)

    assert len(features) == len(daily)
    assert features["date"].min() == daily["date"].min()
    assert features["date"].max() == daily["date"].max()
    assert features["date"].is_monotonic_increasing
    assert set(daily.columns).issubset(features.columns)
    pd.testing.assert_series_equal(
        features["custom_source_value"], daily["custom_source_value"]
    )


def test_quality_flags_map_source_counts_and_boolean_values() -> None:
    daily = sample_daily()
    daily["low_reporting_coverage_flag"] = "false"
    daily.loc[20, "negative_delta_count"] = 2
    daily.loc[21, "duplicate_key_rows"] = 3
    daily.loc[22, "long_gap_gt_7_count"] = 4
    daily.loc[23, "low_reporting_coverage_flag"] = "true"

    features = build_forecasting_features(daily)

    expected_true_rows = {
        "has_negative_delta": 20,
        "has_duplicate_key": 21,
        "has_long_gap_gt_7": 22,
        "has_low_reporting_coverage": 23,
    }
    for column, true_row in expected_true_rows.items():
        expected = pd.Series(False, index=features.index, name=column)
        expected.loc[true_row] = True
        pd.testing.assert_series_equal(features[column], expected)
        assert features[column].dtype == bool


def test_zero_reporting_counts_are_safe_and_same_day_ratios_are_omitted() -> None:
    daily = sample_daily()
    daily.loc[[0, 10, 20], "raw_reporting_consumers"] = 0
    features = build_forecasting_features(daily)
    reporting = daily["raw_reporting_consumers"].astype("float64")

    reporting_values = features[list(REPORTING_FEATURE_COLUMNS)].to_numpy()
    assert not np.isinf(reporting_values).any()
    pd.testing.assert_series_equal(
        features["reporting_consumers_lag_1"],
        reporting.shift(1),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["reporting_consumers_lag_7"],
        reporting.shift(7),
        check_names=False,
    )
    for window_days in (7, 30):
        expected = reporting.shift(1).rolling(
            window_days, min_periods=window_days
        ).mean()
        pd.testing.assert_series_equal(
            features[f"reporting_consumers_rolling_mean_{window_days}"],
            expected,
            check_names=False,
        )
    assert "consumption_per_reporting_consumer" not in features
    assert "reporting_coverage_index" not in features


def test_predictor_contract_excludes_current_day_and_eda_fields() -> None:
    features = build_forecasting_features(sample_daily())
    excluded = {
        "total_consumption_raw_unit",
        "raw_reporting_consumers",
        "negative_delta_count",
        "duplicate_key_rows",
        "long_gap_gt_7_count",
        "low_reporting_coverage_flag",
        "rolling_7d_average",
        "rolling_30d_average",
        "anomaly_baseline",
        "anomaly_score",
        "anomaly_type",
        "has_negative_delta",
        "has_duplicate_key",
        "has_long_gap_gt_7",
        "has_low_reporting_coverage",
        "consumption_per_reporting_consumer",
        "reporting_coverage_index",
        "consumption_segment",
        "contributing_consumers",
        "consumption_share",
        "temperature_avg_c",
        "temperature_min_c",
        "temperature_max_c",
        "heating_degree_c",
        "cooling_degree_c",
        "temperature_extreme_intensity_c",
        "temperature_30d_average_c",
        "temperature_deviation_from_30d_c",
        "temperature_band",
        "weather_available_flag",
        "consumption_deviation_from_30d_pct",
        "consumption_per_contributing_consumer",
    }

    assert LEAKAGE_SAFE_PREDICTOR_COLUMNS == EXPECTED_PREDICTOR_COLUMNS
    assert BASELINE_PREDICTOR_COLUMNS == EXPECTED_BASELINE_PREDICTOR_COLUMNS
    assert set(EXPECTED_PREDICTOR_COLUMNS).issubset(features.columns)
    assert set(LEAKAGE_SAFE_PREDICTOR_COLUMNS).isdisjoint(excluded)
    assert {"rolling_7d_average", "rolling_30d_average", "anomaly_type"}.isdisjoint(
        features.columns
    )


def test_baseline_training_dataset_has_complete_explicit_contract() -> None:
    features = build_forecasting_features(sample_daily(), holidays=sample_holidays())
    training = build_baseline_training_dataset(features)

    assert BASELINE_TRAINING_COLUMNS == (
        "date",
        "total_consumption_raw_unit",
        *EXPECTED_BASELINE_PREDICTOR_COLUMNS,
    )
    assert training.columns.tolist() == list(BASELINE_TRAINING_COLUMNS)
    assert len(training) == 370
    assert training["date"].min() == pd.Timestamp("2023-01-31")
    assert not training.drop(columns=["date"]).isna().any().any()


def test_weather_augmented_training_dataset_has_explicit_comparison_contract() -> None:
    features = add_past_weather_features(
        build_forecasting_features(sample_daily()), sample_weather()
    )

    training = build_weather_augmented_training_dataset(features)

    assert WEATHER_AUGMENTED_PREDICTOR_COLUMNS == (
        EXPECTED_WEATHER_AUGMENTED_PREDICTOR_COLUMNS
    )
    assert WEATHER_AUGMENTED_TRAINING_COLUMNS == (
        "date",
        "total_consumption_raw_unit",
        *EXPECTED_WEATHER_AUGMENTED_PREDICTOR_COLUMNS,
    )
    assert training.columns.tolist() == list(WEATHER_AUGMENTED_TRAINING_COLUMNS)
    assert len(training) == 370
    assert training["date"].min() == pd.Timestamp("2023-01-31")
    assert not training.drop(columns=["date"]).isna().any().any()


def test_weather_augmented_training_dataset_is_empty_without_weather() -> None:
    features = build_forecasting_features(sample_daily(periods=40))

    training = build_weather_augmented_training_dataset(features)

    assert training.empty
    assert training.columns.tolist() == list(WEATHER_AUGMENTED_TRAINING_COLUMNS)


def test_writer_uses_expected_processed_filename(tmp_path: Path) -> None:
    features = add_past_weather_features(
        build_forecasting_features(sample_daily(periods=40)), sample_weather(periods=40)
    )

    write_forecasting_features(features, tmp_path)

    output_path = tmp_path / "daily_forecasting_features.csv"
    assert output_path.is_file()
    saved = pd.read_csv(output_path, parse_dates=["date"])
    assert saved.shape == features.shape
    assert saved.columns.tolist() == features.columns.tolist()
    assert saved["date"].min() == features["date"].min()
    assert saved["date"].max() == features["date"].max()
    assert saved["temperature_avg_lag_1_c"].notna().sum() == 39
    assert saved["temperature_extreme_intensity_rolling_mean_7_c"].notna().sum() == 33

    training_path = tmp_path / "baseline_training_dataset.csv"
    assert training_path.is_file()
    saved_training = pd.read_csv(training_path, parse_dates=["date"])
    expected_training = build_baseline_training_dataset(features)
    assert saved_training.shape == expected_training.shape
    assert saved_training.columns.tolist() == expected_training.columns.tolist()
    assert set(PAST_WEATHER_FEATURE_COLUMNS).isdisjoint(saved_training.columns)

    weather_training_path = tmp_path / "weather_augmented_training_dataset.csv"
    assert weather_training_path.is_file()
    saved_weather_training = pd.read_csv(
        weather_training_path, parse_dates=["date"]
    )
    expected_weather_training = build_weather_augmented_training_dataset(features)
    assert saved_weather_training.shape == expected_weather_training.shape
    assert saved_weather_training.columns.tolist() == list(
        WEATHER_AUGMENTED_TRAINING_COLUMNS
    )
