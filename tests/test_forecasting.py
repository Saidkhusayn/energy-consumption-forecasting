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
    REPORTING_FEATURE_COLUMNS,
    SHORT_TERM_FEATURE_COLUMNS,
    TARGET_LAG_COLUMNS,
    TARGET_ROLLING_COLUMNS,
    TARGET_TREND_COLUMNS,
    build_baseline_training_dataset,
    build_forecasting_features,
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


def test_writer_uses_expected_processed_filename(tmp_path: Path) -> None:
    features = build_forecasting_features(sample_daily(periods=40))

    write_forecasting_features(features, tmp_path)

    output_path = tmp_path / "daily_forecasting_features.csv"
    assert output_path.is_file()
    saved = pd.read_csv(output_path, parse_dates=["date"])
    assert saved.shape == features.shape
    assert saved.columns.tolist() == features.columns.tolist()
    assert saved["date"].min() == features["date"].min()
    assert saved["date"].max() == features["date"].max()

    training_path = tmp_path / "baseline_training_dataset.csv"
    assert training_path.is_file()
    saved_training = pd.read_csv(training_path, parse_dates=["date"])
    expected_training = build_baseline_training_dataset(features)
    assert saved_training.shape == expected_training.shape
    assert saved_training.columns.tolist() == expected_training.columns.tolist()
