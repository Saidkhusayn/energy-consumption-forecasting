from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_analysis.forecasting import (
    CALENDAR_COLUMNS,
    DERIVED_QUALITY_COLUMNS,
    LEAKAGE_SAFE_PREDICTOR_COLUMNS,
    REPORTING_FEATURE_COLUMNS,
    SHORT_TERM_FEATURE_COLUMNS,
    TARGET_LAG_COLUMNS,
    TARGET_ROLLING_COLUMNS,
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
EXPECTED_SHORT_TERM_FEATURE_COLUMNS = (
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
EXPECTED_PREDICTOR_COLUMNS = (
    *EXPECTED_CALENDAR_COLUMNS,
    "consumption_lag_1",
    "consumption_lag_7",
    "consumption_lag_14",
    "consumption_lag_30",
    "consumption_lag_365",
    "consumption_rolling_mean_7",
    "consumption_rolling_mean_30",
    "consumption_rolling_std_7",
    "consumption_rolling_std_30",
    "reporting_consumers_lag_1",
    "reporting_consumers_lag_7",
    "reporting_consumers_rolling_mean_7",
    "reporting_consumers_rolling_mean_30",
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


def test_existing_calendar_columns_are_recomputed_without_duplicates() -> None:
    daily = sample_daily()
    for column in CALENDAR_COLUMNS:
        daily[column] = -1

    features = build_forecasting_features(daily)
    expected = build_forecasting_features(sample_daily())

    for column in CALENDAR_COLUMNS:
        assert features.columns.tolist().count(column) == 1
        pd.testing.assert_series_equal(features[column], expected[column])


@pytest.mark.parametrize("lag_days", [1, 7, 14, 30, 365])
def test_target_lags_use_prior_calendar_days(lag_days: int) -> None:
    daily = sample_daily()
    features = build_forecasting_features(daily)
    expected = daily["total_consumption_raw_unit"].shift(lag_days)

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

    pd.testing.assert_series_equal(
        features[f"consumption_rolling_mean_{window_days}"],
        expected_rolling.mean(),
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


def test_reporting_features_use_shifted_full_windows() -> None:
    daily = sample_daily()
    features = build_forecasting_features(daily)
    reporting = daily["raw_reporting_consumers"].astype("float64")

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

    pd.testing.assert_series_equal(
        features["has_complete_short_term_features"],
        expected_short_term,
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
    assert set(EXPECTED_PREDICTOR_COLUMNS).issubset(features.columns)
    assert set(LEAKAGE_SAFE_PREDICTOR_COLUMNS).isdisjoint(excluded)
    assert {"rolling_7d_average", "rolling_30d_average", "anomaly_type"}.isdisjoint(
        features.columns
    )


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
