"""Tests for the enhanced daily forecasting feature builder."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from build_daily_features import (
    SHORT_TERM_FEATURE_COLUMNS,
    build_daily_features,
    load_and_validate_daily_data,
)


class BuildDailyFeaturesTests(unittest.TestCase):
    """Exercise feature calculations using only temporary synthetic CSV files."""

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.temp_path = Path(self.temporary_directory.name)

        row_count = 400
        row_numbers = np.arange(row_count, dtype="float64")
        self.daily = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=row_count, freq="D"),
                "total_consumption_raw_unit": np.square(row_numbers + 1.0),
                "intervals_contributing": np.arange(row_count, dtype="int64") + 500,
                "zero_delta_intervals_contributing": np.arange(
                    row_count, dtype="int64"
                )
                % 11,
                "raw_reading_rows": np.arange(row_count, dtype="int64") + 1_000,
                "raw_reporting_consumers": np.square(row_numbers % 29) + 100.0,
                "negative_delta_count": np.zeros(row_count, dtype="int64"),
                "duplicate_key_rows": np.zeros(row_count, dtype="int64"),
                "long_gap_gt_7_count": np.zeros(row_count, dtype="int64"),
                "total_consumption_kwh_if_raw_is_wh": np.square(
                    row_numbers + 1.0
                )
                / 1_000.0,
                "low_reporting_coverage_flag": np.zeros(row_count, dtype=bool),
                "custom_original_column": np.arange(row_count, dtype="int64") * 3,
            }
        )

    def _write_csv(self, daily: pd.DataFrame, name: str = "daily.csv") -> Path:
        path = self.temp_path / name
        daily.to_csv(path, index=False)
        return path

    def _build_from_csv(self, daily: pd.DataFrame | None = None) -> pd.DataFrame:
        source = self.daily if daily is None else daily
        path = self._write_csv(source)
        loaded = load_and_validate_daily_data(path)
        return build_daily_features(loaded)

    def test_calendar_features_for_known_dates(self) -> None:
        features = self._build_from_csv()

        sunday = features.loc[features["date"].eq(pd.Timestamp("2023-01-01"))].iloc[0]
        self.assertEqual(int(sunday["year"]), 2023)
        self.assertEqual(int(sunday["quarter"]), 1)
        self.assertEqual(int(sunday["month"]), 1)
        self.assertEqual(int(sunday["day_of_month"]), 1)
        self.assertEqual(int(sunday["day_of_week"]), 6)
        self.assertEqual(int(sunday["day_of_year"]), 1)
        self.assertEqual(int(sunday["week_of_year"]), 52)
        self.assertTrue(bool(sunday["is_weekend"]))

        monday = features.loc[features["date"].eq(pd.Timestamp("2023-01-02"))].iloc[0]
        self.assertEqual(int(monday["day_of_week"]), 0)
        self.assertEqual(int(monday["week_of_year"]), 1)
        self.assertFalse(bool(monday["is_weekend"]))
        self.assertEqual(features["is_weekend"].dtype, bool)

    def test_target_lags_use_exact_calendar_rows(self) -> None:
        features = self._build_from_csv()
        target = self.daily["total_consumption_raw_unit"]

        for lag_days in (1, 7, 14, 30, 365):
            row_index = lag_days + 3
            self.assertEqual(
                features.loc[row_index, f"consumption_lag_{lag_days}"],
                target.iloc[row_index - lag_days],
            )

    def test_rolling_means_exclude_current_day(self) -> None:
        features = self._build_from_csv()
        target = self.daily["total_consumption_raw_unit"]

        self.assertTrue(pd.isna(features.loc[6, "consumption_rolling_mean_7"]))
        self.assertTrue(pd.isna(features.loc[29, "consumption_rolling_mean_30"]))
        self.assertAlmostEqual(
            features.loc[7, "consumption_rolling_mean_7"],
            target.iloc[0:7].mean(),
        )
        self.assertNotAlmostEqual(
            features.loc[7, "consumption_rolling_mean_7"],
            target.iloc[1:8].mean(),
        )
        self.assertAlmostEqual(
            features.loc[30, "consumption_rolling_mean_30"],
            target.iloc[0:30].mean(),
        )

    def test_rolling_standard_deviations_exclude_current_day(self) -> None:
        features = self._build_from_csv()
        target = self.daily["total_consumption_raw_unit"]

        self.assertTrue(pd.isna(features.loc[6, "consumption_rolling_std_7"]))
        self.assertTrue(pd.isna(features.loc[29, "consumption_rolling_std_30"]))
        self.assertAlmostEqual(
            features.loc[7, "consumption_rolling_std_7"],
            target.iloc[0:7].std(),
        )
        self.assertNotAlmostEqual(
            features.loc[7, "consumption_rolling_std_7"],
            target.iloc[1:8].std(),
        )
        self.assertAlmostEqual(
            features.loc[30, "consumption_rolling_std_30"],
            target.iloc[0:30].std(),
        )

    def test_reporting_features_are_shifted(self) -> None:
        features = self._build_from_csv()
        reporting = self.daily["raw_reporting_consumers"]

        self.assertTrue(
            pd.isna(features.loc[6, "reporting_consumers_rolling_mean_7"])
        )
        self.assertTrue(
            pd.isna(features.loc[29, "reporting_consumers_rolling_mean_30"])
        )
        self.assertEqual(features.loc[8, "reporting_consumers_lag_1"], reporting.iloc[7])
        self.assertEqual(features.loc[8, "reporting_consumers_lag_7"], reporting.iloc[1])
        self.assertAlmostEqual(
            features.loc[7, "reporting_consumers_rolling_mean_7"],
            reporting.iloc[0:7].mean(),
        )
        self.assertNotAlmostEqual(
            features.loc[7, "reporting_consumers_rolling_mean_7"],
            reporting.iloc[1:8].mean(),
        )
        self.assertAlmostEqual(
            features.loc[30, "reporting_consumers_rolling_mean_30"],
            reporting.iloc[0:30].mean(),
        )

    def test_zero_reporting_consumers_produce_nan_not_infinity(self) -> None:
        daily = self.daily.copy()
        daily.loc[10, "raw_reporting_consumers"] = 0
        features = self._build_from_csv(daily)

        ratio = features["consumption_per_reporting_consumer"]
        self.assertTrue(pd.isna(ratio.iloc[10]))
        self.assertFalse(np.isinf(ratio.to_numpy()).any())

    def test_duplicate_dates_raise_clear_error(self) -> None:
        daily = self.daily.copy()
        daily.loc[10, "date"] = daily.loc[9, "date"]
        path = self._write_csv(daily, "duplicate.csv")

        with self.assertRaisesRegex(ValueError, "duplicate dates"):
            load_and_validate_daily_data(path)

    def test_missing_calendar_dates_raise_clear_error(self) -> None:
        daily = self.daily.drop(index=10)
        path = self._write_csv(daily, "missing_date.csv")

        with self.assertRaisesRegex(ValueError, "missing calendar dates"):
            load_and_validate_daily_data(path)

    def test_complete_feature_flags_change_only_when_all_inputs_exist(self) -> None:
        features = self._build_from_csv()

        expected_short_term = features[list(SHORT_TERM_FEATURE_COLUMNS)].notna().all(axis=1)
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

        self.assertFalse(features.loc[29, "has_complete_short_term_features"])
        self.assertTrue(features.loc[30, "has_complete_short_term_features"])
        self.assertTrue(features.loc[30:, "has_complete_short_term_features"].all())
        self.assertFalse(features.loc[364, "has_complete_yearly_features"])
        self.assertTrue(features.loc[365, "has_complete_yearly_features"])
        self.assertTrue(features.loc[365:, "has_complete_yearly_features"].all())

    def test_target_coverage_index_and_anomaly_flags_follow_sources(self) -> None:
        daily = self.daily.copy()
        daily.loc[20, "negative_delta_count"] = 2
        daily.loc[20, "duplicate_key_rows"] = 3
        daily.loc[20, "long_gap_gt_7_count"] = 4
        daily.loc[20, "low_reporting_coverage_flag"] = True
        features = self._build_from_csv(daily)

        pd.testing.assert_series_equal(
            features["target_consumption"],
            features["total_consumption_raw_unit"],
            check_names=False,
        )
        expected_coverage = (
            features["raw_reporting_consumers"]
            / features["raw_reporting_consumers"].median()
        )
        np.testing.assert_allclose(
            features["reporting_coverage_index"],
            expected_coverage,
            rtol=0,
            atol=0,
        )

        anomaly_columns = [
            "has_negative_delta",
            "has_duplicate_key",
            "has_long_gap_gt_7",
            "has_low_reporting_coverage",
        ]
        self.assertTrue(features.loc[20, anomaly_columns].all())
        self.assertFalse(features.loc[19, anomaly_columns].any())
        for column in anomaly_columns:
            self.assertEqual(features[column].dtype, bool)

    def test_rows_range_and_original_columns_are_preserved_after_sorting(self) -> None:
        shuffled = self.daily.sample(frac=1.0, random_state=42).reset_index(drop=True)
        features = self._build_from_csv(shuffled)

        self.assertEqual(len(features), len(self.daily))
        self.assertEqual(features["date"].min(), self.daily["date"].min())
        self.assertEqual(features["date"].max(), self.daily["date"].max())
        self.assertTrue(features["date"].is_monotonic_increasing)
        for column in self.daily.columns:
            self.assertIn(column, features.columns)
        pd.testing.assert_series_equal(
            features["custom_original_column"],
            self.daily["custom_original_column"],
            check_names=True,
        )

    def test_missing_anomaly_source_column_raises_clear_error(self) -> None:
        daily = self.daily.drop(columns=["negative_delta_count"])
        path = self._write_csv(daily, "missing_anomaly.csv")

        with self.assertRaisesRegex(ValueError, "negative_delta_count"):
            load_and_validate_daily_data(path)


if __name__ == "__main__":
    unittest.main()
