from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_analysis.weekly_forecasting import (
    BASELINE_AVAILABILITY_COLUMN,
    DAILY_TARGET_COLUMN,
    DATE_COLUMN,
    FORECAST_ORIGIN_COLUMN,
    REQUIRED_INPUT_COLUMNS,
    TARGET_END_COLUMN,
    TARGET_START_COLUMN,
    WEEKLY_BASELINE_RULE_COLUMNS,
    WEEKLY_DATASET_COLUMNS,
    WEEKLY_TARGET_COLUMN,
    build_weekly_forecasting_dataset,
    validate_weekly_forecasting_input,
)


def _daily_data(rows: int = 42) -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.date_range("2024-01-01", periods=rows, freq="D"),
            DAILY_TARGET_COLUMN: np.arange(1, rows + 1, dtype="float64"),
            BASELINE_AVAILABILITY_COLUMN: True,
        }
    )


def test_constants_define_exact_input_rules_and_output_schema() -> None:
    assert REQUIRED_INPUT_COLUMNS == (
        "date",
        "total_consumption_raw_unit",
        "has_complete_baseline_features",
    )
    assert WEEKLY_BASELINE_RULE_COLUMNS == (
        ("previous_7_day_total", "previous_7_day_total_raw_unit"),
        (
            "previous_14_to_8_day_total",
            "previous_14_to_8_day_total_raw_unit",
        ),
        ("previous_4_week_mean_total", "previous_4_week_mean_total_raw_unit"),
    )
    assert WEEKLY_DATASET_COLUMNS == (
        "forecast_origin_date",
        "target_start_date",
        "target_end_date",
        "target_7_day_total_raw_unit",
        "previous_7_day_total_raw_unit",
        "previous_14_to_8_day_total_raw_unit",
        "previous_4_week_mean_total_raw_unit",
    )


def test_weekly_windows_and_dates_match_exact_contract() -> None:
    result = build_weekly_forecasting_dataset(_daily_data(rows=35))

    assert len(result) == 1
    row = result.iloc[0]
    assert row[FORECAST_ORIGIN_COLUMN] == pd.Timestamp("2024-01-28")
    assert row[TARGET_START_COLUMN] == pd.Timestamp("2024-01-29")
    assert row[TARGET_END_COLUMN] == pd.Timestamp("2024-02-04")
    assert row[WEEKLY_TARGET_COLUMN] == pytest.approx(sum(range(29, 36)))
    assert row["previous_7_day_total_raw_unit"] == pytest.approx(
        sum(range(22, 29))
    )
    assert row["previous_14_to_8_day_total_raw_unit"] == pytest.approx(
        sum(range(15, 22))
    )
    expected_four_week_mean = np.mean(
        [
            sum(range(22, 29)),
            sum(range(15, 22)),
            sum(range(8, 15)),
            sum(range(1, 8)),
        ]
    )
    assert row["previous_4_week_mean_total_raw_unit"] == pytest.approx(
        expected_four_week_mean
    )


def test_output_origins_are_unique_ascending_consecutive_and_schema_is_stable() -> None:
    result = build_weekly_forecasting_dataset(_daily_data())

    assert tuple(result.columns) == WEEKLY_DATASET_COLUMNS
    assert len(result) == 8
    assert result[FORECAST_ORIGIN_COLUMN].is_unique
    assert result[FORECAST_ORIGIN_COLUMN].is_monotonic_increasing
    assert result[FORECAST_ORIGIN_COLUMN].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all()
    assert result[TARGET_START_COLUMN].eq(
        result[FORECAST_ORIGIN_COLUMN] + pd.Timedelta(days=1)
    ).all()
    assert result[TARGET_END_COLUMN].eq(
        result[TARGET_START_COLUMN] + pd.Timedelta(days=6)
    ).all()
    assert np.isfinite(
        result.iloc[:, 3:].to_numpy(dtype="float64")
    ).all()


def test_availability_is_checked_on_target_start_only() -> None:
    daily = _daily_data(rows=35)
    daily[BASELINE_AVAILABILITY_COLUMN] = False
    daily.loc[28, BASELINE_AVAILABILITY_COLUMN] = True

    result = build_weekly_forecasting_dataset(daily)

    assert len(result) == 1
    assert result.loc[0, TARGET_START_COLUMN] == daily.loc[28, DATE_COLUMN]


@pytest.mark.parametrize(
    "representation",
    [True, 1, 1.0, "true", " TRUE ", "1"],
)
def test_availability_accepts_only_explicit_true_representations(
    representation: object,
) -> None:
    daily = _daily_data(rows=35)
    daily[BASELINE_AVAILABILITY_COLUMN] = representation

    result = build_weekly_forecasting_dataset(daily)

    assert len(result) == 1


def test_availability_accepts_mixed_explicit_representations() -> None:
    daily = _daily_data(rows=35)
    representations = [True, 1, 1.0, "true", " TRUE ", "1"]
    daily[BASELINE_AVAILABILITY_COLUMN] = [
        representations[index % len(representations)]
        for index in range(len(daily))
    ]

    result = build_weekly_forecasting_dataset(daily)

    assert len(result) == 1


@pytest.mark.parametrize(
    "representation",
    [False, 0, 0.0, "false", " FALSE ", "0"],
)
def test_availability_accepts_explicit_false_representations(
    representation: object,
) -> None:
    daily = _daily_data(rows=36)
    if isinstance(representation, str):
        daily[BASELINE_AVAILABILITY_COLUMN] = "true"
    elif isinstance(representation, float):
        daily[BASELINE_AVAILABILITY_COLUMN] = 1.0
    elif isinstance(representation, int) and not isinstance(representation, bool):
        daily[BASELINE_AVAILABILITY_COLUMN] = 1
    daily.loc[28, BASELINE_AVAILABILITY_COLUMN] = representation

    result = build_weekly_forecasting_dataset(daily)

    assert len(result) == 1
    assert result.loc[0, TARGET_START_COLUMN] == daily.loc[29, DATE_COLUMN]


@pytest.mark.parametrize("bad_value", [None, np.nan, 2, -1, "yes", "", "unknown"])
def test_availability_rejects_missing_or_ambiguous_values(
    bad_value: object,
) -> None:
    invalid = _daily_data()
    invalid[BASELINE_AVAILABILITY_COLUMN] = invalid[
        BASELINE_AVAILABILITY_COLUMN
    ].astype(object)
    invalid.loc[10, BASELINE_AVAILABILITY_COLUMN] = bad_value

    with pytest.raises(ValueError, match="availability|boolean|missing"):
        validate_weekly_forecasting_input(invalid)


def test_availability_is_applied_after_full_spine_windows() -> None:
    daily = _daily_data(rows=35)
    daily.loc[:27, BASELINE_AVAILABILITY_COLUMN] = False

    result = build_weekly_forecasting_dataset(daily)

    assert result.loc[0, "previous_4_week_mean_total_raw_unit"] == pytest.approx(
        101.5
    )


def test_internal_availability_gap_is_rejected() -> None:
    daily = _daily_data()
    daily.loc[31, BASELINE_AVAILABILITY_COLUMN] = False

    with pytest.raises(ValueError, match="origins must be consecutive"):
        build_weekly_forecasting_dataset(daily)


def test_future_target_change_does_not_change_same_origin_predictions() -> None:
    daily = _daily_data(rows=35)
    original = build_weekly_forecasting_dataset(daily)
    changed = daily.copy()
    changed.loc[31, DAILY_TARGET_COLUMN] = 10_000.0

    rebuilt = build_weekly_forecasting_dataset(changed)

    prediction_columns = [column for _, column in WEEKLY_BASELINE_RULE_COLUMNS]
    pd.testing.assert_series_equal(
        original.loc[0, prediction_columns],
        rebuilt.loc[0, prediction_columns],
    )
    assert (
        original.loc[0, WEEKLY_TARGET_COLUMN]
        != rebuilt.loc[0, WEEKLY_TARGET_COLUMN]
    )


def test_input_is_not_mutated() -> None:
    daily = _daily_data()
    original = daily.copy(deep=True)

    build_weekly_forecasting_dataset(daily)

    pd.testing.assert_frame_equal(daily, original)


@pytest.mark.parametrize("missing_column", REQUIRED_INPUT_COLUMNS)
def test_validation_rejects_missing_required_columns(missing_column: str) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_weekly_forecasting_input(
            _daily_data().drop(columns=missing_column)
        )


def test_validation_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        validate_weekly_forecasting_input(
            pd.DataFrame(columns=REQUIRED_INPUT_COLUMNS)
        )


@pytest.mark.parametrize("bad_date", ["not-a-date", None, pd.NaT])
def test_validation_rejects_invalid_or_missing_dates(bad_date: object) -> None:
    invalid = _daily_data()
    invalid[DATE_COLUMN] = invalid[DATE_COLUMN].astype(object)
    invalid.loc[10, DATE_COLUMN] = bad_date

    with pytest.raises(ValueError, match="dates"):
        validate_weekly_forecasting_input(invalid)


def test_validation_rejects_time_of_day_values() -> None:
    invalid = _daily_data()
    invalid.loc[10, DATE_COLUMN] += pd.Timedelta(hours=1)

    with pytest.raises(ValueError, match="time-of-day"):
        validate_weekly_forecasting_input(invalid)


def test_validation_rejects_timezone_aware_dates() -> None:
    invalid = _daily_data()
    invalid[DATE_COLUMN] = invalid[DATE_COLUMN].dt.tz_localize("UTC")

    with pytest.raises(ValueError, match="timezone-naive"):
        validate_weekly_forecasting_input(invalid)


def test_validation_rejects_mixed_timezone_awareness() -> None:
    invalid = _daily_data()
    invalid[DATE_COLUMN] = invalid[DATE_COLUMN].astype(object)
    invalid.loc[10, DATE_COLUMN] = pd.Timestamp(
        "2024-01-11", tz="Asia/Tashkent"
    )

    with pytest.raises(ValueError, match="timezone-naive"):
        validate_weekly_forecasting_input(invalid)


def test_validation_rejects_duplicate_dates() -> None:
    invalid = _daily_data()
    invalid.loc[10, DATE_COLUMN] = invalid.loc[9, DATE_COLUMN]

    with pytest.raises(ValueError, match="duplicates"):
        validate_weekly_forecasting_input(invalid)


def test_validation_rejects_unsorted_dates_without_reordering() -> None:
    invalid = _daily_data()
    invalid.loc[[10, 11], DATE_COLUMN] = invalid.loc[
        [11, 10], DATE_COLUMN
    ].to_numpy()
    original_order = invalid[DATE_COLUMN].copy()

    with pytest.raises(ValueError, match="strictly ascending"):
        validate_weekly_forecasting_input(invalid)

    pd.testing.assert_series_equal(invalid[DATE_COLUMN], original_order)


def test_validation_rejects_missing_calendar_days() -> None:
    invalid = _daily_data().drop(index=10).reset_index(drop=True)

    with pytest.raises(ValueError, match="consecutive calendar days"):
        validate_weekly_forecasting_input(invalid)


@pytest.mark.parametrize(
    "bad_value",
    ["not-numeric", True, np.nan, np.inf, -np.inf],
)
def test_validation_rejects_invalid_daily_targets(bad_value: object) -> None:
    invalid = _daily_data()
    invalid[DAILY_TARGET_COLUMN] = invalid[DAILY_TARGET_COLUMN].astype(object)
    invalid.loc[10, DAILY_TARGET_COLUMN] = bad_value

    with pytest.raises(ValueError, match="numeric|finite"):
        validate_weekly_forecasting_input(invalid)


def test_zero_daily_targets_remain_valid() -> None:
    daily = _daily_data(rows=35)
    daily.loc[28:34, DAILY_TARGET_COLUMN] = 0.0

    result = build_weekly_forecasting_dataset(daily)

    assert result.loc[0, WEEKLY_TARGET_COLUMN] == 0.0


def test_insufficient_history_or_future_rows_are_rejected() -> None:
    with pytest.raises(ValueError, match="No eligible weekly forecast origins"):
        build_weekly_forecasting_dataset(_daily_data(rows=34))


def test_windows_cross_month_and_year_boundaries_by_calendar_day() -> None:
    daily = _daily_data(rows=35)
    daily[DATE_COLUMN] = pd.date_range("2023-12-04", periods=35, freq="D")

    result = build_weekly_forecasting_dataset(daily)

    assert result.loc[0, FORECAST_ORIGIN_COLUMN] == pd.Timestamp("2023-12-31")
    assert result.loc[0, TARGET_START_COLUMN] == pd.Timestamp("2024-01-01")
    assert result.loc[0, TARGET_END_COLUMN] == pd.Timestamp("2024-01-07")


def test_expected_three_year_daily_contract_builds_1060_eligible_origins() -> None:
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    daily = pd.DataFrame(
        {
            DATE_COLUMN: dates,
            DAILY_TARGET_COLUMN: np.arange(1, len(dates) + 1, dtype=float),
            BASELINE_AVAILABILITY_COLUMN: dates >= pd.Timestamp("2022-01-31"),
        }
    )

    result = build_weekly_forecasting_dataset(daily)

    assert len(result) == 1_060
    assert result[FORECAST_ORIGIN_COLUMN].iloc[0] == pd.Timestamp("2022-01-30")
    assert result[FORECAST_ORIGIN_COLUMN].iloc[-1] == pd.Timestamp("2024-12-24")
