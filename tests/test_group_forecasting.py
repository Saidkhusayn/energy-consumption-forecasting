from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

import energy_analysis.group_forecasting as group
from energy_analysis.group_forecasting import (
    EVALUATION_WINDOW_COLUMNS,
    FOLD_METRIC_COLUMNS,
    GROUP_OUTPUT_FILENAMES,
    GROUP_PREDICTOR_COLUMNS,
    MODELING_TABLE_COLUMNS,
    MODEL_ORDER,
    PREDICTION_COLUMNS,
    RUN_MANIFEST_COLUMNS,
    SEGMENT_ORDER,
    SELECTED_PREDICTION_COLUMNS,
    SELECTED_SERIES_METRIC_COLUMNS,
    SELECTION_COLUMNS,
    SERIES_ORDER,
    SUMMARY_METRIC_COLUMNS,
    SYSTEM_COMPARISON_METRIC_COLUMNS,
    SYSTEM_COMPARISON_PREDICTION_COLUMNS,
    GroupForecastingConfig,
    build_group_estimator,
    build_group_evaluation_windows,
    build_group_forecasting_modeling_table,
    build_system_group_comparison,
    calculate_group_metrics,
    evaluate_group_forecasts,
    select_group_models,
    validate_group_forecasting_config,
    validate_group_forecasting_inputs,
    validate_group_forecasting_modeling_table,
    write_group_forecasting_outputs,
)


def synthetic_group_inputs(
    rows: int = 900,
    *,
    start: str = "2019-04-17",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range(start, periods=rows, freq="D")
    position = np.arange(rows, dtype=float)
    low = (
        18_000_000
        + 4_000 * position
        + 1_200_000 * np.sin(2 * np.pi * position / 7)
        + 300_000 * np.sin(2 * np.pi * position / 365.2425)
    )
    medium = (
        32_000_000
        + 7_000 * position
        + 2_100_000 * np.sin(2 * np.pi * position / 7 + 0.3)
        + 700_000 * np.sin(2 * np.pi * position / 365.2425)
    )
    high = (
        51_000_000
        + 11_000 * position
        + 3_800_000 * np.sin(2 * np.pi * position / 7 + 0.7)
        + 1_300_000 * np.sin(2 * np.pi * position / 365.2425)
    )
    system = pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": low + medium + high,
            "ignored_system_field": position,
        }
    )
    segments = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates,
                    "consumption_segment": segment,
                    "total_consumption_raw_unit": values,
                    "contributing_consumers": 10 + position % 5,
                }
            )
            for segment, values in zip(
                SEGMENT_ORDER,
                (low, medium, high),
                strict=True,
            )
        ],
        ignore_index=True,
    )
    return system, segments


def compact_config() -> GroupForecastingConfig:
    return GroupForecastingConfig(
        reused_audit_fraction=0.20,
        seasonal_backtests=3,
        minimum_training_days=180,
    )


@pytest.fixture(scope="module")
def compact_artifacts():
    system, segments = synthetic_group_inputs()
    return evaluate_group_forecasts(system, segments, compact_config())


def _development_summary(
    maes_by_series: dict[str, tuple[float, float, float]],
) -> pd.DataFrame:
    rows = []
    for series_name in SERIES_ORDER:
        maes = maes_by_series[series_name]
        for model_name, mae in zip(MODEL_ORDER, maes, strict=True):
            rows.append(
                {
                    "evaluation_scope": "development",
                    "series": series_name,
                    "series_label": group.SERIES_LABELS[series_name],
                    "model": model_name,
                    "candidate_role": (
                        "fixed_baseline"
                        if model_name == "previous_day_persistence"
                        else "trained_candidate"
                    ),
                    "windows": 3,
                    "prediction_rows": 90,
                    "mae_raw_unit": mae,
                    "rmse_raw_unit": mae * 1.2,
                    "mape_percent": mae / 10,
                    "wape_percent": mae / 11,
                    "mean_error_raw_unit": -mae / 5,
                    "r2": 0.8,
                    "mape_rows_used": 90,
                    "mape_zero_actual_rows_excluded": 0,
                    "negative_prediction_rows": 0,
                }
            )
    return pd.DataFrame(rows, columns=SUMMARY_METRIC_COLUMNS)


def _independent_prediction_metrics(
    predictions: pd.DataFrame,
) -> dict[str, float | int]:
    """Reproduce metrics without calling the production metric helper."""

    actual = predictions["actual_consumption_raw_unit"].to_numpy(dtype=float)
    predicted = predictions[
        "predicted_consumption_raw_unit"
    ].to_numpy(dtype=float)
    error = predicted - actual
    absolute_error = np.abs(error)
    mape_eligible = actual != 0
    denominator = float(np.abs(actual).sum())
    return {
        "prediction_rows": len(predictions),
        "mae_raw_unit": float(absolute_error.mean()),
        "rmse_raw_unit": float(np.sqrt(np.square(error).mean())),
        "mape_percent": (
            float(
                np.mean(
                    absolute_error[mape_eligible]
                    / np.abs(actual[mape_eligible])
                )
                * 100
            )
            if mape_eligible.any()
            else float("nan")
        ),
        "wape_percent": (
            float(absolute_error.sum() / denominator * 100)
            if denominator
            else float("nan")
        ),
        "mean_error_raw_unit": float(error.mean()),
        "r2": (
            float(r2_score(actual, predicted))
            if len(predictions) >= 2
            else float("nan")
        ),
        "mape_rows_used": int(mape_eligible.sum()),
        "mape_zero_actual_rows_excluded": int((~mape_eligible).sum()),
        "negative_prediction_rows": int((predicted < 0).sum()),
    }


def _assert_metric_record(
    record: pd.Series,
    predictions: pd.DataFrame,
    *,
    include_counts: bool,
) -> None:
    expected = _independent_prediction_metrics(predictions)
    fields = [
        "prediction_rows",
        "mae_raw_unit",
        "rmse_raw_unit",
        "mape_percent",
        "wape_percent",
        "mean_error_raw_unit",
        "r2",
    ]
    if include_counts:
        fields.extend(
            [
                "mape_rows_used",
                "mape_zero_actual_rows_excluded",
                "negative_prediction_rows",
            ]
        )
    for field in fields:
        expected_value = expected[field]
        if isinstance(expected_value, float) and np.isnan(expected_value):
            assert pd.isna(record[field]), field
        elif isinstance(expected_value, int):
            assert int(record[field]) == expected_value, field
        else:
            assert float(record[field]) == pytest.approx(expected_value), field


def test_valid_inputs_return_only_aggregate_contract_columns() -> None:
    system_source, segment_source = synthetic_group_inputs(100)
    system_original = system_source.copy(deep=True)
    segment_original = segment_source.copy(deep=True)

    system, segments = validate_group_forecasting_inputs(
        system_source,
        segment_source,
    )

    assert system.columns.tolist() == [
        "date",
        "total_consumption_raw_unit",
    ]
    assert segments.columns.tolist() == [
        "date",
        "consumption_segment",
        "total_consumption_raw_unit",
    ]
    assert tuple(segments["consumption_segment"].drop_duplicates()) == (
        SEGMENT_ORDER
    )
    pd.testing.assert_frame_equal(system_source, system_original)
    pd.testing.assert_frame_equal(segment_source, segment_original)


@pytest.mark.parametrize(
    "table,column,message",
    [
        ("system", "date", "missing required columns"),
        ("system", "total_consumption_raw_unit", "missing required columns"),
        ("segment", "date", "missing required columns"),
        ("segment", "consumption_segment", "missing required columns"),
        ("segment", "total_consumption_raw_unit", "missing required columns"),
    ],
)
def test_missing_required_input_columns_are_rejected(
    table: str,
    column: str,
    message: str,
) -> None:
    system, segments = synthetic_group_inputs(40)
    if table == "system":
        system = system.drop(columns=column)
    else:
        segments = segments.drop(columns=column)
    with pytest.raises(ValueError, match=message):
        validate_group_forecasting_inputs(system, segments)


@pytest.mark.parametrize("table", ["system", "segment"])
def test_empty_inputs_are_rejected(table: str) -> None:
    system, segments = synthetic_group_inputs(40)
    if table == "system":
        system = system.iloc[0:0]
    else:
        segments = segments.iloc[0:0]
    with pytest.raises(ValueError, match="must not be empty"):
        validate_group_forecasting_inputs(system, segments)


def test_unsupported_and_out_of_order_segment_labels_are_rejected() -> None:
    system, segments = synthetic_group_inputs(40)
    unsupported = segments.copy()
    unsupported.loc[0, "consumption_segment"] = "Unknown"
    with pytest.raises(ValueError, match="unsupported labels"):
        validate_group_forecasting_inputs(system, unsupported)

    reordered = pd.concat(
        [
            segments.loc[
                segments["consumption_segment"].eq("Medium use")
            ],
            segments.loc[segments["consumption_segment"].eq("Low use")],
            segments.loc[segments["consumption_segment"].eq("High use")],
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="deterministic order"):
        validate_group_forecasting_inputs(system, reordered)


def test_missing_and_duplicate_segment_date_rows_are_rejected() -> None:
    system, segments = synthetic_group_inputs(40)
    missing = segments.drop(index=5).reset_index(drop=True)
    with pytest.raises(ValueError, match="invalid daily timeline|exactly match"):
        validate_group_forecasting_inputs(system, missing)

    duplicated = pd.concat(
        [segments, segments.iloc[[5]]],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="duplicate date/segment"):
        validate_group_forecasting_inputs(system, duplicated)


@pytest.mark.parametrize(
    "table,mutation,message",
    [
        (
            "system",
            "unordered",
            "strictly ascending",
        ),
        (
            "segment",
            "unordered",
            "strictly ascending",
        ),
        (
            "system",
            "nonconsecutive",
            "complete consecutive",
        ),
        (
            "segment",
            "nonconsecutive",
            "complete consecutive",
        ),
        (
            "system",
            "time",
            "time-of-day",
        ),
        (
            "segment",
            "time",
            "time-of-day",
        ),
        (
            "system",
            "timezone",
            "timezone-naive",
        ),
        (
            "segment",
            "timezone",
            "timezone-naive",
        ),
    ],
)
def test_invalid_input_timelines_are_rejected(
    table: str,
    mutation: str,
    message: str,
) -> None:
    system, segments = synthetic_group_inputs(40)
    if table == "system":
        frame = system
        if mutation == "unordered":
            system = frame.iloc[
                [0, 2, 1, *range(3, len(frame))]
            ].reset_index(drop=True)
        elif mutation == "nonconsecutive":
            system = frame.drop(index=5).reset_index(drop=True)
        elif mutation == "time":
            system.loc[5, "date"] += pd.Timedelta(hours=1)
        else:
            system["date"] = system["date"].dt.tz_localize("UTC")
    else:
        low_indexes = segments.index[
            segments["consumption_segment"].eq("Low use")
        ].tolist()
        if mutation == "unordered":
            segments.loc[
                low_indexes[1:3], "date"
            ] = segments.loc[
                low_indexes[1:3][::-1], "date"
            ].to_numpy()
        elif mutation == "nonconsecutive":
            segments = segments.drop(index=low_indexes[5]).reset_index(
                drop=True
            )
        elif mutation == "time":
            segments.loc[low_indexes[5], "date"] += pd.Timedelta(hours=1)
        else:
            segments["date"] = segments["date"].dt.tz_localize("UTC")

    with pytest.raises(ValueError, match=message):
        validate_group_forecasting_inputs(system, segments)


@pytest.mark.parametrize(
    "table,bad_value,message",
    [
        ("system", True, "not booleans"),
        ("system", None, "complete finite"),
        ("system", np.inf, "complete finite"),
        ("system", -1.0, "nonnegative"),
        ("segment", True, "not booleans"),
        ("segment", None, "complete finite"),
        ("segment", np.inf, "complete finite"),
        ("segment", -1.0, "nonnegative"),
    ],
)
def test_invalid_input_targets_are_rejected(
    table: str,
    bad_value: object,
    message: str,
) -> None:
    system, segments = synthetic_group_inputs(40)
    if table == "system":
        system["total_consumption_raw_unit"] = system[
            "total_consumption_raw_unit"
        ].astype(object)
        system.loc[5, "total_consumption_raw_unit"] = bad_value
    else:
        segments["total_consumption_raw_unit"] = segments[
            "total_consumption_raw_unit"
        ].astype(object)
        segments.loc[5, "total_consumption_raw_unit"] = bad_value
    with pytest.raises(ValueError, match=message):
        validate_group_forecasting_inputs(system, segments)


def test_segment_actuals_must_reconstruct_system_actuals() -> None:
    system, segments = synthetic_group_inputs(40)
    segments.loc[5, "total_consumption_raw_unit"] += 1_000
    with pytest.raises(ValueError, match="do not reconstruct"):
        validate_group_forecasting_inputs(system, segments)


def test_reconstruction_error_reports_earliest_largest_mismatch_details() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    system = pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": [60.0, 59.0, 60.0, 61.0, 60.0],
        }
    )
    segments = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates,
                    "consumption_segment": segment,
                    "total_consumption_raw_unit": value,
                }
            )
            for segment, value in zip(
                SEGMENT_ORDER,
                (10.0, 20.0, 30.0),
                strict=True,
            )
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError) as caught:
        validate_group_forecasting_inputs(system, segments)

    message = str(caught.value)
    assert "largest mismatch" in message
    assert "date=2024-01-02" in message
    assert "system_actual=59" in message
    assert "segment_sum=60" in message
    assert "signed_difference_segment_minus_system=1" in message
    assert "absolute_difference=1 raw units" in message
    assert "date=2024-01-04" not in message


def test_minimum_training_days_one_is_rejected_and_two_is_valid() -> None:
    with pytest.raises(
        ValueError,
        match="minimum_training_days must be an integer of at least 2",
    ):
        validate_group_forecasting_config(
            GroupForecastingConfig(minimum_training_days=1)
        )

    accepted = GroupForecastingConfig(
        seasonal_backtests=1,
        minimum_training_days=2,
    )
    validate_group_forecasting_config(accepted)
    windows = build_group_evaluation_windows(
        pd.Series(pd.date_range("2022-01-01", periods=400, freq="D")),
        accepted,
    )
    assert len(windows) == 2
    assert windows[0].evaluation_scope == "development"
    assert windows[1].evaluation_scope == "reused_historical_audit"


def test_exact_ordered_predictor_contract_is_locked() -> None:
    assert GROUP_PREDICTOR_COLUMNS == (
        "time_index",
        "annual_sin_1",
        "annual_cos_1",
        "annual_sin_2",
        "annual_cos_2",
        "weekday_tuesday",
        "weekday_wednesday",
        "weekday_thursday",
        "weekday_friday",
        "weekday_saturday",
        "weekday_sunday",
        "consumption_lag_1",
        "consumption_lag_7",
        "consumption_lag_14",
        "consumption_lag_30",
        "consumption_rolling_mean_7",
        "consumption_rolling_std_7",
        "consumption_rolling_mean_30",
        "consumption_rolling_std_30",
    )
    assert len(GROUP_PREDICTOR_COLUMNS) == 19
    assert "target_consumption_raw_unit" not in GROUP_PREDICTOR_COLUMNS
    assert not any(
        forbidden in column
        for column in GROUP_PREDICTOR_COLUMNS
        for forbidden in (
            "weather",
            "reporting",
            "balance",
            "payment",
            "consumer_id",
            "segment",
        )
    )


def test_all_four_series_have_identical_eligible_dates_and_exact_schema() -> None:
    system, segments = synthetic_group_inputs(100)
    modeling = build_group_forecasting_modeling_table(system, segments)

    assert modeling.columns.tolist() == list(MODELING_TABLE_COLUMNS)
    assert tuple(modeling["series"].drop_duplicates()) == SERIES_ORDER
    expected_dates = system["date"].iloc[30:].reset_index(drop=True)
    for series_name in SERIES_ORDER:
        actual_dates = modeling.loc[
            modeling["series"].eq(series_name), "date"
        ].reset_index(drop=True)
        pd.testing.assert_series_equal(
            actual_dates,
            expected_dates,
            check_names=False,
        )


def test_lags_and_rollings_match_independent_source_date_calculations() -> None:
    system, segments = synthetic_group_inputs(140)
    modeling = build_group_forecasting_modeling_table(system, segments)
    source = segments.loc[
        segments["consumption_segment"].eq("Low use")
    ].reset_index(drop=True)
    source_position = 100
    target_date = source.loc[source_position, "date"]
    row = modeling.loc[
        modeling["series"].eq("low_use")
        & modeling["date"].eq(target_date)
    ].iloc[0]
    target = source["total_consumption_raw_unit"]

    assert row["consumption_lag_1"] == pytest.approx(
        target.iloc[source_position - 1]
    )
    assert row["consumption_lag_7"] == pytest.approx(
        target.iloc[source_position - 7]
    )
    assert row["consumption_lag_14"] == pytest.approx(
        target.iloc[source_position - 14]
    )
    assert row["consumption_lag_30"] == pytest.approx(
        target.iloc[source_position - 30]
    )
    seven = target.iloc[source_position - 7 : source_position]
    thirty = target.iloc[source_position - 30 : source_position]
    assert row["consumption_rolling_mean_7"] == pytest.approx(
        seven.mean()
    )
    assert row["consumption_rolling_std_7"] == pytest.approx(
        seven.std(ddof=1)
    )
    assert row["consumption_rolling_mean_30"] == pytest.approx(
        thirty.mean()
    )
    assert row["consumption_rolling_std_30"] == pytest.approx(
        thirty.std(ddof=1)
    )


def test_calendar_predictors_use_the_target_date() -> None:
    system, segments = synthetic_group_inputs(140)
    modeling = build_group_forecasting_modeling_table(system, segments)
    target_date = pd.Timestamp(system.loc[100, "date"])
    row = modeling.loc[
        modeling["series"].eq("system")
        & modeling["date"].eq(target_date)
    ].iloc[0]
    phase = 2 * np.pi * (target_date.dayofyear - 1) / 365.2425

    assert row["time_index"] == 100
    assert row["annual_sin_1"] == pytest.approx(np.sin(phase))
    assert row["annual_cos_1"] == pytest.approx(np.cos(phase))
    assert row["annual_sin_2"] == pytest.approx(np.sin(2 * phase))
    assert row["annual_cos_2"] == pytest.approx(np.cos(2 * phase))
    weekdays = [
        "weekday_tuesday",
        "weekday_wednesday",
        "weekday_thursday",
        "weekday_friday",
        "weekday_saturday",
        "weekday_sunday",
    ]
    assert row[weekdays].sum() == (0 if target_date.dayofweek == 0 else 1)
    if target_date.dayofweek > 0:
        assert row[weekdays[target_date.dayofweek - 1]] == 1


def test_target_and_future_mutation_leaves_target_date_predictors_unchanged() -> None:
    system, segments = synthetic_group_inputs(140)
    target_date = pd.Timestamp(system.loc[100, "date"])
    original = build_group_forecasting_modeling_table(system, segments)
    changed_system = system.copy()
    changed_segments = segments.copy()
    changed_system.loc[
        changed_system["date"].ge(target_date),
        "total_consumption_raw_unit",
    ] *= 7
    changed_segments.loc[
        changed_segments["date"].ge(target_date),
        "total_consumption_raw_unit",
    ] *= 7
    rebuilt = build_group_forecasting_modeling_table(
        changed_system,
        changed_segments,
    )

    key = original["date"].eq(target_date)
    original_target = original.loc[
        key,
        ["series", "target_consumption_raw_unit"],
    ].reset_index(drop=True)
    rebuilt_target = rebuilt.loc[
        rebuilt["date"].eq(target_date),
        ["series", "target_consumption_raw_unit"],
    ].reset_index(drop=True)
    assert not original_target["target_consumption_raw_unit"].equals(
        rebuilt_target["target_consumption_raw_unit"]
    )
    original_predictors = original.loc[
        key,
        ["series", *GROUP_PREDICTOR_COLUMNS],
    ].reset_index(drop=True)
    rebuilt_predictors = rebuilt.loc[
        rebuilt["date"].eq(target_date),
        ["series", *GROUP_PREDICTOR_COLUMNS],
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(original_predictors, rebuilt_predictors)
    pd.testing.assert_frame_equal(
        original.loc[original["date"].lt(target_date)].reset_index(drop=True),
        rebuilt.loc[rebuilt["date"].lt(target_date)].reset_index(drop=True),
    )


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("missing_column", "exactly match"),
        ("duplicate", "duplicate"),
        ("unordered", "strictly ascending"),
        ("missing_date", "complete consecutive|identical eligible"),
        ("missing_value", "complete and finite"),
        ("infinite", "complete and finite"),
        ("boolean", "not boolean"),
        ("bad_label", "Series label"),
        ("bad_reconstruction", "reconstruct"),
    ],
)
def test_malformed_modeling_tables_are_rejected(
    mutation: str,
    message: str,
) -> None:
    system, segments = synthetic_group_inputs(80)
    modeling = build_group_forecasting_modeling_table(system, segments)
    changed = modeling.copy()
    if mutation == "missing_column":
        changed = changed.drop(columns="annual_sin_1")
    elif mutation == "duplicate":
        changed = pd.concat([changed, changed.iloc[[0]]], ignore_index=True)
    elif mutation == "unordered":
        indexes = changed.index[changed["series"].eq("system")][:2]
        changed.loc[indexes, "date"] = changed.loc[
            indexes[::-1], "date"
        ].to_numpy()
    elif mutation == "missing_date":
        changed = changed.drop(
            index=changed.index[changed["series"].eq("low_use")][5]
        ).reset_index(drop=True)
    elif mutation == "missing_value":
        changed.loc[0, "consumption_lag_1"] = np.nan
    elif mutation == "infinite":
        changed.loc[0, "consumption_lag_1"] = np.inf
    elif mutation == "boolean":
        changed["consumption_lag_1"] = changed[
            "consumption_lag_1"
        ].astype(object)
        changed.loc[0, "consumption_lag_1"] = True
    elif mutation == "bad_label":
        changed.loc[0, "series_label"] = "Other"
    else:
        changed.loc[
            changed["series"].eq("low_use"),
            "target_consumption_raw_unit",
        ] += 10
    with pytest.raises(ValueError, match=message):
        validate_group_forecasting_modeling_table(changed)


def test_modeling_reconstruction_error_uses_same_date_specific_diagnostic() -> None:
    system, segments = synthetic_group_inputs(80)
    modeling = build_group_forecasting_modeling_table(system, segments)
    dates = modeling.loc[modeling["series"].eq("system"), "date"].iloc[[2, 5]]
    for offset, target_date in zip((-500.0, 500.0), dates, strict=True):
        group_total = modeling.loc[
            modeling["date"].eq(target_date)
            & modeling["series"].isin(("low_use", "medium_use", "high_use")),
            "target_consumption_raw_unit",
        ].sum()
        modeling.loc[
            modeling["date"].eq(target_date)
            & modeling["series"].eq("system"),
            "target_consumption_raw_unit",
        ] = group_total + offset

    with pytest.raises(ValueError) as caught:
        validate_group_forecasting_modeling_table(modeling)

    message = str(caught.value)
    assert "Eligible segment targets do not reconstruct" in message
    assert f"date={pd.Timestamp(dates.iloc[0]).date().isoformat()}" in message
    assert "system_actual=" in message
    assert "segment_sum=" in message
    assert "signed_difference_segment_minus_system=500" in message
    assert "absolute_difference=500 raw units" in message
    assert f"date={pd.Timestamp(dates.iloc[1]).date().isoformat()}" not in message


def test_windows_use_exact_floor_split_and_final_complete_months() -> None:
    system, segments = synthetic_group_inputs(1_100)
    modeling = build_group_forecasting_modeling_table(system, segments)
    dates = modeling.loc[
        modeling["series"].eq("system"), "date"
    ].reset_index(drop=True)
    config = GroupForecastingConfig()
    windows = build_group_evaluation_windows(dates, config)
    development_rows = int(np.floor(len(dates) * 0.80))

    positions = np.arange(development_rows)
    development_dates = dates.iloc[:development_rows].reset_index(drop=True)
    qualifying: list[tuple[str, int, int]] = []
    for period in development_dates.dt.to_period("M").drop_duplicates():
        indexes = positions[
            development_dates.dt.to_period("M").eq(period).to_numpy()
        ]
        start = int(indexes[0])
        stop = int(indexes[-1]) + 1
        if (
            development_dates.iloc[start].day == 1
            and development_dates.iloc[stop - 1]
            == period.end_time.normalize()
            and start >= config.minimum_training_days
        ):
            qualifying.append((str(period), start, stop))
    expected = qualifying[-12:]

    assert len(windows) == 13
    assert [
        (window.name, window.test_start, window.test_stop)
        for window in windows[:-1]
    ] == [
        (f"monthly_backtest_{period}", start, stop)
        for period, start, stop in expected
    ]
    audit = windows[-1]
    assert audit.name == "reused_historical_audit"
    assert audit.evaluation_scope == "reused_historical_audit"
    assert audit.train_stop == development_rows
    assert audit.test_start == development_rows
    assert audit.test_stop == len(dates)
    assert all(
        window.train_stop == window.test_start for window in windows
    )


def test_all_series_and_models_use_identical_window_dates(
    compact_artifacts,
) -> None:
    predictions = compact_artifacts.predictions
    reference = predictions.loc[
        predictions["series"].eq("system")
        & predictions["model"].eq(MODEL_ORDER[0]),
        ["evaluation_scope", "window", "date"],
    ].reset_index(drop=True)
    for series_name in SERIES_ORDER:
        for model_name in MODEL_ORDER:
            actual = predictions.loc[
                predictions["series"].eq(series_name)
                & predictions["model"].eq(model_name),
                ["evaluation_scope", "window", "date"],
            ].reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, reference)


def test_evaluation_window_training_always_ends_before_testing(
    compact_artifacts,
) -> None:
    windows = compact_artifacts.evaluation_windows
    assert windows.columns.tolist() == list(EVALUATION_WINDOW_COLUMNS)
    assert (windows["train_end"] < windows["test_start"]).all()
    assert len(windows.loc[windows["evaluation_scope"].eq("development")]) == 3
    assert len(
        windows.loc[
            windows["evaluation_scope"].eq("reused_historical_audit")
        ]
    ) == 1


def test_scalers_and_estimators_receive_training_rows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system, segments = synthetic_group_inputs(650)
    modeling = build_group_forecasting_modeling_table(system, segments)
    dates = modeling.loc[
        modeling["series"].eq("system"), "date"
    ].reset_index(drop=True)
    windows = build_group_evaluation_windows(
        dates,
        GroupForecastingConfig(
            seasonal_backtests=2,
            minimum_training_days=120,
        ),
    )
    captured: list[tuple[int, float]] = []

    class FakeEstimator:
        def fit(self, predictors, target):
            captured.append(
                (len(predictors), float(predictors["time_index"].max()))
            )
            self.value = float(np.mean(target))
            return self

        def predict(self, predictors):
            return np.repeat(self.value, len(predictors))

    monkeypatch.setattr(
        group,
        "build_group_estimator",
        lambda model_name: FakeEstimator(),
    )
    group._evaluate_windows(modeling, windows)

    expected = []
    system_rows = modeling.loc[
        modeling["series"].eq("system")
    ].reset_index(drop=True)
    for window in windows:
        maximum_time = float(
            system_rows.iloc[window.train_stop - 1]["time_index"]
        )
        for _series in SERIES_ORDER:
            for _model in ("linear_regression", "ridge_regression"):
                expected.append(
                    (window.train_stop - window.train_start, maximum_time)
                )
    assert captured == expected
    assert all(
        system_rows.iloc[window.train_stop - 1]["date"]
        < system_rows.iloc[window.test_start]["date"]
        for window in windows
    )


def test_future_mutation_cannot_change_a_past_training_slice() -> None:
    system, segments = synthetic_group_inputs(650)
    original = build_group_forecasting_modeling_table(system, segments)
    common_dates = original.loc[
        original["series"].eq("system"), "date"
    ].reset_index(drop=True)
    first_window = build_group_evaluation_windows(
        common_dates,
        GroupForecastingConfig(
            seasonal_backtests=2,
            minimum_training_days=120,
        ),
    )[0]
    mutation_date = common_dates.iloc[first_window.test_start]
    changed_system = system.copy()
    changed_segments = segments.copy()
    changed_system.loc[
        changed_system["date"].ge(mutation_date),
        "total_consumption_raw_unit",
    ] *= 5
    changed_segments.loc[
        changed_segments["date"].ge(mutation_date),
        "total_consumption_raw_unit",
    ] *= 5
    rebuilt = build_group_forecasting_modeling_table(
        changed_system,
        changed_segments,
    )
    for series_name in SERIES_ORDER:
        original_train = original.loc[
            original["series"].eq(series_name)
        ].reset_index(drop=True).iloc[
            first_window.train_start : first_window.train_stop
        ]
        rebuilt_train = rebuilt.loc[
            rebuilt["series"].eq(series_name)
        ].reset_index(drop=True).iloc[
            first_window.train_start : first_window.train_stop
        ]
        pd.testing.assert_frame_equal(original_train, rebuilt_train)


def test_locked_model_constructor_settings_are_exact() -> None:
    linear = build_group_estimator("linear_regression")
    ridge = build_group_estimator("ridge_regression")

    assert isinstance(linear.steps[0][1], StandardScaler)
    assert isinstance(linear.steps[1][1], LinearRegression)
    assert linear.steps[0][1].get_params() == StandardScaler().get_params()
    assert linear.steps[1][1].get_params() == LinearRegression().get_params()
    assert isinstance(ridge.steps[0][1], StandardScaler)
    assert isinstance(ridge.steps[1][1], Ridge)
    assert ridge.steps[0][1].get_params() == StandardScaler().get_params()
    assert ridge.steps[1][1].alpha == pytest.approx(1.0)
    assert "random_state" not in linear.steps[1][1].get_params()


def test_previous_day_predictions_equal_stored_lag_one(
    compact_artifacts,
) -> None:
    persistence = compact_artifacts.predictions.loc[
        compact_artifacts.predictions["model"].eq(
            "previous_day_persistence"
        )
    ]
    modeling = compact_artifacts.modeling_table.set_index(["series", "date"])
    expected = [
        modeling.loc[(row.series, row.date), "consumption_lag_1"]
        for row in persistence.itertuples()
    ]
    np.testing.assert_allclose(
        persistence["predicted_consumption_raw_unit"],
        expected,
    )


def test_all_generated_predictions_are_finite(compact_artifacts) -> None:
    assert np.isfinite(
        compact_artifacts.predictions[
            "predicted_consumption_raw_unit"
        ].to_numpy()
    ).all()


def test_fold_metrics_are_independently_reproduced_from_predictions(
    compact_artifacts,
) -> None:
    predictions = compact_artifacts.predictions
    windows = compact_artifacts.evaluation_windows
    grouping_columns = [
        "evaluation_scope",
        "window",
        "series",
        "model",
    ]
    expected_groups = predictions.loc[
        :, grouping_columns
    ].drop_duplicates().reset_index(drop=True)
    actual_groups = compact_artifacts.fold_metrics.loc[
        :, grouping_columns
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual_groups, expected_groups)

    for _, record in compact_artifacts.fold_metrics.iterrows():
        selected = predictions.loc[
            predictions["evaluation_scope"].eq(record["evaluation_scope"])
            & predictions["window"].eq(record["window"])
            & predictions["series"].eq(record["series"])
            & predictions["model"].eq(record["model"])
        ]
        assert not selected.empty
        _assert_metric_record(record, selected, include_counts=True)

        window = windows.loc[
            windows["evaluation_scope"].eq(record["evaluation_scope"])
            & windows["window"].eq(record["window"])
        ].iloc[0]
        assert int(record["training_rows"]) == int(window["training_rows"])
        assert int(record["test_rows"]) == len(selected)
        assert pd.Timestamp(record["train_start"]) == pd.Timestamp(
            window["train_start"]
        )
        assert pd.Timestamp(record["train_end"]) == pd.Timestamp(
            window["train_end"]
        )
        assert pd.Timestamp(record["test_start"]) == selected["date"].min()
        assert pd.Timestamp(record["test_end"]) == selected["date"].max()


def test_summary_metrics_are_independently_reproduced_from_predictions(
    compact_artifacts,
) -> None:
    predictions = compact_artifacts.predictions
    grouping_columns = ["evaluation_scope", "series", "model"]
    expected_groups = predictions.loc[
        :, grouping_columns
    ].drop_duplicates().reset_index(drop=True)
    actual_groups = compact_artifacts.summary_metrics.loc[
        :, grouping_columns
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual_groups, expected_groups)

    for _, record in compact_artifacts.summary_metrics.iterrows():
        selected = predictions.loc[
            predictions["evaluation_scope"].eq(record["evaluation_scope"])
            & predictions["series"].eq(record["series"])
            & predictions["model"].eq(record["model"])
        ]
        assert not selected.empty
        _assert_metric_record(record, selected, include_counts=True)
        assert int(record["windows"]) == selected["window"].nunique()


def test_metrics_match_independent_formulas_and_keep_negative_predictions() -> None:
    actual = np.array([0.0, 10.0, 20.0, 30.0])
    predicted = np.array([-2.0, 11.0, 19.0, 31.0])
    error = predicted - actual
    eligible = actual != 0
    metrics = calculate_group_metrics(actual, predicted)

    assert metrics["prediction_rows"] == 4
    assert metrics["mae_raw_unit"] == pytest.approx(np.abs(error).mean())
    assert metrics["rmse_raw_unit"] == pytest.approx(
        np.sqrt(np.square(error).mean())
    )
    assert metrics["mape_percent"] == pytest.approx(
        np.mean(np.abs(error[eligible]) / actual[eligible]) * 100
    )
    assert metrics["wape_percent"] == pytest.approx(
        np.abs(error).sum() / np.abs(actual).sum() * 100
    )
    assert metrics["mean_error_raw_unit"] == pytest.approx(error.mean())
    assert metrics["r2"] == pytest.approx(r2_score(actual, predicted))
    assert metrics["mape_rows_used"] == 3
    assert metrics["mape_zero_actual_rows_excluded"] == 1
    assert metrics["negative_prediction_rows"] == 1


@pytest.mark.parametrize(
    "actual,predicted,sign,negative_predictions",
    [
        ([1.0, 2.0, 3.0], [1.1, 2.0, 2.9], 1, 0),
        ([1.0, 2.0, 3.0], [-3.0, 0.0, 5.0], -1, 1),
    ],
)
def test_r2_preserves_positive_and_negative_values(
    actual: list[float],
    predicted: list[float],
    sign: int,
    negative_predictions: int,
) -> None:
    metrics = calculate_group_metrics(actual, predicted)
    assert np.sign(metrics["r2"]) == sign
    assert metrics["r2"] == pytest.approx(r2_score(actual, predicted))
    assert metrics["prediction_rows"] == 3
    assert metrics["mape_rows_used"] == 3
    assert metrics["mape_zero_actual_rows_excluded"] == 0
    assert metrics["negative_prediction_rows"] == negative_predictions


def test_one_row_all_zero_metrics_keep_undefined_values_and_exact_counts() -> None:
    metrics = calculate_group_metrics([0.0], [-5.0])
    assert metrics["prediction_rows"] == 1
    assert metrics["mae_raw_unit"] == pytest.approx(5.0)
    assert metrics["rmse_raw_unit"] == pytest.approx(5.0)
    assert metrics["mean_error_raw_unit"] == pytest.approx(-5.0)
    assert pd.isna(metrics["mape_percent"])
    assert pd.isna(metrics["wape_percent"])
    assert pd.isna(metrics["r2"])
    assert metrics["mape_rows_used"] == 0
    assert metrics["mape_zero_actual_rows_excluded"] == 1
    assert metrics["negative_prediction_rows"] == 1


def test_all_zero_valid_series_keep_undefined_percentage_denominators() -> None:
    dates = pd.date_range("2023-01-01", periods=650, freq="D")
    system = pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": 0.0,
        }
    )
    segments = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates,
                    "consumption_segment": segment,
                    "total_consumption_raw_unit": 0.0,
                }
            )
            for segment in SEGMENT_ORDER
        ],
        ignore_index=True,
    )

    artifacts = evaluate_group_forecasts(
        system,
        segments,
        GroupForecastingConfig(
            seasonal_backtests=2,
            minimum_training_days=120,
        ),
    )

    assert artifacts.summary_metrics["mape_percent"].isna().all()
    assert artifacts.summary_metrics["wape_percent"].isna().all()
    assert artifacts.summary_metrics[
        "mape_zero_actual_rows_excluded"
    ].eq(artifacts.summary_metrics["prediction_rows"]).all()
    assert artifacts.summary_metrics["mape_rows_used"].eq(0).all()
    assert artifacts.fold_metrics["mape_percent"].isna().all()
    assert artifacts.fold_metrics["wape_percent"].isna().all()
    assert artifacts.fold_metrics["mape_rows_used"].eq(0).all()
    assert artifacts.fold_metrics[
        "mape_zero_actual_rows_excluded"
    ].eq(artifacts.fold_metrics["prediction_rows"]).all()
    assert artifacts.selected_series_metrics["mape_percent"].isna().all()
    assert artifacts.selected_series_metrics["wape_percent"].isna().all()
    assert artifacts.selected_series_metrics["mape_rows_used"].eq(0).all()
    assert artifacts.selected_series_metrics[
        "mape_zero_actual_rows_excluded"
    ].eq(artifacts.selected_series_metrics["prediction_rows"]).all()
    assert artifacts.selected_series_metrics[
        "negative_prediction_rows"
    ].eq(0).all()
    assert artifacts.system_comparison_metrics["mape_percent"].isna().all()
    assert artifacts.system_comparison_metrics["wape_percent"].isna().all()
    assert artifacts.system_comparison_metrics["mape_rows_used"].eq(0).all()
    assert artifacts.system_comparison_metrics[
        "mape_zero_actual_rows_excluded"
    ].eq(artifacts.system_comparison_metrics["prediction_rows"]).all()
    assert artifacts.selection_table.loc[
        artifacts.selection_table["selected_for_series"], "model"
    ].eq("previous_day_persistence").all()


def test_development_selection_is_separate_for_each_series() -> None:
    summary = _development_summary(
        {
            "system": (90.0, 100.0, 80.0),
            "low_use": (120.0, 80.0, 100.0),
            "medium_use": (120.0, 100.5, 100.0),
            "high_use": (120.0, 102.0, 100.0),
        }
    )
    selection = select_group_models(summary)
    chosen = selection.loc[
        selection["selected_for_series"]
    ].set_index("series")["model"]

    assert chosen.to_dict() == {
        "system": "ridge_regression",
        "low_use": "linear_regression",
        "medium_use": "linear_regression",
        "high_use": "ridge_regression",
    }
    assert selection.groupby("series")["selected_for_series"].sum().eq(1).all()


def test_persistence_remains_selected_when_it_has_lowest_development_mae() -> None:
    summary = _development_summary(
        {series: (80.0, 90.0, 85.0) for series in SERIES_ORDER}
    )
    selection = select_group_models(summary)
    assert selection.loc[
        selection["selected_for_series"], "model"
    ].eq("previous_day_persistence").all()


@pytest.mark.parametrize(
    "linear_mae,expected",
    [
        (100.5, "linear_regression"),
        (100.5001, "ridge_regression"),
    ],
)
def test_linear_ridge_half_percent_boundary_is_exact(
    linear_mae: float,
    expected: str,
) -> None:
    summary = _development_summary(
        {
            series: (120.0, linear_mae, 100.0)
            for series in SERIES_ORDER
        }
    )
    selection = select_group_models(summary)
    assert selection.loc[
        selection["selected_for_series"], "model"
    ].eq(expected).all()


def test_perfect_linear_ridge_tie_selects_linear_without_division_error() -> None:
    summary = _development_summary(
        {
            series: (1.0, 0.0, 0.0)
            for series in SERIES_ORDER
        }
    )

    selection = select_group_models(summary)

    assert selection.loc[
        selection["selected_for_series"], "model"
    ].eq("linear_regression").all()


def test_reused_audit_targets_cannot_change_development_selection() -> None:
    system, segments = synthetic_group_inputs(650)
    config = GroupForecastingConfig(
        seasonal_backtests=2,
        minimum_training_days=120,
    )
    original = evaluate_group_forecasts(system, segments, config)
    audit_start = pd.Timestamp(
        original.run_manifest.loc[0, "reused_audit_start_date"]
    )
    changed_system = system.copy()
    changed_segments = segments.copy()
    changed_system.loc[
        changed_system["date"].ge(audit_start),
        "total_consumption_raw_unit",
    ] *= 4
    changed_segments.loc[
        changed_segments["date"].ge(audit_start),
        "total_consumption_raw_unit",
    ] *= 4
    changed = evaluate_group_forecasts(
        changed_system,
        changed_segments,
        config,
    )

    original_selection = original.selection_table.loc[
        original.selection_table["selected_for_series"],
        ["series", "model"],
    ].reset_index(drop=True)
    changed_selection = changed.selection_table.loc[
        changed.selection_table["selected_for_series"],
        ["series", "model"],
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(original_selection, changed_selection)


def test_selected_predictions_have_exactly_one_candidate_per_series_date(
    compact_artifacts,
) -> None:
    selected = compact_artifacts.selected_predictions
    assert selected.columns.tolist() == list(SELECTED_PREDICTION_COLUMNS)
    assert not selected.duplicated(
        ["evaluation_scope", "window", "series", "date"]
    ).any()
    assert tuple(selected["series"].drop_duplicates()) == SERIES_ORDER


def test_selected_predictions_exactly_reconstruct_locked_candidate_rows(
    compact_artifacts,
) -> None:
    selected_models = (
        compact_artifacts.selection_table.loc[
            compact_artifacts.selection_table["selected_for_series"],
            ["series", "model"],
        ]
        .set_index("series")["model"]
        .to_dict()
    )
    selected = compact_artifacts.selected_predictions
    source = compact_artifacts.predictions
    expected_source = source.loc[
        source["model"].eq(source["series"].map(selected_models))
    ].reset_index(drop=True)
    expected = pd.DataFrame(
        {
            "window": expected_source["window"],
            "evaluation_scope": expected_source["evaluation_scope"],
            "series": expected_source["series"],
            "series_label": expected_source["series_label"],
            "selected_model": expected_source["model"],
            "date": expected_source["date"],
            "actual_consumption_raw_unit": expected_source[
                "actual_consumption_raw_unit"
            ],
            "predicted_consumption_raw_unit": expected_source[
                "predicted_consumption_raw_unit"
            ],
        }
    )
    expected["error_raw_unit"] = (
        expected["predicted_consumption_raw_unit"]
        - expected["actual_consumption_raw_unit"]
    )
    expected["absolute_error_raw_unit"] = expected["error_raw_unit"].abs()
    expected = expected.loc[:, SELECTED_PREDICTION_COLUMNS]
    pd.testing.assert_frame_equal(
        selected.reset_index(drop=True),
        expected.reset_index(drop=True),
    )
    assert selected["evaluation_scope"].drop_duplicates().tolist() == [
        "development",
        "reused_historical_audit",
    ]
    assert len(selected) == len(expected)
    assert not selected.duplicated(
        ["evaluation_scope", "window", "series", "date"]
    ).any()

    for row in selected.itertuples(index=False):
        assert row.selected_model == selected_models[row.series]
        candidate = source.loc[
            source["evaluation_scope"].eq(row.evaluation_scope)
            & source["window"].eq(row.window)
            & source["series"].eq(row.series)
            & source["model"].eq(row.selected_model)
            & source["date"].eq(row.date)
        ]
        assert len(candidate) == 1
        candidate_row = candidate.iloc[0]
        assert row.series_label == candidate_row["series_label"]
        assert row.actual_consumption_raw_unit == pytest.approx(
            candidate_row["actual_consumption_raw_unit"]
        )
        assert row.predicted_consumption_raw_unit == pytest.approx(
            candidate_row["predicted_consumption_raw_unit"]
        )
        assert row.error_raw_unit == pytest.approx(
            row.predicted_consumption_raw_unit
            - row.actual_consumption_raw_unit
        )
        assert row.absolute_error_raw_unit == pytest.approx(
            abs(row.error_raw_unit)
        )


def test_selected_series_metrics_are_independently_reproduced(
    compact_artifacts,
) -> None:
    selected_predictions = compact_artifacts.selected_predictions
    grouping_columns = [
        "evaluation_scope",
        "series",
        "selected_model",
    ]
    expected_groups = selected_predictions.loc[
        :, grouping_columns
    ].drop_duplicates().reset_index(drop=True)
    actual_groups = compact_artifacts.selected_series_metrics.loc[
        :, grouping_columns
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual_groups, expected_groups)

    for _, record in compact_artifacts.selected_series_metrics.iterrows():
        selected = selected_predictions.loc[
            selected_predictions["evaluation_scope"].eq(
                record["evaluation_scope"]
            )
            & selected_predictions["series"].eq(record["series"])
            & selected_predictions["selected_model"].eq(
                record["selected_model"]
            )
        ]
        assert not selected.empty
        _assert_metric_record(record, selected, include_counts=True)


def test_predictions_preserve_chronological_order_without_shuffling(
    compact_artifacts,
) -> None:
    predictions = compact_artifacts.predictions

    for _, group in predictions.groupby(
        ["evaluation_scope", "window", "series", "model"],
        sort=False,
    ):
        assert group["date"].is_monotonic_increasing
        assert group["date"].is_unique


def test_group_sum_and_actual_reconstruction_are_exact_by_date(
    compact_artifacts,
) -> None:
    selected = compact_artifacts.selected_predictions
    comparison = compact_artifacts.system_comparison_predictions
    selected_pivot = selected.pivot(
        index=["evaluation_scope", "window", "date"],
        columns="series",
        values=[
            "actual_consumption_raw_unit",
            "predicted_consumption_raw_unit",
        ],
    )
    expected_group_prediction = selected_pivot[
        "predicted_consumption_raw_unit"
    ][["low_use", "medium_use", "high_use"]].sum(axis=1)
    expected_group_actual = selected_pivot[
        "actual_consumption_raw_unit"
    ][["low_use", "medium_use", "high_use"]].sum(axis=1)
    indexed_comparison = comparison.set_index(
        ["evaluation_scope", "window", "date"]
    )

    np.testing.assert_allclose(
        indexed_comparison["group_sum_prediction_raw_unit"],
        expected_group_prediction.loc[indexed_comparison.index],
    )
    np.testing.assert_allclose(
        indexed_comparison["actual_system_consumption_raw_unit"],
        expected_group_actual.loc[indexed_comparison.index],
    )
    assert comparison["date"].notna().all()


def test_system_comparison_metrics_match_independent_reconstruction(
    compact_artifacts,
) -> None:
    predictions = compact_artifacts.system_comparison_predictions
    metrics = compact_artifacts.system_comparison_metrics
    for scope, scoped in predictions.groupby(
        "evaluation_scope", sort=False
    ):
        actual = scoped[
            "actual_system_consumption_raw_unit"
        ].to_numpy(dtype=float)
        for method, column in (
            ("direct_system", "direct_system_prediction_raw_unit"),
            ("sum_of_selected_groups", "group_sum_prediction_raw_unit"),
        ):
            predicted = scoped[column].to_numpy(dtype=float)
            error = predicted - actual
            eligible = actual != 0
            row = metrics.loc[
                metrics["evaluation_scope"].eq(scope)
                & metrics["forecast_method"].eq(method)
            ].iloc[0]
            assert row["prediction_rows"] == len(actual)
            assert row["mae_raw_unit"] == pytest.approx(
                np.abs(error).mean()
            )
            assert row["rmse_raw_unit"] == pytest.approx(
                np.sqrt(np.square(error).mean())
            )
            assert row["mape_percent"] == pytest.approx(
                np.mean(np.abs(error[eligible]) / actual[eligible]) * 100
            )
            assert row["wape_percent"] == pytest.approx(
                np.abs(error).sum() / np.abs(actual).sum() * 100
            )
            assert row["mean_error_raw_unit"] == pytest.approx(error.mean())
            assert row["r2"] == pytest.approx(
                r2_score(actual, predicted)
            )
            assert row["mape_zero_actual_rows_excluded"] == 0
            assert row["negative_prediction_rows"] == int(
                (predicted < 0).sum()
            )


def test_system_comparison_uses_identical_dates_for_both_methods(
    compact_artifacts,
) -> None:
    comparison = compact_artifacts.system_comparison_predictions
    assert not comparison.duplicated(
        ["evaluation_scope", "window", "date"]
    ).any()
    assert comparison[
        [
            "direct_system_prediction_raw_unit",
            "group_sum_prediction_raw_unit",
        ]
    ].notna().all().all()


def test_artifact_schemas_are_stable_and_consumer_identifiers_are_absent(
    compact_artifacts,
) -> None:
    artifacts = compact_artifacts
    expected = {
        "modeling_table": MODELING_TABLE_COLUMNS,
        "evaluation_windows": EVALUATION_WINDOW_COLUMNS,
        "predictions": PREDICTION_COLUMNS,
        "fold_metrics": FOLD_METRIC_COLUMNS,
        "summary_metrics": SUMMARY_METRIC_COLUMNS,
        "selection_table": SELECTION_COLUMNS,
        "selected_predictions": SELECTED_PREDICTION_COLUMNS,
        "selected_series_metrics": SELECTED_SERIES_METRIC_COLUMNS,
        "system_comparison_predictions": (
            SYSTEM_COMPARISON_PREDICTION_COLUMNS
        ),
        "system_comparison_metrics": SYSTEM_COMPARISON_METRIC_COLUMNS,
        "run_manifest": RUN_MANIFEST_COLUMNS,
    }
    for attribute, columns in expected.items():
        frame = getattr(artifacts, attribute)
        assert frame.columns.tolist() == list(columns)
        assert "consumer_id" not in frame.columns
    assert "consumer_id" not in artifacts.validated_system_series.columns
    assert "consumer_id" not in artifacts.validated_segment_panel.columns


def test_run_manifest_records_material_contract_and_runtime_fields(
    compact_artifacts,
) -> None:
    artifacts = compact_artifacts
    manifest = artifacts.run_manifest
    assert len(manifest) == 1
    row = manifest.iloc[0]
    audit = artifacts.evaluation_windows.loc[
        artifacts.evaluation_windows["evaluation_scope"].eq(
            "reused_historical_audit"
        )
    ].iloc[0]
    system_modeling = artifacts.modeling_table.loc[
        artifacts.modeling_table["series"].eq("system")
    ].reset_index(drop=True)
    selected = (
        artifacts.selection_table.loc[
            artifacts.selection_table["selected_for_series"],
            ["series", "model"],
        ]
        .set_index("series")["model"]
    )

    assert row["experiment_name"] == (
        "retrospective_fixed_segment_forecasting"
    )
    assert row["experiment_status"] == (
        "retrospective fixed-segment forecasting experiment"
    )
    assert row["system_input_filename"] == "daily_system_consumption.csv"
    assert row["segment_input_filename"] == (
        "daily_consumption_by_segment.csv"
    )
    assert row["target"] == "target_consumption_raw_unit"
    assert row["unit_description"] == "raw meter units"
    assert int(row["prediction_horizon_days"]) == 1
    assert row["forecast_mode"] == "rolling_one_day_ahead"
    assert row["segment_definition"] == (
        "fixed_full_period_consumer_behavior"
    )
    assert row["segment_labels"] == ",".join(SEGMENT_ORDER)
    assert row["series"] == ",".join(SERIES_ORDER)
    assert row["models"] == ",".join(MODEL_ORDER)
    assert row["predictors"] == ",".join(GROUP_PREDICTOR_COLUMNS)
    assert int(row["predictor_count"]) == 19
    assert row["selection_scope"] == "pooled_development_mae_only"
    assert row["selection_metric"] == "mae_raw_unit"
    assert float(row["linear_ridge_tolerance_percent"]) == pytest.approx(0.5)
    assert float(row["ridge_alpha"]) == pytest.approx(1.0)
    assert float(row["reused_audit_fraction"]) == pytest.approx(
        artifacts.config.reused_audit_fraction
    )
    assert int(row["development_rows"]) == int(audit["training_rows"])
    assert pd.Timestamp(row["development_end_date"]) == pd.Timestamp(
        audit["train_end"]
    )
    assert int(row["reused_audit_rows"]) == int(audit["test_rows"])
    assert int(row["seasonal_backtests"]) == (
        artifacts.config.seasonal_backtests
    )
    assert int(row["minimum_training_days"]) == (
        artifacts.config.minimum_training_days
    )
    assert pd.Timestamp(row["eligible_start_date"]) == system_modeling[
        "date"
    ].iloc[0]
    assert pd.Timestamp(row["eligible_end_date"]) == system_modeling[
        "date"
    ].iloc[-1]
    assert pd.Timestamp(row["reused_audit_start_date"]) == pd.Timestamp(
        audit["test_start"]
    )
    for series_name in SERIES_ORDER:
        assert row[f"selected_{series_name}_model"] == selected[series_name]
    assert row["numpy_version"] == np.__version__
    assert row["pandas_version"] == pd.__version__
    assert row["scikit_learn_version"] == sklearn.__version__


@pytest.mark.parametrize(
    "keyword,bad_filename,label",
    [
        ("system_input_filename", "../system.csv", "System"),
        ("system_input_filename", "/private/system.csv", "System"),
        ("segment_input_filename", "folder/segments.csv", "Segment"),
        ("segment_input_filename", r"folder\\segments.csv", "Segment"),
        ("segment_input_filename", "", "Segment"),
    ],
)
def test_input_provenance_rejects_paths_and_non_basenames(
    keyword: str,
    bad_filename: str,
    label: str,
) -> None:
    arguments = {keyword: bad_filename}
    with pytest.raises(
        ValueError,
        match=rf"{label} input filename must be a basename only",
    ):
        evaluate_group_forecasts(
            pd.DataFrame(),
            pd.DataFrame(),
            compact_config(),
            **arguments,
        )


def test_writer_emits_exact_eleven_ignored_csv_artifacts(
    compact_artifacts,
    tmp_path: Path,
) -> None:
    expected_filenames = (
        "group_forecasting_modeling_table.csv",
        "group_forecasting_evaluation_windows.csv",
        "group_forecasting_predictions.csv",
        "group_forecasting_fold_metrics.csv",
        "group_forecasting_summary_metrics.csv",
        "group_forecasting_selection.csv",
        "group_forecasting_selected_predictions.csv",
        "group_forecasting_selected_series_metrics.csv",
        "group_forecasting_system_comparison_predictions.csv",
        "group_forecasting_system_comparison_metrics.csv",
        "group_forecasting_run_manifest.csv",
    )
    outputs = write_group_forecasting_outputs(
        compact_artifacts,
        tmp_path,
    )

    assert GROUP_OUTPUT_FILENAMES == expected_filenames
    assert tuple(outputs) == expected_filenames
    assert {path.name for path in tmp_path.glob("*.csv")} == set(
        expected_filenames
    )
    assert all(path.stat().st_size > 0 for path in outputs.values())
    for path in outputs.values():
        text = path.read_text(encoding="utf-8")
        assert "consumer_id" not in text.splitlines()[0]
        assert " 00:00:00" not in text


def test_build_system_comparison_rejects_missing_selected_series(
    compact_artifacts,
) -> None:
    incomplete = compact_artifacts.selected_predictions.loc[
        ~compact_artifacts.selected_predictions["series"].eq("high_use")
    ]
    with pytest.raises(ValueError, match="all four series"):
        build_system_group_comparison(incomplete)


def test_system_comparison_rejects_one_missing_group_row_on_one_date(
    compact_artifacts,
) -> None:
    selected = compact_artifacts.selected_predictions.copy()
    low_row = selected.loc[selected["series"].eq("low_use")].iloc[0]
    key = (
        selected["evaluation_scope"].eq(low_row["evaluation_scope"])
        & selected["window"].eq(low_row["window"])
        & selected["date"].eq(low_row["date"])
    )
    system_row = key & selected["series"].eq("system")
    selected.loc[
        system_row,
        "actual_consumption_raw_unit",
    ] -= low_row["actual_consumption_raw_unit"]
    selected = selected.drop(index=low_row.name)

    with pytest.raises(ValueError, match="complete selected prediction"):
        build_system_group_comparison(selected)
