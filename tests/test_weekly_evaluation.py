from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_analysis.weekly_evaluation import (
    BASELINE_RULE_COLUMNS,
    BASELINE_RULE_NAMES,
    EVALUATION_WINDOWS_FILENAME,
    FOLD_METRIC_COLUMNS,
    FOLD_METRICS_FILENAME,
    FORECAST_ORIGIN_COLUMN,
    MANIFEST_COLUMNS,
    PREDICTION_COLUMNS,
    PREDICTIONS_FILENAME,
    RUN_MANIFEST_FILENAME,
    SUMMARY_METRIC_COLUMNS,
    SUMMARY_METRICS_FILENAME,
    TARGET_END_COLUMN,
    TARGET_START_COLUMN,
    WEEKLY_DATASET_FILENAME,
    WEEKLY_INPUT_COLUMNS,
    WEEKLY_TARGET_COLUMN,
    WINDOW_TABLE_COLUMNS,
    WeeklyEvaluationConfig,
    build_weekly_evaluation_windows,
    build_weekly_experiment_markdown,
    calculate_weekly_metrics,
    evaluate_weekly_baselines,
    validate_weekly_evaluation_input,
    write_weekly_evaluation_outputs,
    write_weekly_experiment_report,
)


def synthetic_weekly_dataset(rows: int = 1_000) -> pd.DataFrame:
    position = np.arange(rows, dtype=float)
    origins = pd.date_range("2021-01-01", periods=rows, freq="D")
    return pd.DataFrame(
        {
            FORECAST_ORIGIN_COLUMN: origins,
            TARGET_START_COLUMN: origins + pd.Timedelta(days=1),
            TARGET_END_COLUMN: origins + pd.Timedelta(days=7),
            WEEKLY_TARGET_COLUMN: 10_000.0 + position * 10.0,
            "previous_7_day_total_raw_unit": 9_000.0 + position,
            "previous_14_to_8_day_total_raw_unit": 8_000.0 + position * 2.0,
            "previous_4_week_mean_total_raw_unit": 8_500.0 + position * 3.0,
        },
        columns=WEEKLY_INPUT_COLUMNS,
    )


@pytest.fixture
def weekly_dataset() -> pd.DataFrame:
    return synthetic_weekly_dataset()


@pytest.fixture
def weekly_artifacts(weekly_dataset: pd.DataFrame):
    return evaluate_weekly_baselines(weekly_dataset)


def test_public_contract_names_and_schemas_are_exact() -> None:
    assert WEEKLY_INPUT_COLUMNS == (
        "forecast_origin_date",
        "target_start_date",
        "target_end_date",
        "target_7_day_total_raw_unit",
        "previous_7_day_total_raw_unit",
        "previous_14_to_8_day_total_raw_unit",
        "previous_4_week_mean_total_raw_unit",
    )
    assert BASELINE_RULE_COLUMNS == (
        ("previous_7_day_total", "previous_7_day_total_raw_unit"),
        (
            "previous_14_to_8_day_total",
            "previous_14_to_8_day_total_raw_unit",
        ),
        ("previous_4_week_mean_total", "previous_4_week_mean_total_raw_unit"),
    )
    assert PREDICTION_COLUMNS == (
        "window",
        "evaluation_scope",
        "baseline_rule",
        "forecast_origin_date",
        "target_start_date",
        "target_end_date",
        "actual_7_day_total_raw_unit",
        "predicted_7_day_total_raw_unit",
        "error_raw_unit",
        "absolute_error_raw_unit",
        "squared_error_raw_unit_squared",
        "absolute_percentage_error_percent",
        "mape_eligible",
    )
    assert WINDOW_TABLE_COLUMNS == (
        "window",
        "evaluation_scope",
        "train_start_origin",
        "train_end_origin",
        "last_training_target_end",
        "embargo_start_origin",
        "embargo_end_origin",
        "test_start_origin",
        "test_end_origin",
        "training_rows",
        "embargo_rows",
        "test_rows",
    )
    assert FOLD_METRIC_COLUMNS == (
        "window",
        "evaluation_scope",
        "baseline_rule",
        "evaluation_start_origin",
        "evaluation_end_origin",
        "rows_evaluated",
        "mae_raw_unit",
        "rmse_raw_unit",
        "mape_percent",
        "wape_percent",
        "mape_rows_used",
        "mape_zero_actual_rows_excluded",
    )
    assert SUMMARY_METRIC_COLUMNS == (
        "evaluation_scope",
        "baseline_rule",
        "windows_evaluated",
        "evaluation_start_origin",
        "evaluation_end_origin",
        "rows_evaluated",
        "mae_raw_unit",
        "rmse_raw_unit",
        "mape_percent",
        "wape_percent",
        "mape_rows_used",
        "mape_zero_actual_rows_excluded",
    )
    assert MANIFEST_COLUMNS == (
        "target",
        "prediction_horizon_days",
        "forecast_mode",
        "overlapping_targets",
        "development_rows",
        "reused_audit_rows",
        "seasonal_backtests",
        "minimum_training_origins",
        "embargo_rows",
        "eligible_start_origin",
        "eligible_end_origin",
        "reused_audit_start_origin",
        "reused_audit_end_origin",
    )


def test_validation_preserves_exact_daily_origin_timeline_without_mutation(
    weekly_dataset: pd.DataFrame,
) -> None:
    original = weekly_dataset.copy(deep=True)

    validated = validate_weekly_evaluation_input(weekly_dataset)

    pd.testing.assert_frame_equal(weekly_dataset, original)
    pd.testing.assert_series_equal(
        validated[TARGET_START_COLUMN],
        validated[FORECAST_ORIGIN_COLUMN] + pd.Timedelta(days=1),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        validated[TARGET_END_COLUMN],
        validated[FORECAST_ORIGIN_COLUMN] + pd.Timedelta(days=7),
        check_names=False,
    )
    assert validated[FORECAST_ORIGIN_COLUMN].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all()


def test_windows_use_floor_split_complete_months_and_exact_six_origin_embargo(
    weekly_dataset: pd.DataFrame,
) -> None:
    windows = build_weekly_evaluation_windows(weekly_dataset)

    assert len(windows) == 13
    monthly = windows[:-1]
    audit = windows[-1]
    assert [window.name for window in monthly] == [
        f"monthly_backtest_{month}"
        for month in pd.period_range("2022-03", "2023-02", freq="M")
    ]
    assert all(window.evaluation_scope == "seasonal_backtest" for window in monthly)
    assert audit.name == "reused_historical_audit"
    assert audit.evaluation_scope == "reused_historical_audit"
    assert audit.test_start == 800
    assert audit.test_stop == 1_000

    for window in windows:
        assert window.train_start == 0
        assert window.train_stop == window.test_start - 6
        assert window.embargo_start == window.train_stop
        assert window.embargo_stop == window.test_start
        assert window.embargo_stop - window.embargo_start == 6
        assert window.test_stop > window.test_start
        last_training_target_end = weekly_dataset[TARGET_END_COLUMN].iloc[
            window.train_stop - 1
        ]
        first_test_origin = weekly_dataset[FORECAST_ORIGIN_COLUMN].iloc[
            window.test_start
        ]
        assert last_training_target_end <= first_test_origin

    for window in monthly:
        test_origins = weekly_dataset[FORECAST_ORIGIN_COLUMN].iloc[
            window.test_start : window.test_stop
        ]
        assert test_origins.iloc[0].day == 1
        assert test_origins.iloc[-1] == test_origins.iloc[0] + pd.offsets.MonthEnd(0)
        assert window.test_stop <= audit.test_start


def test_expected_three_year_contract_produces_required_window_boundaries() -> None:
    weekly = synthetic_weekly_dataset(rows=1_060)
    origins = pd.date_range("2022-01-30", periods=len(weekly), freq="D")
    weekly[FORECAST_ORIGIN_COLUMN] = origins
    weekly[TARGET_START_COLUMN] = origins + pd.Timedelta(days=1)
    weekly[TARGET_END_COLUMN] = origins + pd.Timedelta(days=7)

    windows = build_weekly_evaluation_windows(weekly)

    assert windows[-1].test_start == 848
    assert windows[-1].test_stop == 1_060
    assert [window.name for window in windows[:-1]] == [
        f"monthly_backtest_{month}"
        for month in pd.period_range("2023-05", "2024-04", freq="M")
    ]
    assert all(
        window.embargo_stop - window.embargo_start == 6 for window in windows
    )


def test_predictions_use_only_the_three_stored_rule_columns_in_date_major_order(
    weekly_dataset: pd.DataFrame,
) -> None:
    original = weekly_dataset.copy(deep=True)
    artifacts = evaluate_weekly_baselines(weekly_dataset)

    pd.testing.assert_frame_equal(weekly_dataset, original)
    assert tuple(artifacts.predictions.columns) == PREDICTION_COLUMNS
    source = original.set_index(FORECAST_ORIGIN_COLUMN)
    for rule, source_column in BASELINE_RULE_COLUMNS:
        rule_predictions = artifacts.predictions.loc[
            artifacts.predictions["baseline_rule"].eq(rule)
        ]
        expected = source.loc[
            rule_predictions[FORECAST_ORIGIN_COLUMN], source_column
        ].to_numpy(dtype=float)
        np.testing.assert_array_equal(
            rule_predictions["predicted_7_day_total_raw_unit"], expected
        )

    first_window = artifacts.windows[0]
    first_origin = original[FORECAST_ORIGIN_COLUMN].iloc[first_window.test_start]
    first_rows = artifacts.predictions.loc[
        artifacts.predictions[FORECAST_ORIGIN_COLUMN].eq(first_origin)
    ]
    assert first_rows["baseline_rule"].tolist() == list(BASELINE_RULE_NAMES)
    expected_error = (
        artifacts.predictions["predicted_7_day_total_raw_unit"]
        - artifacts.predictions["actual_7_day_total_raw_unit"]
    )
    np.testing.assert_array_equal(
        artifacts.predictions["error_raw_unit"], expected_error
    )
    np.testing.assert_array_equal(
        artifacts.predictions["squared_error_raw_unit_squared"],
        np.square(expected_error),
    )
    for window in artifacts.predictions["window"].drop_duplicates():
        window_rows = artifacts.predictions.loc[
            artifacts.predictions["window"].eq(window)
        ]
        origins_by_rule = [
            window_rows.loc[
                window_rows["baseline_rule"].eq(rule),
                FORECAST_ORIGIN_COLUMN,
            ].tolist()
            for rule in BASELINE_RULE_NAMES
        ]
        assert origins_by_rule[1:] == origins_by_rule[:-1]


def test_changing_same_origin_target_does_not_change_its_predictions(
    weekly_dataset: pd.DataFrame,
) -> None:
    selected_position = 500
    selected_origin = weekly_dataset.loc[selected_position, FORECAST_ORIGIN_COLUMN]
    original = evaluate_weekly_baselines(weekly_dataset).predictions
    changed_input = weekly_dataset.copy()
    changed_input.loc[selected_position, WEEKLY_TARGET_COLUMN] += 1_000_000

    changed = evaluate_weekly_baselines(changed_input).predictions

    columns = ["baseline_rule", "predicted_7_day_total_raw_unit"]
    pd.testing.assert_frame_equal(
        original.loc[
            original[FORECAST_ORIGIN_COLUMN].eq(selected_origin), columns
        ].reset_index(drop=True),
        changed.loc[
            changed[FORECAST_ORIGIN_COLUMN].eq(selected_origin), columns
        ].reset_index(drop=True),
    )


def test_weekly_metrics_match_hand_calculation_and_zero_rules() -> None:
    metrics = calculate_weekly_metrics(
        actual=[10.0, 0.0, 20.0],
        predicted=[8.0, 4.0, 26.0],
    )

    assert metrics["mae_raw_unit"] == pytest.approx(4.0)
    assert metrics["rmse_raw_unit"] == pytest.approx(np.sqrt(56.0 / 3.0))
    assert metrics["mape_percent"] == pytest.approx(25.0)
    assert metrics["wape_percent"] == pytest.approx(40.0)
    assert metrics["mape_rows_used"] == 2
    assert metrics["mape_zero_actual_rows_excluded"] == 1


def test_all_zero_actuals_are_rejected_for_undefined_wape() -> None:
    with pytest.raises(
        ValueError,
        match="WAPE is undefined when every actual target is zero",
    ):
        calculate_weekly_metrics(
            actual=[0.0, 0.0],
            predicted=[2.0, -3.0],
        )


def test_artifact_tables_have_stable_schemas_scopes_and_manifest(
    weekly_artifacts,
) -> None:
    assert tuple(weekly_artifacts.weekly_dataset.columns) == WEEKLY_INPUT_COLUMNS
    assert tuple(weekly_artifacts.evaluation_windows.columns) == WINDOW_TABLE_COLUMNS
    assert tuple(weekly_artifacts.fold_metrics.columns) == FOLD_METRIC_COLUMNS
    assert tuple(weekly_artifacts.summary_metrics.columns) == SUMMARY_METRIC_COLUMNS
    assert tuple(weekly_artifacts.run_manifest.columns) == MANIFEST_COLUMNS
    assert len(weekly_artifacts.evaluation_windows) == 13
    assert len(weekly_artifacts.fold_metrics) == 39
    assert len(weekly_artifacts.summary_metrics) == 6
    assert weekly_artifacts.summary_metrics["evaluation_scope"].tolist() == [
        *(["seasonal_backtest"] * 3),
        *(["reused_historical_audit"] * 3),
    ]
    assert weekly_artifacts.summary_metrics["baseline_rule"].tolist() == [
        *BASELINE_RULE_NAMES,
        *BASELINE_RULE_NAMES,
    ]
    manifest = weekly_artifacts.run_manifest.iloc[0]
    assert manifest["target"] == WEEKLY_TARGET_COLUMN
    assert manifest["prediction_horizon_days"] == 7
    assert manifest["forecast_mode"] == "rolling_next_7_day_total"
    assert bool(manifest["overlapping_targets"])
    assert manifest["development_rows"] == 800
    assert manifest["reused_audit_rows"] == 200
    assert manifest["seasonal_backtests"] == 12
    assert manifest["minimum_training_origins"] == 365
    assert manifest["embargo_rows"] == 6


def test_pooled_and_reused_summary_metrics_match_independent_calculations(
    weekly_artifacts,
) -> None:
    for summary in weekly_artifacts.summary_metrics.itertuples(index=False):
        selected = weekly_artifacts.predictions.loc[
            weekly_artifacts.predictions["evaluation_scope"].eq(
                summary.evaluation_scope
            )
            & weekly_artifacts.predictions["baseline_rule"].eq(
                summary.baseline_rule
            )
        ]
        actual = selected["actual_7_day_total_raw_unit"].to_numpy(dtype=float)
        predicted = selected[
            "predicted_7_day_total_raw_unit"
        ].to_numpy(dtype=float)
        absolute_error = np.abs(predicted - actual)
        nonzero = actual != 0

        assert summary.windows_evaluated == selected["window"].nunique()
        assert summary.rows_evaluated == len(selected)
        assert summary.mae_raw_unit == pytest.approx(absolute_error.mean())
        assert summary.rmse_raw_unit == pytest.approx(
            np.sqrt(np.square(predicted - actual).mean())
        )
        assert summary.mape_percent == pytest.approx(
            np.mean(absolute_error[nonzero] / np.abs(actual[nonzero])) * 100
        )
        assert summary.wape_percent == pytest.approx(
            absolute_error.sum() / np.abs(actual).sum() * 100
        )
        assert summary.mape_rows_used == int(nonzero.sum())
        assert summary.mape_zero_actual_rows_excluded == int((~nonzero).sum())


def test_writer_emits_only_the_six_stable_csvs(
    weekly_artifacts, tmp_path: Path
) -> None:
    paths = write_weekly_evaluation_outputs(weekly_artifacts, tmp_path)

    expected = {
        WEEKLY_DATASET_FILENAME,
        EVALUATION_WINDOWS_FILENAME,
        PREDICTIONS_FILENAME,
        FOLD_METRICS_FILENAME,
        SUMMARY_METRICS_FILENAME,
        RUN_MANIFEST_FILENAME,
    }
    assert {path.name for path in tmp_path.glob("*.csv")} == expected
    assert set(paths) == {
        "weekly_dataset",
        "evaluation_windows",
        "predictions",
        "fold_metrics",
        "summary_metrics",
        "run_manifest",
    }
    assert tuple(pd.read_csv(paths["predictions"]).columns) == PREDICTION_COLUMNS
    assert tuple(pd.read_csv(paths["evaluation_windows"]).columns) == (
        WINDOW_TABLE_COLUMNS
    )


def test_markdown_and_report_record_provenance_contract_metrics_and_limitations(
    weekly_artifacts, tmp_path: Path
) -> None:
    kwargs = {
        "git_commit": "a" * 40,
        "source_working_tree_state": "clean",
        "input_filename": "daily_forecasting_features.csv",
        "evaluation_date": date(2026, 7, 24),
    }

    markdown = build_weekly_experiment_markdown(weekly_artifacts, **kwargs)

    required_text = (
        "# Weekly Baseline Evaluation",
        "- Experiment name: `weekly_baseline_evaluation`",
        f"- Git commit: `{'a' * 40}`",
        "- Source working tree: `clean`",
        "`target_7_day_total_raw_unit`",
        "`rolling_next_7_day_total`",
        "previous_7_day_total",
        "previous_14_to_8_day_total",
        "previous_4_week_mean_total",
        "six origins",
        "reused_historical_audit",
        "### Per-window metrics",
        "monthly_backtest_2022-03",
        "### Pooled seasonal and reused-audit metrics",
        "mape_percent",
        "wape_percent",
        WEEKLY_DATASET_FILENAME,
        RUN_MANIFEST_FILENAME,
        "physical meter unit is unconfirmed",
        "reconstructed from cumulative meter readings",
        "ingestion and release timestamps are unavailable",
        "errors are correlated",
        "not a fresh unseen test",
        "No verified 2025 target data",
        "no trained model and no weather comparison",
    )
    assert all(text in markdown for text in required_text)

    report_path = tmp_path / "weekly-baseline-evaluation.md"
    returned = write_weekly_experiment_report(
        weekly_artifacts,
        report_path,
        **kwargs,
    )
    assert returned == report_path
    assert report_path.read_text(encoding="utf-8") == markdown


@pytest.mark.parametrize(
    "invalid_columns",
    [
        list(WEEKLY_INPUT_COLUMNS[:-1]),
        [*WEEKLY_INPUT_COLUMNS, "unexpected"],
        [
            WEEKLY_INPUT_COLUMNS[1],
            WEEKLY_INPUT_COLUMNS[0],
            *WEEKLY_INPUT_COLUMNS[2:],
        ],
    ],
)
def test_validation_rejects_any_nonexact_column_contract(
    weekly_dataset: pd.DataFrame, invalid_columns: list[str]
) -> None:
    invalid = weekly_dataset.copy()
    if "unexpected" in invalid_columns:
        invalid["unexpected"] = 1

    with pytest.raises(ValueError, match="exactly match"):
        validate_weekly_evaluation_input(invalid.loc[:, invalid_columns])


def test_validation_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        validate_weekly_evaluation_input(pd.DataFrame(columns=WEEKLY_INPUT_COLUMNS))


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda frame: frame.__setitem__(
                FORECAST_ORIGIN_COLUMN,
                frame[FORECAST_ORIGIN_COLUMN].astype(str),
            )
            or frame.__setitem__(
                FORECAST_ORIGIN_COLUMN,
                frame[FORECAST_ORIGIN_COLUMN].mask(
                    frame.index == 10, "not-a-date"
                ),
            ),
            "valid dates",
        ),
        (
            lambda frame: frame.__setitem__(
                FORECAST_ORIGIN_COLUMN,
                frame[FORECAST_ORIGIN_COLUMN].mask(
                    frame.index == 10,
                    frame.loc[10, FORECAST_ORIGIN_COLUMN]
                    + pd.Timedelta(hours=1),
                ),
            ),
            "time-of-day",
        ),
        (
            lambda frame: frame.__setitem__(
                FORECAST_ORIGIN_COLUMN,
                frame[FORECAST_ORIGIN_COLUMN].mask(
                    frame.index == 10, frame.loc[9, FORECAST_ORIGIN_COLUMN]
                ),
            ),
            "duplicates",
        ),
        (
            lambda frame: frame.__setitem__(
                FORECAST_ORIGIN_COLUMN,
                pd.concat(
                    [
                        frame[FORECAST_ORIGIN_COLUMN].iloc[:10],
                        frame[FORECAST_ORIGIN_COLUMN].iloc[[11, 10]],
                        frame[FORECAST_ORIGIN_COLUMN].iloc[12:],
                    ],
                    ignore_index=True,
                ),
            ),
            "strictly ascending",
        ),
        (
            lambda frame: frame.__setitem__(
                FORECAST_ORIGIN_COLUMN,
                frame[FORECAST_ORIGIN_COLUMN].where(
                    frame.index < 10,
                    frame[FORECAST_ORIGIN_COLUMN] + pd.Timedelta(days=1),
                ),
            ),
            "consecutive calendar days",
        ),
    ],
)
def test_validation_rejects_invalid_origin_timelines(
    weekly_dataset: pd.DataFrame, mutation, message: str
) -> None:
    invalid = weekly_dataset.copy()
    mutation(invalid)

    with pytest.raises(ValueError, match=message):
        validate_weekly_evaluation_input(invalid)


@pytest.mark.parametrize(
    "column",
    (FORECAST_ORIGIN_COLUMN, TARGET_START_COLUMN, TARGET_END_COLUMN),
)
def test_validation_rejects_missing_or_timezone_aware_dates(
    weekly_dataset: pd.DataFrame, column: str
) -> None:
    missing = weekly_dataset.copy()
    missing.loc[10, column] = pd.NaT
    with pytest.raises(ValueError, match="must not be missing"):
        validate_weekly_evaluation_input(missing)

    timezone_aware = weekly_dataset.copy()
    timezone_aware[column] = timezone_aware[column].dt.tz_localize("UTC")
    with pytest.raises(ValueError, match="timezone-naive"):
        validate_weekly_evaluation_input(timezone_aware)


@pytest.mark.parametrize(
    ("column", "offset", "message"),
    [
        (TARGET_START_COLUMN, 2, "exactly one day"),
        (TARGET_END_COLUMN, 8, "exactly seven days"),
    ],
)
def test_validation_rejects_misaligned_target_dates(
    weekly_dataset: pd.DataFrame, column: str, offset: int, message: str
) -> None:
    invalid = weekly_dataset.copy()
    invalid.loc[10, column] = (
        invalid.loc[10, FORECAST_ORIGIN_COLUMN] + pd.Timedelta(days=offset)
    )

    with pytest.raises(ValueError, match=message):
        validate_weekly_evaluation_input(invalid)


@pytest.mark.parametrize("column", WEEKLY_INPUT_COLUMNS[3:])
@pytest.mark.parametrize(
    "bad_value",
    [np.nan, np.inf, -np.inf, "not-numeric", True],
)
def test_validation_rejects_missing_nonnumeric_or_nonfinite_values(
    weekly_dataset: pd.DataFrame, column: str, bad_value: object
) -> None:
    invalid = weekly_dataset.copy()
    if isinstance(bad_value, (str, bool)):
        invalid[column] = invalid[column].astype(object)
    invalid.loc[10, column] = bad_value

    with pytest.raises(ValueError, match="numeric|finite"):
        validate_weekly_evaluation_input(invalid)


@pytest.mark.parametrize(
    "config",
    [
        WeeklyEvaluationConfig(reused_audit_fraction=0),
        WeeklyEvaluationConfig(reused_audit_fraction=1),
        WeeklyEvaluationConfig(reused_audit_fraction=float("nan")),
        WeeklyEvaluationConfig(seasonal_backtests=0),
        WeeklyEvaluationConfig(minimum_training_origins=0),
        WeeklyEvaluationConfig(horizon_days=6),
        WeeklyEvaluationConfig(horizon_days=8),
    ],
)
def test_invalid_config_is_rejected(
    weekly_dataset: pd.DataFrame, config: WeeklyEvaluationConfig
) -> None:
    with pytest.raises(ValueError):
        evaluate_weekly_baselines(weekly_dataset, config)


def test_insufficient_history_for_complete_months_fails_clearly() -> None:
    with pytest.raises(ValueError, match="Not enough complete forecast-origin months"):
        evaluate_weekly_baselines(synthetic_weekly_dataset(rows=500))


def test_metric_validation_rejects_empty_mismatched_and_nonfinite_inputs() -> None:
    with pytest.raises(ValueError, match="at least one"):
        calculate_weekly_metrics([], [])
    with pytest.raises(ValueError, match="same shape"):
        calculate_weekly_metrics([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        calculate_weekly_metrics([1.0], [np.inf])


def test_report_rejects_unverified_source_state(weekly_artifacts) -> None:
    kwargs = {
        "git_commit": "a" * 40,
        "input_filename": "daily_forecasting_features.csv",
        "evaluation_date": date(2026, 7, 24),
    }
    with pytest.raises(ValueError, match="clean tree"):
        build_weekly_experiment_markdown(
            weekly_artifacts,
            source_working_tree_state="dirty",
            **kwargs,
        )
    with pytest.raises(ValueError, match="must not be blank"):
        build_weekly_experiment_markdown(
            weekly_artifacts,
            git_commit=" ",
            source_working_tree_state="clean",
            input_filename="daily_forecasting_features.csv",
            evaluation_date=date(2026, 7, 24),
        )
