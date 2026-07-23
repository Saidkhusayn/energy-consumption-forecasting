from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_analysis.evaluation import (
    BASELINE_RULE_COLUMNS,
    BASELINE_RULE_NAMES,
    DATE_COLUMN,
    METRIC_COLUMNS,
    METRICS_FILENAME,
    PREDICTION_COLUMNS,
    PREDICTIONS_FILENAME,
    REQUIRED_INPUT_COLUMNS,
    SPLIT_COLUMNS,
    SPLITS_FILENAME,
    TARGET_COLUMN,
    build_experiment_markdown,
    calculate_metrics,
    chronological_development_holdout_split,
    create_chronological_evaluation_split,
    evaluate_naive_baselines,
    validate_evaluation_input,
    write_evaluation_outputs,
    write_experiment_report,
)


def _synthetic_evaluation_data(rows: int = 500) -> pd.DataFrame:
    position = np.arange(rows, dtype=float)
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.date_range("2022-01-01", periods=rows, freq="D"),
            TARGET_COLUMN: 1_000.0 + position * 2.0,
            "consumption_lag_1": 900.0 + position,
            "consumption_lag_7": 700.0 + position * 0.5,
            "consumption_rolling_mean_7": 800.0 + position * 0.25,
        }
    )


@pytest.fixture
def evaluation_data() -> pd.DataFrame:
    return _synthetic_evaluation_data()


@pytest.fixture
def evaluation_artifacts(evaluation_data: pd.DataFrame):
    return evaluate_naive_baselines(evaluation_data)


def test_rule_mappings_and_output_schemas_are_exact() -> None:
    assert BASELINE_RULE_COLUMNS == (
        ("previous_day", "consumption_lag_1"),
        ("previous_week", "consumption_lag_7"),
        ("previous_7_day_mean", "consumption_rolling_mean_7"),
    )
    assert BASELINE_RULE_NAMES == (
        "previous_day",
        "previous_week",
        "previous_7_day_mean",
    )
    assert REQUIRED_INPUT_COLUMNS == (
        "date",
        "total_consumption_raw_unit",
        "consumption_lag_1",
        "consumption_lag_7",
        "consumption_rolling_mean_7",
    )
    assert PREDICTION_COLUMNS == (
        "experiment_name",
        "evaluation_stage",
        "fold",
        "date",
        "baseline_rule",
        "actual_total_consumption_raw_unit",
        "predicted_total_consumption_raw_unit",
        "error_raw_unit",
        "absolute_error_raw_unit",
        "squared_error_raw_unit_squared",
        "absolute_percentage_error_percent",
        "mape_eligible",
    )
    assert METRIC_COLUMNS == (
        "experiment_name",
        "evaluation_stage",
        "fold",
        "baseline_rule",
        "evaluation_start_date",
        "evaluation_end_date",
        "rows_evaluated",
        "mae_raw_unit",
        "rmse_raw_unit",
        "mape_percent",
        "mape_rows_used",
        "mape_zero_actual_rows_excluded",
    )
    assert SPLIT_COLUMNS == (
        "split_name",
        "fold",
        "role",
        "start_date",
        "end_date",
        "row_count",
    )


def test_evaluation_uses_fixed_rule_columns_without_mutating_input(
    evaluation_data: pd.DataFrame,
) -> None:
    original = evaluation_data.copy(deep=True)

    artifacts = evaluate_naive_baselines(evaluation_data)

    pd.testing.assert_frame_equal(evaluation_data, original)
    source_by_date = original.set_index(DATE_COLUMN)
    for rule_name, source_column in BASELINE_RULE_COLUMNS:
        rule_predictions = artifacts.predictions.loc[
            artifacts.predictions["baseline_rule"].eq(rule_name)
        ]
        expected = source_by_date.loc[
            rule_predictions[DATE_COLUMN], source_column
        ].to_numpy(dtype=float)
        np.testing.assert_array_equal(
            rule_predictions["predicted_total_consumption_raw_unit"], expected
        )

    expected_error = (
        artifacts.predictions["predicted_total_consumption_raw_unit"]
        - artifacts.predictions["actual_total_consumption_raw_unit"]
    )
    np.testing.assert_array_equal(
        artifacts.predictions["error_raw_unit"], expected_error
    )
    np.testing.assert_array_equal(
        artifacts.predictions["absolute_error_raw_unit"], np.abs(expected_error)
    )
    np.testing.assert_array_equal(
        artifacts.predictions["squared_error_raw_unit_squared"],
        np.square(expected_error),
    )

    artifacts.eligible_data.loc[0, TARGET_COLUMN] = -1.0
    assert evaluation_data.loc[0, TARGET_COLUMN] == original.loc[0, TARGET_COLUMN]


def test_changing_same_day_target_does_not_change_that_dates_predictions(
    evaluation_data: pd.DataFrame,
) -> None:
    selected_position = 375
    selected_date = evaluation_data.loc[selected_position, DATE_COLUMN]
    original_predictions = evaluate_naive_baselines(evaluation_data).predictions

    changed = evaluation_data.copy()
    changed.loc[selected_position, TARGET_COLUMN] = 999_999.0
    changed_predictions = evaluate_naive_baselines(changed).predictions

    original_selected = original_predictions.loc[
        original_predictions[DATE_COLUMN].eq(selected_date),
        ["baseline_rule", "predicted_total_consumption_raw_unit"],
    ].reset_index(drop=True)
    changed_selected = changed_predictions.loc[
        changed_predictions[DATE_COLUMN].eq(selected_date),
        ["baseline_rule", "predicted_total_consumption_raw_unit"],
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(original_selected, changed_selected)


def test_signed_error_is_positive_for_overprediction_and_negative_for_underprediction(
    evaluation_data: pd.DataFrame,
) -> None:
    overprediction_date = evaluation_data.loc[365, DATE_COLUMN]
    underprediction_date = evaluation_data.loc[366, DATE_COLUMN]
    evaluation_data.loc[365, TARGET_COLUMN] = 100.0
    evaluation_data.loc[366, TARGET_COLUMN] = 10_000.0

    predictions = evaluate_naive_baselines(evaluation_data).predictions
    overprediction_errors = predictions.loc[
        predictions[DATE_COLUMN].eq(overprediction_date), "error_raw_unit"
    ]
    underprediction_errors = predictions.loc[
        predictions[DATE_COLUMN].eq(underprediction_date), "error_raw_unit"
    ]

    assert overprediction_errors.gt(0).all()
    assert underprediction_errors.lt(0).all()


def test_chronological_split_uses_floor_based_80_20_cutoff(
    evaluation_data: pd.DataFrame,
) -> None:
    development, holdout = chronological_development_holdout_split(evaluation_data)

    assert len(development) == 400
    assert len(holdout) == 100
    pd.testing.assert_series_equal(
        development[DATE_COLUMN],
        evaluation_data.iloc[:400][DATE_COLUMN],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        holdout[DATE_COLUMN],
        evaluation_data.iloc[400:][DATE_COLUMN],
        check_names=False,
    )

    non_round_data = evaluation_data.iloc[:499]
    development, holdout = chronological_development_holdout_split(non_round_data)
    assert len(development) == 399
    assert len(holdout) == 100


def test_expanding_folds_are_consecutive_near_equal_and_exclude_holdout(
    evaluation_data: pd.DataFrame,
) -> None:
    split = create_chronological_evaluation_split(evaluation_data)

    assert len(split.folds) == 4
    validation_sizes = [len(fold.validation) for fold in split.folds]
    training_sizes = [len(fold.training) for fold in split.folds]
    assert validation_sizes == [9, 9, 9, 8]
    assert max(validation_sizes) - min(validation_sizes) == 1
    assert training_sizes == [365, 374, 383, 392]

    expected_validation = evaluation_data.iloc[365:400].reset_index(drop=True)
    actual_validation = pd.concat(
        [fold.validation for fold in split.folds], ignore_index=True
    )
    pd.testing.assert_frame_equal(actual_validation, expected_validation)

    for fold_number, fold in enumerate(split.folds, start=1):
        assert fold.fold == fold_number
        assert fold.training[DATE_COLUMN].iloc[0] == evaluation_data[DATE_COLUMN].iloc[0]
        assert (
            fold.training[DATE_COLUMN].iloc[-1] + pd.Timedelta(days=1)
            == fold.validation[DATE_COLUMN].iloc[0]
        )
        assert fold.validation[DATE_COLUMN].diff().dropna().eq(pd.Timedelta(days=1)).all()

    validation_dates = set(actual_validation[DATE_COLUMN])
    holdout_dates = set(split.holdout[DATE_COLUMN])
    assert validation_dates.isdisjoint(holdout_dates)
    assert all(
        set(fold.training[DATE_COLUMN]).isdisjoint(holdout_dates)
        for fold in split.folds
    )
    pd.testing.assert_frame_equal(
        split.holdout.reset_index(drop=True),
        evaluation_data.iloc[400:].reset_index(drop=True),
    )


def test_minimum_valid_development_size_produces_four_nonempty_folds(
    evaluation_data: pd.DataFrame,
) -> None:
    artifacts = evaluate_naive_baselines(evaluation_data.iloc[:462])

    assert len(artifacts.chronological_split.development) == 369
    assert [len(fold.validation) for fold in artifacts.chronological_split.folds] == [
        1,
        1,
        1,
        1,
    ]


def test_predictions_have_stable_date_major_rule_order_and_same_dates(
    evaluation_artifacts,
) -> None:
    predictions = evaluation_artifacts.predictions

    assert tuple(predictions.columns) == PREDICTION_COLUMNS
    assert len(predictions) == (35 + 100) * 3
    assert str(predictions["fold"].dtype) == "Int64"

    expected_keys: list[tuple[str, int | None, pd.Timestamp, str]] = []
    for fold in evaluation_artifacts.chronological_split.folds:
        expected_keys.extend(
            (
                "walk_forward_validation",
                fold.fold,
                row_date,
                rule_name,
            )
            for row_date in fold.validation[DATE_COLUMN]
            for rule_name in BASELINE_RULE_NAMES
        )
    expected_keys.extend(
        ("final_holdout", None, row_date, rule_name)
        for row_date in evaluation_artifacts.chronological_split.holdout[DATE_COLUMN]
        for rule_name in BASELINE_RULE_NAMES
    )
    actual_keys = [
        (
            row.evaluation_stage,
            None if pd.isna(row.fold) else int(row.fold),
            row.date,
            row.baseline_rule,
        )
        for row in predictions.itertuples(index=False)
    ]
    assert actual_keys == expected_keys

    for evaluation_stage in ("walk_forward_validation", "final_holdout"):
        stage_predictions = predictions.loc[
            predictions["evaluation_stage"].eq(evaluation_stage)
        ]
        dates_by_rule = [
            stage_predictions.loc[
                stage_predictions["baseline_rule"].eq(rule_name), DATE_COLUMN
            ].tolist()
            for rule_name in BASELINE_RULE_NAMES
        ]
        assert dates_by_rule[0] == dates_by_rule[1] == dates_by_rule[2]


def test_metrics_and_split_tables_have_stable_schema_and_order(
    evaluation_artifacts,
) -> None:
    metrics = evaluation_artifacts.metrics
    splits = evaluation_artifacts.splits

    assert tuple(metrics.columns) == METRIC_COLUMNS
    assert tuple(splits.columns) == SPLIT_COLUMNS
    assert str(metrics["fold"].dtype) == "Int64"
    assert str(splits["fold"].dtype) == "Int64"
    assert len(metrics) == 18

    expected_metric_keys = [
        ("walk_forward_validation", fold, rule_name)
        for fold in range(1, 5)
        for rule_name in BASELINE_RULE_NAMES
    ]
    expected_metric_keys.extend(
        ("walk_forward_overall", None, rule_name)
        for rule_name in BASELINE_RULE_NAMES
    )
    expected_metric_keys.extend(
        ("final_holdout", None, rule_name) for rule_name in BASELINE_RULE_NAMES
    )
    actual_metric_keys = [
        (
            row.evaluation_stage,
            None if pd.isna(row.fold) else int(row.fold),
            row.baseline_rule,
        )
        for row in metrics.itertuples(index=False)
    ]
    assert actual_metric_keys == expected_metric_keys

    assert splits["split_name"].tolist() == [
        "development_period",
        "fold_1_training",
        "fold_1_validation",
        "fold_2_training",
        "fold_2_validation",
        "fold_3_training",
        "fold_3_validation",
        "fold_4_training",
        "fold_4_validation",
        "final_holdout",
    ]
    assert splits["role"].tolist() == [
        "development",
        "training",
        "validation",
        "training",
        "validation",
        "training",
        "validation",
        "training",
        "validation",
        "test",
    ]
    assert splits["row_count"].tolist() == [
        400,
        365,
        9,
        374,
        9,
        383,
        9,
        392,
        8,
        100,
    ]


def test_calculate_metrics_matches_hand_calculation_and_excludes_zero_actuals() -> None:
    result = calculate_metrics(
        actual=[10.0, 0.0, 20.0],
        predicted=[8.0, 4.0, 26.0],
    )

    assert result["mae_raw_unit"] == pytest.approx(4.0)
    assert result["rmse_raw_unit"] == pytest.approx(np.sqrt(56.0 / 3.0))
    assert result["mape_percent"] == pytest.approx(25.0)
    assert result["mape_rows_used"] == 2
    assert result["mape_zero_actual_rows_excluded"] == 1


def test_calculate_metrics_reports_nan_mape_when_all_actuals_are_zero() -> None:
    result = calculate_metrics(actual=[0.0, 0.0], predicted=[2.0, -3.0])

    assert result["mae_raw_unit"] == pytest.approx(2.5)
    assert result["rmse_raw_unit"] == pytest.approx(np.sqrt(6.5))
    assert np.isnan(result["mape_percent"])
    assert result["mape_rows_used"] == 0
    assert result["mape_zero_actual_rows_excluded"] == 2


def test_zero_actual_prediction_rows_are_marked_ineligible_for_mape(
    evaluation_data: pd.DataFrame,
) -> None:
    zero_date = evaluation_data.loc[365, DATE_COLUMN]
    evaluation_data.loc[365, TARGET_COLUMN] = 0.0

    predictions = evaluate_naive_baselines(evaluation_data).predictions
    zero_rows = predictions.loc[predictions[DATE_COLUMN].eq(zero_date)]

    assert len(zero_rows) == len(BASELINE_RULE_NAMES)
    assert not zero_rows["mape_eligible"].any()
    assert zero_rows["absolute_percentage_error_percent"].isna().all()


@pytest.mark.parametrize("missing_column", REQUIRED_INPUT_COLUMNS)
def test_validation_rejects_each_missing_required_column(
    evaluation_data: pd.DataFrame, missing_column: str
) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_evaluation_input(evaluation_data.drop(columns=missing_column))


def test_validation_rejects_empty_input() -> None:
    empty = pd.DataFrame(columns=REQUIRED_INPUT_COLUMNS)

    with pytest.raises(ValueError, match="at least one row"):
        validate_evaluation_input(empty)


@pytest.mark.parametrize("bad_date", ["not-a-date", None, pd.NaT])
def test_validation_rejects_invalid_or_missing_dates(
    evaluation_data: pd.DataFrame, bad_date: object
) -> None:
    invalid = evaluation_data.copy()
    invalid[DATE_COLUMN] = invalid[DATE_COLUMN].astype(object)
    invalid.loc[10, DATE_COLUMN] = bad_date

    with pytest.raises(ValueError, match="dates"):
        validate_evaluation_input(invalid)


def test_validation_rejects_time_of_day_values(
    evaluation_data: pd.DataFrame,
) -> None:
    invalid = evaluation_data.copy()
    invalid.loc[10, DATE_COLUMN] += pd.Timedelta(hours=1)

    with pytest.raises(ValueError, match="time-of-day"):
        validate_evaluation_input(invalid)


def test_validation_rejects_duplicate_dates(evaluation_data: pd.DataFrame) -> None:
    invalid = evaluation_data.copy()
    invalid.loc[10, DATE_COLUMN] = invalid.loc[9, DATE_COLUMN]

    with pytest.raises(ValueError, match="duplicates"):
        validate_evaluation_input(invalid)


def test_validation_rejects_unsorted_dates_without_reordering(
    evaluation_data: pd.DataFrame,
) -> None:
    invalid = evaluation_data.copy()
    invalid.loc[[10, 11], DATE_COLUMN] = invalid.loc[[11, 10], DATE_COLUMN].to_numpy()
    original_order = invalid[DATE_COLUMN].copy()

    with pytest.raises(ValueError, match="strictly ascending"):
        validate_evaluation_input(invalid)

    pd.testing.assert_series_equal(invalid[DATE_COLUMN], original_order)


def test_validation_rejects_date_gaps(evaluation_data: pd.DataFrame) -> None:
    invalid = evaluation_data.copy()
    invalid.loc[10:, DATE_COLUMN] += pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="consecutive calendar days"):
        validate_evaluation_input(invalid)


@pytest.mark.parametrize("column", REQUIRED_INPUT_COLUMNS[1:])
def test_validation_rejects_nonnumeric_values(
    evaluation_data: pd.DataFrame, column: str
) -> None:
    invalid = evaluation_data.copy()
    invalid[column] = invalid[column].astype(object)
    invalid.loc[10, column] = "not-numeric"

    with pytest.raises(ValueError, match="numeric values"):
        validate_evaluation_input(invalid)


@pytest.mark.parametrize("column", REQUIRED_INPUT_COLUMNS[1:])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_validation_rejects_nonfinite_values(
    evaluation_data: pd.DataFrame, column: str, bad_value: float
) -> None:
    invalid = evaluation_data.copy()
    invalid.loc[10, column] = bad_value

    with pytest.raises(ValueError, match="finite values"):
        validate_evaluation_input(invalid)


def test_evaluation_rejects_insufficient_development_rows(
    evaluation_data: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="Insufficient rows"):
        evaluate_naive_baselines(evaluation_data.iloc[:461])


def test_evaluation_rejects_empty_final_holdout(
    evaluation_data: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="holdout must not be empty"):
        evaluate_naive_baselines(evaluation_data, development_fraction=1.0)


def test_output_writer_uses_exact_filenames_schemas_and_date_format(
    evaluation_artifacts, tmp_path: Path
) -> None:
    output_dir = tmp_path / "generated"

    output_paths = write_evaluation_outputs(evaluation_artifacts, output_dir)

    assert output_paths == {
        "predictions": output_dir / PREDICTIONS_FILENAME,
        "metrics": output_dir / METRICS_FILENAME,
        "splits": output_dir / SPLITS_FILENAME,
    }
    assert {path.name for path in output_dir.iterdir()} == {
        PREDICTIONS_FILENAME,
        METRICS_FILENAME,
        SPLITS_FILENAME,
    }
    assert tuple(pd.read_csv(output_paths["predictions"], nrows=0).columns) == (
        PREDICTION_COLUMNS
    )
    assert tuple(pd.read_csv(output_paths["metrics"], nrows=0).columns) == (
        METRIC_COLUMNS
    )
    assert tuple(pd.read_csv(output_paths["splits"], nrows=0).columns) == SPLIT_COLUMNS

    saved_predictions = pd.read_csv(output_paths["predictions"])
    saved_metrics = pd.read_csv(output_paths["metrics"])
    saved_splits = pd.read_csv(output_paths["splits"])
    assert saved_predictions[DATE_COLUMN].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert saved_metrics["evaluation_start_date"].str.fullmatch(
        r"\d{4}-\d{2}-\d{2}"
    ).all()
    assert saved_splits["start_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()


def test_report_contains_contract_results_and_required_limitations(
    evaluation_artifacts, tmp_path: Path
) -> None:
    commit = "a" * 40
    input_path = tmp_path / "private" / "baseline_training_dataset.csv"

    markdown = build_experiment_markdown(
        evaluation_artifacts,
        git_commit=commit,
        source_working_tree_state="clean",
        input_filename=input_path,
        evaluation_date=date(2026, 7, 22),
    )

    required_text = (
        "# Naive Baseline Evaluation",
        "Evaluation date: `2026-07-22`",
        f"Git commit: `{commit}`",
        "Source working tree: `clean`",
        "Input filename: `baseline_training_dataset.csv`",
        "Target: `total_consumption_raw_unit`",
        "Unit description: raw meter units",
        "Forecast horizon: one day ahead",
        "Eligible rows: 500",
        "previous_day",
        "consumption_lag_1",
        "previous_week",
        "consumption_lag_7",
        "previous_7_day_mean",
        "consumption_rolling_mean_7",
        "floor(N * 0.80)",
        "exactly 365 initial training rows",
        "4 consecutive, near-equal validation blocks",
        "Dates are never shuffled",
        "MAPE excludes only rows whose actual target is zero",
        PREDICTIONS_FILENAME,
        METRICS_FILENAME,
        SPLITS_FILENAME,
        "physical meter unit is unconfirmed",
        "evaluation is retrospective",
        "reconstructed by evenly allocating cumulative-reading intervals",
        "lacks ingestion and release timestamps",
        "No 2025 accuracy can be calculated",
        "no trained model and no weather comparison",
    )
    for text in required_text:
        assert text in markdown
    assert str(input_path.parent) not in markdown
    for exact_range in (
        "2022-01-01 | 2023-02-04 | 400",
        "2022-01-01 | 2022-12-31 | 365",
        "2023-01-01 | 2023-01-09 | 9",
        "2023-01-10 | 2023-01-18 | 9",
        "2023-01-19 | 2023-01-27 | 9",
        "2023-01-28 | 2023-02-04 | 8",
        "2023-02-05 | 2023-05-15 | 100",
    ):
        assert exact_range in markdown

    lines = markdown.splitlines()
    results_header_index = lines.index(
        "| Stage | Fold | Rule | Start | End | Rows | MAE | RMSE | MAPE (%) | "
        "MAPE rows | Zero actuals excluded |"
    )
    result_table_lines = lines[results_header_index : results_header_index + 20]
    assert len(result_table_lines) == 20
    assert all(line.count("|") == 12 for line in result_table_lines)


def test_report_writer_uses_requested_temp_path_and_matches_renderer(
    evaluation_artifacts, tmp_path: Path
) -> None:
    report_path = tmp_path / "docs" / "experiments" / "naive-baseline-evaluation.md"
    kwargs = {
        "git_commit": "b" * 40,
        "source_working_tree_state": "clean",
        "input_filename": tmp_path / "baseline_training_dataset.csv",
        "evaluation_date": date(2026, 7, 22),
    }

    returned_path = write_experiment_report(
        evaluation_artifacts,
        report_path,
        **kwargs,
    )

    assert returned_path == report_path
    assert report_path.read_text(encoding="utf-8") == build_experiment_markdown(
        evaluation_artifacts,
        **kwargs,
    )
