import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_analysis.forecasting import (
    BASELINE_PREDICTOR_COLUMNS,
    WEATHER_AUGMENTED_PREDICTOR_COLUMNS,
)
from energy_analysis.modeling import (
    ModelingConfig,
    build_evaluation_windows,
    evaluate_baseline_models,
    write_modeling_artifacts,
)
from energy_analysis.modeling_cli import main as modeling_main
from energy_analysis.model_reporting import write_modeling_report


def sample_training_tables(periods: int = 600) -> tuple[pd.DataFrame, pd.DataFrame]:
    row = np.arange(periods, dtype="float64")
    dates = pd.date_range("2022-01-01", periods=periods, freq="D")
    target = 1000 + 2 * row + 50 * np.sin(2 * np.pi * row / 7)
    baseline = pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": target,
        }
    )
    for index, column in enumerate(BASELINE_PREDICTOR_COLUMNS, start=1):
        baseline[column] = row / index + index
    baseline["consumption_lag_1"] = np.roll(target, 1)
    baseline["consumption_lag_7"] = np.roll(target, 7)

    weather = baseline.copy()
    for index, column in enumerate(
        WEATHER_AUGMENTED_PREDICTOR_COLUMNS[len(BASELINE_PREDICTOR_COLUMNS) :],
        start=1,
    ):
        weather[column] = 10 + np.sin(row / (index + 2))
    return baseline, weather


def compact_config() -> ModelingConfig:
    return ModelingConfig(
        final_holdout_fraction=0.20,
        seasonal_backtests=3,
        minimum_training_days=180,
    )


def test_evaluation_windows_keep_future_rows_out_of_training() -> None:
    baseline, _ = sample_training_tables()

    windows = build_evaluation_windows(baseline["date"], compact_config())

    assert len(windows) == 4
    assert windows[-1].name == "final_holdout"
    assert windows[-1].train_stop == 480
    assert windows[-1].test_start == 480
    assert windows[-1].test_stop == 600
    for window in windows:
        assert window.train_stop == window.test_start
        assert window.train_stop <= window.test_start
        assert window.test_stop <= len(baseline)
    assert all(window.test_stop <= 480 for window in windows[:-1])
    assert [window.test_stop - window.test_start for window in windows[:-1]] == [
        31,
        28,
        31,
    ]


def test_default_windows_span_multiple_seasons_before_final_holdout() -> None:
    dates = pd.Series(pd.date_range("2022-01-31", periods=1066, freq="D"))

    windows = build_evaluation_windows(dates)

    test_starts = [dates.iloc[window.test_start] for window in windows[:-1]]
    assert [date.month for date in test_starts] == [
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        1,
        2,
        3,
        4,
        5,
    ]
    assert windows[-1].test_stop - windows[-1].test_start == 214


def test_models_produce_expected_fold_and_summary_contracts() -> None:
    baseline, weather = sample_training_tables()

    artifacts = evaluate_baseline_models(baseline, weather, compact_config())

    assert len(artifacts.evaluation_windows) == 4
    assert len(artifacts.fold_metrics) == 24
    assert len(artifacts.summary_metrics) == 12
    assert set(artifacts.predictions["model"]) == {
        "naive_previous_day",
        "naive_previous_week",
        "linear_regression",
        "ridge_regression",
    }
    assert set(artifacts.predictions["feature_set"]) == {
        "persistence",
        "baseline",
        "weather_augmented",
    }
    assert artifacts.predictions["predicted_consumption_raw_unit"].notna().all()
    assert set(artifacts.period_metrics["period_type"]) == {
        "calendar_month",
        "season",
    }
    assert artifacts.run_manifest.loc[0, "prediction_horizon_days"] == 1


def test_test_targets_never_change_predictions_for_the_same_window() -> None:
    baseline, weather = sample_training_tables()
    config = compact_config()
    original = evaluate_baseline_models(baseline, weather, config)
    first_window = original.evaluation_windows.iloc[0]
    test_mask = baseline["date"].between(
        first_window["test_start"], first_window["test_end"]
    )
    changed_baseline = baseline.copy()
    changed_weather = weather.copy()
    changed_baseline.loc[test_mask, "total_consumption_raw_unit"] += 1_000_000
    changed_weather.loc[test_mask, "total_consumption_raw_unit"] += 1_000_000

    rebuilt = evaluate_baseline_models(changed_baseline, changed_weather, config)

    original_predictions = original.predictions.loc[
        original.predictions["window"].eq("monthly_backtest_2023-01"),
        ["model", "feature_set", "date", "predicted_consumption_raw_unit"],
    ].reset_index(drop=True)
    rebuilt_predictions = rebuilt.predictions.loc[
        rebuilt.predictions["window"].eq("monthly_backtest_2023-01"),
        ["model", "feature_set", "date", "predicted_consumption_raw_unit"],
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(original_predictions, rebuilt_predictions)


def test_weather_tables_must_use_the_same_dates_and_targets() -> None:
    baseline, weather = sample_training_tables()
    weather.loc[10, "date"] = weather.loc[10, "date"] + pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="unique and increasing"):
        evaluate_baseline_models(baseline, weather, compact_config())

    _, weather = sample_training_tables()
    weather.loc[10, "total_consumption_raw_unit"] += 1
    with pytest.raises(ValueError, match="targets must match exactly"):
        evaluate_baseline_models(baseline, weather, compact_config())


def test_weather_models_are_optional() -> None:
    baseline, _ = sample_training_tables()

    artifacts = evaluate_baseline_models(baseline, None, compact_config())

    assert "weather_augmented" not in set(artifacts.predictions["feature_set"])
    assert len(artifacts.fold_metrics) == 16


def test_writer_uses_expected_local_output_files(tmp_path: Path) -> None:
    baseline, weather = sample_training_tables()
    artifacts = evaluate_baseline_models(baseline, weather, compact_config())

    write_modeling_artifacts(artifacts, tmp_path)

    expected = {
        "modeling_evaluation_windows.csv",
        "modeling_predictions.csv",
        "modeling_fold_metrics.csv",
        "modeling_summary_metrics.csv",
        "modeling_period_metrics.csv",
        "modeling_run_manifest.csv",
    }
    assert {path.name for path in tmp_path.glob("*.csv")} == expected
    summary = pd.read_csv(tmp_path / "modeling_summary_metrics.csv")
    assert len(summary) == 12
    manifest = pd.read_csv(tmp_path / "modeling_run_manifest.csv")
    assert manifest.loc[0, "forecast_mode"] == "rolling_one_day_ahead"


def test_presentation_report_contains_summary_tables_and_figures(
    tmp_path: Path,
) -> None:
    baseline, weather = sample_training_tables()
    artifacts = evaluate_baseline_models(baseline, weather, compact_config())

    write_modeling_report(artifacts, tmp_path)

    expected_tables = {
        "model_comparison.csv",
        "monthly_performance.csv",
        "seasonal_performance.csv",
    }
    expected_figures = {
        "01_holdout_wape_comparison.png",
        "02_monthly_mae.png",
        "03_seasonal_mae.png",
        "04_holdout_actual_vs_predicted.png",
    }
    assert (tmp_path / "executive-summary.md").is_file()
    actual_tables = {path.name for path in (tmp_path / "tables").glob("*.csv")}
    actual_figures = {path.name for path in (tmp_path / "figures").glob("*.png")}
    assert actual_tables == expected_tables
    assert actual_figures == expected_figures
    assert all(
        path.stat().st_size > 1_000
        for path in (tmp_path / "figures").glob("*.png")
    )
    summary_text = (tmp_path / "executive-summary.md").read_text(encoding="utf-8")
    assert "one daily system-consumption value" in summary_text
    assert "monthly windows are evaluation periods" in summary_text


def test_cli_reads_training_tables_without_modifying_them(
    tmp_path: Path, monkeypatch
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    report_dir = tmp_path / "report"
    input_dir.mkdir()
    baseline, weather = sample_training_tables()
    baseline_path = input_dir / "baseline_training_dataset.csv"
    weather_path = input_dir / "weather_augmented_training_dataset.csv"
    baseline.to_csv(baseline_path, index=False)
    weather.to_csv(weather_path, index=False)
    original_baseline = baseline_path.read_bytes()
    original_weather = weather_path.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "energy-train-baselines",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--report-dir",
            str(report_dir),
            "--seasonal-backtests",
            "3",
            "--minimum-training-days",
            "180",
        ],
    )

    modeling_main()

    assert (output_dir / "modeling_summary_metrics.csv").is_file()
    assert (report_dir / "executive-summary.md").is_file()
    assert baseline_path.read_bytes() == original_baseline
    assert weather_path.read_bytes() == original_weather
