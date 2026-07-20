from pathlib import Path

import numpy as np
import pandas as pd

from energy_analysis.forecasting import (
    BASELINE_PREDICTOR_COLUMNS,
    WEATHER_AUGMENTED_PREDICTOR_COLUMNS,
)
from energy_analysis.model_selection import (
    NonlinearConfig,
    evaluate_and_select_model,
    load_model_payload,
    write_model_selection_artifacts,
)
from energy_analysis.model_selection_reporting import write_model_selection_report
from energy_analysis.modeling import ModelingConfig


def sample_training_tables(periods: int = 600) -> tuple[pd.DataFrame, pd.DataFrame]:
    row = np.arange(periods, dtype="float64")
    dates = pd.date_range("2022-01-01", periods=periods, freq="D")
    target = 1_000 + 2 * row + 50 * np.sin(2 * np.pi * row / 7)
    baseline = pd.DataFrame(
        {"date": dates, "total_consumption_raw_unit": target}
    )
    for index, column in enumerate(BASELINE_PREDICTOR_COLUMNS, start=1):
        baseline[column] = row / index + index
    baseline["time_index"] = row
    baseline["consumption_lag_1"] = np.roll(target, 1)
    baseline["consumption_lag_7"] = np.roll(target, 7)

    weather = baseline.copy()
    for index, column in enumerate(
        WEATHER_AUGMENTED_PREDICTOR_COLUMNS[len(BASELINE_PREDICTOR_COLUMNS) :],
        start=1,
    ):
        weather[column] = 10 + np.sin(row / (index + 2))
    return baseline, weather


def compact_modeling_config() -> ModelingConfig:
    return ModelingConfig(
        final_holdout_fraction=0.20,
        seasonal_backtests=3,
        minimum_training_days=180,
    )


def compact_nonlinear_config() -> NonlinearConfig:
    return NonlinearConfig(max_iter=20, max_leaf_nodes=7, min_samples_leaf=10)


def test_selection_uses_development_metrics_and_keeps_weather_research_only() -> None:
    baseline, weather = sample_training_tables()

    artifacts = evaluate_and_select_model(
        baseline,
        weather,
        compact_modeling_config(),
        compact_nonlinear_config(),
    )

    assert "hist_gradient_boosting" in set(
        artifacts.development_summary_metrics["model"]
    )
    weather_rows = artifacts.selection_table["feature_set"].eq(
        "weather_augmented"
    )
    assert not artifacts.selection_table.loc[
        weather_rows, "selection_eligible"
    ].any()
    selected = artifacts.selection_table.loc[
        artifacts.selection_table["selected_for_holdout"]
    ]
    assert len(selected) == 1
    assert selected.iloc[0]["feature_set"] == "baseline"
    assert set(artifacts.holdout_predictions["model"]) == {
        "naive_previous_day",
        selected.iloc[0]["model"],
    }


def test_holdout_targets_cannot_change_development_selection() -> None:
    baseline, weather = sample_training_tables()
    config = compact_modeling_config()
    original = evaluate_and_select_model(
        baseline,
        weather,
        config,
        compact_nonlinear_config(),
    )
    changed_baseline = baseline.copy()
    changed_weather = weather.copy()
    holdout_start = int(np.floor(len(baseline) * 0.8))
    changed_baseline.loc[holdout_start:, "total_consumption_raw_unit"] += 1_000_000
    changed_weather.loc[holdout_start:, "total_consumption_raw_unit"] += 1_000_000

    changed = evaluate_and_select_model(
        changed_baseline,
        changed_weather,
        config,
        compact_nonlinear_config(),
    )

    original_choice = original.selection_table.loc[
        original.selection_table["selected_for_holdout"],
        ["model", "feature_set"],
    ].reset_index(drop=True)
    changed_choice = changed.selection_table.loc[
        changed.selection_table["selected_for_holdout"],
        ["model", "feature_set"],
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(original_choice, changed_choice)
    pd.testing.assert_frame_equal(
        original.development_summary_metrics,
        changed.development_summary_metrics,
    )


def test_writer_persists_complete_selection_evidence_and_model(tmp_path: Path) -> None:
    baseline, weather = sample_training_tables()
    artifacts = evaluate_and_select_model(
        baseline,
        weather,
        compact_modeling_config(),
        compact_nonlinear_config(),
    )

    write_model_selection_artifacts(artifacts, tmp_path)

    expected_csvs = {
        "development_predictions.csv",
        "development_fold_metrics.csv",
        "development_summary_metrics.csv",
        "selection_table.csv",
        "holdout_predictions.csv",
        "holdout_metrics.csv",
        "error_details.csv",
        "error_group_metrics.csv",
        "largest_errors.csv",
        "selected_model_feature_effects.csv",
        "run_manifest.csv",
    }
    assert {path.name for path in tmp_path.glob("*.csv")} == expected_csvs
    model_path = tmp_path / "model" / "selected_model.joblib"
    assert model_path.is_file()
    payload = load_model_payload(model_path)
    assert payload["feature_set"] == "baseline"
    assert payload["prediction_horizon_days"] == 1


def test_report_writer_creates_plain_language_tables_and_figures(
    tmp_path: Path,
) -> None:
    baseline, weather = sample_training_tables()
    artifacts = evaluate_and_select_model(
        baseline,
        weather,
        compact_modeling_config(),
        compact_nonlinear_config(),
    )

    write_model_selection_report(artifacts, tmp_path)

    expected_figures = {
        "01_development_model_comparison.png",
        "02_monthly_candidate_performance.png",
        "03_largest_development_errors.png",
        "04_selected_model_error_by_season.png",
        "05_final_holdout_audit.png",
    }
    expected_tables = {
        "development_model_comparison.csv",
        "largest_development_errors.csv",
        "error_by_context.csv",
        "final_holdout_audit.csv",
        "top_selected_model_effects.csv",
    }
    actual_figures = {path.name for path in (tmp_path / "figures").glob("*.png")}
    actual_tables = {path.name for path in (tmp_path / "tables").glob("*.csv")}
    assert actual_figures == expected_figures
    assert actual_tables == expected_tables
    summary = (tmp_path / "executive-summary.md").read_text(encoding="utf-8")
    assert "development-month backtests only" in summary
    assert "Weather:** excluded" in summary
