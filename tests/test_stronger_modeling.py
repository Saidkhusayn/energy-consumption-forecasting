from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_analysis.forecasting import BASELINE_PREDICTOR_COLUMNS
from energy_analysis.model_selection import load_model_payload
from energy_analysis.modeling import ModelingConfig
from energy_analysis.stronger_model_diagnostics import LINEAR_MODEL_NAME
from energy_analysis.stronger_model_reporting import write_stronger_model_report
from energy_analysis.stronger_modeling import (
    GRADIENT_BOOSTING_SEARCH_SPACE,
    StrongerModelConfig,
    build_inner_monthly_windows,
    evaluate_stronger_model,
    write_stronger_model_artifacts,
)


def sample_training_table(periods: int = 600) -> pd.DataFrame:
    row = np.arange(periods, dtype="float64")
    dates = pd.date_range("2022-01-01", periods=periods, freq="D")
    target = 1_000 + 2 * row + 50 * np.sin(2 * np.pi * row / 7)
    frame = pd.DataFrame(
        {"date": dates, "total_consumption_raw_unit": target}
    )
    for index, column in enumerate(BASELINE_PREDICTOR_COLUMNS, start=1):
        frame[column] = row / index + index
    frame["time_index"] = row
    frame["consumption_lag_1"] = np.roll(target, 1)
    frame["consumption_lag_7"] = np.roll(target, 7)
    frame["is_public_holiday"] = 0
    frame["is_day_before_public_holiday"] = 0
    frame["is_day_after_public_holiday"] = 0
    return frame


def compact_modeling_config() -> ModelingConfig:
    return ModelingConfig(
        final_holdout_fraction=0.20,
        seasonal_backtests=3,
        minimum_training_days=180,
    )


def compact_stronger_config() -> StrongerModelConfig:
    return StrongerModelConfig(
        inner_validation_months=2,
        inner_minimum_training_days=90,
        minimum_monthly_wins=2,
        bootstrap_iterations=50,
    )


@pytest.fixture(scope="module")
def artifacts():
    return evaluate_stronger_model(
        sample_training_table(),
        compact_modeling_config(),
        compact_stronger_config(),
    )


def test_search_space_is_exactly_the_predeclared_eight_configurations() -> None:
    assert [config.config_id for config in GRADIENT_BOOSTING_SEARCH_SPACE] == [
        f"GBR-{index:02d}" for index in range(1, 9)
    ]
    assert {config.loss for config in GRADIENT_BOOSTING_SEARCH_SPACE} == {
        "squared_error",
        "huber",
    }

    changed = list(GRADIENT_BOOSTING_SEARCH_SPACE)
    changed[0] = changed[1]
    with pytest.raises(ValueError, match="locked eight configs"):
        evaluate_stronger_model(
            sample_training_table(),
            compact_modeling_config(),
            compact_stronger_config(),
            tuple(changed),
        )


def test_inner_windows_are_complete_and_strictly_chronological() -> None:
    dates = pd.Series(pd.date_range("2022-01-01", "2023-05-31", freq="D"))

    windows = build_inner_monthly_windows(
        dates,
        validation_months=3,
        minimum_training_days=365,
    )

    assert [window.name for window in windows] == [
        "inner_tuning_2023-03",
        "inner_tuning_2023-04",
        "inner_tuning_2023-05",
    ]
    for window in windows:
        assert window.train_stop == window.test_start
        assert dates.iloc[window.train_stop - 1] < dates.iloc[window.test_start]
        assert dates.iloc[window.test_start].day == 1
        assert dates.iloc[window.test_stop - 1].is_month_end


def test_holdout_targets_cannot_change_nested_development_decision(artifacts) -> None:
    changed = sample_training_table()
    holdout_start = int(np.floor(len(changed) * 0.8))
    changed.loc[holdout_start:, "total_consumption_raw_unit"] += 1_000_000

    changed_artifacts = evaluate_stronger_model(
        changed,
        compact_modeling_config(),
        compact_stronger_config(),
    )

    pd.testing.assert_frame_equal(
        artifacts.outer_choices,
        changed_artifacts.outer_choices,
    )
    pd.testing.assert_frame_equal(
        artifacts.development_comparison,
        changed_artifacts.development_comparison,
    )
    assert artifacts.acceptance_decision["passed"].tolist() == (
        changed_artifacts.acceptance_decision["passed"].tolist()
    )


def test_failed_acceptance_preserves_linear_operational_fallback() -> None:
    strict = StrongerModelConfig(
        inner_validation_months=2,
        inner_minimum_training_days=90,
        minimum_mae_improvement_fraction=0.99,
        minimum_monthly_wins=2,
        bootstrap_iterations=20,
    )

    artifacts = evaluate_stronger_model(
        sample_training_table(),
        compact_modeling_config(),
        strict,
    )

    assert not artifacts.acceptance_decision["deployment_approved"].iloc[0]
    assert artifacts.selected_payload["model_name"] == LINEAR_MODEL_NAME
    assert artifacts.selected_payload["weather_required"] is False


def test_artifacts_reports_and_models_are_complete(
    artifacts,
    tmp_path: Path,
) -> None:
    artifact_dir = tmp_path / "artifacts"
    report_dir = tmp_path / "report"

    write_stronger_model_artifacts(artifacts, artifact_dir)
    write_stronger_model_report(artifacts, report_dir)

    assert len(list(artifact_dir.glob("*.csv"))) == 17
    assert (artifact_dir / "model" / "locked_challenger.joblib").is_file()
    selected_path = artifact_dir / "model" / "selected_model.joblib"
    assert selected_path.is_file()
    payload = load_model_payload(selected_path)
    assert payload["prediction_horizon_days"] == 1
    assert payload["predictor_contract_sha256"]

    expected_figures = {
        "01_baseline_challenger_comparison.png",
        "02_monthly_mae_difference.png",
        "03_seasonal_comparison.png",
        "04_challenger_actual_vs_predicted.png",
        "05_largest_errors.png",
        "06_permutation_importance.png",
    }
    assert {path.name for path in (report_dir / "figures").glob("*.png")} == (
        expected_figures
    )
    assert len(list((report_dir / "tables").glob("*.csv"))) == 5
    summary = (report_dir / "executive-summary.md").read_text(encoding="utf-8")
    assert "reused audit, not a fresh unseen test" in summary
