from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import energy_analysis.trend_residual_boosting_reporting as reporting
from energy_analysis.trend_residual_boosting import (
    TREND_BOOSTING_OUTPUT_FILENAMES,
)
from energy_analysis.trend_residual_boosting_reporting import (
    DEVELOPMENT_MAE_FIGURE,
    FIGURE_FILENAMES,
    MODEL_LABELS,
    MODEL_ORDER,
    RESIDUAL_COMPARISON_FIGURE,
    REUSED_AUDIT_FORECAST_FIGURE,
    build_trend_residual_boosting_experiment_markdown,
    prepare_development_mae_comparison_data,
    prepare_reused_audit_forecast_data,
    prepare_reused_audit_residual_data,
    write_trend_residual_boosting_experiment_report,
    write_trend_residual_boosting_figures,
)


SYNTHETIC_GIT_COMMIT = "4" * 40
DEVELOPMENT = "development"
REUSED_AUDIT = "reused_historical_audit"


def _prediction_rows() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    model_offsets = {
        "linear_reference": 2_000_000.0,
        "local_linear_trend_7": -4_000_000.0,
        "local_linear_trend_30": 3_000_000.0,
        "direct_gradient_boosting": -1_000_000.0,
        "trend_residual_gradient_boosting": 500_000.0,
    }
    for scope, start, periods, window in (
        (DEVELOPMENT, "2023-06-01", 4, "2023-06"),
        (REUSED_AUDIT, "2024-06-01", 6, REUSED_AUDIT),
    ):
        for day_number, timestamp in enumerate(
            pd.date_range(start, periods=periods, freq="D"),
            start=1,
        ):
            actual = 100_000_000.0 + day_number * 1_000_000.0
            for model in MODEL_ORDER:
                predicted = actual + model_offsets[model]
                error = predicted - actual
                rows.append(
                    {
                        "window": window,
                        "evaluation_scope": scope,
                        "model": model,
                        "config_id": (
                            "config_1"
                            if "gradient_boosting" in model
                            else "not_applicable"
                        ),
                        "date": timestamp,
                        "actual_consumption_raw_unit": actual,
                        "predicted_consumption_raw_unit": predicted,
                        "linear_component_raw_unit": actual - 750_000.0,
                        "residual_correction_raw_unit": (
                            predicted - (actual - 750_000.0)
                        ),
                        "error_raw_unit": error,
                        "absolute_error_raw_unit": abs(error),
                        "squared_error_raw_unit_squared": error**2,
                        "absolute_percentage_error_percent": (
                            abs(error) / actual * 100
                        ),
                        "mape_eligible": True,
                    }
                )
    return pd.DataFrame(rows)


def _summary_metrics() -> pd.DataFrame:
    mae_by_model = {
        "linear_reference": 3_200_000.0,
        "local_linear_trend_7": 4_800_000.0,
        "local_linear_trend_30": 4_200_000.0,
        "direct_gradient_boosting": 3_500_000.0,
        "trend_residual_gradient_boosting": 3_000_000.0,
    }
    rows: list[dict[str, object]] = []
    for scope in (DEVELOPMENT, REUSED_AUDIT):
        for model in MODEL_ORDER:
            mae = mae_by_model[model]
            if scope == REUSED_AUDIT:
                mae += 400_000.0
            rows.append(
                {
                    "evaluation_scope": scope,
                    "model": model,
                    "windows": 12 if scope == DEVELOPMENT else 1,
                    "prediction_rows": 48 if scope == DEVELOPMENT else 6,
                    "mae_raw_unit": mae,
                    "rmse_raw_unit": mae * 1.25,
                    "mape_percent": mae / 1_000_000,
                    "wape_percent": mae / 1_100_000,
                    "mean_error_raw_unit": mae / 4,
                    "r2": 0.6 if model == "linear_reference" else 0.55,
                    "mape_rows_used": 48 if scope == DEVELOPMENT else 6,
                    "mape_zero_actual_rows_excluded": 0,
                    "negative_prediction_rows": 0,
                }
            )
    return pd.DataFrame(rows)


def _artifacts() -> SimpleNamespace:
    return SimpleNamespace(
        modeling_table=pd.DataFrame(
            {
                "date": pd.date_range("2022-01-31", periods=4, freq="D"),
                "total_consumption_raw_unit": [
                    100_000_000.0,
                    101_000_000.0,
                    102_000_000.0,
                    103_000_000.0,
                ],
            }
        ),
        search_space=pd.DataFrame(
            {
                "config_id": ["config_1", "config_2"],
                "n_estimators": [100, 150],
                "learning_rate": [0.05, 0.03],
                "max_depth": [2, 3],
            }
        ),
        evaluation_windows=pd.DataFrame(
            {
                "window": ["2023-06", REUSED_AUDIT],
                "evaluation_scope": [DEVELOPMENT, REUSED_AUDIT],
                "train_start": ["2022-01-31", "2022-01-31"],
                "train_end": ["2023-05-31", "2024-05-31"],
                "test_start": ["2023-06-01", "2024-06-01"],
                "test_end": ["2023-06-30", "2024-12-31"],
                "training_rows": [486, 852],
                "test_rows": [30, 214],
            }
        ),
        inner_windows=pd.DataFrame(
            {
                "outer_window": ["2023-06"],
                "inner_window": ["2023-03"],
                "train_end": ["2023-02-28"],
                "test_start": ["2023-03-01"],
                "test_end": ["2023-03-31"],
            }
        ),
        inner_metrics=pd.DataFrame(
            {
                "outer_window": ["2023-06", "2023-06"],
                "config_id": ["config_1", "config_2"],
                "mae_raw_unit": [3_100_000.0, 3_300_000.0],
            }
        ),
        outer_choices=pd.DataFrame(
            {
                "window": ["2023-06"],
                "selected_config_id": ["config_1"],
                "inner_mae_raw_unit": [3_100_000.0],
            }
        ),
        predictions=_prediction_rows(),
        fold_metrics=pd.DataFrame(
            {
                "window": ["2023-06"],
                "evaluation_scope": [DEVELOPMENT],
                "model": ["linear_reference"],
                "mae_raw_unit": [3_200_000.0],
            }
        ),
        summary_metrics=_summary_metrics(),
        acceptance=pd.DataFrame(
            {
                "rule": [
                    "development_mae",
                    "monthly_wins",
                    "audit_safety",
                ],
                "threshold": [
                    "lower_than_linear",
                    "at_least_7",
                    "no_material_regression",
                ],
                "observed": ["6.25% lower", "8", "passed"],
                "passed": [True, True, True],
                "development_accepted": [True, True, True],
                "audit_safety_passed": [True, True, True],
                "conclusion": [
                    "residual_challenger_supported",
                    "residual_challenger_supported",
                    "residual_challenger_supported",
                ],
            }
        ),
        residual_diagnostics=pd.DataFrame(
            {
                "evaluation_scope": [DEVELOPMENT, REUSED_AUDIT],
                "model": [
                    "linear_reference",
                    "trend_residual_gradient_boosting",
                ],
                "residual_mean_raw_unit": [500_000.0, 250_000.0],
                "residual_std_raw_unit": [4_000_000.0, 3_500_000.0],
            }
        ),
        context_metrics=pd.DataFrame(
            {
                "context": ["weekday", "weekend"],
                "model": [
                    "trend_residual_gradient_boosting",
                    "trend_residual_gradient_boosting",
                ],
                "mae_raw_unit": [2_900_000.0, 3_200_000.0],
            }
        ),
        permutation_importance=pd.DataFrame(
            {
                "rank": [1, 2],
                "feature": ["consumption_lag_1", "consumption_rolling_mean_7"],
                "mean_mae_increase_raw_unit": [2_000_000.0, 1_000_000.0],
            }
        ),
        run_manifest=pd.DataFrame(
            {
                "experiment_name": ["trend_residual_boosting_evaluation"],
                "input_filename": ["daily_forecasting_features.csv"],
                "input_sha256": ["a" * 64],
                "holiday_reference_filename": [
                    "uzbekistan_public_holidays_2022_2025.csv"
                ],
                "holiday_reference_sha256": ["b" * 64],
                "holiday_feature_rows_checked": [1_096],
                "holiday_feature_mismatch_count": [0],
                "target": ["total_consumption_raw_unit"],
                "forecast_horizon_days": [1],
                "reused_audit_fraction": [0.20],
                "seasonal_backtests": [12],
                "minimum_training_days": [365],
                "inner_validation_months": [3],
                "bootstrap_iterations": [2_000],
            }
        ),
    )


def test_reused_audit_figure_sources_are_exact_and_aligned() -> None:
    artifacts = _artifacts()

    forecast = prepare_reused_audit_forecast_data(artifacts)
    residuals = prepare_reused_audit_residual_data(artifacts)

    assert list(forecast.columns) == [
        "date",
        "actual_consumption_raw_unit",
        "linear_reference",
        "direct_gradient_boosting",
        "trend_residual_gradient_boosting",
    ]
    assert list(residuals.columns) == [
        "date",
        "linear_reference",
        "trend_residual_gradient_boosting",
    ]
    expected_dates = pd.Series(pd.date_range("2024-06-01", periods=6, freq="D"))
    pd.testing.assert_series_equal(
        forecast["date"],
        expected_dates,
        check_names=False,
    )
    np.testing.assert_allclose(
        forecast["linear_reference"]
        - forecast["actual_consumption_raw_unit"],
        2_000_000.0,
    )
    np.testing.assert_allclose(residuals["linear_reference"], 2_000_000.0)
    np.testing.assert_allclose(
        residuals["trend_residual_gradient_boosting"],
        500_000.0,
    )


def test_reused_audit_source_rejects_misaligned_model_dates() -> None:
    artifacts = _artifacts()
    predictions = artifacts.predictions
    drop_index = predictions.index[
        predictions["evaluation_scope"].eq(REUSED_AUDIT)
        & predictions["model"].eq("direct_gradient_boosting")
    ][0]
    artifacts.predictions = predictions.drop(index=drop_index)

    with pytest.raises(ValueError, match="identical reused-audit dates"):
        prepare_reused_audit_forecast_data(artifacts)


def test_reused_audit_source_rejects_inconsistent_actuals() -> None:
    artifacts = _artifacts()
    mask = (
        artifacts.predictions["evaluation_scope"].eq(REUSED_AUDIT)
        & artifacts.predictions["model"].eq("linear_reference")
    )
    index = artifacts.predictions.index[mask][0]
    artifacts.predictions.loc[index, "actual_consumption_raw_unit"] += 1_000.0
    artifacts.predictions.loc[index, "error_raw_unit"] -= 1_000.0

    with pytest.raises(ValueError, match="identical actual values"):
        prepare_reused_audit_forecast_data(artifacts)


def test_reused_audit_source_rejects_nonfinite_prediction() -> None:
    artifacts = _artifacts()
    mask = (
        artifacts.predictions["evaluation_scope"].eq(REUSED_AUDIT)
        & artifacts.predictions["model"].eq("linear_reference")
    )
    artifacts.predictions.loc[
        artifacts.predictions.index[mask][0],
        "predicted_consumption_raw_unit",
    ] = np.inf

    with pytest.raises(ValueError, match="complete and finite"):
        prepare_reused_audit_forecast_data(artifacts)


def test_development_mae_source_has_all_five_models_in_stable_order() -> None:
    data = prepare_development_mae_comparison_data(_artifacts())

    assert data["model"].tolist() == list(MODEL_ORDER)
    assert data["model_label"].tolist() == [
        MODEL_LABELS[model] for model in MODEL_ORDER
    ]
    np.testing.assert_allclose(
        data["mae_raw_unit"],
        [3_200_000, 4_800_000, 4_200_000, 3_500_000, 3_000_000],
    )


def test_development_mae_source_rejects_missing_model() -> None:
    artifacts = _artifacts()
    artifacts.summary_metrics = artifacts.summary_metrics.loc[
        ~(
            artifacts.summary_metrics["evaluation_scope"].eq(DEVELOPMENT)
            & artifacts.summary_metrics["model"].eq(
                "trend_residual_gradient_boosting"
            )
        )
    ]

    with pytest.raises(ValueError, match="exactly the five declared models"):
        prepare_development_mae_comparison_data(artifacts)


def test_writer_creates_exactly_three_nonempty_root_figures(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "trend-report"

    outputs = write_trend_residual_boosting_figures(
        _artifacts(),
        output_dir,
    )

    assert FIGURE_FILENAMES == (
        "trend_boosting_reused_audit_forecast_vs_actual.png",
        "trend_boosting_development_mae_comparison.png",
        "trend_boosting_residual_comparison.png",
    )
    assert tuple(outputs) == FIGURE_FILENAMES
    assert {path.name for path in output_dir.iterdir()} == set(FIGURE_FILENAMES)
    assert all(path.parent == output_dir for path in outputs.values())
    assert all(path.stat().st_size > 1_000 for path in outputs.values())
    assert not any(path.is_dir() for path in output_dir.iterdir())


def test_figure_artists_match_validated_sources_and_are_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = _artifacts()
    captured = []
    original_subplots = reporting.plt.subplots

    def capture_subplots(*args: object, **kwargs: object):
        figure, axes = original_subplots(*args, **kwargs)
        captured.append(figure)
        return figure, axes

    monkeypatch.setattr(reporting.plt, "subplots", capture_subplots)

    write_trend_residual_boosting_figures(artifacts, tmp_path)

    assert len(captured) == 3
    forecast_figure, mae_figure, residual_figure = captured

    forecast_axis = forecast_figure.axes[0]
    assert [line.get_label() for line in forecast_axis.lines] == [
        "Actual",
        "Linear Regression",
        "Direct Gradient Boosting",
        "Trend + Residual Gradient Boosting",
    ]
    assert len(forecast_axis.lines) == 4
    source = prepare_reused_audit_forecast_data(artifacts)
    for line, column in zip(
        forecast_axis.lines,
        (
            "actual_consumption_raw_unit",
            "linear_reference",
            "direct_gradient_boosting",
            "trend_residual_gradient_boosting",
        ),
        strict=True,
    ):
        np.testing.assert_array_equal(
            pd.to_datetime(line.get_xdata()).to_numpy(),
            source["date"].to_numpy(),
        )
        np.testing.assert_allclose(
            line.get_ydata(),
            source[column] / 1_000_000,
        )
    assert "Not a Fresh Unseen Test" in forecast_axis.get_title()

    mae_axis = mae_figure.axes[0]
    assert len(mae_axis.patches) == 5
    np.testing.assert_allclose(
        [patch.get_width() for patch in mae_axis.patches],
        [3.2, 4.8, 4.2, 3.5, 3.0],
    )
    assert [tick.get_text() for tick in mae_axis.get_yticklabels()] == [
        MODEL_LABELS[model] for model in MODEL_ORDER
    ]

    residual_axis = residual_figure.axes[0]
    assert [line.get_label() for line in residual_axis.lines] == [
        "Linear Regression",
        "Trend + Residual Gradient Boosting",
        "Zero error",
    ]
    assert len(residual_axis.lines) == 3
    residual_source = prepare_reused_audit_residual_data(artifacts)
    for line, column in zip(
        residual_axis.lines[:2],
        ("linear_reference", "trend_residual_gradient_boosting"),
        strict=True,
    ):
        np.testing.assert_allclose(
            line.get_ydata(),
            residual_source[column] / 1_000_000,
        )
    np.testing.assert_allclose(residual_axis.lines[2].get_ydata(), [0, 0])
    assert "Not a Fresh Unseen Test" in residual_axis.get_title()
    assert reporting.plt.get_fignums() == []


def test_figure_validation_finishes_before_output_directory_creation(
    tmp_path: Path,
) -> None:
    artifacts = _artifacts()
    artifacts.summary_metrics = artifacts.summary_metrics.loc[
        artifacts.summary_metrics["model"].ne("local_linear_trend_7")
    ]
    output_dir = tmp_path / "not-created"

    with pytest.raises(ValueError, match="five declared models"):
        write_trend_residual_boosting_figures(artifacts, output_dir)

    assert not output_dir.exists()


def test_markdown_is_artifact_driven_and_records_provenance() -> None:
    markdown = build_trend_residual_boosting_experiment_markdown(
        _artifacts(),
        git_commit=SYNTHETIC_GIT_COMMIT,
        source_working_tree_state="clean",
        evaluation_date=date(2026, 7, 28),
    )

    assert "# Trend + Residual Gradient Boosting Evaluation" in markdown
    assert f"Source commit: `{SYNTHETIC_GIT_COMMIT}`" in markdown
    assert "Source working tree: `clean`" in markdown
    assert "Input file: `daily_forecasting_features.csv`" in markdown
    assert f"Input SHA-256: `{'a' * 64}`" in markdown
    assert (
        "Holiday reference: "
        "`uzbekistan_public_holidays_2022_2025.csv`" in markdown
    )
    assert f"Holiday reference SHA-256: `{'b' * 64}`" in markdown
    assert "Holiday feature rows checked: `1096`" in markdown
    assert "Holiday feature mismatches: `0`" in markdown
    assert "every stored holiday flag was reconstructed" in markdown
    assert "same verified values" in markdown
    assert "/private/" not in markdown
    assert "3.200" in markdown
    assert "3.000" in markdown
    assert "residual_challenger_supported" in markdown
    assert "does not approve deployment" in markdown
    assert "not a fresh unseen test" in markdown
    assert "No verified 2025 actual target data exists" in markdown
    assert (
        "Any forecasting-improvement claim must be supported by the recorded"
        in markdown
    )
    assert "This phase produces no model binary" in markdown
    assert all(
        filename in markdown
        for filename in (*TREND_BOOSTING_OUTPUT_FILENAMES, *FIGURE_FILENAMES)
    )


def _flowed(markdown: str) -> str:
    """Collapse Markdown line wrapping so prose assertions stay readable."""

    return " ".join(markdown.split())


def test_markdown_documents_bootstrap_sign_orientation() -> None:
    markdown = build_trend_residual_boosting_experiment_markdown(
        _artifacts(),
        git_commit=SYNTHETIC_GIT_COMMIT,
        source_working_tree_state="clean",
        evaluation_date=date(2026, 7, 28),
    )
    flowed = _flowed(markdown)

    assert "Paired block bootstrap" in markdown
    assert (
        "`bootstrap_mae_difference_raw_unit` = mean residual-challenger "
        "absolute error minus mean Linear-reference absolute error." in flowed
    )
    assert (
        "Negative values therefore favour the trend-residual challenger and "
        "positive values favour Linear Regression." in flowed
    )
    assert "paired seven-day block bootstrap over the development" in flowed
    assert (
        "it does not enter tuning, configuration selection, or any "
        "acceptance rule." in flowed
    )


def test_markdown_documents_importance_spread_and_determinism_scope() -> None:
    markdown = build_trend_residual_boosting_experiment_markdown(
        _artifacts(),
        git_commit=SYNTHETIC_GIT_COMMIT,
        source_working_tree_state="clean",
        evaluation_date=date(2026, 7, 28),
    )
    flowed = _flowed(markdown)

    # Permutation-importance spread must be described as across-fold, and the
    # within-fold repeat count must be explicitly ruled out as its source.
    assert (
        "`importance_mean_raw_unit` is the mean across development folds of "
        "each fold's own mean MAE increase." in flowed
    )
    assert (
        "`fold_std_raw_unit` is the sample standard deviation of those "
        "per-fold means across development folds" in flowed
    )
    assert (
        "The within-fold permutation-repeat standard deviation reported by "
        "scikit-learn is validated internally but is not published here" in flowed
    )
    assert (
        "`repeat_count` records only how many permutations were drawn inside "
        "each fold and is not the source of `fold_std_raw_unit`." in flowed
    )
    assert "importance_std_raw_unit" not in markdown

    # Determinism evidence must not imply the reused-audit refit was repeated.
    assert (
        "The `deterministic_development_predictions` rule is deliberately a "
        "development-scope rule." in flowed
    )
    assert (
        "Every development residual fit is repeated using that development "
        "window's own selected configuration, and the final locked residual "
        "configuration is additionally repeated on the last development "
        "window." in flowed
    )
    assert (
        "The reused-audit refit is not itself repeated as part of this rule; "
        "the audit contributes only its separate finite-prediction and MAE "
        "safety veto." in flowed
    )


def test_report_writer_uses_basename_metadata(tmp_path: Path) -> None:
    report_path = tmp_path / "docs" / "trend-report.md"

    written = write_trend_residual_boosting_experiment_report(
        _artifacts(),
        report_path,
        git_commit=SYNTHETIC_GIT_COMMIT,
        source_working_tree_state="clean",
        evaluation_date="2026-07-28",
    )

    assert written == report_path
    assert report_path.stat().st_size > 1_000
    invalid = _artifacts()
    invalid.run_manifest.loc[
        0, "input_filename"
    ] = "/private/data/daily_forecasting_features.csv"
    with pytest.raises(ValueError, match="filename, not a path"):
        build_trend_residual_boosting_experiment_markdown(
            invalid,
            git_commit=SYNTHETIC_GIT_COMMIT,
            source_working_tree_state="clean",
            evaluation_date="2026-07-28",
        )


def test_report_rejects_nonzero_holiday_mismatches_before_directory_creation(
    tmp_path: Path,
) -> None:
    artifacts = _artifacts()
    artifacts.run_manifest.loc[0, "holiday_feature_mismatch_count"] = 1
    report_path = tmp_path / "not-created" / "trend-report.md"

    with pytest.raises(ValueError, match="must be zero"):
        write_trend_residual_boosting_experiment_report(
            artifacts,
            report_path,
            git_commit=SYNTHETIC_GIT_COMMIT,
            source_working_tree_state="clean",
            evaluation_date="2026-07-28",
        )

    assert not report_path.parent.exists()


def test_dirty_provenance_prevents_report_directory_creation(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "not-created" / "trend-report.md"

    with pytest.raises(RuntimeError, match="clean working tree"):
        write_trend_residual_boosting_experiment_report(
            _artifacts(),
            report_path,
            git_commit=SYNTHETIC_GIT_COMMIT,
            source_working_tree_state="dirty",
            evaluation_date="2026-07-28",
        )

    assert not report_path.parent.exists()


def test_malformed_commit_prevents_report_directory_creation(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "not-created" / "trend-report.md"

    with pytest.raises(RuntimeError, match="valid full Git commit"):
        write_trend_residual_boosting_experiment_report(
            _artifacts(),
            report_path,
            git_commit="short",
            source_working_tree_state="clean",
            evaluation_date="2026-07-28",
        )

    assert not report_path.parent.exists()


def test_acceptance_is_research_only_and_rejects_unknown_conclusion() -> None:
    artifacts = _artifacts()
    artifacts.acceptance["conclusion"] = "deployment_approved"

    with pytest.raises(ValueError, match="supported research conclusion"):
        build_trend_residual_boosting_experiment_markdown(
            artifacts,
            git_commit=SYNTHETIC_GIT_COMMIT,
            source_working_tree_state="clean",
            evaluation_date="2026-07-28",
        )
