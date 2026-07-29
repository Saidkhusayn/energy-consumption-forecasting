from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from energy_analysis.classical_forecasting import HORIZONS, MODEL_NAMES
from energy_analysis.classical_forecasting_reporting import (
    FIGURE_FILENAMES,
    build_classical_experiment_markdown,
    prepare_horizon_curve_data,
    write_classical_experiment_report,
    write_classical_forecasting_figures,
)
from energy_analysis.provenance import CLEAN_WORKING_TREE_STATE


VALID_COMMIT = "a" * 40


def synthetic_artifacts() -> SimpleNamespace:
    horizon_rows = []
    for scope_index, scope in enumerate(
        ("development", "reused_historical_audit")
    ):
        origins = 12 if scope == "development" else 3
        for model_index, model in enumerate(MODEL_NAMES, start=1):
            for horizon in HORIZONS:
                scale = float((scope_index + 1) * model_index * horizon)
                horizon_rows.append(
                    {
                        "evaluation_scope": scope,
                        "model": model,
                        "horizon_days": horizon,
                        "origins_evaluated": origins,
                        "prediction_rows": origins,
                        "evaluation_start_origin": pd.Timestamp("2023-01-31"),
                        "evaluation_end_origin": pd.Timestamp("2024-06-30"),
                        "mae_raw_unit": scale * 1_000_000,
                        "rmse_raw_unit": scale * 1_200_000,
                        "mape_percent": scale / 10,
                        "wape_percent": scale / 11,
                        "mean_error_raw_unit": -scale * 100_000,
                        "r2": 0.8 - scale / 1_000,
                        "mape_rows_used": origins,
                        "mape_zero_actual_rows_excluded": 0,
                        "negative_prediction_rows": 0,
                        "fit_warning_count": model_index - 1,
                        "nonconverged_fit_count": 0,
                    }
                )
    horizon_metrics = pd.DataFrame(horizon_rows)

    path_frames = []
    for scope, origin in (
        ("development", pd.Timestamp("2024-03-31")),
        ("reused_historical_audit", pd.Timestamp("2024-09-30")),
    ):
        steps = np.arange(1, 61)
        actual = 80_000_000 + 5_000_000 * np.sin(2 * np.pi * steps / 7)
        frame = pd.DataFrame(
            {
                "date": origin + pd.to_timedelta(steps, unit="D"),
                "evaluation_scope": scope,
                "forecast_origin_date": origin,
                "forecast_step": steps,
                "actual_consumption_raw_unit": actual,
                "previous_day_persistence": np.full(60, 80_000_000.0),
                "weekly_seasonal_persistence": actual + 500_000,
                "arima": actual - 750_000,
                "sarima_weekly": actual + 250_000,
            }
        )
        path_frames.append(frame)
    representative_paths = pd.concat(path_frames, ignore_index=True)

    origin_rows = []
    development_origins = pd.date_range(
        "2023-01-31", periods=12, freq="ME"
    )
    reused_origins = pd.date_range("2024-01-31", periods=3, freq="ME")
    reused_start = pd.Timestamp("2024-01-01")
    for scope, dates in (
        ("development", development_origins),
        ("reused_historical_audit", reused_origins),
    ):
        for number, origin in enumerate(dates, start=1):
            origin_rows.append(
                {
                    "evaluation_scope": scope,
                    "origin_number": number,
                    "forecast_origin_date": origin,
                    "training_start_date": pd.Timestamp("2022-01-01"),
                    "training_end_date": origin,
                    "training_rows": (origin - pd.Timestamp("2022-01-01")).days + 1,
                    "maximum_target_date": origin + pd.Timedelta(days=60),
                    "horizons": ",".join(str(value) for value in HORIZONS),
                    "reused_audit_start_date": reused_start,
                }
            )
    origins = pd.DataFrame(origin_rows)

    config = SimpleNamespace(
        reused_audit_fraction=0.20,
        development_origin_count=12,
        minimum_training_days=365,
        horizons=HORIZONS,
    )
    run_manifest = pd.DataFrame(
        [
            {
                "target": "total_consumption_raw_unit",
                "forecast_mode": "direct_multi_horizon_daily",
                "horizons": ",".join(str(value) for value in HORIZONS),
                "development_origins": 12,
                "reused_audit_origins": 3,
            }
        ]
    )
    return SimpleNamespace(
        horizon_metrics=horizon_metrics,
        representative_paths=representative_paths,
        origins=origins,
        origin_metrics=pd.DataFrame(),
        fit_diagnostics=pd.DataFrame(),
        run_manifest=run_manifest,
        config=config,
    )


@pytest.mark.parametrize("metric_column", ["mae_raw_unit", "wape_percent"])
def test_curve_source_contains_all_horizons_for_all_models(
    metric_column: str,
) -> None:
    curve = prepare_horizon_curve_data(
        synthetic_artifacts(),
        metric_column,
    )

    assert len(curve) == len(MODEL_NAMES) * len(HORIZONS)
    assert curve["model"].drop_duplicates().tolist() == list(MODEL_NAMES)
    for model in MODEL_NAMES:
        assert curve.loc[
            curve["model"].eq(model), "horizon_days"
        ].tolist() == list(HORIZONS)


def test_incomplete_development_curve_is_rejected() -> None:
    artifacts = synthetic_artifacts()
    missing = artifacts.horizon_metrics.loc[
        ~(
            artifacts.horizon_metrics["evaluation_scope"].eq("development")
            & artifacts.horizon_metrics["model"].eq(MODEL_NAMES[0])
            & artifacts.horizon_metrics["horizon_days"].eq(HORIZONS[-1])
        )
    ].copy()
    artifacts.horizon_metrics = missing

    with pytest.raises(ValueError, match="every supported horizon"):
        prepare_horizon_curve_data(artifacts, "mae_raw_unit")


def test_writer_creates_exactly_four_nonempty_root_level_figures(
    tmp_path: Path,
) -> None:
    outputs = write_classical_forecasting_figures(
        synthetic_artifacts(),
        tmp_path,
    )

    assert set(outputs) == set(FIGURE_FILENAMES)
    assert {path.name for path in tmp_path.glob("*.png")} == set(
        FIGURE_FILENAMES
    )
    assert not any(path.is_dir() for path in tmp_path.iterdir())
    assert all(path.stat().st_size > 1_000 for path in outputs.values())


def test_markdown_records_clean_provenance_contract_and_artifact_results() -> None:
    markdown = build_classical_experiment_markdown(
        synthetic_artifacts(),
        git_commit=VALID_COMMIT,
        source_working_tree_state=CLEAN_WORKING_TREE_STATE,
        input_filename="daily_system_consumption.csv",
        evaluation_date=date(2026, 7, 27),
    )
    normalized_markdown = " ".join(markdown.split())

    assert f"Source commit: `{VALID_COMMIT}`" in markdown
    assert "Source working tree: `clean`" in markdown
    assert "D+h" in markdown
    assert "1, 3, 6, 7, 14, 30, 60 days" in markdown
    assert "ARIMA" in markdown
    assert "Weekly SARIMA" in markdown
    assert "Dates are never shuffled" in markdown
    assert "Actual values are joined only after predictions are generated" in markdown
    assert "R² may" in markdown
    assert "reused historical audit is not a fresh unseen test" in markdown
    assert "D+1 is the strongest horizon" in normalized_markdown
    assert (
        "D+3 to D+7 forecasts are progressively less reliable than D+1"
        in normalized_markdown
    )
    assert "short-range research estimates" in normalized_markdown
    assert "uncertainty and error increase with horizon" in normalized_markdown
    assert "strict monotonic degradation" in normalized_markdown
    assert "Fixed-origin D+14 to D+60 forecasts are weak" in normalized_markdown
    assert "No model dominates every horizon" in normalized_markdown
    assert (
        "negative long-horizon R-squared results remain visible"
        in normalized_markdown
    )
    assert (
        "must not be confused with rolling one-day operation"
        in normalized_markdown
    )
    assert "classical_predictions.csv" in markdown
    assert "horizon_mae_curve.png" in markdown
    assert "development" in markdown
    assert "reused_historical_audit" in markdown


def test_report_writer_writes_markdown_from_the_same_artifacts(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "docs" / "experiment.md"

    written = write_classical_experiment_report(
        synthetic_artifacts(),
        report_path,
        git_commit=VALID_COMMIT,
        source_working_tree_state=CLEAN_WORKING_TREE_STATE,
        input_filename="daily_system_consumption.csv",
        evaluation_date="2026-07-27",
    )

    assert written == report_path
    text = report_path.read_text(encoding="utf-8")
    assert "Classical Multi-Horizon Forecast Evaluation" in text
    assert "| development |" in text
    assert "MAE (million)" in text


def test_dirty_provenance_prevents_report_directory_creation(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "not-created" / "experiment.md"

    with pytest.raises(RuntimeError, match="clean working tree"):
        write_classical_experiment_report(
            synthetic_artifacts(),
            report_path,
            git_commit=VALID_COMMIT,
            source_working_tree_state="dirty",
            input_filename="daily_system_consumption.csv",
            evaluation_date="2026-07-27",
        )

    assert not report_path.parent.exists()
