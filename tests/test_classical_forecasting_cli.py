from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
import tomllib

import numpy as np
import pandas as pd
import pytest

from energy_analysis import (
    classical_forecasting,
    classical_forecasting_cli,
    evaluation_cli,
    provenance,
)
from energy_analysis.classical_forecasting import (
    FIT_DIAGNOSTIC_COLUMNS,
    FIT_DIAGNOSTICS_FILENAME,
    HORIZON_METRIC_COLUMNS,
    HORIZON_METRICS_FILENAME,
    MANIFEST_COLUMNS,
    ORIGIN_COLUMNS,
    ORIGIN_METRIC_COLUMNS,
    ORIGIN_METRICS_FILENAME,
    ORIGINS_FILENAME,
    PREDICTION_COLUMNS,
    PREDICTIONS_FILENAME,
    REPRESENTATIVE_PATH_COLUMNS,
    REPRESENTATIVE_PATHS_FILENAME,
    RUN_MANIFEST_FILENAME,
    ForecastPathResult,
)
from energy_analysis.classical_forecasting_reporting import FIGURE_FILENAMES
from energy_analysis.paths import (
    CLASSICAL_MULTI_HORIZON_REPORT_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
)
from energy_analysis.provenance import GitProvenance


SYNTHETIC_GIT_COMMIT = "c" * 40
CSV_FILENAMES = (
    ORIGINS_FILENAME,
    PREDICTIONS_FILENAME,
    ORIGIN_METRICS_FILENAME,
    HORIZON_METRICS_FILENAME,
    REPRESENTATIVE_PATHS_FILENAME,
    FIT_DIAGNOSTICS_FILENAME,
    RUN_MANIFEST_FILENAME,
)


def _write_synthetic_daily_series(path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    source = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=12, freq="D"),
            "total_consumption_raw_unit": [
                100.0,
                105.0,
                103.0,
                108.0,
                110.0,
                109.0,
                112.0,
                114.0,
                116.0,
                113.0,
                118.0,
                120.0,
            ],
            "ignored_extra_column": range(12),
        }
    )
    source.to_csv(path, index=False, date_format="%Y-%m-%d")
    return source


def _write_dense_synthetic_daily_series(
    path: Path, rows: int = 1_100
) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    index = np.arange(rows, dtype=float)
    source = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=rows, freq="D"),
            "total_consumption_raw_unit": (
                80_000_000
                + 8_000_000 * np.sin(2 * np.pi * index / 7)
                + 2_000_000 * np.sin(2 * np.pi * index / 365.25)
                + 10_000 * index
            ),
            "ignored_extra_column": index,
        }
    )
    source.to_csv(path, index=False, date_format="%Y-%m-%d")
    return source


def _patch_in_memory_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SimpleNamespace, list[object]]:
    artifacts = SimpleNamespace(
        origins=pd.DataFrame(
            {
                "evaluation_scope": [
                    "development",
                    "reused_historical_audit",
                ]
            }
        )
    )
    captured: list[object] = []

    def evaluate(
        daily_series: pd.DataFrame,
        *,
        config: object,
    ) -> SimpleNamespace:
        captured.extend((daily_series.copy(), config))
        return artifacts

    monkeypatch.setattr(
        classical_forecasting_cli,
        "evaluate_classical_forecasts",
        evaluate,
    )
    return artifacts, captured


def test_parser_defaults_match_classical_contract() -> None:
    args = classical_forecasting_cli.build_parser().parse_args([])

    assert vars(args).keys() == {
        "input_file",
        "output_dir",
        "experiment_report",
        "reused_audit_fraction",
        "development_origin_count",
        "minimum_training_days",
    }
    assert args.input_file == (
        PROCESSED_DATA_DIR / "daily_system_consumption.csv"
    )
    assert args.output_dir == CLASSICAL_MULTI_HORIZON_REPORT_DIR
    assert args.experiment_report == (
        PROJECT_ROOT
        / "docs"
        / "experiments"
        / "classical-multi-horizon-evaluation.md"
    )
    assert args.reused_audit_fraction == pytest.approx(0.20)
    assert args.development_origin_count == 12
    assert args.minimum_training_days == 365


def test_parser_accepts_only_the_requested_custom_configuration() -> None:
    args = classical_forecasting_cli.build_parser().parse_args(
        [
            "--input-file",
            "input.csv",
            "--output-dir",
            "reports",
            "--experiment-report",
            "experiment.md",
            "--reused-audit-fraction",
            "0.25",
            "--development-origin-count",
            "8",
            "--minimum-training-days",
            "400",
        ]
    )

    assert args.input_file == Path("input.csv")
    assert args.output_dir == Path("reports")
    assert args.experiment_report == Path("experiment.md")
    assert args.reused_audit_fraction == pytest.approx(0.25)
    assert args.development_origin_count == 8
    assert args.minimum_training_days == 400


def test_main_reads_synthetic_csv_and_writes_exact_outputs_after_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input" / "daily_system_consumption.csv"
    output_dir = tmp_path / "reports" / "classical"
    report_path = tmp_path / "docs" / "experiments" / "classical.md"
    source = _write_synthetic_daily_series(input_path)
    artifacts, captured = _patch_in_memory_evaluation(monkeypatch)
    events: list[str] = []
    report_arguments: dict[str, object] = {}

    def clean_provenance() -> GitProvenance:
        events.append("provenance")
        assert not output_dir.exists()
        assert not report_path.exists()
        return GitProvenance(
            commit=SYNTHETIC_GIT_COMMIT,
            working_tree_state="clean",
        )

    def write_csvs(
        received: object,
        destination: Path,
    ) -> dict[str, Path]:
        events.append("csvs")
        assert received is artifacts
        assert destination == output_dir
        destination.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        for key, filename in zip(
            classical_forecasting_cli.CSV_OUTPUT_KEYS,
            CSV_FILENAMES,
            strict=True,
        ):
            path = destination / filename
            path.write_text("synthetic\n", encoding="utf-8")
            paths[key] = path
        return paths

    def write_figures(
        received: object,
        destination: Path,
    ) -> dict[str, Path]:
        events.append("figures")
        assert received is artifacts
        assert destination == output_dir
        paths: dict[str, Path] = {}
        for filename in FIGURE_FILENAMES:
            path = destination / filename
            path.write_bytes(b"synthetic-png")
            paths[filename] = path
        return paths

    def write_report(
        received: object,
        destination: Path,
        *,
        git_commit: str,
        source_working_tree_state: str,
        input_filename: str,
        evaluation_date: date,
    ) -> Path:
        events.append("report")
        assert received is artifacts
        assert destination == report_path
        report_arguments.update(
            {
                "git_commit": git_commit,
                "source_working_tree_state": source_working_tree_state,
                "input_filename": input_filename,
                "evaluation_date": evaluation_date,
            }
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            f"- Source commit: `{git_commit}`\n"
            f"- Source working tree: `{source_working_tree_state}`\n",
            encoding="utf-8",
        )
        return destination

    monkeypatch.setattr(
        classical_forecasting_cli,
        "get_git_provenance",
        clean_provenance,
    )
    monkeypatch.setattr(
        classical_forecasting_cli,
        "write_classical_forecasting_outputs",
        write_csvs,
    )
    monkeypatch.setattr(
        classical_forecasting_cli,
        "write_classical_forecasting_figures",
        write_figures,
    )
    monkeypatch.setattr(
        classical_forecasting_cli,
        "write_classical_experiment_report",
        write_report,
    )

    classical_forecasting_cli.main(
        [
            "--input-file",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--experiment-report",
            str(report_path),
            "--reused-audit-fraction",
            "0.25",
            "--development-origin-count",
            "8",
            "--minimum-training-days",
            "400",
        ]
    )

    received_data = captured[0]
    pd.testing.assert_frame_equal(
        received_data,
        pd.read_csv(input_path),
    )
    assert tuple(received_data.columns) == tuple(source.columns)
    config = captured[1]
    assert config.reused_audit_fraction == pytest.approx(0.25)
    assert config.development_origin_count == 8
    assert config.minimum_training_days == 400
    assert events == ["provenance", "csvs", "figures", "report"]
    assert {path.name for path in output_dir.iterdir()} == {
        *CSV_FILENAMES,
        *FIGURE_FILENAMES,
    }
    assert report_path.exists()
    assert report_arguments["git_commit"] == SYNTHETIC_GIT_COMMIT
    assert report_arguments["source_working_tree_state"] == "clean"
    assert report_arguments["input_filename"] == "daily_system_consumption.csv"
    assert isinstance(report_arguments["evaluation_date"], date)


def test_dirty_working_tree_writes_no_csv_figure_or_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input" / "daily_system_consumption.csv"
    output_dir = tmp_path / "reports" / "classical"
    report_path = tmp_path / "docs" / "experiments" / "classical.md"
    _write_synthetic_daily_series(input_path)
    _patch_in_memory_evaluation(monkeypatch)

    def dirty_provenance() -> GitProvenance:
        raise RuntimeError(
            "Reproducible evaluation requires a clean working tree."
        )

    monkeypatch.setattr(
        classical_forecasting_cli,
        "get_git_provenance",
        dirty_provenance,
    )
    monkeypatch.setattr(
        classical_forecasting_cli,
        "write_classical_forecasting_outputs",
        lambda *args, **kwargs: pytest.fail("CSV writer must not be called"),
    )
    monkeypatch.setattr(
        classical_forecasting_cli,
        "write_classical_forecasting_figures",
        lambda *args, **kwargs: pytest.fail("Figure writer must not be called"),
    )
    monkeypatch.setattr(
        classical_forecasting_cli,
        "write_classical_experiment_report",
        lambda *args, **kwargs: pytest.fail("Report writer must not be called"),
    )

    with pytest.raises(RuntimeError, match="requires a clean working tree"):
        classical_forecasting_cli.main(
            [
                "--input-file",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--experiment-report",
                str(report_path),
            ]
        )

    assert not output_dir.exists()
    assert not report_path.exists()


def test_main_runs_real_pipeline_using_only_temporary_synthetic_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input" / "daily_system_consumption.csv"
    output_dir = tmp_path / "reports" / "classical"
    report_path = tmp_path / "docs" / "experiments" / "classical.md"
    _write_dense_synthetic_daily_series(input_path)
    original_forecast_model_path = classical_forecasting.forecast_model_path

    def fast_forecast(model_name, training_values, *, steps=60):
        if model_name in {
            "previous_day_persistence",
            "weekly_seasonal_persistence",
        }:
            return original_forecast_model_path(
                model_name, training_values, steps=steps
            )
        training = np.asarray(list(training_values), dtype=float)
        offset = 250_000 if model_name == "arima" else -250_000
        return ForecastPathResult(
            values=np.repeat(training[-1] + offset, steps),
            converged=True,
        )

    monkeypatch.setattr(
        classical_forecasting,
        "forecast_model_path",
        fast_forecast,
    )
    monkeypatch.setattr(
        classical_forecasting_cli,
        "get_git_provenance",
        lambda: GitProvenance(
            commit=SYNTHETIC_GIT_COMMIT,
            working_tree_state="clean",
        ),
    )

    classical_forecasting_cli.main(
        [
            "--input-file",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--experiment-report",
            str(report_path),
            "--minimum-training-days",
            "120",
        ]
    )

    expected_schemas = {
        ORIGINS_FILENAME: ORIGIN_COLUMNS,
        PREDICTIONS_FILENAME: PREDICTION_COLUMNS,
        ORIGIN_METRICS_FILENAME: ORIGIN_METRIC_COLUMNS,
        HORIZON_METRICS_FILENAME: HORIZON_METRIC_COLUMNS,
        REPRESENTATIVE_PATHS_FILENAME: REPRESENTATIVE_PATH_COLUMNS,
        FIT_DIAGNOSTICS_FILENAME: FIT_DIAGNOSTIC_COLUMNS,
        RUN_MANIFEST_FILENAME: MANIFEST_COLUMNS,
    }
    assert {path.name for path in output_dir.glob("*.csv")} == set(
        expected_schemas
    )
    for filename, schema in expected_schemas.items():
        output = pd.read_csv(output_dir / filename)
        assert output.columns.tolist() == list(schema)
        assert not output.empty
    assert {path.name for path in output_dir.glob("*.png")} == set(
        FIGURE_FILENAMES
    )
    assert all(
        (output_dir / filename).stat().st_size > 1_000
        for filename in FIGURE_FILENAMES
    )
    report = report_path.read_text(encoding="utf-8")
    assert f"Source commit: `{SYNTHETIC_GIT_COMMIT}`" in report
    assert "Source working tree: `clean`" in report
    assert "reused historical audit is not a fresh unseen test" in report


def test_pyproject_declares_exact_ten_command_contract() -> None:
    project = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )

    assert project["project"]["scripts"] == {
        "energy-analysis": "energy_analysis.cli:main",
        "energy-evaluate-naive": "energy_analysis.evaluation_cli:main",
        "energy-evaluate-weekly": "energy_analysis.weekly_evaluation_cli:main",
        "energy-train-baselines": "energy_analysis.modeling_cli:main",
        "energy-select-model": "energy_analysis.model_selection_cli:main",
        "energy-train-stronger": "energy_analysis.stronger_modeling_cli:main",
        "energy-predict-next-day": "energy_analysis.prediction_cli:main",
        "energy-evaluate-classical": (
            "energy_analysis.classical_forecasting_cli:main"
        ),
        "energy-evaluate-groups": (
            "energy_analysis.group_forecasting_cli:main"
        ),
        "energy-evaluate-trend-boosting": (
            "energy_analysis.trend_residual_boosting_cli:main"
        ),
    }


def test_naive_cli_still_reexports_shared_provenance_api() -> None:
    assert evaluation_cli.CLEAN_WORKING_TREE_STATE == "clean"
    assert evaluation_cli.GitProvenance is provenance.GitProvenance
    assert (
        evaluation_cli.get_current_git_commit
        is provenance.get_current_git_commit
    )
    assert evaluation_cli.get_git_provenance is provenance.get_git_provenance


def test_detailed_classical_csvs_are_ignored_by_repository_policy() -> None:
    ignore_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "reports/generated/classical-multi-horizon/*.csv" in ignore_text
