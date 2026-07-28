from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tomllib

import numpy as np
import pandas as pd
import pytest

from energy_analysis import evaluation_cli, provenance, weekly_evaluation_cli
from energy_analysis.paths import PROCESSED_DATA_DIR, PROJECT_ROOT
from energy_analysis.provenance import GitProvenance
from energy_analysis.weekly_evaluation import (
    EVALUATION_WINDOWS_FILENAME,
    FOLD_METRIC_COLUMNS,
    FOLD_METRICS_FILENAME,
    MANIFEST_COLUMNS,
    PREDICTION_COLUMNS,
    PREDICTIONS_FILENAME,
    RUN_MANIFEST_FILENAME,
    SUMMARY_METRIC_COLUMNS,
    SUMMARY_METRICS_FILENAME,
    WEEKLY_DATASET_FILENAME,
    WEEKLY_INPUT_COLUMNS,
    WINDOW_TABLE_COLUMNS,
)


SYNTHETIC_GIT_COMMIT = "b" * 40
EXPECTED_OUTPUT_FILENAMES = (
    WEEKLY_DATASET_FILENAME,
    EVALUATION_WINDOWS_FILENAME,
    PREDICTIONS_FILENAME,
    FOLD_METRICS_FILENAME,
    SUMMARY_METRICS_FILENAME,
    RUN_MANIFEST_FILENAME,
)


def _write_synthetic_input(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "total_consumption_raw_unit": [100.0],
            "has_complete_baseline_features": [True],
        }
    ).to_csv(path, index=False)


def _write_evaluable_synthetic_input(path: Path) -> None:
    dates = pd.date_range("2020-12-04", periods=1_034, freq="D")
    position = np.arange(len(dates), dtype=float)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": (
                10_000.0 + position * 2.0 + np.sin(position / 7.0) * 50.0
            ),
            "has_complete_baseline_features": True,
        }
    ).to_csv(path, index=False, date_format="%Y-%m-%d")


def _patch_in_memory_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[pd.DataFrame, SimpleNamespace, list[object]]:
    weekly_dataset = pd.DataFrame({"eligible_origin": [1, 2]})
    artifacts = SimpleNamespace(weekly_dataset=weekly_dataset)
    captured: list[object] = []

    def build_weekly(daily_data: pd.DataFrame) -> pd.DataFrame:
        captured.append(daily_data.copy())
        return weekly_dataset

    def evaluate_weekly(
        received: pd.DataFrame, *, config: object
    ) -> SimpleNamespace:
        assert received is weekly_dataset
        captured.append(config)
        return artifacts

    monkeypatch.setattr(
        weekly_evaluation_cli,
        "build_weekly_forecasting_dataset",
        build_weekly,
    )
    monkeypatch.setattr(
        weekly_evaluation_cli,
        "evaluate_weekly_baselines",
        evaluate_weekly,
    )
    return weekly_dataset, artifacts, captured


def test_parser_defaults_match_weekly_contract() -> None:
    args = weekly_evaluation_cli.build_parser().parse_args([])

    assert args.input_file == PROCESSED_DATA_DIR / "daily_forecasting_features.csv"
    assert args.output_dir == PROCESSED_DATA_DIR
    assert args.experiment_report == (
        PROJECT_ROOT / "docs" / "experiments" / "weekly-baseline-evaluation.md"
    )
    assert args.reused_audit_fraction == pytest.approx(0.20)
    assert args.seasonal_backtests == 12
    assert args.minimum_training_origins == 365


def test_main_writes_six_outputs_and_clean_report_with_custom_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input" / "daily_forecasting_features.csv"
    output_dir = tmp_path / "processed"
    report_path = tmp_path / "docs" / "experiments" / "weekly.md"
    _write_synthetic_input(input_path)
    _, artifacts, captured = _patch_in_memory_evaluation(monkeypatch)
    monkeypatch.setattr(
        weekly_evaluation_cli,
        "get_git_provenance",
        lambda: GitProvenance(
            commit=SYNTHETIC_GIT_COMMIT,
            working_tree_state="clean",
        ),
    )

    def write_outputs(received: object, destination: Path) -> dict[str, Path]:
        assert received is artifacts
        assert destination == output_dir
        destination.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        for key, filename in zip(
            weekly_evaluation_cli.OUTPUT_KEYS,
            EXPECTED_OUTPUT_FILENAMES,
            strict=True,
        ):
            path = destination / filename
            path.write_text("synthetic\n", encoding="utf-8")
            paths[key] = path
        return paths

    def write_report(
        received: object,
        destination: Path,
        *,
        git_commit: str,
        source_working_tree_state: str,
        input_filename: Path,
        evaluation_date: date,
    ) -> Path:
        assert received is artifacts
        assert destination == report_path
        assert git_commit == SYNTHETIC_GIT_COMMIT
        assert source_working_tree_state == "clean"
        assert input_filename == input_path
        assert isinstance(evaluation_date, date)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            f"- Git commit: `{git_commit}`\n"
            f"- Source working tree: `{source_working_tree_state}`\n",
            encoding="utf-8",
        )
        return destination

    monkeypatch.setattr(
        weekly_evaluation_cli,
        "write_weekly_evaluation_outputs",
        write_outputs,
    )
    monkeypatch.setattr(
        weekly_evaluation_cli,
        "write_weekly_experiment_report",
        write_report,
    )

    weekly_evaluation_cli.main(
        [
            "--input-file",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--experiment-report",
            str(report_path),
            "--reused-audit-fraction",
            "0.25",
            "--seasonal-backtests",
            "8",
            "--minimum-training-origins",
            "400",
        ]
    )

    config = captured[1]
    assert config.reused_audit_fraction == pytest.approx(0.25)
    assert config.seasonal_backtests == 8
    assert config.minimum_training_origins == 400
    assert config.horizon_days == 7
    assert {path.name for path in output_dir.iterdir()} == set(
        EXPECTED_OUTPUT_FILENAMES
    )
    report = report_path.read_text(encoding="utf-8")
    assert f"- Git commit: `{SYNTHETIC_GIT_COMMIT}`" in report
    assert "- Source working tree: `clean`" in report


def test_main_runs_real_weekly_writers_with_only_synthetic_tmp_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input" / "daily_forecasting_features.csv"
    output_dir = tmp_path / "processed"
    report_path = tmp_path / "docs" / "experiments" / "weekly.md"
    _write_evaluable_synthetic_input(input_path)
    monkeypatch.setattr(
        weekly_evaluation_cli,
        "get_git_provenance",
        lambda: GitProvenance(
            commit=SYNTHETIC_GIT_COMMIT,
            working_tree_state="clean",
        ),
    )

    weekly_evaluation_cli.main(
        [
            "--input-file",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--experiment-report",
            str(report_path),
        ]
    )

    assert {path.name for path in output_dir.glob("*.csv")} == set(
        EXPECTED_OUTPUT_FILENAMES
    )
    expected_schemas = {
        WEEKLY_DATASET_FILENAME: WEEKLY_INPUT_COLUMNS,
        EVALUATION_WINDOWS_FILENAME: WINDOW_TABLE_COLUMNS,
        PREDICTIONS_FILENAME: PREDICTION_COLUMNS,
        FOLD_METRICS_FILENAME: FOLD_METRIC_COLUMNS,
        SUMMARY_METRICS_FILENAME: SUMMARY_METRIC_COLUMNS,
        RUN_MANIFEST_FILENAME: MANIFEST_COLUMNS,
    }
    for filename, columns in expected_schemas.items():
        assert tuple(pd.read_csv(output_dir / filename).columns) == columns
    report = report_path.read_text(encoding="utf-8")
    assert f"- Git commit: `{SYNTHETIC_GIT_COMMIT}`" in report
    assert "- Source working tree: `clean`" in report
    assert "- Eligible origins: 1000" in report


def test_dirty_git_state_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input" / "daily_forecasting_features.csv"
    output_dir = tmp_path / "processed"
    report_path = tmp_path / "docs" / "experiments" / "weekly.md"
    _write_synthetic_input(input_path)
    _patch_in_memory_evaluation(monkeypatch)
    commands: list[list[str]] = []

    def dirty_git_run(
        command: list[str],
        *,
        cwd: Path,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        assert cwd == PROJECT_ROOT
        assert check is True
        assert capture_output is True
        assert text is True
        stdout = (
            SYNTHETIC_GIT_COMMIT + "\n"
            if command == ["git", "rev-parse", "HEAD"]
            else "?? unexpected_file.py\n"
        )
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(provenance.subprocess, "run", dirty_git_run)
    monkeypatch.setattr(
        weekly_evaluation_cli,
        "write_weekly_evaluation_outputs",
        lambda *args, **kwargs: pytest.fail("CSV writer must not be called"),
    )
    monkeypatch.setattr(
        weekly_evaluation_cli,
        "write_weekly_experiment_report",
        lambda *args, **kwargs: pytest.fail("Report writer must not be called"),
    )

    with pytest.raises(RuntimeError, match="requires a clean working tree"):
        weekly_evaluation_cli.main(
            [
                "--input-file",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--experiment-report",
                str(report_path),
            ]
        )

    assert commands == [
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--porcelain", "--untracked-files=normal"],
    ]
    assert not output_dir.exists()
    assert not report_path.exists()


def test_git_status_failure_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input" / "daily_forecasting_features.csv"
    output_dir = tmp_path / "processed"
    report_path = tmp_path / "docs" / "experiments" / "weekly.md"
    _write_synthetic_input(input_path)
    _patch_in_memory_evaluation(monkeypatch)

    def failing_git_run(
        command: list[str],
        *,
        cwd: Path,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert cwd == PROJECT_ROOT
        assert check is True
        assert capture_output is True
        assert text is True
        if command == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=SYNTHETIC_GIT_COMMIT + "\n",
                stderr="",
            )
        raise subprocess.CalledProcessError(128, command)

    monkeypatch.setattr(provenance.subprocess, "run", failing_git_run)
    monkeypatch.setattr(
        weekly_evaluation_cli,
        "write_weekly_evaluation_outputs",
        lambda *args, **kwargs: pytest.fail("CSV writer must not be called"),
    )
    monkeypatch.setattr(
        weekly_evaluation_cli,
        "write_weekly_experiment_report",
        lambda *args, **kwargs: pytest.fail("Report writer must not be called"),
    )

    with pytest.raises(
        RuntimeError,
        match=r"^Could not determine the Git working-tree state\.$",
    ):
        weekly_evaluation_cli.main(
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
    assert evaluation_cli.get_current_git_commit is provenance.get_current_git_commit
    assert evaluation_cli.get_git_provenance is provenance.get_git_provenance
