from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from energy_analysis import evaluation_cli
from energy_analysis.evaluation import (
    METRIC_COLUMNS,
    METRICS_FILENAME,
    PREDICTION_COLUMNS,
    PREDICTIONS_FILENAME,
    SPLIT_COLUMNS,
    SPLITS_FILENAME,
)


SYNTHETIC_GIT_COMMIT = "a" * 40


def write_synthetic_baseline_input(input_path: Path) -> pd.DataFrame:
    """Write 500 eligible, consecutive dates without reading project data."""

    dates = pd.date_range("2022-01-01", periods=507, freq="D")
    day_number = np.arange(len(dates), dtype="float64")
    target = 1_000.0 + day_number * 0.5 + np.sin(day_number / 7.0) * 25.0
    source = pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": target,
        }
    )
    source["consumption_lag_1"] = source[
        "total_consumption_raw_unit"
    ].shift(1)
    source["consumption_lag_7"] = source[
        "total_consumption_raw_unit"
    ].shift(7)
    source["consumption_rolling_mean_7"] = (
        source["total_consumption_raw_unit"].shift(1).rolling(7).mean()
    )
    eligible = source.dropna().reset_index(drop=True)
    assert len(eligible) == 500

    input_path.parent.mkdir(parents=True, exist_ok=True)
    eligible.to_csv(input_path, index=False, date_format="%Y-%m-%d")
    return eligible


def test_main_writes_csvs_and_report_from_synthetic_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input" / "baseline_training_dataset.csv"
    output_dir = tmp_path / "processed"
    report_path = tmp_path / "docs" / "experiments" / "naive-baseline.md"
    write_synthetic_baseline_input(input_path)
    git_commands: list[list[str]] = []

    def clean_git_run(
        command: list[str],
        *,
        cwd: Path,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        git_commands.append(command)
        assert cwd == evaluation_cli.PROJECT_ROOT
        assert check is True
        assert capture_output is True
        assert text is True
        stdout = SYNTHETIC_GIT_COMMIT + "\n" if command[-1] == "HEAD" else ""
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(evaluation_cli.subprocess, "run", clean_git_run)

    evaluation_cli.main(
        [
            "--input-file",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--experiment-report",
            str(report_path),
        ]
    )

    predictions = pd.read_csv(output_dir / PREDICTIONS_FILENAME)
    metrics = pd.read_csv(output_dir / METRICS_FILENAME)
    splits = pd.read_csv(output_dir / SPLITS_FILENAME)
    assert tuple(predictions.columns) == PREDICTION_COLUMNS
    assert tuple(metrics.columns) == METRIC_COLUMNS
    assert tuple(splits.columns) == SPLIT_COLUMNS

    # 500 rows split into 400 development and 100 holdout rows. The four
    # validation folds cover the last 35 development rows, and each date is
    # evaluated by all three fixed baseline rules.
    assert len(predictions) == (35 + 100) * 3
    assert len(metrics) == (4 + 1 + 1) * 3
    assert len(splits) == 1 + 4 * 2 + 1
    assert set(predictions["evaluation_stage"]) == {
        "walk_forward_validation",
        "final_holdout",
    }
    development_rows = splits.loc[
        splits["split_name"].eq("development_period"), "row_count"
    ].item()
    holdout_rows = splits.loc[
        splits["split_name"].eq("final_holdout"), "row_count"
    ].item()
    assert development_rows == 400
    assert holdout_rows == 100

    report = report_path.read_text(encoding="utf-8")
    assert report.startswith("# Naive Baseline Evaluation\n")
    assert f"- Git commit: `{SYNTHETIC_GIT_COMMIT}`" in report
    assert "- Source working tree: `clean`" in report
    assert "- Input filename: `baseline_training_dataset.csv`" in report
    for filename in (PREDICTIONS_FILENAME, METRICS_FILENAME, SPLITS_FILENAME):
        assert f"`{filename}`" in report
    assert git_commands == [
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--porcelain", "--untracked-files=normal"],
    ]


def test_main_rejects_invalid_input_before_git_or_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input" / "baseline_training_dataset.csv"
    output_dir = tmp_path / "processed"
    report_path = tmp_path / "docs" / "experiments" / "naive-baseline.md"
    invalid = write_synthetic_baseline_input(input_path).drop(
        columns="consumption_lag_7"
    )
    invalid.to_csv(input_path, index=False, date_format="%Y-%m-%d")

    def fail_if_git_is_called() -> evaluation_cli.GitProvenance:
        pytest.fail("Git provenance must not be queried for invalid input")

    monkeypatch.setattr(
        evaluation_cli,
        "get_git_provenance",
        fail_if_git_is_called,
    )

    with pytest.raises(
        ValueError,
        match="missing required columns: consumption_lag_7",
    ):
        evaluation_cli.main(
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


def test_main_git_failure_occurs_before_any_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input" / "baseline_training_dataset.csv"
    output_dir = tmp_path / "processed"
    report_path = tmp_path / "docs" / "experiments" / "naive-baseline.md"
    write_synthetic_baseline_input(input_path)

    def fail_git() -> evaluation_cli.GitProvenance:
        raise RuntimeError("Could not determine the current Git commit.")

    monkeypatch.setattr(evaluation_cli, "get_git_provenance", fail_git)

    with pytest.raises(RuntimeError, match="Could not determine"):
        evaluation_cli.main(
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


@pytest.mark.parametrize(
    "dirty_status",
    [
        " M src/energy_analysis/evaluation.py\n",
        "?? unexpected_file.py\n",
    ],
)
def test_main_rejects_dirty_working_tree_before_any_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dirty_status: str,
) -> None:
    input_path = tmp_path / "input" / "baseline_training_dataset.csv"
    output_dir = tmp_path / "processed"
    report_path = tmp_path / "docs" / "experiments" / "naive-baseline.md"
    write_synthetic_baseline_input(input_path)
    git_commands: list[list[str]] = []

    def dirty_git_run(
        command: list[str],
        *,
        cwd: Path,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        git_commands.append(command)
        assert cwd == evaluation_cli.PROJECT_ROOT
        assert check is True
        assert capture_output is True
        assert text is True
        stdout = (
            SYNTHETIC_GIT_COMMIT + "\n"
            if command == ["git", "rev-parse", "HEAD"]
            else dirty_status
        )
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(evaluation_cli.subprocess, "run", dirty_git_run)

    with pytest.raises(RuntimeError, match="requires a clean working tree"):
        evaluation_cli.main(
            [
                "--input-file",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--experiment-report",
                str(report_path),
            ]
        )

    assert git_commands == [
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--porcelain", "--untracked-files=normal"],
    ]
    assert not output_dir.exists()
    assert not report_path.exists()


def test_main_reports_git_status_failure_before_any_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input" / "baseline_training_dataset.csv"
    output_dir = tmp_path / "processed"
    report_path = tmp_path / "docs" / "experiments" / "naive-baseline.md"
    write_synthetic_baseline_input(input_path)
    git_commands: list[list[str]] = []

    def failing_status_run(
        command: list[str],
        *,
        cwd: Path,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        git_commands.append(command)
        assert cwd == evaluation_cli.PROJECT_ROOT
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

    monkeypatch.setattr(evaluation_cli.subprocess, "run", failing_status_run)

    with pytest.raises(
        RuntimeError,
        match=r"^Could not determine the Git working-tree state\.$",
    ):
        evaluation_cli.main(
            [
                "--input-file",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--experiment-report",
                str(report_path),
            ]
        )

    assert git_commands == [
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--porcelain", "--untracked-files=normal"],
    ]
    assert not output_dir.exists()
    assert not report_path.exists()


@pytest.mark.parametrize(
    "subprocess_error",
    [
        FileNotFoundError("git executable not found"),
        subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"]),
    ],
)
def test_get_current_git_commit_reports_subprocess_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocess_error: Exception,
) -> None:
    def fail_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess_error

    monkeypatch.setattr(evaluation_cli.subprocess, "run", fail_run)

    with pytest.raises(
        RuntimeError,
        match=r"^Could not determine the current Git commit\.$",
    ):
        evaluation_cli.get_current_git_commit(tmp_path)


def test_get_current_git_commit_rejects_malformed_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def malformed_run(
        command: list[str],
        *,
        cwd: Path,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert command == ["git", "rev-parse", "HEAD"]
        assert cwd == tmp_path
        assert check is True
        assert capture_output is True
        assert text is True
        return subprocess.CompletedProcess(
            command,
            returncode=0,
            stdout="not-a-full-commit\n",
            stderr="",
        )

    monkeypatch.setattr(evaluation_cli.subprocess, "run", malformed_run)

    with pytest.raises(
        RuntimeError,
        match=r"^Could not determine a valid full Git commit\.$",
    ):
        evaluation_cli.get_current_git_commit(tmp_path)
