from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
import tomllib

import numpy as np
import pandas as pd
import pytest

from energy_analysis import group_forecasting_cli
from energy_analysis.group_forecasting import GROUP_OUTPUT_FILENAMES
from energy_analysis.group_forecasting_reporting import FIGURE_FILENAMES
from energy_analysis.paths import (
    GROUP_FORECASTING_REPORT_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
)
from energy_analysis.provenance import GitProvenance


SYNTHETIC_GIT_COMMIT = "d" * 40


def _write_synthetic_inputs(
    system_path: Path,
    segment_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    system_path.parent.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    system = pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": [100.0, 110.0],
        }
    )
    segments = pd.DataFrame(
        {
            "date": dates.repeat(3),
            "consumption_segment": [
                "Low use",
                "Medium use",
                "High use",
            ]
            * len(dates),
            "total_consumption_raw_unit": [
                20.0,
                30.0,
                50.0,
                22.0,
                33.0,
                55.0,
            ],
        }
    )
    system.to_csv(system_path, index=False, date_format="%Y-%m-%d")
    segments.to_csv(segment_path, index=False, date_format="%Y-%m-%d")
    return system, segments


def _patch_in_memory_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SimpleNamespace, list[object]]:
    artifacts = SimpleNamespace(
        modeling_table=pd.DataFrame(
            {
                "series": ["system", "low_use"],
                "date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            }
        )
    )
    captured: list[object] = []

    def evaluate(
        system_daily: pd.DataFrame,
        segment_daily: pd.DataFrame,
        *,
        config: object,
        system_input_filename: str,
        segment_input_filename: str,
    ) -> SimpleNamespace:
        captured.extend(
            (
                system_daily.copy(),
                segment_daily.copy(),
                config,
                system_input_filename,
                segment_input_filename,
            )
        )
        return artifacts

    monkeypatch.setattr(
        group_forecasting_cli,
        "evaluate_group_forecasts",
        evaluate,
    )
    return artifacts, captured


def _write_evaluable_synthetic_inputs(
    system_path: Path,
    segment_path: Path,
    rows: int = 730,
) -> None:
    position = np.arange(rows, dtype="float64")
    dates = pd.date_range("2022-01-01", periods=rows, freq="D")
    low_use = (
        20_000_000
        + 3_000 * position
        + 1_200_000 * np.sin(2 * np.pi * position / 7)
    )
    medium_use = (
        30_000_000
        + 5_000 * position
        + 1_800_000 * np.sin(2 * np.pi * position / 7 + 0.2)
    )
    high_use = (
        50_000_000
        + 8_000 * position
        + 3_500_000 * np.sin(2 * np.pi * position / 7 + 0.4)
    )
    system_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": (
                low_use + medium_use + high_use
            ),
        }
    ).to_csv(system_path, index=False, date_format="%Y-%m-%d")
    pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates,
                    "consumption_segment": segment,
                    "total_consumption_raw_unit": values,
                }
            )
            for segment, values in (
                ("Low use", low_use),
                ("Medium use", medium_use),
                ("High use", high_use),
            )
        ],
        ignore_index=True,
    ).to_csv(segment_path, index=False, date_format="%Y-%m-%d")


def test_parser_defaults_match_group_forecasting_contract() -> None:
    args = group_forecasting_cli.build_parser().parse_args([])

    assert vars(args).keys() == {
        "system_input",
        "segment_input",
        "output_dir",
        "experiment_report",
        "reused_audit_fraction",
        "seasonal_backtests",
        "minimum_training_days",
    }
    assert args.system_input == (
        PROCESSED_DATA_DIR / "daily_system_consumption.csv"
    )
    assert args.segment_input == (
        PROCESSED_DATA_DIR / "daily_consumption_by_segment.csv"
    )
    assert args.output_dir == GROUP_FORECASTING_REPORT_DIR
    assert args.experiment_report == (
        PROJECT_ROOT
        / "docs"
        / "experiments"
        / "group-forecasting-evaluation.md"
    )
    assert args.reused_audit_fraction == pytest.approx(0.20)
    assert args.seasonal_backtests == 12
    assert args.minimum_training_days == 365


def test_parser_accepts_only_the_requested_custom_configuration() -> None:
    args = group_forecasting_cli.build_parser().parse_args(
        [
            "--system-input",
            "system.csv",
            "--segment-input",
            "segments.csv",
            "--output-dir",
            "reports",
            "--experiment-report",
            "experiment.md",
            "--reused-audit-fraction",
            "0.25",
            "--seasonal-backtests",
            "8",
            "--minimum-training-days",
            "400",
        ]
    )

    assert args.system_input == Path("system.csv")
    assert args.segment_input == Path("segments.csv")
    assert args.output_dir == Path("reports")
    assert args.experiment_report == Path("experiment.md")
    assert args.reused_audit_fraction == pytest.approx(0.25)
    assert args.seasonal_backtests == 8
    assert args.minimum_training_days == 400


def test_help_exits_before_reading_or_evaluating(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        group_forecasting_cli.pd,
        "read_csv",
        lambda *args, **kwargs: pytest.fail("--help must not read input"),
    )
    monkeypatch.setattr(
        group_forecasting_cli,
        "evaluate_group_forecasts",
        lambda *args, **kwargs: pytest.fail("--help must not evaluate"),
    )

    with pytest.raises(SystemExit) as exc_info:
        group_forecasting_cli.main(["--help"])

    assert exc_info.value.code == 0
    assert "retrospective" in capsys.readouterr().out


def test_main_reads_both_inputs_and_writes_only_after_clean_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system_path = tmp_path / "inputs" / "daily_system_consumption.csv"
    segment_path = (
        tmp_path / "inputs" / "daily_consumption_by_segment.csv"
    )
    output_dir = tmp_path / "reports" / "group-forecasting"
    report_path = tmp_path / "docs" / "experiments" / "groups.md"
    source_system, source_segments = _write_synthetic_inputs(
        system_path,
        segment_path,
    )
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
        paths = {}
        for filename in GROUP_OUTPUT_FILENAMES:
            path = destination / filename
            path.write_text("synthetic\n", encoding="utf-8")
            paths[filename] = path
        return paths

    def write_figures(
        received: object,
        destination: Path,
    ) -> dict[str, Path]:
        events.append("figures")
        assert received is artifacts
        assert destination == output_dir
        paths = {}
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
        system_input_filename: str,
        segment_input_filename: str,
        evaluation_date: date,
    ) -> Path:
        events.append("report")
        assert received is artifacts
        assert destination == report_path
        report_arguments.update(
            {
                "git_commit": git_commit,
                "source_working_tree_state": source_working_tree_state,
                "system_input_filename": system_input_filename,
                "segment_input_filename": segment_input_filename,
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
        group_forecasting_cli,
        "get_git_provenance",
        clean_provenance,
    )
    monkeypatch.setattr(
        group_forecasting_cli,
        "write_group_forecasting_outputs",
        write_csvs,
    )
    monkeypatch.setattr(
        group_forecasting_cli,
        "write_group_forecasting_figures",
        write_figures,
    )
    monkeypatch.setattr(
        group_forecasting_cli,
        "write_group_forecasting_experiment_report",
        write_report,
    )

    group_forecasting_cli.main(
        [
            "--system-input",
            str(system_path),
            "--segment-input",
            str(segment_path),
            "--output-dir",
            str(output_dir),
            "--experiment-report",
            str(report_path),
            "--reused-audit-fraction",
            "0.25",
            "--seasonal-backtests",
            "8",
            "--minimum-training-days",
            "400",
        ]
    )

    pd.testing.assert_frame_equal(
        captured[0],
        pd.read_csv(system_path),
    )
    pd.testing.assert_frame_equal(
        captured[1],
        pd.read_csv(segment_path),
    )
    assert tuple(captured[0].columns) == tuple(source_system.columns)
    assert tuple(captured[1].columns) == tuple(source_segments.columns)
    config = captured[2]
    assert config.reused_audit_fraction == pytest.approx(0.25)
    assert config.seasonal_backtests == 8
    assert config.minimum_training_days == 400
    assert captured[3] == system_path.name
    assert captured[4] == segment_path.name
    assert events == ["provenance", "csvs", "figures", "report"]
    assert {path.name for path in output_dir.iterdir()} == {
        *GROUP_OUTPUT_FILENAMES,
        *FIGURE_FILENAMES,
    }
    assert report_arguments == {
        "git_commit": SYNTHETIC_GIT_COMMIT,
        "source_working_tree_state": "clean",
        "system_input_filename": system_path.name,
        "segment_input_filename": segment_path.name,
        "evaluation_date": report_arguments["evaluation_date"],
    }
    assert isinstance(report_arguments["evaluation_date"], date)


def test_dirty_tree_prevents_every_output_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system_path = tmp_path / "inputs" / "system.csv"
    segment_path = tmp_path / "inputs" / "segments.csv"
    output_dir = tmp_path / "reports" / "groups"
    report_path = tmp_path / "docs" / "groups.md"
    _write_synthetic_inputs(system_path, segment_path)
    _patch_in_memory_evaluation(monkeypatch)

    def dirty_provenance() -> GitProvenance:
        raise RuntimeError(
            "Reproducible evaluation requires a clean working tree."
        )

    monkeypatch.setattr(
        group_forecasting_cli,
        "get_git_provenance",
        dirty_provenance,
    )
    monkeypatch.setattr(
        group_forecasting_cli,
        "write_group_forecasting_outputs",
        lambda *args, **kwargs: pytest.fail("CSV writer must not be called"),
    )
    monkeypatch.setattr(
        group_forecasting_cli,
        "write_group_forecasting_figures",
        lambda *args, **kwargs: pytest.fail("Figure writer must not be called"),
    )
    monkeypatch.setattr(
        group_forecasting_cli,
        "write_group_forecasting_experiment_report",
        lambda *args, **kwargs: pytest.fail("Report writer must not be called"),
    )

    with pytest.raises(RuntimeError, match="requires a clean working tree"):
        group_forecasting_cli.main(
            [
                "--system-input",
                str(system_path),
                "--segment-input",
                str(segment_path),
                "--output-dir",
                str(output_dir),
                "--experiment-report",
                str(report_path),
            ]
        )

    assert not output_dir.exists()
    assert not report_path.exists()


def test_main_integrates_real_group_apis_using_only_temporary_synthetic_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system_path = tmp_path / "inputs" / "daily_system_consumption.csv"
    segment_path = (
        tmp_path / "inputs" / "daily_consumption_by_segment.csv"
    )
    output_dir = tmp_path / "reports" / "group-forecasting"
    report_path = tmp_path / "docs" / "experiments" / "groups.md"
    _write_evaluable_synthetic_inputs(system_path, segment_path)
    monkeypatch.setattr(
        group_forecasting_cli,
        "get_git_provenance",
        lambda: GitProvenance(
            commit=SYNTHETIC_GIT_COMMIT,
            working_tree_state="clean",
        ),
    )

    group_forecasting_cli.main(
        [
            "--system-input",
            str(system_path),
            "--segment-input",
            str(segment_path),
            "--output-dir",
            str(output_dir),
            "--experiment-report",
            str(report_path),
            "--seasonal-backtests",
            "3",
            "--minimum-training-days",
            "120",
        ]
    )

    assert {path.name for path in output_dir.glob("*.csv")} == set(
        GROUP_OUTPUT_FILENAMES
    )
    assert {path.name for path in output_dir.glob("*.png")} == set(
        FIGURE_FILENAMES
    )
    assert all(
        (output_dir / filename).stat().st_size > 1_000
        for filename in FIGURE_FILENAMES
    )
    for filename in GROUP_OUTPUT_FILENAMES:
        output = pd.read_csv(output_dir / filename)
        assert not output.empty
        assert "consumer_id" not in output.columns
    manifest = pd.read_csv(
        output_dir / "group_forecasting_run_manifest.csv"
    ).iloc[0]
    assert manifest["system_input_filename"] == system_path.name
    assert manifest["segment_input_filename"] == segment_path.name
    report = report_path.read_text(encoding="utf-8")
    assert f"Source commit: `{SYNTHETIC_GIT_COMMIT}`" in report
    assert "Source working tree: `clean`" in report
    assert "retrospective fixed-segment forecasting" in report


def test_project_registers_exact_ten_commands() -> None:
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


def test_group_output_path_and_csv_ignore_policy_are_explicit() -> None:
    assert GROUP_FORECASTING_REPORT_DIR == (
        PROJECT_ROOT / "reports" / "generated" / "group-forecasting"
    )
    ignore_lines = (
        PROJECT_ROOT / ".gitignore"
    ).read_text(encoding="utf-8").splitlines()
    assert "reports/generated/group-forecasting/*.csv" in ignore_lines
