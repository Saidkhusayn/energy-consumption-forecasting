from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
import re
import tomllib

import pandas as pd
import pytest

from energy_analysis import trend_residual_boosting_cli
from energy_analysis.paths import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    TREND_RESIDUAL_BOOSTING_REPORT_DIR,
)
from energy_analysis.provenance import GitProvenance
from energy_analysis.trend_residual_boosting import (
    TREND_BOOSTING_OUTPUT_FILENAMES,
)
from energy_analysis.trend_residual_boosting_reporting import (
    FIGURE_FILENAMES,
)


SYNTHETIC_GIT_COMMIT = "e" * 40


def _write_synthetic_input(path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "total_consumption_raw_unit": [100.0, 110.0],
        }
    )
    frame.to_csv(path, index=False)
    return frame


def _manual_artifacts() -> SimpleNamespace:
    return SimpleNamespace(
        acceptance=pd.DataFrame(
            {
                "conclusion": [
                    "residual_challenger_not_supported",
                ]
            }
        )
    )


def test_parser_defaults_match_phase_b_contract() -> None:
    parser = trend_residual_boosting_cli.build_parser()
    args = parser.parse_args([])

    assert vars(args).keys() == {
        "input",
        "output_dir",
        "experiment_report",
        "reused_audit_fraction",
        "seasonal_backtests",
        "minimum_training_days",
        "inner_validation_months",
        "bootstrap_iterations",
    }
    assert args.input == (
        PROCESSED_DATA_DIR / "daily_forecasting_features.csv"
    )
    assert args.output_dir == TREND_RESIDUAL_BOOSTING_REPORT_DIR
    assert args.experiment_report == (
        PROJECT_ROOT
        / "docs"
        / "experiments"
        / "trend-residual-boosting-evaluation.md"
    )
    assert args.reused_audit_fraction == pytest.approx(0.20)
    assert args.seasonal_backtests == 12
    assert args.minimum_training_days == 365
    assert args.inner_validation_months == 3
    assert args.bootstrap_iterations == 2_000

    option_strings = {
        option
        for action in parser._actions
        for option in action.option_strings
    }
    assert option_strings == {
        "-h",
        "--help",
        "--input",
        "--output-dir",
        "--experiment-report",
        "--reused-audit-fraction",
        "--seasonal-backtests",
        "--minimum-training-days",
        "--inner-validation-months",
        "--bootstrap-iterations",
    }


def test_parser_accepts_only_requested_custom_configuration() -> None:
    args = trend_residual_boosting_cli.build_parser().parse_args(
        [
            "--input",
            "features.csv",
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
            "--inner-validation-months",
            "2",
            "--bootstrap-iterations",
            "50",
        ]
    )

    assert args.input == Path("features.csv")
    assert args.output_dir == Path("reports")
    assert args.experiment_report == Path("experiment.md")
    assert args.reused_audit_fraction == pytest.approx(0.25)
    assert args.seasonal_backtests == 8
    assert args.minimum_training_days == 400
    assert args.inner_validation_months == 2
    assert args.bootstrap_iterations == 50


def test_help_exits_before_reading_or_evaluating(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        trend_residual_boosting_cli.pd,
        "read_csv",
        lambda *args, **kwargs: pytest.fail("--help must not read input"),
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "evaluate_trend_residual_boosting",
        lambda *args, **kwargs: pytest.fail("--help must not evaluate"),
    )

    with pytest.raises(SystemExit) as exc_info:
        trend_residual_boosting_cli.main(["--help"])

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--input INPUT" in help_text
    assert "--inner-validation-months" in help_text
    assert "--bootstrap-iterations" in help_text


def test_main_evaluates_in_memory_then_proves_provenance_before_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "inputs" / "synthetic_features.csv"
    output_dir = tmp_path / "reports" / "trend-residual-boosting"
    report_path = tmp_path / "docs" / "experiments" / "trend.md"
    source = _write_synthetic_input(input_path)
    artifacts = _manual_artifacts()
    events: list[str] = []
    captured: dict[str, object] = {}

    def evaluate(
        frame: pd.DataFrame,
        *,
        config: object,
        input_filename: str,
    ) -> SimpleNamespace:
        events.append("evaluate")
        captured["frame"] = frame.copy()
        captured["config"] = config
        captured["input_filename"] = input_filename
        return artifacts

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
        for filename in TREND_BOOSTING_OUTPUT_FILENAMES:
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
        captured["report_metadata"] = {
            "git_commit": git_commit,
            "source_working_tree_state": source_working_tree_state,
            "input_filename": input_filename,
            "evaluation_date": evaluation_date,
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("synthetic report\n", encoding="utf-8")
        return destination

    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "evaluate_trend_residual_boosting",
        evaluate,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "get_git_provenance",
        clean_provenance,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "write_trend_residual_boosting_outputs",
        write_csvs,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "write_trend_residual_boosting_figures",
        write_figures,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "write_trend_residual_boosting_experiment_report",
        write_report,
    )

    trend_residual_boosting_cli.main(
        [
            "--input",
            str(input_path),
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
            "--inner-validation-months",
            "2",
            "--bootstrap-iterations",
            "50",
        ]
    )

    assert events == ["evaluate", "provenance", "csvs", "figures", "report"]
    pd.testing.assert_frame_equal(captured["frame"], source)
    config = captured["config"]
    assert config.reused_audit_fraction == pytest.approx(0.25)
    assert config.seasonal_backtests == 8
    assert config.minimum_training_days == 400
    assert config.inner_validation_months == 2
    assert config.bootstrap_iterations == 50
    assert captured["input_filename"] == input_path.name
    assert captured["report_metadata"] == {
        "git_commit": SYNTHETIC_GIT_COMMIT,
        "source_working_tree_state": "clean",
        "input_filename": input_path.name,
        "evaluation_date": date.today(),
    }
    assert {path.name for path in output_dir.glob("*.csv")} == set(
        TREND_BOOSTING_OUTPUT_FILENAMES
    )
    assert {path.name for path in output_dir.glob("*.png")} == set(
        FIGURE_FILENAMES
    )
    assert report_path.exists()
    assert "residual_challenger_not_supported" in capsys.readouterr().out


def test_dirty_provenance_prevents_every_output_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "inputs" / "synthetic_features.csv"
    output_dir = tmp_path / "reports" / "trend-residual-boosting"
    report_path = tmp_path / "docs" / "experiments" / "trend.md"
    _write_synthetic_input(input_path)
    artifacts = _manual_artifacts()

    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "evaluate_trend_residual_boosting",
        lambda *args, **kwargs: artifacts,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "get_git_provenance",
        lambda: (_ for _ in ()).throw(
            RuntimeError(
                "Reproducible evaluation requires a clean working tree."
            )
        ),
    )
    for writer_name in (
        "write_trend_residual_boosting_outputs",
        "write_trend_residual_boosting_figures",
        "write_trend_residual_boosting_experiment_report",
    ):
        monkeypatch.setattr(
            trend_residual_boosting_cli,
            writer_name,
            lambda *args, **kwargs: pytest.fail(
                "Dirty provenance must prevent every output write"
            ),
        )

    with pytest.raises(RuntimeError, match="clean working tree"):
        trend_residual_boosting_cli.main(
            [
                "--input",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--experiment-report",
                str(report_path),
            ]
        )

    assert not output_dir.exists()
    assert not report_path.exists()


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


def test_csv_ignore_rule_is_exact_and_figures_remain_trackable() -> None:
    ignore_lines = (
        PROJECT_ROOT / ".gitignore"
    ).read_text(encoding="utf-8").splitlines()
    csv_rule = "reports/generated/trend-residual-boosting/*.csv"

    assert ignore_lines.count(csv_rule) == 1
    assert "reports/generated/trend-residual-boosting/*.png" not in ignore_lines
    assert "reports/generated/trend-residual-boosting/" not in ignore_lines
    assert all(Path(filename).suffix == ".csv" for filename in (
        TREND_BOOSTING_OUTPUT_FILENAMES
    ))
    assert all(Path(filename).suffix == ".png" for filename in FIGURE_FILENAMES)


def test_phase_b_modules_do_not_import_joblib_or_pickle() -> None:
    source_paths = (
        Path(trend_residual_boosting_cli.__file__),
        PROJECT_ROOT / "src" / "energy_analysis" / "trend_residual_boosting.py",
        PROJECT_ROOT
        / "src"
        / "energy_analysis"
        / "trend_residual_boosting_reporting.py",
    )
    binary_import = re.compile(
        r"^\s*(?:from|import)\s+(?:joblib|pickle)\b",
        flags=re.MULTILINE,
    )

    for path in source_paths:
        assert binary_import.search(path.read_text(encoding="utf-8")) is None
    assert not any(
        Path(filename).suffix in {".joblib", ".pkl", ".pickle"}
        for filename in (*TREND_BOOSTING_OUTPUT_FILENAMES, *FIGURE_FILENAMES)
    )
