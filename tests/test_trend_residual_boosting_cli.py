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
    PUBLIC_HOLIDAYS_FILE,
    TREND_RESIDUAL_BOOSTING_REPORT_DIR,
)
from energy_analysis.provenance import GitProvenance
from energy_analysis.trend_residual_boosting import (
    HolidayFeatureValidation,
    PhaseBFileFingerprint,
    PhaseBInputProvenance,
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
            "is_public_holiday": [True, False],
            "is_religious_holiday": [False, False],
            "is_day_before_public_holiday": [False, False],
            "is_day_after_public_holiday": [False, True],
        }
    )
    frame.to_csv(path, index=False)
    return frame


def _write_synthetic_holiday_reference(path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "holiday_key": ["new_year"],
            "holiday_name": ["New Year"],
            "holiday_type": ["fixed_date"],
            "source_url": ["https://example.test/new-year"],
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
        "holiday_reference",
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
    assert args.holiday_reference == PUBLIC_HOLIDAYS_FILE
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
        "--holiday-reference",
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
            "--holiday-reference",
            "custom_holidays.csv",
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
    assert args.holiday_reference == Path("custom_holidays.csv")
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
        trend_residual_boosting_cli,
        "fingerprint_phase_b_file",
        lambda *args, **kwargs: pytest.fail("--help must not hash input"),
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli.pd,
        "read_csv",
        lambda *args, **kwargs: pytest.fail("--help must not read input"),
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "load_public_holidays",
        lambda *args, **kwargs: pytest.fail(
            "--help must not read holiday reference"
        ),
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "validate_holiday_feature_consistency",
        lambda *args, **kwargs: pytest.fail("--help must not validate"),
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
    assert "--holiday-reference HOLIDAY_REFERENCE" in help_text
    assert "validate all four stored holiday flags" in help_text
    assert "--inner-validation-months" in help_text
    assert "--bootstrap-iterations" in help_text


def test_main_evaluates_in_memory_then_proves_provenance_before_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "inputs" / "synthetic_features.csv"
    holiday_path = tmp_path / "reference" / "custom_holidays.csv"
    output_dir = tmp_path / "reports" / "trend-residual-boosting"
    report_path = tmp_path / "docs" / "experiments" / "trend.md"
    source = _write_synthetic_input(input_path)
    holiday_source = _write_synthetic_holiday_reference(holiday_path)
    artifacts = _manual_artifacts()
    events: list[str] = []
    captured: dict[str, object] = {}
    input_fingerprint = PhaseBFileFingerprint(
        filename=input_path.name,
        sha256="a" * 64,
    )
    holiday_fingerprint = PhaseBFileFingerprint(
        filename=holiday_path.name,
        sha256="b" * 64,
    )
    expected_input_fingerprint = input_fingerprint
    expected_holiday_fingerprint = holiday_fingerprint
    verified_provenance = PhaseBInputProvenance(
        input_filename=input_path.name,
        input_sha256=input_fingerprint.sha256,
        holiday_reference_filename=holiday_path.name,
        holiday_reference_sha256=holiday_fingerprint.sha256,
        holiday_feature_rows_checked=len(source),
        holiday_feature_mismatch_count=0,
    )

    def fingerprint(path: Path) -> PhaseBFileFingerprint:
        if path == input_path:
            events.append("fingerprint_input")
            return input_fingerprint
        assert path == holiday_path
        events.append("fingerprint_holiday")
        return holiday_fingerprint

    def read_input(path: Path) -> pd.DataFrame:
        events.append("read_input")
        assert path == input_path
        return source.copy()

    def load_holidays(path: Path) -> pd.DataFrame:
        events.append("read_holiday")
        assert path == holiday_path
        return holiday_source.copy()

    def validate_holidays(
        frame: pd.DataFrame,
        reference: pd.DataFrame,
    ) -> HolidayFeatureValidation:
        events.append("validate_holidays")
        pd.testing.assert_frame_equal(frame, source)
        pd.testing.assert_frame_equal(reference, holiday_source)
        return HolidayFeatureValidation(
            rows_checked=len(frame),
            mismatch_count=0,
        )

    def build_provenance(
        *,
        input_fingerprint: PhaseBFileFingerprint,
        holiday_reference_fingerprint: PhaseBFileFingerprint,
        holiday_validation: HolidayFeatureValidation,
    ) -> PhaseBInputProvenance:
        events.append("build_provenance")
        assert input_fingerprint == expected_input_fingerprint
        assert holiday_reference_fingerprint == expected_holiday_fingerprint
        assert holiday_validation == HolidayFeatureValidation(
            rows_checked=len(source),
            mismatch_count=0,
        )
        return verified_provenance

    def verify(
        path: Path,
        expected: PhaseBFileFingerprint,
    ) -> None:
        if path == input_path:
            events.append("verify_input")
            assert expected == input_fingerprint
        else:
            assert path == holiday_path
            events.append("verify_holiday")
            assert expected == holiday_fingerprint

    def evaluate(
        frame: pd.DataFrame,
        *,
        config: object,
        input_provenance: PhaseBInputProvenance,
    ) -> SimpleNamespace:
        events.append("evaluate")
        captured["frame"] = frame.copy()
        captured["config"] = config
        captured["input_provenance"] = input_provenance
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
        evaluation_date: date,
    ) -> Path:
        events.append("report")
        assert received is artifacts
        assert destination == report_path
        captured["report_metadata"] = {
            "git_commit": git_commit,
            "source_working_tree_state": source_working_tree_state,
            "evaluation_date": evaluation_date,
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("synthetic report\n", encoding="utf-8")
        return destination

    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "fingerprint_phase_b_file",
        fingerprint,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli.pd,
        "read_csv",
        read_input,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "load_public_holidays",
        load_holidays,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "validate_holiday_feature_consistency",
        validate_holidays,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "build_phase_b_input_provenance",
        build_provenance,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "verify_phase_b_file_unchanged",
        verify,
    )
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
            "--holiday-reference",
            str(holiday_path),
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

    assert events == [
        "fingerprint_input",
        "fingerprint_holiday",
        "read_input",
        "read_holiday",
        "validate_holidays",
        "build_provenance",
        "verify_input",
        "verify_holiday",
        "evaluate",
        "provenance",
        "verify_input",
        "verify_holiday",
        "csvs",
        "figures",
        "report",
    ]
    pd.testing.assert_frame_equal(captured["frame"], source)
    config = captured["config"]
    assert config.reused_audit_fraction == pytest.approx(0.25)
    assert config.seasonal_backtests == 8
    assert config.minimum_training_days == 400
    assert config.inner_validation_months == 2
    assert config.bootstrap_iterations == 50
    assert captured["input_provenance"] == verified_provenance
    assert captured["report_metadata"] == {
        "git_commit": SYNTHETIC_GIT_COMMIT,
        "source_working_tree_state": "clean",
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


def test_holiday_mismatch_stops_before_evaluator_provenance_or_any_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "inputs" / "stale_features.csv"
    holiday_path = tmp_path / "reference" / "custom_holidays.csv"
    output_dir = tmp_path / "not-created" / "outputs"
    report_path = tmp_path / "not-created" / "docs" / "report.md"
    input_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "date": ["2024-12-31"],
            "total_consumption_raw_unit": [876_543_210.125],
            "is_public_holiday": [False],
            "is_religious_holiday": [False],
            "is_day_before_public_holiday": [False],
            "is_day_after_public_holiday": [False],
        }
    ).to_csv(input_path, index=False)
    holiday_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "date": ["2025-01-01"],
            "holiday_key": ["new_year"],
            "holiday_name": ["New Year"],
            "holiday_type": ["fixed_date"],
            "source_url": ["https://example.test/new-year"],
        }
    ).to_csv(holiday_path, index=False)

    for forbidden_name in (
        "evaluate_trend_residual_boosting",
        "get_git_provenance",
        "write_trend_residual_boosting_outputs",
        "write_trend_residual_boosting_figures",
        "write_trend_residual_boosting_experiment_report",
    ):
        monkeypatch.setattr(
            trend_residual_boosting_cli,
            forbidden_name,
            lambda *args, **kwargs: pytest.fail(
                "Holiday validation must finish before evaluation or writes"
            ),
        )

    with pytest.raises(ValueError) as exc_info:
        trend_residual_boosting_cli.main(
            [
                "--input",
                str(input_path),
                "--holiday-reference",
                str(holiday_path),
                "--output-dir",
                str(output_dir),
                "--experiment-report",
                str(report_path),
            ]
        )

    message = str(exc_info.value)
    assert "Holiday feature mismatch count: 1" in message
    assert "date=2024-12-31" in message
    assert "column=is_day_before_public_holiday" in message
    assert "expected=true" in message
    assert "observed=false" in message
    assert "876543210.125" not in message
    assert str(tmp_path) not in message
    assert not output_dir.exists()
    assert not report_path.parent.exists()


def test_source_change_after_evaluation_fails_before_every_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "inputs" / "synthetic_features.csv"
    holiday_path = tmp_path / "reference" / "custom_holidays.csv"
    output_dir = tmp_path / "not-created" / "outputs"
    report_path = tmp_path / "not-created" / "docs" / "report.md"
    _write_synthetic_input(input_path)
    _write_synthetic_holiday_reference(holiday_path)
    artifacts = _manual_artifacts()

    def mutate_after_evaluation(*args: object, **kwargs: object) -> object:
        input_path.write_bytes(input_path.read_bytes() + b"\n")
        return artifacts

    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "evaluate_trend_residual_boosting",
        mutate_after_evaluation,
    )
    monkeypatch.setattr(
        trend_residual_boosting_cli,
        "get_git_provenance",
        lambda: GitProvenance(
            commit=SYNTHETIC_GIT_COMMIT,
            working_tree_state="clean",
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
                "Changed source files must prevent every output write"
            ),
        )

    with pytest.raises(RuntimeError, match="changed after preflight"):
        trend_residual_boosting_cli.main(
            [
                "--input",
                str(input_path),
                "--holiday-reference",
                str(holiday_path),
                "--output-dir",
                str(output_dir),
                "--experiment-report",
                str(report_path),
            ]
        )

    assert not output_dir.exists()
    assert not report_path.parent.exists()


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
