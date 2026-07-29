"""Command-line entry point for the trend/residual boosting experiment."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Sequence

import pandas as pd

from .holidays import load_public_holidays
from .paths import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    PUBLIC_HOLIDAYS_FILE,
    TREND_RESIDUAL_BOOSTING_REPORT_DIR,
)
from .provenance import get_git_provenance
from .trend_residual_boosting import (
    TrendResidualBoostingArtifacts,
    TrendResidualBoostingConfig,
    build_phase_b_input_provenance,
    evaluate_trend_residual_boosting,
    fingerprint_phase_b_file,
    validate_holiday_feature_consistency,
    verify_phase_b_file_unchanged,
    write_trend_residual_boosting_outputs,
)


DEFAULT_INPUT_FILE = PROCESSED_DATA_DIR / "daily_forecasting_features.csv"
DEFAULT_HOLIDAY_REFERENCE = PUBLIC_HOLIDAYS_FILE
DEFAULT_OUTPUT_DIR = TREND_RESIDUAL_BOOSTING_REPORT_DIR
DEFAULT_EXPERIMENT_REPORT = (
    PROJECT_ROOT
    / "docs"
    / "experiments"
    / "trend-residual-boosting-evaluation.md"
)


def write_trend_residual_boosting_figures(
    artifacts: TrendResidualBoostingArtifacts,
    output_dir: Path,
) -> dict[str, Path]:
    """Load the plotting module only after provenance has succeeded."""

    from .trend_residual_boosting_reporting import (
        write_trend_residual_boosting_figures as writer,
    )

    return writer(artifacts, output_dir)


def write_trend_residual_boosting_experiment_report(
    artifacts: TrendResidualBoostingArtifacts,
    report_path: Path,
    *,
    git_commit: str,
    source_working_tree_state: str,
    evaluation_date: date | str,
) -> Path:
    """Load the report module only after provenance has succeeded."""

    from .trend_residual_boosting_reporting import (
        write_trend_residual_boosting_experiment_report as writer,
    )

    return writer(
        artifacts,
        report_path,
        git_commit=git_commit,
        source_working_tree_state=source_working_tree_state,
        evaluation_date=evaluation_date,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the intentionally narrow Phase B research CLI."""

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate local linear trends, direct gradient boosting, and "
            "trend-residual gradient boosting for the one-day system target."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help=(
            "Complete daily forecasting-feature CSV. Pair custom input with "
            "--holiday-reference."
        ),
    )
    parser.add_argument(
        "--holiday-reference",
        type=Path,
        default=DEFAULT_HOLIDAY_REFERENCE,
        help=(
            "Reviewed Uzbekistan holiday-reference CSV used to validate all "
            "four stored holiday flags."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated aggregate CSVs and figures.",
    )
    parser.add_argument(
        "--experiment-report",
        type=Path,
        default=DEFAULT_EXPERIMENT_REPORT,
        help="Tracked Markdown experiment report path.",
    )
    parser.add_argument(
        "--reused-audit-fraction",
        type=float,
        default=TrendResidualBoostingConfig.reused_audit_fraction,
        help="Ordered fraction reserved for the reused historical audit.",
    )
    parser.add_argument(
        "--seasonal-backtests",
        type=int,
        default=TrendResidualBoostingConfig.seasonal_backtests,
        help="Number of complete monthly outer development windows.",
    )
    parser.add_argument(
        "--minimum-training-days",
        type=int,
        default=TrendResidualBoostingConfig.minimum_training_days,
        help="Minimum completed daily observations for each training window.",
    )
    parser.add_argument(
        "--inner-validation-months",
        type=int,
        default=TrendResidualBoostingConfig.inner_validation_months,
        help="Complete inner months used inside each outer training partition.",
    )
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=TrendResidualBoostingConfig.bootstrap_iterations,
        help="Iterations for the fixed block-bootstrap diagnostic.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run one provenance-verified trend/residual boosting experiment."""

    args = build_parser().parse_args(argv)
    input_fingerprint = fingerprint_phase_b_file(args.input)
    holiday_reference_fingerprint = fingerprint_phase_b_file(
        args.holiday_reference
    )
    features = pd.read_csv(args.input)
    holiday_reference = load_public_holidays(args.holiday_reference)
    holiday_validation = validate_holiday_feature_consistency(
        features,
        holiday_reference,
    )
    input_provenance = build_phase_b_input_provenance(
        input_fingerprint=input_fingerprint,
        holiday_reference_fingerprint=holiday_reference_fingerprint,
        holiday_validation=holiday_validation,
    )
    verify_phase_b_file_unchanged(args.input, input_fingerprint)
    verify_phase_b_file_unchanged(
        args.holiday_reference,
        holiday_reference_fingerprint,
    )
    config = TrendResidualBoostingConfig(
        reused_audit_fraction=args.reused_audit_fraction,
        seasonal_backtests=args.seasonal_backtests,
        minimum_training_days=args.minimum_training_days,
        inner_validation_months=args.inner_validation_months,
        bootstrap_iterations=args.bootstrap_iterations,
    )
    artifacts = evaluate_trend_residual_boosting(
        features,
        config=config,
        input_provenance=input_provenance,
    )

    # Keep all results in memory until Git proves that the implementation is a
    # clean committed revision. No output directory or report exists before it.
    provenance = get_git_provenance()
    verify_phase_b_file_unchanged(args.input, input_fingerprint)
    verify_phase_b_file_unchanged(
        args.holiday_reference,
        holiday_reference_fingerprint,
    )

    csv_paths = write_trend_residual_boosting_outputs(
        artifacts,
        args.output_dir,
    )
    figure_paths = write_trend_residual_boosting_figures(
        artifacts,
        args.output_dir,
    )
    report_path = write_trend_residual_boosting_experiment_report(
        artifacts,
        args.experiment_report,
        git_commit=provenance.commit,
        source_working_tree_state=provenance.working_tree_state,
        evaluation_date=date.today(),
    )

    conclusion = artifacts.acceptance.iloc[0]["conclusion"]
    print(
        "Trend/residual boosting research evaluation complete: "
        f"{conclusion}."
    )
    print(
        "Generated CSVs: "
        + ", ".join(str(path) for path in csv_paths.values())
    )
    print(
        "Generated figures: "
        + ", ".join(str(path) for path in figure_paths.values())
    )
    print(f"Experiment report: {report_path}")


__all__ = [
    "DEFAULT_EXPERIMENT_REPORT",
    "DEFAULT_HOLIDAY_REFERENCE",
    "DEFAULT_INPUT_FILE",
    "DEFAULT_OUTPUT_DIR",
    "build_parser",
    "main",
    "write_trend_residual_boosting_experiment_report",
    "write_trend_residual_boosting_figures",
]


if __name__ == "__main__":
    main()
