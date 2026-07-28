"""Command-line entry point for the trend/residual boosting experiment."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Sequence

import pandas as pd

from .paths import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    TREND_RESIDUAL_BOOSTING_REPORT_DIR,
)
from .provenance import get_git_provenance
from .trend_residual_boosting import (
    TrendResidualBoostingArtifacts,
    TrendResidualBoostingConfig,
    evaluate_trend_residual_boosting,
    write_trend_residual_boosting_outputs,
)


DEFAULT_INPUT_FILE = PROCESSED_DATA_DIR / "daily_forecasting_features.csv"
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
    input_filename: str,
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
        input_filename=input_filename,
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
        help="Complete daily forecasting-feature CSV.",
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
    features = pd.read_csv(args.input)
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
        input_filename=args.input.name,
    )

    # Keep all results in memory until Git proves that the implementation is a
    # clean committed revision. No output directory or report exists before it.
    provenance = get_git_provenance()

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
        input_filename=args.input.name,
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
    "DEFAULT_INPUT_FILE",
    "DEFAULT_OUTPUT_DIR",
    "build_parser",
    "main",
    "write_trend_residual_boosting_experiment_report",
    "write_trend_residual_boosting_figures",
]


if __name__ == "__main__":
    main()
