"""Command-line entry point for retrospective fixed-segment forecasting."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Sequence

import pandas as pd

from .group_forecasting import (
    GROUP_OUTPUT_FILENAMES,
    GroupForecastingConfig,
    evaluate_group_forecasts,
    write_group_forecasting_outputs,
)
from .group_forecasting_reporting import (
    write_group_forecasting_experiment_report,
    write_group_forecasting_figures,
)
from .paths import (
    GROUP_FORECASTING_REPORT_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
)
from .provenance import get_git_provenance


DEFAULT_SYSTEM_INPUT_FILE = (
    PROCESSED_DATA_DIR / "daily_system_consumption.csv"
)
DEFAULT_SEGMENT_INPUT_FILE = (
    PROCESSED_DATA_DIR / "daily_consumption_by_segment.csv"
)
DEFAULT_OUTPUT_DIR = GROUP_FORECASTING_REPORT_DIR
DEFAULT_EXPERIMENT_REPORT = (
    PROJECT_ROOT
    / "docs"
    / "experiments"
    / "group-forecasting-evaluation.md"
)


def build_parser() -> argparse.ArgumentParser:
    """Build the intentionally narrow fixed-segment evaluation CLI."""

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one-day forecasts for the whole system and fixed "
            "retrospective Low-, Medium-, and High-use segments."
        )
    )
    parser.add_argument(
        "--system-input",
        type=Path,
        default=DEFAULT_SYSTEM_INPUT_FILE,
        help="Complete daily system-consumption CSV.",
    )
    parser.add_argument(
        "--segment-input",
        type=Path,
        default=DEFAULT_SEGMENT_INPUT_FILE,
        help="Daily fixed-segment consumption CSV.",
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
        default=GroupForecastingConfig.reused_audit_fraction,
        help="Ordered fraction reserved for the reused historical audit.",
    )
    parser.add_argument(
        "--seasonal-backtests",
        type=int,
        default=GroupForecastingConfig.seasonal_backtests,
        help="Number of complete monthly development windows.",
    )
    parser.add_argument(
        "--minimum-training-days",
        type=int,
        default=GroupForecastingConfig.minimum_training_days,
        help="Minimum completed daily training observations.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run one provenance-verified fixed-segment evaluation."""

    args = build_parser().parse_args(argv)
    system_daily = pd.read_csv(args.system_input)
    segment_daily = pd.read_csv(args.segment_input)
    config = GroupForecastingConfig(
        reused_audit_fraction=args.reused_audit_fraction,
        seasonal_backtests=args.seasonal_backtests,
        minimum_training_days=args.minimum_training_days,
    )
    artifacts = evaluate_group_forecasts(
        system_daily,
        segment_daily,
        config=config,
        system_input_filename=args.system_input.name,
        segment_input_filename=args.segment_input.name,
    )

    # Keep every result in memory until Git proves that the implementation is
    # committed and clean. No output directory or report exists before this.
    provenance = get_git_provenance()

    csv_paths = write_group_forecasting_outputs(artifacts, args.output_dir)
    figure_paths = write_group_forecasting_figures(
        artifacts,
        args.output_dir,
    )
    report_path = write_group_forecasting_experiment_report(
        artifacts,
        args.experiment_report,
        git_commit=provenance.commit,
        source_working_tree_state=provenance.working_tree_state,
        system_input_filename=args.system_input.name,
        segment_input_filename=args.segment_input.name,
        evaluation_date=date.today(),
    )

    print(
        "Retrospective fixed-segment forecasting evaluation complete: "
        f"{len(artifacts.modeling_table)} series-date rows."
    )
    print(
        "Generated CSVs: "
        + ", ".join(
            str(csv_paths[filename])
            for filename in GROUP_OUTPUT_FILENAMES
        )
    )
    print(
        "Generated figures: "
        + ", ".join(str(path) for path in figure_paths.values())
    )
    print(f"Experiment report: {report_path}")


__all__ = [
    "DEFAULT_EXPERIMENT_REPORT",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_SEGMENT_INPUT_FILE",
    "DEFAULT_SYSTEM_INPUT_FILE",
    "build_parser",
    "main",
]


if __name__ == "__main__":
    main()
