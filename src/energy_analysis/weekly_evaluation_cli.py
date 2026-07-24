"""Command-line entry point for weekly fixed-baseline evaluation."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Sequence

import pandas as pd

from .paths import PROCESSED_DATA_DIR, PROJECT_ROOT
from .provenance import get_git_provenance
from .weekly_evaluation import (
    DEFAULT_HORIZON_DAYS,
    DEFAULT_MINIMUM_TRAINING_ORIGINS,
    DEFAULT_REUSED_AUDIT_FRACTION,
    DEFAULT_SEASONAL_BACKTESTS,
    WeeklyEvaluationConfig,
    evaluate_weekly_baselines,
    write_weekly_evaluation_outputs,
    write_weekly_experiment_report,
)
from .weekly_forecasting import build_weekly_forecasting_dataset


DEFAULT_INPUT_FILE = PROCESSED_DATA_DIR / "daily_forecasting_features.csv"
DEFAULT_OUTPUT_DIR = PROCESSED_DATA_DIR
DEFAULT_EXPERIMENT_REPORT = (
    PROJECT_ROOT / "docs" / "experiments" / "weekly-baseline-evaluation.md"
)
OUTPUT_KEYS = (
    "weekly_dataset",
    "evaluation_windows",
    "predictions",
    "fold_metrics",
    "summary_metrics",
    "run_manifest",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate fixed next-seven-day total consumption baselines."
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="Complete daily forecasting-features CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the six generated weekly evaluation CSVs.",
    )
    parser.add_argument(
        "--experiment-report",
        type=Path,
        default=DEFAULT_EXPERIMENT_REPORT,
        help="Tracked Markdown weekly experiment report path.",
    )
    parser.add_argument(
        "--reused-audit-fraction",
        type=float,
        default=DEFAULT_REUSED_AUDIT_FRACTION,
        help="Ordered fraction reserved for the reused historical audit.",
    )
    parser.add_argument(
        "--seasonal-backtests",
        type=int,
        default=DEFAULT_SEASONAL_BACKTESTS,
        help="Number of complete development months to evaluate.",
    )
    parser.add_argument(
        "--minimum-training-origins",
        type=int,
        default=DEFAULT_MINIMUM_TRAINING_ORIGINS,
        help="Minimum origins required after each horizon embargo.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    daily_data = pd.read_csv(args.input_file)
    weekly_dataset = build_weekly_forecasting_dataset(daily_data)
    config = WeeklyEvaluationConfig(
        reused_audit_fraction=args.reused_audit_fraction,
        seasonal_backtests=args.seasonal_backtests,
        minimum_training_origins=args.minimum_training_origins,
        horizon_days=DEFAULT_HORIZON_DAYS,
    )
    artifacts = evaluate_weekly_baselines(weekly_dataset, config=config)
    provenance = get_git_provenance()

    output_paths = write_weekly_evaluation_outputs(artifacts, args.output_dir)
    report_path = write_weekly_experiment_report(
        artifacts,
        args.experiment_report,
        git_commit=provenance.commit,
        source_working_tree_state=provenance.working_tree_state,
        input_filename=args.input_file,
        evaluation_date=date.today(),
    )

    print(
        "Weekly baseline evaluation complete: "
        f"{len(artifacts.weekly_dataset)} eligible forecast origins."
    )
    print(
        "Generated CSVs: "
        + ", ".join(str(output_paths[key]) for key in OUTPUT_KEYS)
    )
    print(f"Experiment report: {report_path}")


__all__ = [
    "DEFAULT_EXPERIMENT_REPORT",
    "DEFAULT_INPUT_FILE",
    "DEFAULT_OUTPUT_DIR",
    "OUTPUT_KEYS",
    "build_parser",
    "main",
]


if __name__ == "__main__":
    main()
