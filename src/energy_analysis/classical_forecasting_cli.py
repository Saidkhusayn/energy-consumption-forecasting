"""Command-line entry point for fixed classical multi-horizon evaluation."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Sequence

import pandas as pd

from .classical_forecasting import (
    DEFAULT_DEVELOPMENT_ORIGIN_COUNT,
    DEFAULT_MINIMUM_TRAINING_DAYS,
    DEFAULT_REUSED_AUDIT_FRACTION,
    ClassicalForecastingConfig,
    evaluate_classical_forecasts,
    write_classical_forecasting_outputs,
)
from .classical_forecasting_reporting import (
    write_classical_experiment_report,
    write_classical_forecasting_figures,
)
from .paths import (
    CLASSICAL_MULTI_HORIZON_REPORT_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
)
from .provenance import get_git_provenance


DEFAULT_INPUT_FILE = PROCESSED_DATA_DIR / "daily_system_consumption.csv"
DEFAULT_OUTPUT_DIR = CLASSICAL_MULTI_HORIZON_REPORT_DIR
DEFAULT_EXPERIMENT_REPORT = (
    PROJECT_ROOT
    / "docs"
    / "experiments"
    / "classical-multi-horizon-evaluation.md"
)
CSV_OUTPUT_KEYS = (
    "origins",
    "predictions",
    "origin_metrics",
    "horizon_metrics",
    "representative_paths",
    "fit_diagnostics",
    "run_manifest",
)


def build_parser() -> argparse.ArgumentParser:
    """Build the intentionally narrow classical-evaluation CLI."""

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate fixed persistence, ARIMA, and weekly SARIMA forecasts "
            "at seven direct daily horizons."
        )
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="Complete daily system-consumption CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated classical CSVs and figures.",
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
        default=DEFAULT_REUSED_AUDIT_FRACTION,
        help="Ordered fraction reserved for the reused historical audit.",
    )
    parser.add_argument(
        "--development-origin-count",
        type=int,
        default=DEFAULT_DEVELOPMENT_ORIGIN_COUNT,
        help="Number of final qualifying development month-end origins.",
    )
    parser.add_argument(
        "--minimum-training-days",
        type=int,
        default=DEFAULT_MINIMUM_TRAINING_DAYS,
        help="Minimum completed daily observations through each origin.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run one provenance-verified classical evaluation."""

    args = build_parser().parse_args(argv)
    daily_series = pd.read_csv(args.input_file)
    config = ClassicalForecastingConfig(
        reused_audit_fraction=args.reused_audit_fraction,
        development_origin_count=args.development_origin_count,
        minimum_training_days=args.minimum_training_days,
    )
    artifacts = evaluate_classical_forecasts(daily_series, config=config)

    # Evaluation stays in memory until Git proves that the source is a clean,
    # committed revision. No output directory or report is created before this.
    provenance = get_git_provenance()

    csv_paths = write_classical_forecasting_outputs(
        artifacts,
        args.output_dir,
    )
    figure_paths = write_classical_forecasting_figures(
        artifacts,
        args.output_dir,
    )
    report_path = write_classical_experiment_report(
        artifacts,
        args.experiment_report,
        git_commit=provenance.commit,
        source_working_tree_state=provenance.working_tree_state,
        input_filename=args.input_file.name,
        evaluation_date=date.today(),
    )

    print(
        "Classical multi-horizon evaluation complete: "
        f"{len(artifacts.origins)} chronological forecast origins."
    )
    print(
        "Generated CSVs: "
        + ", ".join(str(csv_paths[key]) for key in CSV_OUTPUT_KEYS)
    )
    print(
        "Generated figures: "
        + ", ".join(str(path) for path in figure_paths.values())
    )
    print(f"Experiment report: {report_path}")


__all__ = [
    "CSV_OUTPUT_KEYS",
    "DEFAULT_EXPERIMENT_REPORT",
    "DEFAULT_INPUT_FILE",
    "DEFAULT_OUTPUT_DIR",
    "build_parser",
    "main",
]


if __name__ == "__main__":
    main()
