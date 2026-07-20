"""Command-line entry point for leakage-safe baseline model evaluation."""

import argparse
from pathlib import Path

import pandas as pd

from .modeling import ModelingConfig, evaluate_baseline_models, write_modeling_artifacts
from .model_reporting import write_modeling_report
from .paths import MODELING_ARTIFACTS_DIR, MODELING_REPORT_DIR, PROCESSED_DATA_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate daily persistence, linear, and ridge baselines."
    )
    parser.add_argument("--input-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=MODELING_ARTIFACTS_DIR)
    parser.add_argument("--report-dir", type=Path, default=MODELING_REPORT_DIR)
    parser.add_argument("--final-holdout-fraction", type=float, default=0.20)
    parser.add_argument("--seasonal-backtests", type=int, default=12)
    parser.add_argument("--minimum-training-days", type=int, default=365)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    baseline_path = args.input_dir / "baseline_training_dataset.csv"
    weather_path = args.input_dir / "weather_augmented_training_dataset.csv"
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Missing {baseline_path}; run energy-analysis before model training"
        )

    baseline = pd.read_csv(baseline_path)
    weather_augmented = pd.read_csv(weather_path) if weather_path.exists() else None
    config = ModelingConfig(
        final_holdout_fraction=args.final_holdout_fraction,
        seasonal_backtests=args.seasonal_backtests,
        minimum_training_days=args.minimum_training_days,
        ridge_alpha=args.ridge_alpha,
    )
    artifacts = evaluate_baseline_models(baseline, weather_augmented, config)
    write_modeling_artifacts(artifacts, args.output_dir)
    write_modeling_report(artifacts, args.report_dir)
    print(f"Wrote baseline model evaluation to {args.output_dir}")
    print(f"Wrote presentation report to {args.report_dir}")
    print(artifacts.summary_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
