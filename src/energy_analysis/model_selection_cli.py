"""Command-line entry point for controlled model selection and final fitting."""

import argparse
from pathlib import Path

import pandas as pd

from .model_selection import evaluate_and_select_model, write_model_selection_artifacts
from .paths import (
    MODEL_SELECTION_ARTIFACTS_DIR,
    MODEL_SELECTION_REPORT_DIR,
    PROCESSED_DATA_DIR,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare fixed daily candidates on development windows, audit the "
            "selected model on holdout, and fit the final operational model."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=MODEL_SELECTION_ARTIFACTS_DIR,
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=MODEL_SELECTION_REPORT_DIR,
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    baseline_path = args.input_dir / "baseline_training_dataset.csv"
    weather_path = args.input_dir / "weather_augmented_training_dataset.csv"
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Missing {baseline_path}; run energy-analysis before model selection"
        )
    baseline = pd.read_csv(baseline_path)
    weather = pd.read_csv(weather_path) if weather_path.exists() else None
    artifacts = evaluate_and_select_model(baseline, weather)
    write_model_selection_artifacts(artifacts, args.artifact_dir)

    # Imported here so model evaluation remains usable without plotting side effects.
    from .model_selection_reporting import write_model_selection_report

    write_model_selection_report(artifacts, args.report_dir)
    selected = artifacts.selection_table.loc[
        artifacts.selection_table["selected_for_holdout"]
    ].iloc[0]
    print(f"Selected {selected['model']} using development MAE only")
    print(f"Wrote model-selection artifacts to {args.artifact_dir}")
    print(f"Wrote model-selection report to {args.report_dir}")


if __name__ == "__main__":
    main()
