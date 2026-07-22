"""Command-line entry point for nested stronger-model evaluation."""

import argparse
from pathlib import Path

import pandas as pd

from .paths import (
    PROCESSED_DATA_DIR,
    STRONGER_MODEL_ARTIFACTS_DIR,
    STRONGER_MODEL_REPORT_DIR,
)
from .stronger_modeling import (
    evaluate_stronger_model,
    write_stronger_model_artifacts,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tune the locked gradient-boosting challenger on nested development "
            "months, compare it with baselines, and preserve the safe fallback."
        )
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=PROCESSED_DATA_DIR / "baseline_training_dataset.csv",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=STRONGER_MODEL_ARTIFACTS_DIR,
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=STRONGER_MODEL_REPORT_DIR,
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.input_file.exists():
        raise FileNotFoundError(
            f"Missing {args.input_file}; run energy-analysis before stronger modeling"
        )
    artifacts = evaluate_stronger_model(pd.read_csv(args.input_file))
    write_stronger_model_artifacts(artifacts, args.artifact_dir)

    from .stronger_model_reporting import write_stronger_model_report

    write_stronger_model_report(artifacts, args.report_dir)
    manifest = artifacts.run_manifest.iloc[0]
    print(f"Locked challenger configuration: {manifest['locked_config_id']}")
    print(
        "Selected operational model: "
        f"{manifest['selected_operational_model']}"
    )
    print(f"Wrote stronger-model artifacts to {args.artifact_dir}")
    print(f"Wrote stronger-model report to {args.report_dir}")


if __name__ == "__main__":
    main()
