"""Command-line entry points for data preparation."""

import argparse
from pathlib import Path

from .consumption import build_consumption_artifacts, write_consumption_artifacts
from .features import build_eda_artifacts, write_eda_artifacts
from .io import load_meter_readings
from .paths import PROCESSED_DATA_DIR, RAW_DATA_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build clean consumption and EDA-ready datasets."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(f"Loading meter readings from {args.raw_dir} ...")
    readings = load_meter_readings(args.raw_dir)
    print(f"Loaded {len(readings):,} rows. Building consumption tables ...")
    artifacts = build_consumption_artifacts(readings)
    write_consumption_artifacts(artifacts, args.output_dir)
    eda_artifacts = build_eda_artifacts(artifacts)
    write_eda_artifacts(eda_artifacts, args.output_dir)
    print(f"Wrote prepared data to {args.output_dir}")
    print(artifacts.quality_summary.to_string(index=False))


if __name__ == "__main__":
    main()
