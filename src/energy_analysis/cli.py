"""Command-line entry points for data preparation."""

import argparse
from pathlib import Path

from .consumption import build_consumption_artifacts, write_consumption_artifacts
from .features import build_eda_artifacts, write_eda_artifacts
from .forecasting import build_forecasting_features, write_forecasting_features
from .io import load_daily_weather, load_meter_readings
from .paths import PROCESSED_DATA_DIR, RAW_DATA_DIR
from .weather import build_weather_artifacts, write_weather_artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build clean consumption, EDA, and forecasting datasets."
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
    forecasting_features = build_forecasting_features(artifacts.daily)
    write_forecasting_features(forecasting_features, args.output_dir)
    eda_artifacts = build_eda_artifacts(artifacts)
    write_eda_artifacts(eda_artifacts, args.output_dir)
    weather_files = sorted(args.raw_dir.glob("weather_daily_*.csv"))
    if weather_files:
        print(f"Loading {len(weather_files)} daily weather file(s) ...")
        weather = load_daily_weather(args.raw_dir)
        weather_artifacts = build_weather_artifacts(eda_artifacts, weather)
        write_weather_artifacts(weather_artifacts, args.output_dir)
    else:
        print("No weather_daily_*.csv files found; skipping weather outputs.")
    print(f"Wrote prepared data to {args.output_dir}")
    print(artifacts.quality_summary.to_string(index=False))


if __name__ == "__main__":
    main()
