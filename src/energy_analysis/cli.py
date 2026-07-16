"""Command-line entry points for data preparation."""

import argparse
from pathlib import Path

from .consumption import build_consumption_artifacts, write_consumption_artifacts
from .features import build_eda_artifacts, write_eda_artifacts
from .forecasting import (
    add_past_weather_features,
    build_forecasting_features,
    write_forecasting_features,
)
from .holidays import (
    build_holiday_artifacts,
    load_public_holidays,
    write_holiday_artifacts,
)
from .io import load_daily_weather, load_meter_readings
from .paths import PROCESSED_DATA_DIR, PUBLIC_HOLIDAYS_FILE, RAW_DATA_DIR
from .weather import (
    build_weather_artifacts,
    remove_weather_artifacts,
    write_weather_artifacts,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build clean consumption, EDA, forecasting, holiday, and optional "
            "weather datasets."
        )
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--holiday-file", type=Path, default=PUBLIC_HOLIDAYS_FILE)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(f"Loading meter readings from {args.raw_dir} ...")
    readings = load_meter_readings(args.raw_dir)
    print(f"Loaded {len(readings):,} rows. Building consumption tables ...")
    artifacts = build_consumption_artifacts(readings)
    holidays = None
    if args.holiday_file.exists():
        print(f"Loading public holidays from {args.holiday_file} ...")
        holidays = load_public_holidays(args.holiday_file)
    else:
        print(
            f"No holiday reference found at {args.holiday_file}; "
            "using false holiday flags."
        )

    forecasting_features = build_forecasting_features(
        artifacts.daily, holidays=holidays
    )
    eda_artifacts = build_eda_artifacts(artifacts)
    holiday_artifacts = (
        build_holiday_artifacts(eda_artifacts, holidays)
        if holidays is not None
        else None
    )
    weather_artifacts = None
    weather_files = sorted(args.raw_dir.glob("weather_daily_*.csv"))
    if weather_files:
        print(f"Loading {len(weather_files)} daily weather file(s) ...")
        weather = load_daily_weather(args.raw_dir)
        forecasting_features = add_past_weather_features(
            forecasting_features, weather
        )
        weather_artifacts = build_weather_artifacts(eda_artifacts, weather)
    else:
        print("No weather_daily_*.csv files found; skipping weather outputs.")

    write_consumption_artifacts(artifacts, args.output_dir)
    write_eda_artifacts(eda_artifacts, args.output_dir)
    if holiday_artifacts is not None:
        write_holiday_artifacts(holiday_artifacts, args.output_dir)
    if weather_artifacts is not None:
        write_weather_artifacts(weather_artifacts, args.output_dir)
    else:
        remove_weather_artifacts(args.output_dir)
    write_forecasting_features(forecasting_features, args.output_dir)
    print(f"Wrote prepared data to {args.output_dir}")
    print(artifacts.quality_summary.to_string(index=False))


if __name__ == "__main__":
    main()
