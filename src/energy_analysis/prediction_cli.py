"""Command-line entry point for one-day-ahead operational prediction."""

import argparse
from pathlib import Path

import pandas as pd

from .holidays import load_public_holidays
from .paths import (
    NEXT_DAY_PREDICTION_FILE,
    PROCESSED_DATA_DIR,
    PUBLIC_HOLIDAYS_FILE,
    SELECTED_MODEL_FILE,
)
from .prediction import load_and_predict_next_day, write_prediction


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict next-day system consumption with the selected model."
    )
    parser.add_argument(
        "--daily-input",
        type=Path,
        default=PROCESSED_DATA_DIR / "daily_system_consumption.csv",
    )
    parser.add_argument("--holiday-file", type=Path, default=PUBLIC_HOLIDAYS_FILE)
    parser.add_argument("--model-file", type=Path, default=SELECTED_MODEL_FILE)
    parser.add_argument("--output-file", type=Path, default=NEXT_DAY_PREDICTION_FILE)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.daily_input.exists():
        raise FileNotFoundError(
            f"Missing {args.daily_input}; run energy-analysis before prediction"
        )
    if not args.model_file.exists():
        raise FileNotFoundError(
            f"Missing {args.model_file}; run energy-train-stronger before prediction"
        )
    daily_history = pd.read_csv(args.daily_input)
    holidays = load_public_holidays(args.holiday_file)
    prediction = load_and_predict_next_day(
        args.model_file,
        daily_history,
        holidays,
    )
    write_prediction(prediction, args.output_file)
    print(f"Wrote next-day prediction to {args.output_file}")
    print(prediction.to_string(index=False))


if __name__ == "__main__":
    main()
