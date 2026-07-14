"""Create standalone EDA charts from the daily system consumption output."""

import os
import tempfile
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    mpl_config_dir = Path(tempfile.gettempdir()) / "energy_consumption_forecasting_matplotlib"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "data" / "processed" / "daily_consumption_features.csv"
FIGURES_DIR = BASE_DIR / "notebooks" / "figures"
OUTPUT_FILENAMES = [
    "daily_total_consumption.png",
    "rolling_average_7_day.png",
    "rolling_average_30_day.png",
    "monthly_average_consumption.png",
    "weekday_average_consumption.png",
]


def load_daily_consumption() -> tuple[pd.DataFrame, str, str]:
    """Load the daily consumption CSV and return chart-ready data and labels."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Missing input CSV: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV, parse_dates=["date"])
    if "date" not in df.columns:
        raise ValueError("Input CSV must contain a 'date' column.")

    consumption_col = "total_consumption_raw_unit"
    if consumption_col not in df.columns:
        raise ValueError(f"Input CSV must contain '{consumption_col}'.")
    ylabel = "Consumption (raw unit)"

    df = df.sort_values("date").reset_index(drop=True)
    return df, consumption_col, ylabel


def save_line_chart(
    df: pd.DataFrame,
    value_col: str,
    ylabel: str,
    title: str,
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["date"], df[value_col], linewidth=1.2, color="#1f77b4")
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close(fig)


def save_rolling_average_chart(
    df: pd.DataFrame,
    consumption_col: str,
    ylabel: str,
    window_days: int,
    filename: str,
) -> None:
    rolling_col = f"rolling_average_{window_days}_day"
    plot_df = df[["date", consumption_col]].copy()
    plot_df[rolling_col] = plot_df[consumption_col].rolling(
        window=window_days,
        min_periods=1,
    ).mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(
        plot_df["date"],
        plot_df[consumption_col],
        linewidth=0.8,
        alpha=0.35,
        color="#8c8c8c",
        label="Daily total",
    )
    ax.plot(
        plot_df["date"],
        plot_df[rolling_col],
        linewidth=1.8,
        color="#1f77b4",
        label=f"{window_days}-day rolling average",
    )
    ax.set_title(f"{window_days}-Day Rolling Average Consumption")
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close(fig)


def save_monthly_average_chart(
    df: pd.DataFrame,
    consumption_col: str,
    ylabel: str,
) -> None:
    monthly = (
        df.set_index("date")[consumption_col]
        .resample("MS")
        .mean()
        .reset_index(name="average_consumption")
    )
    monthly["month_label"] = monthly["date"].dt.strftime("%Y-%m")

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(monthly["month_label"], monthly["average_consumption"], color="#1f77b4")
    ax.set_title("Monthly Average Daily Consumption")
    ax.set_xlabel("Month")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", labelrotation=75)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "monthly_average_consumption.png", dpi=150)
    plt.close(fig)


def save_weekday_average_chart(
    df: pd.DataFrame,
    consumption_col: str,
    ylabel: str,
) -> None:
    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    weekday = df.copy()
    weekday["weekday"] = weekday["date"].dt.day_name()
    weekday_average = (
        weekday.groupby("weekday")[consumption_col]
        .mean()
        .reindex(weekday_order)
        .reset_index(name="average_consumption")
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(
        weekday_average["weekday"],
        weekday_average["average_consumption"],
        color="#1f77b4",
    )
    ax.set_title("Weekday Average Daily Consumption")
    ax.set_xlabel("Weekday")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "weekday_average_consumption.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df, consumption_col, ylabel = load_daily_consumption()

    save_line_chart(
        df,
        consumption_col,
        ylabel,
        "Daily Total Consumption",
        "daily_total_consumption.png",
    )
    save_rolling_average_chart(
        df,
        consumption_col,
        ylabel,
        7,
        "rolling_average_7_day.png",
    )
    save_rolling_average_chart(
        df,
        consumption_col,
        ylabel,
        30,
        "rolling_average_30_day.png",
    )
    save_monthly_average_chart(df, consumption_col, ylabel)
    save_weekday_average_chart(df, consumption_col, ylabel)

    print(f"Read: {INPUT_CSV}")
    print(f"Using consumption column: {consumption_col}")
    print(f"Saved charts to: {FIGURES_DIR}")
    for filename in OUTPUT_FILENAMES:
        print(f"  {filename}")


if __name__ == "__main__":
    main()
