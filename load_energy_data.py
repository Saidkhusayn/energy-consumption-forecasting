"""
Load the project's raw energy CSV datasets.

The data folder contains three raw dataset families:
- meter_readings_*.csv: cumulative meter readings by consumer and date
- account_balances_*.csv: balance movements by consumer and monthly period
- confirmed_payments_*.csv: confirmed consumer payments
"""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def _read_csv_family(data_dir: Path, pattern: str) -> pd.DataFrame:
    parts = []
    for path in sorted(data_dir.glob(pattern)):
        df = pd.read_csv(path)
        df["source_file"] = path.name
        parts.append(df)

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_energy_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return raw meter readings, account balances, and confirmed payments."""
    data_dir = Path(data_dir)

    readings = _read_csv_family(data_dir, "meter_readings_*.csv")
    balances = _read_csv_family(data_dir, "account_balances_*.csv")
    payments = _read_csv_family(data_dir, "confirmed_payments_*.csv")

    if "pLoadingeriod" in balances.columns and "period" not in balances.columns:
        balances = balances.rename(columns={"pLoadingeriod": "period"})
    elif "pLoadingeriod" in balances.columns:
        balances["period"] = balances["period"].fillna(balances["pLoadingeriod"])
        balances = balances.drop(columns=["pLoadingeriod"])

    return readings, balances, payments


if __name__ == "__main__":
    reading_df, balance_df, payment_df = load_energy_data()

    print(f"Readings: {len(reading_df):,} rows, columns={list(reading_df.columns)}")
    print(f"Balances: {len(balance_df):,} rows, columns={list(balance_df.columns)}")
    print(f"Payments: {len(payment_df):,} rows, columns={list(payment_df.columns)}")
