"""Load and validate the project's source CSV files."""

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from .paths import RAW_DATA_DIR


METER_COLUMNS = ("consumer_id", "reading_date", "reading")
BALANCE_COLUMNS = ("consumer_id", "period", "balance_in", "balance_out")
PAYMENT_COLUMNS = ("consumer_id", "amount", "payment_date")
WEATHER_COLUMNS = ("date", "tavg", "tmin", "tmax")

_COLUMN_ALIASES = {
    "ploadingeriod": "period",
}


def normalize_column_name(name: object) -> str:
    """Return a stable snake-case name for a source column."""
    normalized = (
        str(name)
        .lstrip("\ufeff")
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )
    return _COLUMN_ALIASES.get(normalized, normalized)


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize headers and coalesce columns that become duplicates."""
    normalized = frame.copy()
    normalized.columns = [normalize_column_name(column) for column in normalized.columns]

    if not normalized.columns.duplicated().any():
        return normalized

    merged: dict[str, pd.Series] = {}
    for column in dict.fromkeys(normalized.columns):
        matching = normalized.loc[:, normalized.columns == column]
        merged[column] = matching.bfill(axis=1).iloc[:, 0]
    return pd.DataFrame(merged, index=normalized.index)


def _validate_columns(frame: pd.DataFrame, required: Iterable[str], path: Path) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")


def _read_csv(
    path: Path,
    *,
    required: Iterable[str],
    numeric: Iterable[str] = (),
    dates: Iterable[str] = (),
) -> pd.DataFrame:
    frame = normalize_columns(pd.read_csv(path, skipinitialspace=True))
    _validate_columns(frame, required, path)

    for column in numeric:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    for column in dates:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="raise")

    frame["source_file"] = path.name
    return frame


def _read_csv_family(
    data_dir: Path,
    pattern: str,
    *,
    required: Iterable[str],
    numeric: Iterable[str] = (),
    dates: Iterable[str] = (),
) -> pd.DataFrame:
    paths = sorted(Path(data_dir).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matched {Path(data_dir) / pattern}")

    parts = [
        _read_csv(path, required=required, numeric=numeric, dates=dates)
        for path in paths
    ]
    return pd.concat(parts, ignore_index=True)


def load_meter_readings(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load all cumulative meter-reading files with consistent types."""
    return _read_csv_family(
        data_dir,
        "meter_readings_*.csv",
        required=METER_COLUMNS,
        numeric=("consumer_id", "reading"),
        dates=("reading_date",),
    )


def load_account_balances(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load account balances, including files with the legacy period typo."""
    return _read_csv_family(
        data_dir,
        "account_balances_*.csv",
        required=BALANCE_COLUMNS,
        numeric=("consumer_id", "balance_in", "balance_out"),
        dates=("period",),
    )


def load_payments(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load confirmed consumer payments."""
    return _read_csv_family(
        data_dir,
        "confirmed_payments_*.csv",
        required=PAYMENT_COLUMNS,
        numeric=("consumer_id", "amount"),
        dates=("payment_date",),
    )


def load_daily_weather(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load the provided daily weather series."""
    return _read_csv_family(
        data_dir,
        "weather_daily_*.csv",
        required=WEATHER_COLUMNS,
        numeric=("tavg", "tmin", "tmax", "prcp", "wspd", "pres"),
        dates=("date",),
    )


def load_energy_data(data_dir: Path = RAW_DATA_DIR) -> Mapping[str, pd.DataFrame]:
    """Load all three source-data families."""
    return {
        "readings": load_meter_readings(data_dir),
        "balances": load_account_balances(data_dir),
        "payments": load_payments(data_dir),
    }
