"""Validate weather data and join it to consumption features."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import EDAArtifacts, SEGMENT_ORDER


TEMPERATURE_BAND_ORDER = [
    "Cold (<5 C)",
    "Cool (5-15 C)",
    "Mild (15-25 C)",
    "Hot (25+ C)",
]


@dataclass(frozen=True)
class WeatherArtifacts:
    """Validated weather and joined consumption-weather tables."""

    daily_weather: pd.DataFrame
    daily_consumption_weather: pd.DataFrame
    daily_segment_weather: pd.DataFrame


def prepare_daily_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Validate dates and rename source weather fields with explicit units."""
    required = {"date", "tavg", "tmin", "tmax"}
    missing = sorted(required - set(weather.columns))
    if missing:
        raise ValueError(f"Weather data is missing columns: {', '.join(missing)}")

    prepared = weather.copy()
    prepared["date"] = pd.to_datetime(prepared["date"], errors="raise").dt.normalize()
    if prepared["date"].duplicated().any():
        duplicate_dates = prepared.loc[prepared["date"].duplicated(), "date"]
        examples = ", ".join(date.date().isoformat() for date in duplicate_dates.head(3))
        raise ValueError(f"Weather data contains duplicate dates: {examples}")

    prepared = prepared.sort_values("date").reset_index(drop=True)
    rename_columns = {
        "tavg": "temperature_avg_c",
        "tmin": "temperature_min_c",
        "tmax": "temperature_max_c",
        "prcp": "precipitation_mm",
        "wspd": "wind_speed_kmh",
        "pres": "pressure_hpa",
    }
    prepared = prepared.rename(
        columns={
            source: target
            for source, target in rename_columns.items()
            if source in prepared
        }
    )
    temperature_columns = [
        "temperature_avg_c",
        "temperature_min_c",
        "temperature_max_c",
    ]
    prepared["temperature_complete_flag"] = prepared[temperature_columns].notna().all(axis=1)
    return prepared


def _temperature_bands(temperature: pd.Series) -> pd.Categorical:
    return pd.cut(
        temperature,
        bins=[-np.inf, 5, 15, 25, np.inf],
        labels=TEMPERATURE_BAND_ORDER,
        right=False,
        ordered=True,
    )


def build_weather_artifacts(
    eda: EDAArtifacts,
    weather: pd.DataFrame,
    *,
    heating_base_c: float = 18.0,
    cooling_base_c: float = 22.0,
) -> WeatherArtifacts:
    """Join weather to system and segment consumption using the daily date key."""
    daily_weather = prepare_daily_weather(weather)
    daily = eda.daily_features.merge(
        daily_weather, on="date", how="left", validate="one_to_one"
    )
    daily["weather_available_flag"] = daily["temperature_avg_c"].notna()
    daily["temperature_30d_average_c"] = daily["temperature_avg_c"].rolling(
        30, min_periods=15
    ).mean()
    daily["temperature_deviation_from_30d_c"] = (
        daily["temperature_avg_c"] - daily["temperature_30d_average_c"]
    )
    daily["consumption_deviation_from_30d_pct"] = np.where(
        daily["rolling_30d_average"].gt(0),
        (daily["total_consumption_raw_unit"] / daily["rolling_30d_average"] - 1) * 100,
        np.nan,
    )
    daily["heating_degree_c"] = (heating_base_c - daily["temperature_avg_c"]).clip(lower=0)
    daily["cooling_degree_c"] = (daily["temperature_avg_c"] - cooling_base_c).clip(lower=0)
    daily["temperature_band"] = _temperature_bands(daily["temperature_avg_c"])

    segment_weather = eda.daily_by_segment.merge(
        daily_weather[["date", "temperature_avg_c"]],
        on="date",
        how="left",
        validate="many_to_one",
    )
    segment_weather["temperature_band"] = _temperature_bands(
        segment_weather["temperature_avg_c"]
    )
    segment_weather["consumption_per_contributing_consumer"] = np.where(
        segment_weather["contributing_consumers"].gt(0),
        segment_weather["total_consumption_raw_unit"]
        / segment_weather["contributing_consumers"],
        np.nan,
    )
    segment_weather["consumption_segment"] = pd.Categorical(
        segment_weather["consumption_segment"], categories=SEGMENT_ORDER, ordered=True
    )

    return WeatherArtifacts(
        daily_weather=daily_weather,
        daily_consumption_weather=daily,
        daily_segment_weather=segment_weather,
    )


def write_weather_artifacts(artifacts: WeatherArtifacts, output_dir: Path) -> None:
    """Write weather and joined analysis tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "daily_weather.csv": artifacts.daily_weather,
        "daily_consumption_weather.csv": artifacts.daily_consumption_weather,
        "daily_segment_weather.csv": artifacts.daily_segment_weather,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False)
