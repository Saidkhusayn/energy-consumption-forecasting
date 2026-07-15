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

HEATING_BASE_C = 18.0
COOLING_BASE_C = 22.0
TEMPERATURE_SENSITIVITY_COLUMNS = (
    "heating_degree_c",
    "cooling_degree_c",
    "temperature_extreme_intensity_c",
)
WEATHER_OUTPUT_FILENAMES = (
    "daily_weather.csv",
    "daily_consumption_weather.csv",
    "daily_segment_weather.csv",
)


@dataclass(frozen=True)
class WeatherArtifacts:
    """Validated weather and joined consumption-weather tables."""

    daily_weather: pd.DataFrame
    daily_consumption_weather: pd.DataFrame
    daily_segment_weather: pd.DataFrame


def build_temperature_sensitivity_features(
    temperature_avg_c: pd.Series,
    *,
    heating_base_c: float = HEATING_BASE_C,
    cooling_base_c: float = COOLING_BASE_C,
) -> pd.DataFrame:
    """Calculate exploratory cold/heat intensity from average temperature."""
    temperature = pd.to_numeric(temperature_avg_c, errors="raise").astype("float64")
    non_finite = temperature.notna() & ~np.isfinite(temperature)
    if non_finite.any():
        raise ValueError(
            "Average temperature must contain only finite values or missing values"
        )
    heating_degree = (heating_base_c - temperature).clip(lower=0)
    cooling_degree = (temperature - cooling_base_c).clip(lower=0)
    return pd.DataFrame(
        {
            "heating_degree_c": heating_degree,
            "cooling_degree_c": cooling_degree,
            "temperature_extreme_intensity_c": heating_degree + cooling_degree,
        },
        index=temperature.index,
    )


def prepare_daily_weather(
    weather: pd.DataFrame,
    *,
    heating_base_c: float = HEATING_BASE_C,
    cooling_base_c: float = COOLING_BASE_C,
) -> pd.DataFrame:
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
    for column in temperature_columns:
        prepared[column] = pd.to_numeric(prepared[column], errors="raise").astype(
            "float64"
        )
        non_finite = prepared[column].notna() & ~np.isfinite(prepared[column])
        if non_finite.any():
            raise ValueError(
                f"Column '{column}' must contain only finite values or missing values"
            )
    prepared["temperature_complete_flag"] = (
        prepared[temperature_columns].notna().all(axis=1)
    )
    sensitivity = build_temperature_sensitivity_features(
        prepared["temperature_avg_c"],
        heating_base_c=heating_base_c,
        cooling_base_c=cooling_base_c,
    )
    prepared[list(TEMPERATURE_SENSITIVITY_COLUMNS)] = sensitivity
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
    heating_base_c: float = HEATING_BASE_C,
    cooling_base_c: float = COOLING_BASE_C,
) -> WeatherArtifacts:
    """Join weather to system and segment consumption using the daily date key."""
    daily_weather = prepare_daily_weather(
        weather,
        heating_base_c=heating_base_c,
        cooling_base_c=cooling_base_c,
    )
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
    outputs = dict(
        zip(
            WEATHER_OUTPUT_FILENAMES,
            (
                artifacts.daily_weather,
                artifacts.daily_consumption_weather,
                artifacts.daily_segment_weather,
            ),
            strict=True,
        )
    )
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False)


def remove_weather_artifacts(output_dir: Path) -> None:
    """Remove generated weather tables when the current run has no weather input."""
    output_dir = Path(output_dir)
    for filename in WEATHER_OUTPUT_FILENAMES:
        (output_dir / filename).unlink(missing_ok=True)
