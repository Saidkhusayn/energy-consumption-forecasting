from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_analysis.features import EDAArtifacts
from energy_analysis.weather import (
    build_temperature_sensitivity_features,
    build_weather_artifacts,
    prepare_daily_weather,
    write_weather_artifacts,
)


def sample_eda() -> EDAArtifacts:
    dates = pd.date_range("2024-01-01", periods=4)
    daily = pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": [100.0, 120.0, 80.0, 150.0],
            "rolling_30d_average": [100.0, 110.0, 100.0, 112.5],
        }
    )
    segments = pd.DataFrame(
        {
            "date": dates,
            "consumption_segment": ["Low use"] * 4,
            "total_consumption_raw_unit": [20.0, 24.0, 16.0, 30.0],
            "contributing_consumers": [10, 10, 8, 10],
        }
    )
    return EDAArtifacts(
        daily_features=daily,
        consumer_profiles=pd.DataFrame(),
        daily_by_segment=segments,
        monthly_by_segment=pd.DataFrame(),
    )


def sample_weather() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4),
            "tavg": [0.0, 10.0, 20.0, 30.0],
            "tmin": [-5.0, 5.0, 15.0, 25.0],
            "tmax": [5.0, 15.0, 25.0, 35.0],
            "source_file": ["weather.csv"] * 4,
        }
    )


def test_prepare_weather_rejects_duplicate_dates() -> None:
    duplicated = pd.concat([sample_weather(), sample_weather().iloc[[0]]])

    with pytest.raises(ValueError, match="duplicate dates"):
        prepare_daily_weather(duplicated)


def test_temperature_sensitivity_uses_exploratory_heating_and_cooling_bases() -> None:
    temperature = pd.Series([-5.0, 18.0, 20.0, 22.0, 35.0, np.nan])

    sensitivity = build_temperature_sensitivity_features(temperature)

    assert sensitivity["heating_degree_c"].tolist()[:5] == [23.0, 0.0, 0.0, 0.0, 0.0]
    assert sensitivity["cooling_degree_c"].tolist()[:5] == [0.0, 0.0, 0.0, 0.0, 13.0]
    assert sensitivity["temperature_extreme_intensity_c"].tolist()[:5] == [
        23.0,
        0.0,
        0.0,
        0.0,
        13.0,
    ]
    assert sensitivity.iloc[-1].isna().all()


@pytest.mark.parametrize("non_finite", [np.inf, -np.inf])
def test_temperature_sensitivity_rejects_non_finite_values(
    non_finite: float,
) -> None:
    with pytest.raises(ValueError, match="finite values or missing values"):
        build_temperature_sensitivity_features(pd.Series([20.0, non_finite]))


def test_weather_preparation_rejects_non_finite_temperature_fields() -> None:
    weather = sample_weather()
    weather.loc[1, "tmin"] = np.inf

    with pytest.raises(ValueError, match="temperature_min_c.*finite values"):
        prepare_daily_weather(weather)


def test_weather_features_join_dates_and_calculate_degree_values() -> None:
    artifacts = build_weather_artifacts(sample_eda(), sample_weather())
    daily = artifacts.daily_consumption_weather

    assert daily["temperature_avg_c"].tolist() == [0.0, 10.0, 20.0, 30.0]
    assert daily["heating_degree_c"].tolist() == [18.0, 8.0, 0.0, 0.0]
    assert daily["cooling_degree_c"].tolist() == [0.0, 0.0, 0.0, 8.0]
    assert daily["temperature_extreme_intensity_c"].tolist() == [18.0, 8.0, 0.0, 8.0]
    assert daily["temperature_band"].astype(str).tolist() == [
        "Cold (<5 C)",
        "Cool (5-15 C)",
        "Mild (15-25 C)",
        "Hot (25+ C)",
    ]
    assert np.isclose(
        artifacts.daily_segment_weather.loc[0, "consumption_per_contributing_consumer"],
        2.0,
    )


def test_weather_writer_preserves_temperature_sensitivity_features(
    tmp_path: Path,
) -> None:
    artifacts = build_weather_artifacts(sample_eda(), sample_weather())

    write_weather_artifacts(artifacts, tmp_path)

    expected_files = {
        "daily_weather.csv",
        "daily_consumption_weather.csv",
        "daily_segment_weather.csv",
    }
    assert {path.name for path in tmp_path.glob("*.csv")} == expected_files
    saved_weather = pd.read_csv(tmp_path / "daily_weather.csv")
    saved_consumption_weather = pd.read_csv(
        tmp_path / "daily_consumption_weather.csv"
    )
    assert saved_weather["temperature_extreme_intensity_c"].tolist() == [
        18.0,
        8.0,
        0.0,
        8.0,
    ]
    assert saved_consumption_weather["temperature_extreme_intensity_c"].tolist() == [
        18.0,
        8.0,
        0.0,
        8.0,
    ]
