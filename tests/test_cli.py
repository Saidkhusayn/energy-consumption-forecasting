import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_analysis.cli import main
from energy_analysis.forecasting import PAST_WEATHER_FEATURE_COLUMNS
from energy_analysis.weather import WEATHER_OUTPUT_FILENAMES


def write_synthetic_readings(raw_dir: Path) -> pd.DatetimeIndex:
    raw_dir.mkdir()
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    readings = pd.concat(
        [
            pd.DataFrame(
                {
                    "consumer_id": consumer_id,
                    "reading_date": dates,
                    "reading": np.arange(len(dates), dtype="float64")
                    * daily_rate,
                }
            )
            for consumer_id, daily_rate in enumerate(
                [1.0, 2.0, 3.0, 4.0], start=1
            )
        ],
        ignore_index=True,
    )
    readings.to_csv(raw_dir / "meter_readings_synthetic.csv", index=False)
    return dates


def run_pipeline(raw_dir: Path, output_dir: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "energy-analysis",
            "--raw-dir",
            str(raw_dir),
            "--output-dir",
            str(output_dir),
            "--holiday-file",
            str(tmp_path / "missing_holidays.csv"),
        ],
    )

    main()


def test_pipeline_writes_forecasting_table_without_weather(
    tmp_path: Path, monkeypatch
) -> None:
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    dates = write_synthetic_readings(raw_dir)

    run_pipeline(raw_dir, output_dir, tmp_path, monkeypatch)

    forecasting = pd.read_csv(
        output_dir / "daily_forecasting_features.csv", parse_dates=["date"]
    )
    assert len(forecasting) == 40
    assert forecasting["date"].min() == dates.min()
    assert forecasting["date"].max() == dates.max()
    assert forecasting[list(PAST_WEATHER_FEATURE_COLUMNS)].isna().all().all()
    weather_training = pd.read_csv(
        output_dir / "weather_augmented_training_dataset.csv"
    )
    assert weather_training.empty
    assert not (output_dir / "daily_weather.csv").exists()


def test_pipeline_augments_forecasting_table_when_weather_is_available(
    tmp_path: Path, monkeypatch
) -> None:
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    dates = write_synthetic_readings(raw_dir)
    temperature = np.resize(np.array([0.0, 10.0, 20.0, 30.0]), len(dates))
    pd.DataFrame(
        {
            "date": dates,
            "tavg": temperature,
            "tmin": temperature - 5,
            "tmax": temperature + 5,
        }
    ).to_csv(raw_dir / "weather_daily_synthetic.csv", index=False)

    run_pipeline(raw_dir, output_dir, tmp_path, monkeypatch)

    forecasting = pd.read_csv(
        output_dir / "daily_forecasting_features.csv", parse_dates=["date"]
    )
    daily_weather = pd.read_csv(output_dir / "daily_weather.csv")
    weather_training = pd.read_csv(
        output_dir / "weather_augmented_training_dataset.csv"
    )
    assert len(forecasting) == len(dates)
    assert forecasting["temperature_avg_lag_1_c"].notna().sum() == 39
    assert (
        forecasting["temperature_extreme_intensity_rolling_mean_7_c"]
        .notna()
        .sum()
        == 33
    )
    assert daily_weather["temperature_extreme_intensity_c"].tolist()[:4] == [
        18.0,
        8.0,
        0.0,
        8.0,
    ]
    assert len(weather_training) == 10
    assert len(weather_training.columns) == 42


def test_pipeline_removes_stale_weather_outputs_when_weather_is_removed(
    tmp_path: Path, monkeypatch
) -> None:
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    dates = write_synthetic_readings(raw_dir)
    weather_path = raw_dir / "weather_daily_synthetic.csv"
    pd.DataFrame(
        {
            "date": dates,
            "tavg": 20.0,
            "tmin": 15.0,
            "tmax": 25.0,
        }
    ).to_csv(weather_path, index=False)

    run_pipeline(raw_dir, output_dir, tmp_path, monkeypatch)
    assert all((output_dir / name).exists() for name in WEATHER_OUTPUT_FILENAMES)

    unrelated_output = output_dir / "weather_notes.csv"
    similarly_named_output = output_dir / "daily_weather_backup.csv"
    outside_output = tmp_path / "daily_weather.csv"
    unrelated_output.write_text("keep me\n", encoding="utf-8")
    similarly_named_output.write_text("keep me too\n", encoding="utf-8")
    outside_output.write_text("outside output directory\n", encoding="utf-8")

    weather_path.unlink()
    run_pipeline(raw_dir, output_dir, tmp_path, monkeypatch)

    assert all(not (output_dir / name).exists() for name in WEATHER_OUTPUT_FILENAMES)
    assert unrelated_output.read_text(encoding="utf-8") == "keep me\n"
    assert similarly_named_output.read_text(encoding="utf-8") == "keep me too\n"
    assert outside_output.read_text(encoding="utf-8") == "outside output directory\n"
    assert (raw_dir / "meter_readings_synthetic.csv").exists()
    forecasting = pd.read_csv(output_dir / "daily_forecasting_features.csv")
    assert forecasting[list(PAST_WEATHER_FEATURE_COLUMNS)].isna().all().all()
    assert not forecasting["has_complete_past_weather_features"].any()


def test_invalid_weather_does_not_partially_replace_existing_outputs(
    tmp_path: Path, monkeypatch
) -> None:
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    dates = write_synthetic_readings(raw_dir)
    weather_path = raw_dir / "weather_daily_synthetic.csv"
    weather = pd.DataFrame(
        {
            "date": dates,
            "tavg": 20.0,
            "tmin": 15.0,
            "tmax": 25.0,
        }
    )
    weather.to_csv(weather_path, index=False)
    run_pipeline(raw_dir, output_dir, tmp_path, monkeypatch)
    original_outputs = {
        path.name: path.read_bytes() for path in output_dir.glob("*.csv")
    }

    readings_path = raw_dir / "meter_readings_synthetic.csv"
    readings = pd.read_csv(readings_path)
    readings.loc[readings.index[-1], "reading"] += 100.0
    readings.to_csv(readings_path, index=False)
    weather.loc[0, "tavg"] = np.inf
    weather.to_csv(weather_path, index=False)

    with pytest.raises(ValueError, match="finite values"):
        run_pipeline(raw_dir, output_dir, tmp_path, monkeypatch)

    current_outputs = {
        path.name: path.read_bytes() for path in output_dir.glob("*.csv")
    }
    assert current_outputs == original_outputs
