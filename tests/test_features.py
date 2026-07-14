import numpy as np
import pandas as pd

from energy_analysis.features import (
    add_daily_features,
    build_consumer_profiles,
    build_segment_trends,
)


def test_daily_features_add_calendar_rollups_and_anomaly_labels() -> None:
    dates = pd.date_range("2024-01-01", periods=40)
    daily = pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": [10.0] * 20 + [1000.0] + [10.0] * 19,
            "low_reporting_coverage_flag": [False] * 40,
        }
    )

    result = add_daily_features(daily)

    assert result.loc[0, "season"] == "Winter"
    assert result.loc[0, "day_name"] == "Monday"
    assert result.loc[0, "pipeline_warmup_flag"]
    assert result.loc[6, "rolling_7d_average"] == 10.0
    assert result.loc[20, "anomaly_type"] == "Spike"


def sample_intervals() -> pd.DataFrame:
    rows = []
    for consumer_id, daily_rate in enumerate([1.0, 2.0, 10.0, 20.0], start=1):
        rows.append(
            {
                "consumer_id": consumer_id,
                "previous_date": pd.Timestamp("2024-01-01"),
                "reading_date": pd.Timestamp("2024-01-03"),
                "days_between": 2,
                "consumption_delta": daily_rate * 2,
                "daily_allocated_consumption": daily_rate,
            }
        )
    return pd.DataFrame(rows)


def test_consumer_profiles_create_stable_quartile_segments() -> None:
    profiles = build_consumer_profiles(sample_intervals())

    assert profiles["consumption_segment"].astype(str).tolist() == [
        "Low use",
        "Medium use",
        "Medium use",
        "High use",
    ]


def test_segment_trends_sum_to_original_interval_consumption() -> None:
    intervals = sample_intervals()
    profiles = build_consumer_profiles(intervals)
    dates = pd.date_range("2024-01-01", "2024-01-03")

    daily, monthly = build_segment_trends(intervals, profiles, dates)

    assert np.isclose(daily["total_consumption_raw_unit"].sum(), 66.0)
    assert np.isclose(monthly["consumption_share"].sum(), 1.0)
