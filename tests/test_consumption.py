import pandas as pd

from energy_analysis.consumption import build_consumption_artifacts, prepare_intervals


def sample_readings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "consumer_id": [1, 1, 2, 2, 2, 3, 3],
            "reading_date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-03",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-01",
                    "2024-01-01",
                ]
            ),
            "reading": [100, 120, 200, 210, 205, 10, 12],
        }
    )


def test_prepare_intervals_excludes_duplicates_and_negative_deltas() -> None:
    valid, duplicates, negative = prepare_intervals(sample_readings())

    assert len(valid) == 2
    assert len(duplicates) == 2
    assert len(negative) == 1
    assert valid["daily_allocated_consumption"].tolist() == [10.0, 10.0]


def test_build_daily_consumption_allocates_interval_to_following_days() -> None:
    artifacts = build_consumption_artifacts(sample_readings())

    assert artifacts.daily["total_consumption_raw_unit"].tolist() == [0.0, 20.0, 10.0]
    assert artifacts.daily["intervals_contributing"].tolist() == [0, 2, 1]
    assert artifacts.daily["negative_delta_count"].tolist() == [0, 0, 1]
    assert artifacts.daily["duplicate_key_rows"].tolist() == [2, 0, 0]


def test_monthly_output_uses_mean_and_total_daily_consumption() -> None:
    monthly = build_consumption_artifacts(sample_readings()).monthly.iloc[0]

    assert monthly["total_consumption_raw_unit"] == 30.0
    assert monthly["average_daily_consumption_raw_unit"] == 10.0
