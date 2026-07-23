import numpy as np
import pandas as pd
import pytest

from energy_analysis.features import EDAArtifacts
from energy_analysis.holidays import build_holiday_artifacts, prepare_public_holidays


def sample_eda() -> EDAArtifacts:
    dates = pd.date_range("2024-01-01", periods=120)
    daily = pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": [100.0] * len(dates),
            "raw_reporting_consumers": [10] * len(dates),
            "pipeline_warmup_flag": [False] * len(dates),
            "low_reporting_coverage_flag": [False] * len(dates),
        }
    )
    holiday_date = pd.Timestamp("2024-03-08")
    daily.loc[daily["date"].eq(holiday_date), "total_consumption_raw_unit"] = 80.0
    daily.loc[daily["date"].eq(holiday_date), "raw_reporting_consumers"] = 2
    daily.loc[daily["date"].eq(holiday_date), "low_reporting_coverage_flag"] = True
    return EDAArtifacts(
        daily_features=daily,
        consumer_profiles=pd.DataFrame(),
        daily_by_segment=pd.DataFrame(),
        monthly_by_segment=pd.DataFrame(),
    )


def sample_holidays() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2024-03-08"],
            "holiday_key": ["international_womens_day"],
            "holiday_name": ["International Women's Day"],
            "holiday_type": ["fixed_date"],
            "source_url": ["https://example.test/holidays"],
        }
    )


def test_prepare_public_holidays_rejects_duplicate_dates() -> None:
    duplicated = pd.concat([sample_holidays(), sample_holidays()], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate dates"):
        prepare_public_holidays(duplicated)


def test_holiday_effect_uses_same_weekday_controls_and_retains_quality_flag() -> None:
    artifacts = build_holiday_artifacts(sample_eda(), sample_holidays())
    event = artifacts.holiday_event_effects.iloc[0]

    assert event["control_days"] == 8
    assert event["control_median_consumption_raw_unit"] == 100.0
    assert np.isclose(event["consumption_deviation_pct"], -20.0)
    assert np.isclose(event["reporting_consumers_deviation_pct"], -80.0)
    assert event["low_reporting_coverage_flag"]
    assert event["analysis_eligible_flag"]
    assert len(artifacts.holiday_event_window) == 7
    assert artifacts.daily_consumption_holidays["is_public_holiday"].sum() == 1


def test_warmup_holiday_is_not_analysis_eligible() -> None:
    eda = sample_eda()
    eda.daily_features.loc[
        eda.daily_features["date"].eq(pd.Timestamp("2024-03-08")),
        "pipeline_warmup_flag",
    ] = True

    event = build_holiday_artifacts(eda, sample_holidays()).holiday_event_effects.iloc[0]

    assert not event["analysis_eligible_flag"]


def test_future_reference_holidays_are_ignored_by_historical_eda() -> None:
    holidays = pd.concat(
        [
            sample_holidays(),
            pd.DataFrame(
                {
                    "date": ["2025-01-01"],
                    "holiday_key": ["new_year"],
                    "holiday_name": ["New Year"],
                    "holiday_type": ["fixed_date"],
                    "source_url": ["https://example.test/new-year"],
                }
            ),
        ],
        ignore_index=True,
    )

    artifacts = build_holiday_artifacts(sample_eda(), holidays)

    assert len(artifacts.holiday_event_effects) == 1
    assert artifacts.holiday_event_effects.loc[0, "holiday_key"] == (
        "international_womens_day"
    )
