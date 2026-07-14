"""Prepare calendar, anomaly, and consumer-segment features for EDA."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .consumption import ConsumptionArtifacts, allocate_intervals_daily


SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]
SEGMENT_ORDER = ["Low use", "Medium use", "High use"]


@dataclass(frozen=True)
class EDAArtifacts:
    """Analysis-ready tables derived from clean consumption intervals."""

    daily_features: pd.DataFrame
    consumer_profiles: pd.DataFrame
    daily_by_segment: pd.DataFrame
    monthly_by_segment: pd.DataFrame


def season_from_month(month: pd.Series) -> pd.Categorical:
    """Map calendar months to meteorological seasons."""
    labels = np.select(
        [month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8])],
        ["Winter", "Spring", "Summer"],
        default="Autumn",
    )
    return pd.Categorical(labels, categories=SEASON_ORDER, ordered=True)


def add_daily_features(
    daily: pd.DataFrame,
    *,
    anomaly_window: int = 29,
    anomaly_threshold: float = 4.5,
    pipeline_warmup_days: int = 30,
) -> pd.DataFrame:
    """Add rolling trends, calendar keys, and robust spike/drop labels."""
    featured = daily.copy().sort_values("date").reset_index(drop=True)
    featured["date"] = pd.to_datetime(featured["date"])
    consumption = featured["total_consumption_raw_unit"]

    featured["rolling_7d_average"] = consumption.rolling(7, min_periods=1).mean()
    featured["rolling_30d_average"] = consumption.rolling(30, min_periods=1).mean()
    featured["year"] = featured["date"].dt.year
    featured["month"] = featured["date"].dt.month
    featured["month_name"] = featured["date"].dt.month_name().str[:3]
    featured["day_of_week"] = featured["date"].dt.dayofweek
    featured["day_name"] = featured["date"].dt.day_name()
    featured["season"] = season_from_month(featured["month"])

    min_periods = max(7, anomaly_window // 2)
    baseline = consumption.rolling(
        anomaly_window, center=True, min_periods=min_periods
    ).median()
    deviation = consumption - baseline
    rolling_mad = deviation.abs().rolling(
        anomaly_window, center=True, min_periods=min_periods
    ).median()
    robust_scale = 1.4826 * rolling_mad
    featured["anomaly_baseline"] = baseline
    featured["anomaly_score"] = np.select(
        [robust_scale.gt(0), deviation.gt(0), deviation.lt(0)],
        [deviation / robust_scale.replace(0, np.nan), np.inf, -np.inf],
        default=0.0,
    )
    featured["anomaly_type"] = np.select(
        [
            featured["anomaly_score"].ge(anomaly_threshold),
            featured["anomaly_score"].le(-anomaly_threshold),
        ],
        ["Spike", "Drop"],
        default="Normal",
    )
    featured["pipeline_warmup_flag"] = featured["date"] < (
        featured["date"].min() + pd.Timedelta(days=pipeline_warmup_days)
    )
    featured["possible_data_quality_anomaly"] = (
        featured["anomaly_type"].ne("Normal")
        & (
            featured["low_reporting_coverage_flag"].fillna(False)
            | featured["pipeline_warmup_flag"]
        )
    )
    return featured


def build_consumer_profiles(intervals: pd.DataFrame) -> pd.DataFrame:
    """Assign stable low/medium/high-use segments using full-period behavior."""
    profiles = (
        intervals.groupby("consumer_id")
        .agg(
            first_observed_date=("previous_date", "min"),
            last_observed_date=("reading_date", "max"),
            valid_intervals=("consumption_delta", "size"),
            observed_days=("days_between", "sum"),
            total_consumption_raw_unit=("consumption_delta", "sum"),
            median_daily_consumption_raw_unit=("daily_allocated_consumption", "median"),
        )
        .reset_index()
    )
    profiles["average_daily_consumption_raw_unit"] = (
        profiles["total_consumption_raw_unit"] / profiles["observed_days"]
    )

    lower, upper = profiles["average_daily_consumption_raw_unit"].quantile([0.25, 0.75])
    profiles["consumption_segment"] = pd.Categorical(
        np.select(
            [
                profiles["average_daily_consumption_raw_unit"].le(lower),
                profiles["average_daily_consumption_raw_unit"].le(upper),
            ],
            ["Low use", "Medium use"],
            default="High use",
        ),
        categories=SEGMENT_ORDER,
        ordered=True,
    )
    return profiles


def build_segment_trends(
    intervals: pd.DataFrame,
    profiles: pd.DataFrame,
    all_dates: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate daily and monthly consumption for stable consumer segments."""
    segment_lookup = profiles.set_index("consumer_id")["consumption_segment"]
    segmented = intervals.assign(
        consumption_segment=intervals["consumer_id"].map(segment_lookup)
    )

    daily_parts = []
    for segment in SEGMENT_ORDER:
        segment_intervals = segmented.loc[segmented["consumption_segment"] == segment]
        consumption, contributing, _ = allocate_intervals_daily(
            segment_intervals, all_dates
        )
        daily_parts.append(
            pd.DataFrame(
                {
                    "date": all_dates,
                    "consumption_segment": segment,
                    "total_consumption_raw_unit": consumption,
                    "contributing_consumers": contributing,
                }
            )
        )
    daily_by_segment = pd.concat(daily_parts, ignore_index=True)
    daily_by_segment["consumption_segment"] = pd.Categorical(
        daily_by_segment["consumption_segment"], categories=SEGMENT_ORDER, ordered=True
    )

    monthly_source = daily_by_segment.assign(
        month=daily_by_segment["date"].dt.to_period("M").astype(str)
    )
    monthly_by_segment = (
        monthly_source.groupby(
            ["month", "consumption_segment"], observed=True, sort=True
        )
        .agg(
            total_consumption_raw_unit=("total_consumption_raw_unit", "sum"),
            average_daily_consumption_raw_unit=("total_consumption_raw_unit", "mean"),
            average_contributing_consumers=("contributing_consumers", "mean"),
        )
        .reset_index()
    )
    month_totals = monthly_by_segment.groupby("month")[
        "total_consumption_raw_unit"
    ].transform("sum")
    monthly_by_segment["consumption_share"] = (
        monthly_by_segment["total_consumption_raw_unit"] / month_totals
    )
    return daily_by_segment, monthly_by_segment


def build_eda_artifacts(consumption: ConsumptionArtifacts) -> EDAArtifacts:
    """Build every table needed by the local-data EDA notebooks."""
    daily_features = add_daily_features(consumption.daily)
    profiles = build_consumer_profiles(consumption.intervals)
    all_dates = pd.DatetimeIndex(consumption.daily["date"])
    daily_by_segment, monthly_by_segment = build_segment_trends(
        consumption.intervals, profiles, all_dates
    )
    return EDAArtifacts(
        daily_features=daily_features,
        consumer_profiles=profiles,
        daily_by_segment=daily_by_segment,
        monthly_by_segment=monthly_by_segment,
    )


def write_eda_artifacts(artifacts: EDAArtifacts, output_dir: Path) -> None:
    """Write compact analysis tables; consumer profiles remain ignored by Git."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "daily_consumption_features.csv": artifacts.daily_features,
        "consumer_profiles.csv": artifacts.consumer_profiles,
        "daily_consumption_by_segment.csv": artifacts.daily_by_segment,
        "monthly_consumption_by_segment.csv": artifacts.monthly_by_segment,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False)
