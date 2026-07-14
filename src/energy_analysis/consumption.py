"""Transform cumulative meter readings into reproducible consumption tables."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ConsumptionArtifacts:
    """Tables produced by the meter-reading preparation pipeline."""

    daily: pd.DataFrame
    monthly: pd.DataFrame
    intervals: pd.DataFrame
    duplicate_rows: pd.DataFrame
    negative_intervals: pd.DataFrame
    quality_summary: pd.DataFrame


def prepare_intervals(
    readings: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create valid consumption intervals and isolate invalid source records."""
    required = {"consumer_id", "reading_date", "reading"}
    missing = sorted(required - set(readings.columns))
    if missing:
        raise ValueError(f"Meter readings are missing columns: {', '.join(missing)}")

    ordered = readings.sort_values(
        ["consumer_id", "reading_date"], kind="mergesort"
    ).copy()

    # TODO: Confirm the duplicate-record policy with the utility domain owner.
    duplicate_mask = ordered.duplicated(["consumer_id", "reading_date"], keep=False)
    duplicate_rows = ordered.loc[duplicate_mask].copy()

    clean = ordered.loc[
        ~duplicate_mask, ["consumer_id", "reading_date", "reading"]
    ].copy()
    clean["previous_date"] = clean.groupby("consumer_id")["reading_date"].shift()
    clean["previous_reading"] = clean.groupby("consumer_id")["reading"].shift()

    intervals = clean.dropna(subset=["previous_date"]).copy()
    intervals["days_between"] = (
        intervals["reading_date"] - intervals["previous_date"]
    ).dt.days.astype("int32")
    intervals["consumption_delta"] = (
        intervals["reading"] - intervals["previous_reading"]
    )

    negative_intervals = intervals.loc[intervals["consumption_delta"] < 0].copy()
    valid_intervals = intervals.loc[
        (intervals["days_between"] > 0) & (intervals["consumption_delta"] >= 0)
    ].copy()
    valid_intervals["daily_allocated_consumption"] = (
        valid_intervals["consumption_delta"] / valid_intervals["days_between"]
    )
    return valid_intervals, duplicate_rows, negative_intervals


def allocate_intervals_daily(
    intervals: pd.DataFrame,
    all_dates: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocate interval totals across days without expanding to daily rows."""
    size = len(all_dates)
    consumption_diff = np.zeros(size + 1, dtype="float64")
    interval_diff = np.zeros(size + 1, dtype="int64")
    zero_diff = np.zeros(size + 1, dtype="int64")
    if intervals.empty:
        return consumption_diff[:-1], interval_diff[:-1], zero_diff[:-1]

    date_to_index = pd.Series(np.arange(size, dtype=np.int32), index=all_dates)
    starts = intervals["previous_date"] + pd.Timedelta(days=1)
    ends = intervals["reading_date"]
    start_index = date_to_index.loc[starts].to_numpy()
    end_index = date_to_index.loc[ends].to_numpy()

    rates = intervals["daily_allocated_consumption"].to_numpy(dtype="float64")
    np.add.at(consumption_diff, start_index, rates)
    np.add.at(consumption_diff, end_index + 1, -rates)

    np.add.at(interval_diff, start_index, 1)
    np.add.at(interval_diff, end_index + 1, -1)

    zero_mask = intervals["consumption_delta"].to_numpy() == 0
    np.add.at(zero_diff, start_index[zero_mask], 1)
    np.add.at(zero_diff, end_index[zero_mask] + 1, -1)

    return (
        np.cumsum(consumption_diff[:-1]),
        np.cumsum(interval_diff[:-1]),
        np.cumsum(zero_diff[:-1]),
    )


def _counts_by_date(
    frame: pd.DataFrame, date_column: str, output_column: str
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["date", output_column])
    return (
        frame.groupby(date_column)
        .size()
        .rename(output_column)
        .rename_axis("date")
        .reset_index()
    )


def build_consumption_artifacts(readings: pd.DataFrame) -> ConsumptionArtifacts:
    """Build system-level daily/monthly consumption and quality outputs."""
    if readings.empty:
        raise ValueError("Cannot build consumption outputs from an empty dataset")

    valid, duplicate_rows, negative_intervals = prepare_intervals(readings)
    start_date = readings["reading_date"].min()
    end_date = readings["reading_date"].max()
    all_dates = pd.date_range(start_date, end_date, freq="D")

    consumption, contributing, zero_contributing = allocate_intervals_daily(
        valid, all_dates
    )
    daily = pd.DataFrame(
        {
            "date": all_dates,
            "total_consumption_raw_unit": consumption,
            "intervals_contributing": contributing,
            "zero_delta_intervals_contributing": zero_contributing,
        }
    )

    raw_reporting = (
        readings.groupby("reading_date")
        .agg(
            raw_reading_rows=("consumer_id", "size"),
            raw_reporting_consumers=("consumer_id", "nunique"),
        )
        .rename_axis("date")
        .reset_index()
    )
    long_gaps = valid.loc[valid["days_between"] > 7]
    daily_counts = (
        raw_reporting,
        _counts_by_date(negative_intervals, "reading_date", "negative_delta_count"),
        _counts_by_date(duplicate_rows, "reading_date", "duplicate_key_rows"),
        _counts_by_date(long_gaps, "reading_date", "long_gap_gt_7_count"),
    )
    for counts in daily_counts:
        daily = daily.merge(counts, on="date", how="left")

    count_columns = [
        "raw_reading_rows",
        "raw_reporting_consumers",
        "negative_delta_count",
        "duplicate_key_rows",
        "long_gap_gt_7_count",
    ]
    daily[count_columns] = daily[count_columns].fillna(0).astype("int64")
    median_reporting = daily["raw_reporting_consumers"].median()
    daily["low_reporting_coverage_flag"] = daily["raw_reporting_consumers"] < (
        0.8 * median_reporting
    )

    monthly_source = daily.assign(month=daily["date"].dt.to_period("M").astype(str))
    monthly = (
        monthly_source.groupby("month", sort=True)
        .agg(
            total_consumption_raw_unit=("total_consumption_raw_unit", "sum"),
            average_daily_consumption_raw_unit=("total_consumption_raw_unit", "mean"),
            average_reporting_consumers=("raw_reporting_consumers", "mean"),
            low_reporting_days=("low_reporting_coverage_flag", "sum"),
            negative_delta_count=("negative_delta_count", "sum"),
            duplicate_key_rows=("duplicate_key_rows", "sum"),
            long_gap_gt_7_count=("long_gap_gt_7_count", "sum"),
        )
        .reset_index()
    )

    missing_dates = pd.Index(all_dates).difference(pd.Index(raw_reporting["date"]))
    quality_summary = pd.DataFrame(
        [
            ("raw_rows", len(readings)),
            ("unique_consumers", readings["consumer_id"].nunique()),
            ("date_min", start_date.date().isoformat()),
            ("date_max", end_date.date().isoformat()),
            ("duplicate_consumer_date_rows", len(duplicate_rows)),
            ("valid_nonnegative_intervals", len(valid)),
            ("negative_delta_intervals_excluded", len(negative_intervals)),
            ("zero_delta_intervals_kept", int(valid["consumption_delta"].eq(0).sum())),
            ("long_gap_gt_7_intervals", int(valid["days_between"].gt(7).sum())),
            ("long_gap_gt_30_intervals", int(valid["days_between"].gt(30).sum())),
            ("median_reporting_consumers_per_day", float(median_reporting)),
            ("low_reporting_days", int(daily["low_reporting_coverage_flag"].sum())),
            ("dates_with_no_raw_readings", len(missing_dates)),
        ],
        columns=["metric", "value"],
    )

    return ConsumptionArtifacts(
        daily=daily,
        monthly=monthly,
        intervals=valid,
        duplicate_rows=duplicate_rows,
        negative_intervals=negative_intervals,
        quality_summary=quality_summary,
    )


def write_consumption_artifacts(
    artifacts: ConsumptionArtifacts, output_dir: Path
) -> None:
    """Write prepared tables using stable, version-control-safe filenames."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "daily_system_consumption.csv": artifacts.daily,
        "monthly_system_consumption.csv": artifacts.monthly,
        "duplicate_consumer_date_rows.csv": artifacts.duplicate_rows,
        "negative_delta_intervals.csv": artifacts.negative_intervals,
        "data_quality_summary.csv": artifacts.quality_summary,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False)
