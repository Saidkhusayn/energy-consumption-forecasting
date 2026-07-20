"""Validate public holidays and estimate descriptive holiday-centered effects."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import EDAArtifacts
from .paths import PUBLIC_HOLIDAYS_FILE


HOLIDAY_COLUMNS = {
    "date",
    "holiday_key",
    "holiday_name",
    "holiday_type",
    "source_url",
}
HOLIDAY_TYPES = {"fixed_date", "religious_variable_date"}
STATUTORY_HOLIDAY_KEYS = {
    "new_year",
    "international_womens_day",
    "navruz",
    "eid_al_fitr",
    "memory_and_honor_day",
    "eid_al_adha",
    "independence_day",
    "teachers_and_mentors_day",
    "constitution_day",
}
DEFAULT_EVENT_WINDOW_DAYS = 3
DEFAULT_CONTROL_WEEKS = 4
MIN_CONTROL_DAYS = 4


@dataclass(frozen=True)
class HolidayArtifacts:
    """Daily joins and event-level tables for public-holiday EDA."""

    daily_consumption_holidays: pd.DataFrame
    holiday_event_effects: pd.DataFrame
    holiday_effect_summary: pd.DataFrame
    holiday_event_window: pd.DataFrame


def prepare_public_holidays(holidays: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a public-holiday reference table."""
    missing = sorted(HOLIDAY_COLUMNS - set(holidays.columns))
    if missing:
        raise ValueError(f"Holiday data is missing columns: {', '.join(missing)}")

    prepared = holidays.copy()
    prepared["date"] = pd.to_datetime(prepared["date"], errors="raise").dt.normalize()
    if prepared["date"].duplicated().any():
        duplicate_dates = prepared.loc[prepared["date"].duplicated(), "date"]
        examples = ", ".join(date.date().isoformat() for date in duplicate_dates.head(3))
        raise ValueError(f"Holiday data contains duplicate dates: {examples}")

    text_columns = ["holiday_key", "holiday_name", "holiday_type", "source_url"]
    for column in text_columns:
        prepared[column] = prepared[column].astype("string").str.strip()
        if prepared[column].isna().any() or prepared[column].eq("").any():
            raise ValueError(f"Holiday data contains a blank {column}")

    invalid_types = sorted(set(prepared["holiday_type"]) - HOLIDAY_TYPES)
    if invalid_types:
        raise ValueError(f"Holiday data has unsupported types: {', '.join(invalid_types)}")
    if not prepared["source_url"].str.startswith("https://").all():
        raise ValueError("Holiday source URLs must use HTTPS")

    return prepared.sort_values("date").reset_index(drop=True)


def load_public_holidays(path: Path = PUBLIC_HOLIDAYS_FILE) -> pd.DataFrame:
    """Load and validate the committed public-holiday reference table."""
    return prepare_public_holidays(pd.read_csv(path))


def require_complete_holiday_year(
    holidays: pd.DataFrame,
    year: int,
) -> pd.DataFrame:
    """Validate that every statutory holiday is available for a forecast year."""
    prepared = prepare_public_holidays(holidays)
    year_rows = prepared.loc[prepared["date"].dt.year.eq(year)]
    observed = set(year_rows["holiday_key"])
    missing = sorted(STATUTORY_HOLIDAY_KEYS - observed)
    unexpected = sorted(observed - STATUTORY_HOLIDAY_KEYS)
    if missing or unexpected:
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if unexpected:
            details.append("unexpected: " + ", ".join(unexpected))
        raise ValueError(
            f"Holiday reference is incomplete for {year} ({'; '.join(details)})"
        )
    return prepared


def _holiday_window_dates(
    holiday_dates: pd.Series, event_window_days: int
) -> set[pd.Timestamp]:
    return {
        date + pd.Timedelta(days=relative_day)
        for date in holiday_dates
        for relative_day in range(-event_window_days, event_window_days + 1)
    }


def _same_weekday_baseline(
    target_date: pd.Timestamp,
    daily_by_date: pd.DataFrame,
    excluded_dates: set[pd.Timestamp],
    control_weeks: int,
) -> dict[str, float | int]:
    candidate_dates = [
        target_date + pd.Timedelta(days=direction * week * 7)
        for week in range(1, control_weeks + 1)
        for direction in (-1, 1)
    ]
    available_dates = daily_by_date.index.intersection(candidate_dates)
    controls = daily_by_date.loc[available_dates]
    controls = controls.loc[
        ~controls.index.isin(excluded_dates)
        & ~controls["pipeline_warmup_flag"].fillna(True)
    ]
    return {
        "control_days": len(controls),
        "control_low_coverage_days": int(
            controls["low_reporting_coverage_flag"].fillna(True).sum()
        ),
        "control_median_consumption_raw_unit": controls[
            "total_consumption_raw_unit"
        ].median(),
        "control_median_reporting_consumers": controls[
            "raw_reporting_consumers"
        ].median(),
    }


def _percent_difference(value: float, baseline: float) -> float:
    if pd.isna(baseline) or baseline <= 0:
        return np.nan
    return (value / baseline - 1) * 100


def _build_event_row(
    target: pd.Series,
    holiday: pd.Series,
    baseline: dict[str, float | int],
) -> dict[str, object]:
    consumption_baseline = float(baseline["control_median_consumption_raw_unit"])
    reporting_baseline = float(baseline["control_median_reporting_consumers"])
    consumption = float(target["total_consumption_raw_unit"])
    reporting_consumers = float(target["raw_reporting_consumers"])
    control_days = int(baseline["control_days"])
    return {
        "holiday_date": holiday["date"],
        "year": holiday["date"].year,
        "holiday_key": holiday["holiday_key"],
        "holiday_name": holiday["holiday_name"],
        "holiday_type": holiday["holiday_type"],
        "source_url": holiday["source_url"],
        "total_consumption_raw_unit": consumption,
        "control_median_consumption_raw_unit": consumption_baseline,
        "consumption_deviation_raw_unit": consumption - consumption_baseline,
        "consumption_deviation_pct": _percent_difference(
            consumption, consumption_baseline
        ),
        "raw_reporting_consumers": reporting_consumers,
        "control_median_reporting_consumers": reporting_baseline,
        "reporting_consumers_deviation_pct": _percent_difference(
            reporting_consumers, reporting_baseline
        ),
        "control_days": control_days,
        "control_low_coverage_days": baseline["control_low_coverage_days"],
        "pipeline_warmup_flag": bool(target["pipeline_warmup_flag"]),
        "low_reporting_coverage_flag": bool(
            target["low_reporting_coverage_flag"]
        ),
        "analysis_eligible_flag": bool(
            not target["pipeline_warmup_flag"]
            and control_days >= MIN_CONTROL_DAYS
            and consumption_baseline > 0
        ),
    }


def _summarize_holiday_effects(event_effects: pd.DataFrame) -> pd.DataFrame:
    summary_source = event_effects.assign(
        eligible_consumption=event_effects["total_consumption_raw_unit"].where(
            event_effects["analysis_eligible_flag"]
        ),
        eligible_baseline=event_effects[
            "control_median_consumption_raw_unit"
        ].where(event_effects["analysis_eligible_flag"]),
        eligible_consumption_deviation=event_effects[
            "consumption_deviation_pct"
        ].where(event_effects["analysis_eligible_flag"]),
        eligible_reporting_deviation=event_effects[
            "reporting_consumers_deviation_pct"
        ].where(event_effects["analysis_eligible_flag"]),
    )
    return (
        summary_source.groupby(
            ["holiday_key", "holiday_name", "holiday_type"], sort=False
        )
        .agg(
            observed_occurrences=("holiday_date", "size"),
            eligible_occurrences=("analysis_eligible_flag", "sum"),
            low_coverage_occurrences=("low_reporting_coverage_flag", "sum"),
            average_holiday_consumption_raw_unit=("eligible_consumption", "mean"),
            average_control_baseline_raw_unit=("eligible_baseline", "mean"),
            average_consumption_deviation_pct=(
                "eligible_consumption_deviation",
                "mean",
            ),
            median_consumption_deviation_pct=(
                "eligible_consumption_deviation",
                "median",
            ),
            minimum_consumption_deviation_pct=(
                "eligible_consumption_deviation",
                "min",
            ),
            maximum_consumption_deviation_pct=(
                "eligible_consumption_deviation",
                "max",
            ),
            average_reporting_consumers_deviation_pct=(
                "eligible_reporting_deviation",
                "mean",
            ),
        )
        .reset_index()
    )


def build_holiday_artifacts(
    eda: EDAArtifacts,
    holidays: pd.DataFrame,
    *,
    event_window_days: int = DEFAULT_EVENT_WINDOW_DAYS,
    control_weeks: int = DEFAULT_CONTROL_WEEKS,
) -> HolidayArtifacts:
    """Join holidays and compare each event with nearby dates on the same weekday."""
    if event_window_days < 0:
        raise ValueError("event_window_days must be non-negative")
    if control_weeks < 1:
        raise ValueError("control_weeks must be positive")

    prepared_holidays = prepare_public_holidays(holidays)
    daily = eda.daily_features.copy().sort_values("date").reset_index(drop=True)
    daily["date"] = pd.to_datetime(daily["date"], errors="raise").dt.normalize()
    required_daily = {
        "date",
        "total_consumption_raw_unit",
        "raw_reporting_consumers",
        "pipeline_warmup_flag",
        "low_reporting_coverage_flag",
    }
    missing_daily = sorted(required_daily - set(daily.columns))
    if missing_daily:
        raise ValueError(
            f"Daily consumption data is missing columns: {', '.join(missing_daily)}"
        )
    if daily["date"].duplicated().any():
        raise ValueError("Daily consumption data contains duplicate dates")

    daily_dates = set(daily["date"])
    missing_dates = sorted(set(prepared_holidays["date"]) - daily_dates)
    if missing_dates:
        examples = ", ".join(date.date().isoformat() for date in missing_dates[:3])
        raise ValueError(f"Holiday dates fall outside daily consumption data: {examples}")

    daily_holidays = daily.merge(
        prepared_holidays, on="date", how="left", validate="one_to_one"
    )
    daily_holidays["is_public_holiday"] = daily_holidays["holiday_key"].notna()
    daily_by_date = daily_holidays.set_index("date")
    excluded_control_dates = _holiday_window_dates(
        prepared_holidays["date"], event_window_days
    )

    event_rows = []
    window_rows = []
    for _, holiday in prepared_holidays.iterrows():
        holiday_date = holiday["date"]
        holiday_target = daily_by_date.loc[holiday_date]
        holiday_baseline = _same_weekday_baseline(
            holiday_date, daily_by_date, excluded_control_dates, control_weeks
        )
        event_rows.append(_build_event_row(holiday_target, holiday, holiday_baseline))

        for relative_day in range(-event_window_days, event_window_days + 1):
            target_date = holiday_date + pd.Timedelta(days=relative_day)
            if target_date not in daily_by_date.index:
                continue
            target = daily_by_date.loc[target_date]
            baseline = _same_weekday_baseline(
                target_date, daily_by_date, excluded_control_dates, control_weeks
            )
            window_row = _build_event_row(target, holiday, baseline)
            window_row.update(
                {
                    "date": target_date,
                    "relative_day": relative_day,
                    "is_public_holiday": bool(target["is_public_holiday"]),
                }
            )
            window_rows.append(window_row)

    event_effects = pd.DataFrame(event_rows).sort_values("holiday_date").reset_index(
        drop=True
    )
    event_window = pd.DataFrame(window_rows).sort_values(
        ["holiday_date", "relative_day"]
    ).reset_index(drop=True)
    effect_summary = _summarize_holiday_effects(event_effects)
    return HolidayArtifacts(
        daily_consumption_holidays=daily_holidays,
        holiday_event_effects=event_effects,
        holiday_effect_summary=effect_summary,
        holiday_event_window=event_window,
    )


def write_holiday_artifacts(artifacts: HolidayArtifacts, output_dir: Path) -> None:
    """Write holiday joins and descriptive event-effect tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "daily_consumption_holidays.csv": artifacts.daily_consumption_holidays,
        "holiday_event_effects.csv": artifacts.holiday_event_effects,
        "holiday_effect_summary.csv": artifacts.holiday_effect_summary,
        "holiday_event_window.csv": artifacts.holiday_event_window,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False)
