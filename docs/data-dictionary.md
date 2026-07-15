# Data Dictionary

## Source Data

| Dataset | Required columns | Notes |
|---|---|---|
| Meter readings | `consumer_id`, `reading_date`, `reading` | Cumulative readings; multiple date-partitioned files |
| Account balances | `consumer_id`, `period`, `balance_in`, `balance_out` | The loader corrects the legacy `pLoadingeriod` header |
| Confirmed payments | `consumer_id`, `amount`, `payment_date` | A second source identifier may remain as `consumer_id__1` |
| Daily weather | `date`, `tavg`, `tmin`, `tmax` | Temperatures interpreted as Celsius; exact station/location not embedded |
| Public holidays | `date`, `holiday_key`, `holiday_name`, `holiday_type`, `source_url` | Reviewed public reference table tracked in Git |

Every source table receives a `source_file` column. Headers are trimmed and normalized before files are combined.

## Processed Outputs

| File | Purpose | Contains consumer IDs |
|---|---|---|
| `daily_system_consumption.csv` | Daily system total, contributing intervals, and quality counts | No |
| `monthly_system_consumption.csv` | Monthly totals, daily averages, and quality counts | No |
| `daily_consumption_features.csv` | Calendar, rolling-average, anomaly, and quality features | No |
| `daily_forecasting_features.csv` | Past-only forecasting features plus target and quality context | No |
| `consumer_profiles.csv` | Per-consumer behavior and stable consumption segment | Yes |
| `daily_consumption_by_segment.csv` | Daily aggregate totals for the three segments | No |
| `monthly_consumption_by_segment.csv` | Monthly segment totals, averages, and shares | No |
| `duplicate_consumer_date_rows.csv` | Source records excluded as duplicate keys | Yes |
| `negative_delta_intervals.csv` | Intervals excluded because consumption decreased | Yes |
| `data_quality_summary.csv` | Full-run coverage and exclusion counts | No |
| `daily_weather.csv` | Validated daily weather with explicit unit names | No |
| `daily_consumption_weather.csv` | System consumption, weather, trend, and degree features | No |
| `daily_segment_weather.csv` | Segment consumption joined to daily average temperature | No |
| `daily_consumption_holidays.csv` | Daily consumption and public-holiday labels | No |
| `holiday_event_effects.csv` | Exact-date holiday observations and same-weekday baselines | No |
| `holiday_effect_summary.csv` | Holiday-level averages and observed ranges | No |
| `holiday_event_window.csv` | Event rows for three days before through three days after each holiday | No |

## Core Daily Fields

| Column | Meaning |
|---|---|
| `date` | Calendar date used for all future daily joins |
| `total_consumption_raw_unit` | Sum of valid interval consumption allocated to the day |
| `intervals_contributing` | Valid consumer intervals active on the day |
| `raw_reporting_consumers` | Distinct consumers with a source reading on the day |
| `low_reporting_coverage_flag` | Reporting count below 80% of the daily median |
| `rolling_7d_average` | Retrospective trailing seven-day average through the current date |
| `rolling_30d_average` | Retrospective trailing 30-day average through the current date |
| `anomaly_score` | Robust deviation from the centered local median, which can use surrounding dates |
| `anomaly_type` | `Normal`, `Spike`, or `Drop` |
| `pipeline_warmup_flag` | Date falls within the first 30 dataset days |
| `possible_data_quality_anomaly` | Candidate overlaps warm-up or low coverage |

The rolling averages and centered anomaly fields above are intended for retrospective EDA. They are not same-day forecasting predictors. Full-period consumer segments are also descriptive and require training-period-only recalculation before predictive use.

## Leakage-Safe Forecasting Fields

`daily_forecasting_features.csv` is built in memory from the same daily system table written as `daily_system_consumption.csv`; it does not reread the processed file or the raw meter readings. It preserves the complete daily timeline and uses `total_consumption_raw_unit` as the target. A missing or duplicated calendar date is rejected rather than treating row offsets as elapsed days.

| Column | Meaning |
|---|---|
| `year`, `quarter`, `month` | Calendar year, quarter, and month |
| `day_of_month`, `day_of_week`, `day_of_year` | Calendar day fields; Monday is day of week 0 |
| `week_of_year` | ISO calendar week number |
| `is_weekend` | Saturday or Sunday flag |
| `consumption_lag_1`, `consumption_lag_7`, `consumption_lag_14`, `consumption_lag_30`, `consumption_lag_365` | Target value from the stated number of prior calendar days |
| `consumption_rolling_mean_7`, `consumption_rolling_mean_30` | Full-window mean of prior target values after `shift(1)` |
| `consumption_rolling_std_7`, `consumption_rolling_std_30` | Full-window standard deviation of prior target values after `shift(1)` |
| `reporting_consumers_lag_1`, `reporting_consumers_lag_7` | Raw reporting-consumer count from the stated prior day |
| `reporting_consumers_rolling_mean_7`, `reporting_consumers_rolling_mean_30` | Full-window mean of reporting counts after `shift(1)` |
| `has_negative_delta` | `negative_delta_count` is greater than zero on the current date |
| `has_duplicate_key` | `duplicate_key_rows` is greater than zero on the current date |
| `has_long_gap_gt_7` | `long_gap_gt_7_count` is greater than zero on the current date |
| `has_low_reporting_coverage` | Boolean mapping of `low_reporting_coverage_flag` on the current date |
| `has_complete_short_term_features` | Every non-yearly lag and full-window rolling feature is available |
| `has_complete_yearly_features` | Short-term features and `consumption_lag_365` are available |

Early rows with unavailable lags or incomplete rolling windows remain in the output with missing feature values. Current-day reporting, interval, and quality fields are retained for diagnostics and filtering, not included in the same-day past-only predictor set. Current-day reporting ratios, current-inclusive EDA rolling averages, centered anomaly fields, full-period consumer segments, and weather fields are not added to this table. Weather remains a separate optional analysis until its exact station/location and original provenance are confirmed.

## Weather Fields

| Column | Meaning |
|---|---|
| `temperature_avg_c` | Daily average temperature in degrees Celsius |
| `temperature_min_c` | Daily minimum temperature in degrees Celsius |
| `temperature_max_c` | Daily maximum temperature in degrees Celsius |
| `temperature_30d_average_c` | Trailing 30-day average temperature |
| `consumption_deviation_from_30d_pct` | Daily consumption difference from its trailing 30-day average |
| `heating_degree_c` | Exploratory degrees below the 18 C heating base |
| `cooling_degree_c` | Exploratory degrees above the 22 C cooling base |
| `temperature_band` | Cold, cool, mild, or hot daily average category |

## Holiday Fields

| Column | Meaning |
|---|---|
| `holiday_date` | Statutory holiday date at the center of the event |
| `relative_day` | Calendar offset from the holiday date, from `-3` through `+3` |
| `control_median_consumption_raw_unit` | Median consumption on nearby dates with the same weekday |
| `consumption_deviation_pct` | Percent difference between observed consumption and its control median |
| `reporting_consumers_deviation_pct` | Percent difference in raw reporting consumers from the control median |
| `control_days` | Number of valid nearby same-weekday dates used in the baseline |
| `analysis_eligible_flag` | Event is outside warm-up and has at least four control days |
| `low_reporting_coverage_flag` | Holiday or window date has low raw meter-reading coverage |

Raw and processed CSV files remain ignored by Git regardless of whether a specific output contains consumer IDs. Only reviewed public CSVs under `data/reference/` are tracked.
