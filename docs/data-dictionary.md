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
| `daily_forecasting_features.csv` | Past-only forecasting features, optional weather history, target, and quality context | No |
| `baseline_training_dataset.csv` | Complete target and predictor rows for naive evaluation and later regression | No |
| `weather_augmented_training_dataset.csv` | Baseline rows plus seven complete past-weather predictors for a controlled comparison | No |
| `naive_baseline_predictions.csv` | Row-level predictions and errors for the three fixed naive rules | No |
| `naive_baseline_metrics.csv` | Per-fold, combined-validation, and final-holdout MAE, RMSE, and MAPE | No |
| `naive_baseline_splits.csv` | Auditable dates and row counts for development, expanding folds, and final holdout | No |
| `weekly_forecasting_dataset.csv` | Eligible rolling seven-day targets and three fixed historical baseline predictions | No |
| `weekly_baseline_evaluation_windows.csv` | Weekly training, six-origin embargo, seasonal-test, and reused-audit boundaries | No |
| `weekly_baseline_predictions.csv` | Row-level weekly actuals, fixed-baseline predictions, and errors | No |
| `weekly_baseline_fold_metrics.csv` | MAE, RMSE, MAPE, and WAPE for each weekly evaluation window and rule | No |
| `weekly_baseline_summary_metrics.csv` | Pooled seasonal-backtest and reused-audit metrics for each weekly rule | No |
| `weekly_baseline_run_manifest.csv` | Weekly target, horizon, split, embargo, and eligible-origin settings | No |
| `modeling_evaluation_windows.csv` | Exact chronological training and evaluation date boundaries | No |
| `modeling_predictions.csv` | Per-date actuals, predictions, and errors by window and model | No |
| `modeling_fold_metrics.csv` | Metrics for every model and monthly/holdout window | No |
| `modeling_summary_metrics.csv` | Pooled backtest and final-holdout metrics | No |
| `modeling_period_metrics.csv` | Month and season error metrics | No |
| `modeling_run_manifest.csv` | Prediction contract, split settings, predictor counts, and library version | No |
| `selection_table.csv` | Development-only eligibility, ranking, and selected model | No |
| `development_predictions.csv` | Per-date development predictions for every declared candidate | No |
| `holdout_predictions.csv` | Final audit predictions for the selected model and previous-day benchmark | No |
| `error_details.csv` | Selected-model development errors with calendar and holiday context | No |
| `selected_model.joblib` | Trusted fitted weather-free estimator and inference metadata | No |
| `next_day_prediction.csv` | One unverified prediction without an actual target value | No |
| `search_space.csv` | Exact eight stronger-model configurations declared before evaluation | No |
| `inner_windows.csv` | Chronological inner tuning windows inside each outer training period | No |
| `inner_metrics.csv` | Per-configuration metrics used only for nested tuning | No |
| `outer_choices.csv` | Configuration selected independently for every outer month | No |
| `development_comparison.csv` | Pooled outer-fold baseline and challenger metrics | No |
| `acceptance_decision.csv` | Predeclared promotion rules, observations, and pass/fail decision | No |
| `bootstrap_interval.csv` | Paired seven-day block-bootstrap interval for challenger-minus-linear MAE | No |
| `reused_holdout_metrics.csv` | Locked challenger, linear, and persistence metrics on the previously opened holdout | No |
| `permutation_importance.csv` | Outer-fold challenger importance measured as MAE increase after shuffling | No |
| `locked_challenger.joblib` | Trusted fitted challenger retained even when promotion fails | No |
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
| `year`, `quarter`, `month` | Raw calendar context retained in the full table, not used by the baseline contract |
| `day_of_month`, `day_of_week`, `day_of_year` | Calendar day fields; Monday is day of week 0 |
| `week_of_year` | ISO calendar week number |
| `is_weekend` | Saturday or Sunday flag |
| `time_index` | Number of days since the first dataset date; captures a linear long-term trend |
| `day_of_year_sin`, `day_of_year_cos` | Annual seasonality encoded as one cycle per year |
| `day_of_year_sin_2`, `day_of_year_cos_2` | Second annual harmonic; can represent both winter and summer demand peaks |
| `is_tuesday` through `is_sunday` | Weekday indicators with Monday represented when all six are false |
| `is_public_holiday` | Date is a statutory public holiday in the reference table |
| `is_religious_holiday` | Date is Ramadan Hayit or Qurbon Hayit |
| `is_day_before_public_holiday`, `is_day_after_public_holiday` | Date immediately surrounds a public holiday |
| `consumption_lag_1`, `consumption_lag_2`, `consumption_lag_3`, `consumption_lag_7`, `consumption_lag_14`, `consumption_lag_28`, `consumption_lag_30`, `consumption_lag_365` | Target value from the stated number of prior calendar days |
| `consumption_rolling_mean_*`, `consumption_rolling_std_*` | Full-window mean and standard deviation of prior target values for 7 or 30 days |
| `consumption_rolling_median_*`, `consumption_rolling_min_*`, `consumption_rolling_max_*` | Robust center and range of prior target values for 7 or 30 days |
| `consumption_change_1d` | Prior day's consumption minus consumption two days earlier |
| `consumption_same_week_change` | Seven-day lag minus 14-day lag |
| `consumption_recent_trend` | Prior 7-day mean minus prior 30-day mean |
| `reporting_consumers_lag_1`, `reporting_consumers_lag_7` | Raw reporting-consumer count from the stated prior day |
| `reporting_consumers_rolling_mean_7`, `reporting_consumers_rolling_mean_30` | Full-window mean of reporting counts after `shift(1)` |
| `reporting_consumers_recent_trend` | Prior 7-day reporting mean minus prior 30-day reporting mean |
| `temperature_avg_lag_1_c`, `temperature_avg_lag_7_c` | Observed average temperature one or seven calendar days earlier |
| `heating_degree_lag_1_c` | Exploratory heating degrees from the prior day, `max(18 - prior temperature, 0)` |
| `cooling_degree_lag_1_c` | Exploratory cooling degrees from the prior day, `max(prior temperature - 22, 0)` |
| `temperature_extreme_intensity_lag_1_c`, `temperature_extreme_intensity_lag_7_c` | Combined cold/hot intensity from one or seven days earlier |
| `temperature_extreme_intensity_rolling_mean_7_c` | Complete seven-day mean of prior extreme intensity, calculated after `shift(1)` |
| `has_negative_delta` | `negative_delta_count` is greater than zero on the current date |
| `has_duplicate_key` | `duplicate_key_rows` is greater than zero on the current date |
| `has_long_gap_gt_7` | `long_gap_gt_7_count` is greater than zero on the current date |
| `has_low_reporting_coverage` | Boolean mapping of `low_reporting_coverage_flag` on the current date |
| `has_complete_short_term_features` | Every target- and reporting-history field in `SHORT_TERM_FEATURE_COLUMNS` is available; optional weather history is not included |
| `has_complete_baseline_features` | Every predictor in `BASELINE_PREDICTOR_COLUMNS` is available |
| `has_complete_yearly_features` | Short-term features and `consumption_lag_365` are available |
| `has_complete_past_weather_features` | Every optional lagged/rolling observed-weather field is available; false when no weather file is present |

Early rows with unavailable lags or incomplete rolling windows remain in the full output with missing feature values. The optional weather-history columns are always present in the schema and are populated only when weather input is available. Missing weather dates or values do not remove daily rows, and the complete seven-day rolling feature remains missing until all seven prior calendar days are available. `baseline_training_dataset.csv` contains `date`, `total_consumption_raw_unit`, and `BASELINE_PREDICTOR_COLUMNS`. `weather_augmented_training_dataset.csv` uses the same contract plus `PAST_WEATHER_FEATURE_COLUMNS` and keeps only dates on which both groups are complete; without weather it contains headers and zero rows. Current-day reporting, interval, and quality fields are retained in the full table for diagnostics, not included in the same-day predictor set. Current-day reporting ratios, current-inclusive EDA rolling averages, centered anomaly fields, full-period consumer segments, and same-day observed weather fields are excluded.

## Naive Baseline Evaluation Outputs

`energy-evaluate-naive` reads the baseline training table by default and writes
the following three generated CSVs. The columns in each file appear exactly in
the order shown below. The rules are `previous_day`, `previous_week`, and
`previous_7_day_mean`; all predict the one-day-ahead daily system target in raw
meter units and use no weather fields.

### `naive_baseline_predictions.csv`

| Column | Meaning |
|---|---|
| `experiment_name` | Evaluation identifier; the default is `naive_baseline_evaluation` |
| `evaluation_stage` | `walk_forward_validation` or `final_holdout` |
| `fold` | Validation fold number 1 through 4; missing for final-holdout rows |
| `date` | Target calendar date |
| `baseline_rule` | One of the three fixed naive rule names |
| `actual_total_consumption_raw_unit` | Observed daily system target in raw meter units |
| `predicted_total_consumption_raw_unit` | Rule prediction in raw meter units |
| `error_raw_unit` | Prediction minus actual; positive means overprediction and negative means underprediction |
| `absolute_error_raw_unit` | Absolute value of `error_raw_unit` |
| `squared_error_raw_unit_squared` | Square of `error_raw_unit` |
| `absolute_percentage_error_percent` | `100 * absolute_error / abs(actual)`; missing when actual is zero |
| `mape_eligible` | True when the actual is nonzero and the row is included in MAPE |

Rows are ordered chronologically within evaluation stage and fold, with the
three baseline rules in their declared order for each date.

### `naive_baseline_metrics.csv`

| Column | Meaning |
|---|---|
| `experiment_name` | Evaluation identifier |
| `evaluation_stage` | `walk_forward_validation`, `walk_forward_overall`, or `final_holdout` |
| `fold` | Fold number for a single validation fold; missing for combined validation and final holdout |
| `baseline_rule` | Fixed naive rule summarized by the row |
| `evaluation_start_date` | First target date included in the metric scope |
| `evaluation_end_date` | Last target date included in the metric scope |
| `rows_evaluated` | Number of predictions used by MAE and RMSE |
| `mae_raw_unit` | Mean absolute error in raw meter units |
| `rmse_raw_unit` | Root mean squared error in raw meter units |
| `mape_percent` | Mean absolute percentage error over nonzero actuals; missing if none are nonzero |
| `mape_rows_used` | Number of nonzero-actual rows used for MAPE |
| `mape_zero_actual_rows_excluded` | Number of zero-actual rows excluded only from MAPE |

### `naive_baseline_splits.csv`

| Column | Meaning |
|---|---|
| `split_name` | `development_period`, `fold_<n>_training`, `fold_<n>_validation`, or `final_holdout` |
| `fold` | Fold number for training and validation rows; missing for development and final holdout |
| `role` | `development`, `training`, `validation`, or `test` |
| `start_date` | First date in the described split |
| `end_date` | Last date in the described split |
| `row_count` | Number of eligible daily rows in the split |

The development period contains the first `floor(N * 0.80)` eligible rows and
the final holdout contains the remainder. Expanding validation starts with 365
development rows and uses four consecutive, near-equal validation blocks. The
split file records the repeated expanding training windows intentionally; its
row counts therefore are descriptions of each fold, not disjoint totals to sum.

## Weekly Baseline Evaluation Outputs

`energy-evaluate-weekly` derives an eligible rolling seven-day dataset from
`daily_forecasting_features.csv` and writes the six files below. These outputs
contain system totals only and no consumer identifiers. The official Phase W1
evaluation is complete and recorded in the
[verified weekly experiment report](experiments/weekly-baseline-evaluation.md).
Previous Seven-Day Total was the strongest fixed baseline in both development
and reused historical audit scopes. Phase W1 contains no trained weekly model.

### `weekly_forecasting_dataset.csv`

| Column | Meaning |
|---|---|
| `forecast_origin_date` | Latest completed daily record when the rolling weekly forecast is issued |
| `target_start_date` | First target date, one day after the forecast origin |
| `target_end_date` | Seventh and final target date, seven days after the forecast origin |
| `target_7_day_total_raw_unit` | Actual total system consumption from target start through target end |
| `previous_7_day_total_raw_unit` | Fixed prediction using the seven days ending on the origin |
| `previous_14_to_8_day_total_raw_unit` | Fixed prediction using target start minus 14 through target start minus 8 |
| `previous_4_week_mean_total_raw_unit` | Mean of the four non-overlapping seven-day totals immediately before target start |

### `weekly_baseline_evaluation_windows.csv`

| Column | Meaning |
|---|---|
| `window` | Monthly backtest identifier or `reused_historical_audit` |
| `evaluation_scope` | `seasonal_backtest` or `reused_historical_audit` |
| `train_start_origin` | First included training forecast origin |
| `train_end_origin` | Last included training forecast origin |
| `last_training_target_end` | Target end associated with the last included training origin |
| `embargo_start_origin` | First of the six excluded origins before the test window |
| `embargo_end_origin` | Last of the six excluded origins before the test window |
| `test_start_origin` | First evaluated forecast origin |
| `test_end_origin` | Last evaluated forecast origin |
| `training_rows` | Included training-origin count after the embargo |
| `embargo_rows` | Excluded origin count; six for the seven-day horizon |
| `test_rows` | Evaluated origin count |

### `weekly_baseline_predictions.csv`

| Column | Meaning |
|---|---|
| `window` | Evaluation-window identifier |
| `evaluation_scope` | `seasonal_backtest` or `reused_historical_audit` |
| `baseline_rule` | One of the three fixed weekly rule names |
| `forecast_origin_date` | Latest completed daily record available to the rule |
| `target_start_date` | First date included in the seven-day target |
| `target_end_date` | Last date included in the seven-day target |
| `actual_7_day_total_raw_unit` | Observed seven-day system total |
| `predicted_7_day_total_raw_unit` | Stored fixed-rule prediction |
| `error_raw_unit` | Prediction minus actual |
| `absolute_error_raw_unit` | Absolute value of the signed error |
| `squared_error_raw_unit_squared` | Square of the signed error |
| `absolute_percentage_error_percent` | Absolute percentage error; missing when actual is zero |
| `mape_eligible` | True when the actual is nonzero and usable for MAPE |

### `weekly_baseline_fold_metrics.csv`

| Column | Meaning |
|---|---|
| `window` | Single monthly or reused-audit window |
| `evaluation_scope` | `seasonal_backtest` or `reused_historical_audit` |
| `baseline_rule` | Fixed weekly rule summarized by the row |
| `evaluation_start_origin` | First evaluated origin in the window |
| `evaluation_end_origin` | Last evaluated origin in the window |
| `rows_evaluated` | Prediction rows used by MAE, RMSE, and WAPE |
| `mae_raw_unit` | Mean absolute error in raw meter units |
| `rmse_raw_unit` | Root mean squared error in raw meter units |
| `mape_percent` | Mean absolute percentage error over nonzero actuals |
| `wape_percent` | Total absolute error divided by total absolute actual consumption |
| `mape_rows_used` | Nonzero-actual rows used for MAPE |
| `mape_zero_actual_rows_excluded` | Zero-actual rows excluded only from MAPE |

### `weekly_baseline_summary_metrics.csv`

| Column | Meaning |
|---|---|
| `evaluation_scope` | Pooled `seasonal_backtest` or `reused_historical_audit` |
| `baseline_rule` | Fixed weekly rule summarized by the row |
| `windows_evaluated` | Distinct evaluation windows pooled into the row |
| `evaluation_start_origin` | First evaluated origin in the scope |
| `evaluation_end_origin` | Last evaluated origin in the scope |
| `rows_evaluated` | Prediction rows pooled into the metrics |
| `mae_raw_unit` | Pooled mean absolute error |
| `rmse_raw_unit` | Pooled root mean squared error |
| `mape_percent` | Pooled mean absolute percentage error over nonzero actuals |
| `wape_percent` | Pooled weighted absolute percentage error |
| `mape_rows_used` | Nonzero-actual rows used for MAPE |
| `mape_zero_actual_rows_excluded` | Zero-actual rows excluded only from MAPE |

### `weekly_baseline_run_manifest.csv`

| Column | Meaning |
|---|---|
| `target` | `target_7_day_total_raw_unit` |
| `prediction_horizon_days` | Seven calendar days |
| `forecast_mode` | `rolling_next_7_day_total` |
| `overlapping_targets` | True because adjacent origins share six target dates |
| `development_rows` | Ordered origins assigned to development |
| `reused_audit_rows` | Ordered origins assigned to the reused historical audit |
| `seasonal_backtests` | Number of selected complete development months |
| `minimum_training_origins` | Minimum included history after applying the embargo |
| `embargo_rows` | Six excluded origins before every test window |
| `eligible_start_origin` | First eligible forecast origin |
| `eligible_end_origin` | Last eligible forecast origin |
| `reused_audit_start_origin` | First origin in the reused historical audit |
| `reused_audit_end_origin` | Last origin in the reused historical audit |

MAPE excludes only zero actual targets and reports the exclusion counts. WAPE
uses every evaluated row and is undefined when the sum of absolute actual
targets is zero; such a metric scope is rejected rather than epsilon-adjusted.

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
| `temperature_extreme_intensity_c` | Sum of heating and cooling degrees; zero from 18 C through 22 C and positive under colder or hotter conditions |
| `temperature_band` | Cold, cool, mild, or hot daily average category |

The unlagged weather fields above are same-day observed-weather EDA fields.
They are not same-day forecasting predictors. The 18 C and 22 C bases are
exploratory defaults rather than optimized thresholds. Production target-date
weather predictors require archived forecasts; the forecasting table currently
uses only lagged observed weather.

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
