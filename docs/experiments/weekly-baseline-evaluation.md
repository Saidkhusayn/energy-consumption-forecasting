# Weekly Baseline Evaluation

## Experiment metadata

- Experiment name: `weekly_baseline_evaluation`
- Evaluation date: `2026-07-24`
- Git commit: `21619776726e0815dc8b9ed254c0e0230b770d96`
- Source working tree: `clean`
- Input filename: `daily_forecasting_features.csv`
- Target: `target_7_day_total_raw_unit`
- Unit description: raw meter units
- Forecast horizon: next 7 calendar days
- Forecast mode: `rolling_next_7_day_total`
- Eligible forecast-origin range: 2022-01-30 through 2024-12-24
- Eligible origins: 1060

Git verified the source working tree as `clean` before any
official outputs were written, so the commit above identifies the implementation
used for these results.

## Target and fixed baseline rules

Forecast origin D is the latest completed daily record when the forecast is
issued. The target is total system consumption from D + 1 through D + 7.
Adjacent forecast origins therefore have overlapping seven-day targets. The
rules are fixed benchmarks and fit no machine-learning model.

| Baseline rule | Definition |
| --- | --- |
| previous_7_day_total | Sum from origin - 6 through origin. |
| previous_14_to_8_day_total | Sum from target start - 14 through target start - 8. |
| previous_4_week_mean_total | Mean of target-start offsets -7:-1, -14:-8, -21:-15, and -28:-22. |

## Chronological evaluation

The first
`floor(N * (1 - 0.2))` origins form
development and the remainder are the `reused_historical_audit`. The final
12 complete forecast-origin months wholly
inside development are evaluated as expanding monthly backtests. Every window
removes six origins between training and evaluation. Consequently, the last
training target ends no later than the first evaluation origin.

With the default reused-audit fraction of 0.20, this is an ordered 80%
development and 20% reused-audit protocol. Dates are never shuffled.

| window | evaluation_scope | train_start_origin | train_end_origin | last_training_target_end | embargo_start_origin | embargo_end_origin | test_start_origin | test_end_origin | training_rows | embargo_rows | test_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| monthly_backtest_2023-05 | seasonal_backtest | 2022-01-30 | 2023-04-24 | 2023-05-01 | 2023-04-25 | 2023-04-30 | 2023-05-01 | 2023-05-31 | 450 | 6 | 31 |
| monthly_backtest_2023-06 | seasonal_backtest | 2022-01-30 | 2023-05-25 | 2023-06-01 | 2023-05-26 | 2023-05-31 | 2023-06-01 | 2023-06-30 | 481 | 6 | 30 |
| monthly_backtest_2023-07 | seasonal_backtest | 2022-01-30 | 2023-06-24 | 2023-07-01 | 2023-06-25 | 2023-06-30 | 2023-07-01 | 2023-07-31 | 511 | 6 | 31 |
| monthly_backtest_2023-08 | seasonal_backtest | 2022-01-30 | 2023-07-25 | 2023-08-01 | 2023-07-26 | 2023-07-31 | 2023-08-01 | 2023-08-31 | 542 | 6 | 31 |
| monthly_backtest_2023-09 | seasonal_backtest | 2022-01-30 | 2023-08-25 | 2023-09-01 | 2023-08-26 | 2023-08-31 | 2023-09-01 | 2023-09-30 | 573 | 6 | 30 |
| monthly_backtest_2023-10 | seasonal_backtest | 2022-01-30 | 2023-09-24 | 2023-10-01 | 2023-09-25 | 2023-09-30 | 2023-10-01 | 2023-10-31 | 603 | 6 | 31 |
| monthly_backtest_2023-11 | seasonal_backtest | 2022-01-30 | 2023-10-25 | 2023-11-01 | 2023-10-26 | 2023-10-31 | 2023-11-01 | 2023-11-30 | 634 | 6 | 30 |
| monthly_backtest_2023-12 | seasonal_backtest | 2022-01-30 | 2023-11-24 | 2023-12-01 | 2023-11-25 | 2023-11-30 | 2023-12-01 | 2023-12-31 | 664 | 6 | 31 |
| monthly_backtest_2024-01 | seasonal_backtest | 2022-01-30 | 2023-12-25 | 2024-01-01 | 2023-12-26 | 2023-12-31 | 2024-01-01 | 2024-01-31 | 695 | 6 | 31 |
| monthly_backtest_2024-02 | seasonal_backtest | 2022-01-30 | 2024-01-25 | 2024-02-01 | 2024-01-26 | 2024-01-31 | 2024-02-01 | 2024-02-29 | 726 | 6 | 29 |
| monthly_backtest_2024-03 | seasonal_backtest | 2022-01-30 | 2024-02-23 | 2024-03-01 | 2024-02-24 | 2024-02-29 | 2024-03-01 | 2024-03-31 | 755 | 6 | 31 |
| monthly_backtest_2024-04 | seasonal_backtest | 2022-01-30 | 2024-03-25 | 2024-04-01 | 2024-03-26 | 2024-03-31 | 2024-04-01 | 2024-04-30 | 786 | 6 | 30 |
| reused_historical_audit | reused_historical_audit | 2022-01-30 | 2024-05-20 | 2024-05-27 | 2024-05-21 | 2024-05-26 | 2024-05-27 | 2024-12-24 | 842 | 6 | 212 |

## Results

MAE is `mean(abs(prediction - actual))`, and RMSE is
`sqrt(mean((prediction - actual) ** 2))`; both use every row. MAPE is
`100 * mean(abs(prediction - actual) / abs(actual))` over nonzero actuals only
and is missing when none are eligible. WAPE is
`100 * sum(abs(prediction - actual)) / sum(abs(actual))`; evaluation is
rejected when every actual in its scope is zero.

### Per-window metrics

| window | evaluation_scope | baseline_rule | evaluation_start_origin | evaluation_end_origin | rows_evaluated | mae_raw_unit | rmse_raw_unit | mape_percent | wape_percent | mape_rows_used | mape_zero_actual_rows_excluded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| monthly_backtest_2023-05 | seasonal_backtest | previous_7_day_total | 2023-05-01 | 2023-05-31 | 31 | 16740804.666947 | 27918012.610842 | 3.364591 | 3.572661 | 31 | 0 |
| monthly_backtest_2023-05 | seasonal_backtest | previous_14_to_8_day_total | 2023-05-01 | 2023-05-31 | 31 | 23728850.029512 | 36015613.295512 | 4.899187 | 5.063982 | 31 | 0 |
| monthly_backtest_2023-05 | seasonal_backtest | previous_4_week_mean_total | 2023-05-01 | 2023-05-31 | 31 | 27679851.335447 | 35398688.556506 | 5.757345 | 5.907166 | 31 | 0 |
| monthly_backtest_2023-06 | seasonal_backtest | previous_7_day_total | 2023-06-01 | 2023-06-30 | 30 | 107781533.634489 | 119494517.994161 | 15.763833 | 15.413949 | 30 | 0 |
| monthly_backtest_2023-06 | seasonal_backtest | previous_14_to_8_day_total | 2023-06-01 | 2023-06-30 | 30 | 175537132.858154 | 190805402.555878 | 24.796422 | 25.103748 | 30 | 0 |
| monthly_backtest_2023-06 | seasonal_backtest | previous_4_week_mean_total | 2023-06-01 | 2023-06-30 | 30 | 143349918.934773 | 173400936.360931 | 19.731074 | 20.500621 | 30 | 0 |
| monthly_backtest_2023-07 | seasonal_backtest | previous_7_day_total | 2023-07-01 | 2023-07-31 | 31 | 68823154.784547 | 80666318.606370 | 8.248230 | 8.392008 | 31 | 0 |
| monthly_backtest_2023-07 | seasonal_backtest | previous_14_to_8_day_total | 2023-07-01 | 2023-07-31 | 31 | 122159344.783232 | 130858675.129426 | 14.648665 | 14.895601 | 31 | 0 |
| monthly_backtest_2023-07 | seasonal_backtest | previous_4_week_mean_total | 2023-07-01 | 2023-07-31 | 31 | 112009209.961254 | 128232686.233583 | 13.030009 | 13.657936 | 31 | 0 |
| monthly_backtest_2023-08 | seasonal_backtest | previous_7_day_total | 2023-08-01 | 2023-08-31 | 31 | 132611494.365673 | 142556109.698333 | 22.699285 | 22.105317 | 31 | 0 |
| monthly_backtest_2023-08 | seasonal_backtest | previous_14_to_8_day_total | 2023-08-01 | 2023-08-31 | 31 | 164863447.823714 | 200250459.694424 | 28.247797 | 27.481470 | 31 | 0 |
| monthly_backtest_2023-08 | seasonal_backtest | previous_4_week_mean_total | 2023-08-01 | 2023-08-31 | 31 | 180708782.023147 | 195571255.910773 | 32.466288 | 30.122765 | 31 | 0 |
| monthly_backtest_2023-09 | seasonal_backtest | previous_7_day_total | 2023-09-01 | 2023-09-30 | 30 | 11702639.999601 | 16261662.962877 | 2.548853 | 2.542871 | 30 | 0 |
| monthly_backtest_2023-09 | seasonal_backtest | previous_14_to_8_day_total | 2023-09-01 | 2023-09-30 | 30 | 44703379.813387 | 78178272.582729 | 9.727578 | 9.713616 | 30 | 0 |
| monthly_backtest_2023-09 | seasonal_backtest | previous_4_week_mean_total | 2023-09-01 | 2023-09-30 | 30 | 57874288.266326 | 71930544.061073 | 12.655514 | 12.575528 | 30 | 0 |
| monthly_backtest_2023-10 | seasonal_backtest | previous_7_day_total | 2023-10-01 | 2023-10-31 | 31 | 42902921.468664 | 57296391.237071 | 7.303881 | 7.555485 | 31 | 0 |
| monthly_backtest_2023-10 | seasonal_backtest | previous_14_to_8_day_total | 2023-10-01 | 2023-10-31 | 31 | 66860561.293853 | 84282592.970857 | 11.374193 | 11.774582 | 31 | 0 |
| monthly_backtest_2023-10 | seasonal_backtest | previous_4_week_mean_total | 2023-10-01 | 2023-10-31 | 31 | 72725267.464428 | 84631750.357266 | 12.337763 | 12.807395 | 31 | 0 |
| monthly_backtest_2023-11 | seasonal_backtest | previous_7_day_total | 2023-11-01 | 2023-11-30 | 30 | 42931982.963667 | 48757467.974769 | 6.568078 | 6.549663 | 30 | 0 |
| monthly_backtest_2023-11 | seasonal_backtest | previous_14_to_8_day_total | 2023-11-01 | 2023-11-30 | 30 | 53178698.472286 | 61552028.062179 | 8.027000 | 8.112892 | 30 | 0 |
| monthly_backtest_2023-11 | seasonal_backtest | previous_4_week_mean_total | 2023-11-01 | 2023-11-30 | 30 | 40070715.367784 | 53826964.332761 | 5.991421 | 6.113150 | 30 | 0 |
| monthly_backtest_2023-12 | seasonal_backtest | previous_7_day_total | 2023-12-01 | 2023-12-31 | 31 | 129506674.247573 | 159211011.880830 | 15.366247 | 15.980973 | 31 | 0 |
| monthly_backtest_2023-12 | seasonal_backtest | previous_14_to_8_day_total | 2023-12-01 | 2023-12-31 | 31 | 188154894.739121 | 212057882.112803 | 22.595104 | 23.218095 | 31 | 0 |
| monthly_backtest_2023-12 | seasonal_backtest | previous_4_week_mean_total | 2023-12-01 | 2023-12-31 | 31 | 124816083.758191 | 164756943.355676 | 14.170178 | 15.402160 | 31 | 0 |
| monthly_backtest_2024-01 | seasonal_backtest | previous_7_day_total | 2024-01-01 | 2024-01-31 | 31 | 44406157.413764 | 53450077.942571 | 5.610713 | 5.650472 | 31 | 0 |
| monthly_backtest_2024-01 | seasonal_backtest | previous_14_to_8_day_total | 2024-01-01 | 2024-01-31 | 31 | 49822888.590089 | 58498475.381085 | 6.282904 | 6.339726 | 31 | 0 |
| monthly_backtest_2024-01 | seasonal_backtest | previous_4_week_mean_total | 2024-01-01 | 2024-01-31 | 31 | 71627521.982254 | 77275002.641254 | 9.281826 | 9.114262 | 31 | 0 |
| monthly_backtest_2024-02 | seasonal_backtest | previous_7_day_total | 2024-02-01 | 2024-02-29 | 29 | 90663424.924721 | 110909281.347386 | 10.843821 | 10.794579 | 29 | 0 |
| monthly_backtest_2024-02 | seasonal_backtest | previous_14_to_8_day_total | 2024-02-01 | 2024-02-29 | 29 | 100100533.642851 | 117903880.214514 | 11.797987 | 11.918181 | 29 | 0 |
| monthly_backtest_2024-02 | seasonal_backtest | previous_4_week_mean_total | 2024-02-01 | 2024-02-29 | 29 | 77162179.730109 | 87031758.922616 | 9.157031 | 9.187092 | 29 | 0 |
| monthly_backtest_2024-03 | seasonal_backtest | previous_7_day_total | 2024-03-01 | 2024-03-31 | 31 | 71038878.487045 | 81523757.614067 | 10.183727 | 10.052962 | 31 | 0 |
| monthly_backtest_2024-03 | seasonal_backtest | previous_14_to_8_day_total | 2024-03-01 | 2024-03-31 | 31 | 118475061.481250 | 126933698.291305 | 16.859850 | 16.765823 | 31 | 0 |
| monthly_backtest_2024-03 | seasonal_backtest | previous_4_week_mean_total | 2024-03-01 | 2024-03-31 | 31 | 106023920.719458 | 122186897.129412 | 15.706765 | 15.003819 | 31 | 0 |
| monthly_backtest_2024-04 | seasonal_backtest | previous_7_day_total | 2024-04-01 | 2024-04-30 | 30 | 42629578.481656 | 49220981.854827 | 7.395017 | 7.428130 | 30 | 0 |
| monthly_backtest_2024-04 | seasonal_backtest | previous_14_to_8_day_total | 2024-04-01 | 2024-04-30 | 30 | 73104555.464414 | 81135256.426265 | 13.064246 | 12.738343 | 30 | 0 |
| monthly_backtest_2024-04 | seasonal_backtest | previous_4_week_mean_total | 2024-04-01 | 2024-04-30 | 30 | 75907195.624440 | 80167931.677061 | 13.671627 | 13.226698 | 30 | 0 |
| reused_historical_audit | reused_historical_audit | previous_7_day_total | 2024-05-27 | 2024-12-24 | 212 | 66696125.927502 | 89570790.831284 | 9.108399 | 9.330922 | 212 | 0 |
| reused_historical_audit | reused_historical_audit | previous_14_to_8_day_total | 2024-05-27 | 2024-12-24 | 212 | 115915291.399797 | 145961093.413622 | 15.988672 | 16.216782 | 212 | 0 |
| reused_historical_audit | reused_historical_audit | previous_4_week_mean_total | 2024-05-27 | 2024-12-24 | 212 | 113469388.783049 | 143988077.033963 | 16.215894 | 15.874596 | 212 | 0 |

### Pooled seasonal and reused-audit metrics

| evaluation_scope | baseline_rule | windows_evaluated | evaluation_start_origin | evaluation_end_origin | rows_evaluated | mae_raw_unit | rmse_raw_unit | mape_percent | wape_percent | mape_rows_used | mape_zero_actual_rows_excluded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seasonal_backtest | previous_7_day_total | 12 | 2023-05-01 | 2024-04-30 | 366 | 66851213.179399 | 90158518.930847 | 9.668910 | 10.045726 | 366 | 0 |
| seasonal_backtest | previous_14_to_8_day_total | 12 | 2023-05-01 | 2024-04-30 | 366 | 98509958.975010 | 128290578.059419 | 14.379065 | 14.803083 | 366 | 0 |
| seasonal_backtest | previous_4_week_mean_total | 12 | 2023-05-01 | 2024-04-30 | 366 | 91030263.695471 | 116909146.112564 | 13.694804 | 13.679109 | 366 | 0 |
| reused_historical_audit | previous_7_day_total | 1 | 2024-05-27 | 2024-12-24 | 212 | 66696125.927502 | 89570790.831284 | 9.108399 | 9.330922 | 212 | 0 |
| reused_historical_audit | previous_14_to_8_day_total | 1 | 2024-05-27 | 2024-12-24 | 212 | 115915291.399797 | 145961093.413622 | 15.988672 | 16.216782 | 212 | 0 |
| reused_historical_audit | previous_4_week_mean_total | 1 | 2024-05-27 | 2024-12-24 | 212 | 113469388.783049 | 143988077.033963 | 16.215894 | 15.874596 | 212 | 0 |

## Generated outputs

- `weekly_forecasting_dataset.csv`
- `weekly_baseline_evaluation_windows.csv`
- `weekly_baseline_predictions.csv`
- `weekly_baseline_fold_metrics.csv`
- `weekly_baseline_summary_metrics.csv`
- `weekly_baseline_run_manifest.csv`

## Known limitations

- The physical meter unit is unconfirmed, so values remain labelled as raw meter units.
- Daily targets were reconstructed from cumulative meter readings.
- Source ingestion and release timestamps are unavailable.
- The evaluation is retrospective.
- Adjacent-origin seven-day targets overlap, so their errors are correlated.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 target data is available.
- Phase W1 contains no trained model and no weather comparison.
