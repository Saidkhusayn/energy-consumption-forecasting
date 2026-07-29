# Trend + Residual Gradient Boosting Evaluation

## Experiment Metadata

- Evaluation date: `2026-07-29`
- Source commit: `688d1cbeeb6fec01196b04f4eab88756abacb4fc`
- Source working tree: `clean`
- Input file: `daily_forecasting_features.csv`
- Input SHA-256: `108dcaabe0cde1f0e230c991c9b07e04711b727fd83fbcf022408fefab587954`
- Holiday reference: `uzbekistan_public_holidays_2022_2025.csv`
- Holiday reference SHA-256: `2420dac86ed2325a0082f6e2450a77a5c598a43d099ec121ae3abed739f9995a`
- Holiday feature rows checked: `1096`
- Holiday feature mismatches: `0`
- Target: `total_consumption_raw_unit` one calendar day ahead
- Unit: raw units; the physical meter unit remains unconfirmed
- Status: retrospective research evaluation

The results were produced from the committed revision shown above with a
Git-verified clean working tree.
Before model evaluation, every stored holiday flag was reconstructed from the
reviewed reference and compared across all input dates. The zero mismatch count
and the two streaming SHA-256 fingerprints above are the same verified values
carried in the in-memory run manifest.

## Target and Candidate Models

At the end of date **D**, every candidate predicts total system consumption on
**D+1**. Five fixed research candidates use the same eligible dates:

1. **Linear Regression** (`linear_reference`) is the established weather-free
   reference.
2. **Local Linear Trend - 7 Days** (`local_linear_trend_7`) extrapolates a local
   trend fitted only to the seven completed daily targets through D.
3. **Local Linear Trend - 30 Days** (`local_linear_trend_30`) uses the analogous
   thirty-day completed-history window.
4. **Direct Gradient Boosting** (`direct_gradient_boosting`) predicts the target
   directly from the baseline contract plus five completed-history trend
   predictors.
5. **Trend + Residual Gradient Boosting**
   (`trend_residual_gradient_boosting`) combines the standardized,
   training-fitted Linear reference with a gradient-boosting correction
   learned from its in-sample training residuals.

No weather, consumer identifiers, or target-day actual values are model inputs.
The five appended trend predictors are C(D)-C(D-1), C(D)-C(D-7), the completed
7-day minus 30-day mean, and OLS slopes over the completed 7-day and 30-day
windows. All end on D.
The search space is fixed before evaluation:

| config_id | loss | n_estimators | learning_rate | max_depth | min_samples_leaf | subsample | alpha | max_features | random_state |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GBR-01 | squared_error | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 |
| GBR-02 | squared_error | 250 | 0.03 | 2 | 20 | 0.8 | 0.9 | NA | 42 |
| GBR-03 | squared_error | 150 | 0.05 | 2 | 20 | 1 | 0.9 | NA | 42 |
| GBR-04 | squared_error | 250 | 0.05 | 3 | 20 | 0.8 | 0.9 | NA | 42 |
| GBR-05 | huber | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 |
| GBR-06 | huber | 250 | 0.03 | 2 | 20 | 0.8 | 0.9 | NA | 42 |
| GBR-07 | huber | 150 | 0.05 | 2 | 20 | 1 | 0.9 | NA | 42 |
| GBR-08 | huber | 250 | 0.05 | 3 | 20 | 0.8 | 0.9 | NA | 42 |

## Chronological Evaluation and Leakage Controls

Ordered eligible dates are divided into development and a reused historical
audit as recorded in the manifest. Development uses complete monthly
expanding-window backtests. Every outer training period performs its nested
configuration choice using only earlier complete inner validation months.
Dates are never shuffled.

| window | evaluation_scope | train_start | train_end | test_start | test_end | training_rows | test_rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| monthly_backtest_2023-06 | development | 2022-01-31 | 2023-05-31 | 2023-06-01 | 2023-06-30 | 486 | 30 |
| monthly_backtest_2023-07 | development | 2022-01-31 | 2023-06-30 | 2023-07-01 | 2023-07-31 | 516 | 31 |
| monthly_backtest_2023-08 | development | 2022-01-31 | 2023-07-31 | 2023-08-01 | 2023-08-31 | 547 | 31 |
| monthly_backtest_2023-09 | development | 2022-01-31 | 2023-08-31 | 2023-09-01 | 2023-09-30 | 578 | 30 |
| monthly_backtest_2023-10 | development | 2022-01-31 | 2023-09-30 | 2023-10-01 | 2023-10-31 | 608 | 31 |
| monthly_backtest_2023-11 | development | 2022-01-31 | 2023-10-31 | 2023-11-01 | 2023-11-30 | 639 | 30 |
| monthly_backtest_2023-12 | development | 2022-01-31 | 2023-11-30 | 2023-12-01 | 2023-12-31 | 669 | 31 |
| monthly_backtest_2024-01 | development | 2022-01-31 | 2023-12-31 | 2024-01-01 | 2024-01-31 | 700 | 31 |
| monthly_backtest_2024-02 | development | 2022-01-31 | 2024-01-31 | 2024-02-01 | 2024-02-29 | 731 | 29 |
| monthly_backtest_2024-03 | development | 2022-01-31 | 2024-02-29 | 2024-03-01 | 2024-03-31 | 760 | 31 |
| monthly_backtest_2024-04 | development | 2022-01-31 | 2024-03-31 | 2024-04-01 | 2024-04-30 | 791 | 30 |
| monthly_backtest_2024-05 | development | 2022-01-31 | 2024-04-30 | 2024-05-01 | 2024-05-31 | 821 | 31 |
| reused_historical_audit | reused_historical_audit | 2022-01-31 | 2024-05-31 | 2024-06-01 | 2024-12-31 | 852 | 214 |

For every fold, the trained Linear and boosting estimators fit only the
training partition. Each fixed local-trend comparator is recalculated for each
rolling one-day-ahead origin using history completed by that origin, so a later
evaluation row may legitimately use an earlier evaluation day's now-completed
actual. Residual targets are constructed only from predictions made by the
training-fitted Linear reference on its training rows. No outer test target or
reused-audit target enters tuning. All candidates use identical evaluation
dates. The reused historical audit has been examined in earlier project phases
and is not a fresh unseen test.

## Nested Development Choices

| outer_window | evaluation_scope | architecture | selected_config_id | loss | n_estimators | learning_rate | max_depth | min_samples_leaf | subsample | alpha | max_features | random_state | pooled_inner_mae_raw_unit | tie_tolerance_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| monthly_backtest_2023-06 | development | direct_target_prediction | GBR-05 | huber | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 2.35402e+06 | 0.005 |
| monthly_backtest_2023-06 | development | residual_correction | GBR-05 | huber | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 2.12917e+06 | 0.005 |
| monthly_backtest_2023-07 | development | direct_target_prediction | GBR-07 | huber | 150 | 0.05 | 2 | 20 | 1 | 0.9 | NA | 42 | 2.7032e+06 | 0.005 |
| monthly_backtest_2023-07 | development | residual_correction | GBR-05 | huber | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 2.52571e+06 | 0.005 |
| monthly_backtest_2023-08 | development | direct_target_prediction | GBR-07 | huber | 150 | 0.05 | 2 | 20 | 1 | 0.9 | NA | 42 | 3.54773e+06 | 0.005 |
| monthly_backtest_2023-08 | development | residual_correction | GBR-07 | huber | 150 | 0.05 | 2 | 20 | 1 | 0.9 | NA | 42 | 3.35427e+06 | 0.005 |
| monthly_backtest_2023-09 | development | direct_target_prediction | GBR-07 | huber | 150 | 0.05 | 2 | 20 | 1 | 0.9 | NA | 42 | 4.80509e+06 | 0.005 |
| monthly_backtest_2023-09 | development | residual_correction | GBR-07 | huber | 150 | 0.05 | 2 | 20 | 1 | 0.9 | NA | 42 | 4.69499e+06 | 0.005 |
| monthly_backtest_2023-10 | development | direct_target_prediction | GBR-08 | huber | 250 | 0.05 | 3 | 20 | 0.8 | 0.9 | NA | 42 | 3.83088e+06 | 0.005 |
| monthly_backtest_2023-10 | development | residual_correction | GBR-01 | squared_error | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 3.90616e+06 | 0.005 |
| monthly_backtest_2023-11 | development | direct_target_prediction | GBR-08 | huber | 250 | 0.05 | 3 | 20 | 0.8 | 0.9 | NA | 42 | 2.622e+06 | 0.005 |
| monthly_backtest_2023-11 | development | residual_correction | GBR-01 | squared_error | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 2.93921e+06 | 0.005 |
| monthly_backtest_2023-12 | development | direct_target_prediction | GBR-08 | huber | 250 | 0.05 | 3 | 20 | 0.8 | 0.9 | NA | 42 | 1.74532e+06 | 0.005 |
| monthly_backtest_2023-12 | development | residual_correction | GBR-03 | squared_error | 150 | 0.05 | 2 | 20 | 1 | 0.9 | NA | 42 | 1.77839e+06 | 0.005 |
| monthly_backtest_2024-01 | development | direct_target_prediction | GBR-06 | huber | 250 | 0.03 | 2 | 20 | 0.8 | 0.9 | NA | 42 | 3.19631e+06 | 0.005 |
| monthly_backtest_2024-01 | development | residual_correction | GBR-08 | huber | 250 | 0.05 | 3 | 20 | 0.8 | 0.9 | NA | 42 | 2.88102e+06 | 0.005 |
| monthly_backtest_2024-02 | development | direct_target_prediction | GBR-01 | squared_error | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 3.52098e+06 | 0.005 |
| monthly_backtest_2024-02 | development | residual_correction | GBR-01 | squared_error | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 3.47404e+06 | 0.005 |
| monthly_backtest_2024-03 | development | direct_target_prediction | GBR-01 | squared_error | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 4.20785e+06 | 0.005 |
| monthly_backtest_2024-03 | development | residual_correction | GBR-01 | squared_error | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 4.13909e+06 | 0.005 |
| monthly_backtest_2024-04 | development | direct_target_prediction | GBR-06 | huber | 250 | 0.03 | 2 | 20 | 0.8 | 0.9 | NA | 42 | 3.79527e+06 | 0.005 |
| monthly_backtest_2024-04 | development | residual_correction | GBR-01 | squared_error | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 3.70097e+06 | 0.005 |
| monthly_backtest_2024-05 | development | direct_target_prediction | GBR-03 | squared_error | 150 | 0.05 | 2 | 20 | 1 | 0.9 | NA | 42 | 3.18482e+06 | 0.005 |
| monthly_backtest_2024-05 | development | residual_correction | GBR-05 | huber | 150 | 0.03 | 2 | 10 | 1 | 0.9 | NA | 42 | 3.32228e+06 | 0.005 |
| development_configuration_lock | development_configuration_lock | direct_target_prediction | GBR-06 | huber | 250 | 0.03 | 2 | 20 | 0.8 | 0.9 | NA | 42 | 2.25321e+06 | 0.005 |
| development_configuration_lock | development_configuration_lock | residual_correction | GBR-06 | huber | 250 | 0.03 | 2 | 20 | 0.8 | 0.9 | NA | 42 | 2.58834e+06 | 0.005 |

## Summary Metrics

| Scope | Model | Rows | MAE (million) | RMSE (million) | MAPE | WAPE | Mean error (million) | R² | MAPE rows | Zero actuals excluded | Negative predictions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | Linear Regression | 366 | 3.312 | 4.810 | 3.407% | 3.469% | -0.032 | 0.9479 | 366 | 0 | 0 |
| development | Local Linear Trend — 7 Days | 366 | 6.026 | 8.154 | 6.233% | 6.311% | 0.027 | 0.8503 | 366 | 0 | 0 |
| development | Local Linear Trend — 30 Days | 366 | 9.505 | 13.240 | 9.670% | 9.956% | 0.062 | 0.6053 | 366 | 0 | 0 |
| development | Direct Gradient Boosting | 366 | 3.485 | 5.039 | 3.485% | 3.650% | -0.041 | 0.9428 | 366 | 0 | 0 |
| development | Trend + Residual Gradient Boosting | 366 | 3.469 | 4.908 | 3.575% | 3.633% | 0.162 | 0.9458 | 366 | 0 | 0 |
| reused_historical_audit | Linear Regression | 214 | 3.724 | 5.361 | 3.494% | 3.628% | -0.558 | 0.9562 | 214 | 0 | 0 |
| reused_historical_audit | Local Linear Trend — 7 Days | 214 | 6.238 | 8.508 | 6.085% | 6.078% | 0.039 | 0.8898 | 214 | 0 | 0 |
| reused_historical_audit | Local Linear Trend — 30 Days | 214 | 10.679 | 13.751 | 10.212% | 10.405% | 0.316 | 0.7122 | 214 | 0 | 0 |
| reused_historical_audit | Direct Gradient Boosting | 214 | 3.932 | 5.557 | 3.688% | 3.831% | -0.406 | 0.9530 | 214 | 0 | 0 |
| reused_historical_audit | Trend + Residual Gradient Boosting | 214 | 3.631 | 5.172 | 3.407% | 3.538% | -0.533 | 0.9593 | 214 | 0 | 0 |

MAE is the primary comparison metric. RMSE gives larger misses more weight.
MAPE excludes only zero actual values and reports the exclusions. WAPE is total
absolute error divided by total absolute actual consumption. Mean error is
prediction minus actual, so positive values indicate overprediction. R² may be
negative and does not by itself establish forecast quality.

## Research Acceptance

| rule | threshold | observed | passed | development_accepted | audit_safety_passed | conclusion |
| --- | --- | --- | --- | --- | --- | --- |
| pooled_development_mae_improvement | >=2.00% | -4.7317 | False | False | True | residual_challenger_not_supported |
| monthly_development_wins | >=7 | 3 | False | False | True | residual_challenger_not_supported |
| maximum_seasonal_mae_regression | <=10.00% | 8.08582 | True | False | True | residual_challenger_not_supported |
| absolute_bias_increase_raw_unit | <=250000 | 129,790 | True | False | True | residual_challenger_not_supported |
| deterministic_development_predictions | required | True | True | False | True | residual_challenger_not_supported |
| reused_historical_audit_safety_veto | finite and residual MAE no more than 10.00% worse than Linear | linear_mae=3723530.49686;residual_mae=3631143.6942;finite=True | True | False | True | residual_challenger_not_supported |

The table records development support and reused-audit safety separately. The
final research conclusion is `residual_challenger_supported` only when every
development rule and the audit safety veto pass. The audit cannot retune a
configuration or change any development metric.
This conclusion does not approve deployment. It does not replace the selected
operational model or authorize a model artifact change.

The `deterministic_development_predictions` rule is deliberately a
development-scope rule. Every development residual fit is repeated using that
development window's own selected configuration, and the final locked residual
configuration is additionally repeated on the last development window. The
reused-audit refit is not itself repeated as part of this rule; the audit
contributes only its separate finite-prediction and MAE safety veto.

## Residual and Context Diagnostics

### Residual diagnostics

| evaluation_scope | model | prediction_rows | residual_autocorrelation_lag_1 | residual_autocorrelation_lag_7 | overprediction_days | underprediction_days | mean_absolute_residual_raw_unit | residual_standard_deviation_raw_unit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | linear_reference | 366 | 0.0441046 | 0.205225 | 194 | 172 | 3.31206e+06 | 4.81633e+06 |
| development | trend_residual_gradient_boosting | 366 | 0.105238 | 0.199954 | 206 | 160 | 3.46877e+06 | 4.91216e+06 |

### Context metrics

| context_type | context_value | prediction_rows | linear_mae_raw_unit | residual_mae_raw_unit | mae_improvement_raw_unit | mae_improvement_percent | linear_wape_percent | residual_wape_percent | linear_mean_error_raw_unit | residual_mean_error_raw_unit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| calendar_month | 06-June | 30 | 3.85476e+06 | 3.85566e+06 | -896.591 | -0.0232593 | 3.97143 | 3.97236 | -2.12374e+06 | -2.25607e+06 |
| calendar_month | 07-July | 31 | 4.79358e+06 | 5.10256e+06 | -308,982 | -6.44574 | 4.23388 | 4.50678 | -2.10529e+06 | -2.44587e+06 |
| calendar_month | 08-August | 31 | 5.25694e+06 | 5.31728e+06 | -60,340.4 | -1.14782 | 5.6051 | 5.66944 | 871,751 | 1.08786e+06 |
| calendar_month | 09-September | 30 | 1.62845e+06 | 1.87111e+06 | -242,657 | -14.9011 | 2.49282 | 2.86427 | 962,372 | 1.34989e+06 |
| calendar_month | 10-October | 31 | 2.15948e+06 | 2.21159e+06 | -52,105.2 | -2.41285 | 2.75013 | 2.81649 | 95,517.7 | -24,737.9 |
| calendar_month | 11-November | 30 | 1.96726e+06 | 1.94871e+06 | 18,547.7 | 0.942822 | 2.12501 | 2.10498 | 727,249 | 736,501 |
| calendar_month | 12-December | 31 | 5.00445e+06 | 5.07014e+06 | -65,690.5 | -1.31264 | 4.37966 | 4.43715 | 860,765 | 903,064 |
| calendar_month | 01-January | 31 | 3.44161e+06 | 3.98006e+06 | -538,451 | -15.6453 | 3.11987 | 3.60799 | 2.04906e+06 | 2.3699e+06 |
| calendar_month | 02-February | 29 | 3.60712e+06 | 3.98301e+06 | -375,891 | -10.4208 | 3.01255 | 3.32648 | -1.08459e+06 | -2.25367e+06 |
| calendar_month | 03-March | 31 | 4.09344e+06 | 3.84133e+06 | 252,108 | 6.15882 | 3.93138 | 3.68926 | -1.7907e+06 | -364,795 |
| calendar_month | 04-April | 30 | 1.93223e+06 | 2.52888e+06 | -596,650 | -30.8788 | 2.26197 | 2.96044 | -393,781 | 1.31815e+06 |
| calendar_month | 05-May | 31 | 1.89972e+06 | 1.82973e+06 | 69,984.5 | 3.68394 | 2.6533 | 2.55555 | 1.45614e+06 | 1.38236e+06 |
| season | summer | 92 | 4.64357e+06 | 4.76831e+06 | -124,738 | -2.68625 | 4.57931 | 4.70232 | -1.10818e+06 | -1.19326e+06 |
| season | autumn | 91 | 1.92105e+06 | 2.01268e+06 | -91,632.4 | -4.76992 | 2.43772 | 2.55399 | 589,557 | 679,395 |
| season | winter | 91 | 4.02675e+06 | 4.35234e+06 | -325,596 | -8.08582 | 3.51183 | 3.79579 | 645,620 | 396,766 |
| season | spring | 92 | 2.64951e+06 | 2.73554e+06 | -86,028.7 | -3.24697 | 3.04313 | 3.14194 | -241,141 | 772,706 |
| actual_consumption_quartile | lowest_quartile | 91 | 1.97861e+06 | 2.15533e+06 | -176,712 | -8.93111 | 2.8736 | 3.13024 | 1.19345e+06 | 1.50646e+06 |
| actual_consumption_quartile | lower_middle_quartile | 92 | 2.94694e+06 | 3.07346e+06 | -126,525 | -4.29345 | 3.37709 | 3.52209 | -87,133.1 | 427,031 |
| actual_consumption_quartile | upper_middle_quartile | 91 | 3.77834e+06 | 3.87408e+06 | -95,739.5 | -2.53391 | 3.70978 | 3.80378 | 47,384.4 | 168,951 |
| actual_consumption_quartile | highest_quartile | 92 | 4.53491e+06 | 4.76236e+06 | -227,444 | -5.0154 | 3.66537 | 3.8492 | -1.26778e+06 | -1.44032e+06 |
| seven_day_trend_direction | rising | 170 | 3.52268e+06 | 3.72725e+06 | -204,572 | -5.80729 | 3.49435 | 3.69728 | 398,969 | 432,434 |
| seven_day_trend_direction | approximately_flat | 17 | 3.11559e+06 | 3.32689e+06 | -211,305 | -6.78217 | 3.65017 | 3.89773 | -487,083 | -537,537 |
| seven_day_trend_direction | falling | 179 | 3.13069e+06 | 3.23677e+06 | -106,083 | -3.38849 | 3.42626 | 3.54235 | -398,214 | -28,695.1 |

### Permutation importance

| architecture | feature | evaluated_folds | importance_mean_raw_unit | fold_std_raw_unit | importance_rank | scoring | random_state | repeat_count | interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct_target_prediction | consumption_lag_1 | 12 | 8.47364e+06 | 5.14948e+06 | 1 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | is_tuesday | 12 | 277,981 | 285,326 | 2 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | consumption_change_1d | 12 | 92,587.5 | 124,087 | 3 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | consumption_change_1_day | 12 | 87,439.5 | 85,246.9 | 4 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | consumption_change_7_days | 12 | 22,394.3 | 148,450 | 5 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | reporting_consumers_lag_1 | 12 | 22,322 | 24,647.4 | 6 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | consumption_slope_30_days | 12 | 14,043.7 | 55,869.4 | 7 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | consumption_lag_28 | 12 | 13,296.8 | 30,339.5 | 8 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | consumption_lag_7 | 12 | 12,845.3 | 102,061 | 9 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | consumption_rolling_median_30 | 12 | 11,529.6 | 18,553.6 | 10 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | day_of_year_sin_2 | 12 | 11,409.2 | 57,129.3 | 11 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | reporting_consumers_rolling_mean_7 | 12 | 6,118.36 | 26,324.6 | 12 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | is_wednesday | 12 | 6,029.82 | 17,052.7 | 13 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | consumption_rolling_median_7 | 12 | 2,998.02 | 51,756.2 | 14 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |
| direct_target_prediction | consumption_rolling_std_7 | 12 | 2,337.81 | 39,621.1 | 15 | negative_mean_absolute_error | 42 | 5 | direct_target_prediction_not_causal |

Permutation importance describes predictive reliance within this retrospective
experiment. It is not evidence of causality, and correlated predictors may
share or distort importance.

`importance_mean_raw_unit` is the mean across development folds of each fold's
own mean MAE increase. `fold_std_raw_unit` is the sample standard deviation of
those per-fold means across development folds, so it describes how stable a
predictor's measured reliance is from fold to fold. The within-fold
permutation-repeat standard deviation reported by scikit-learn is validated
internally but is not published here, so `repeat_count` records only how many
permutations were drawn inside each fold and is not the source of
`fold_std_raw_unit`.

### Paired block bootstrap

The manifest records a paired seven-day block bootstrap over the development
dates shared by both models. Its orientation is fixed:

`bootstrap_mae_difference_raw_unit` = mean residual-challenger absolute error
minus mean Linear-reference absolute error.

Negative values therefore favour the trend-residual challenger and positive
values favour Linear Regression. The interval is a descriptive uncertainty
diagnostic only: it does not enter tuning, configuration selection, or any
acceptance rule.

## Run Manifest

| Manifest field | Value |
| --- | --- |
| experiment_name | trend_residual_boosting_evaluation |
| experiment_status | comparative retrospective research experiment |
| input_filename | daily_forecasting_features.csv |
| input_sha256 | 108dcaabe0cde1f0e230c991c9b07e04711b727fd83fbcf022408fefab587954 |
| holiday_reference_filename | uzbekistan_public_holidays_2022_2025.csv |
| holiday_reference_sha256 | 2420dac86ed2325a0082f6e2450a77a5c598a43d099ec121ae3abed739f9995a |
| holiday_feature_rows_checked | 1096 |
| holiday_feature_mismatch_count | 0 |
| target | total_consumption_raw_unit |
| unit_description | raw meter units |
| prediction_horizon_days | 1 |
| forecast_mode | rolling_one_day_ahead |
| baseline_predictors | time_index,day_of_year_sin,day_of_year_cos,day_of_year_sin_2,day_of_year_cos_2,is_tuesday,is_wednesday,is_thursday,is_friday,is_saturday,is_sunday,is_public_holiday,is_religious_holiday,is_day_before_public_holiday,is_day_after_public_holiday,consumption_lag_1,consumption_lag_7,consumption_lag_14,consumption_lag_28,consumption_rolling_mean_7,consumption_rolling_mean_30,consumption_rolling_std_7,consumption_rolling_std_30,consumption_rolling_median_7,consumption_rolling_median_30,consumption_change_1d,consumption_same_week_change,consumption_recent_trend,reporting_consumers_lag_1,reporting_consumers_lag_7,reporting_consumers_rolling_mean_7,reporting_consumers_rolling_mean_30,reporting_consumers_recent_trend |
| trend_predictors | consumption_change_1_day,consumption_change_7_days,consumption_mean_gap_7_30,consumption_slope_7_days,consumption_slope_30_days |
| boosting_predictor_count | 38 |
| models | linear_reference,local_linear_trend_7,local_linear_trend_30,direct_gradient_boosting,trend_residual_gradient_boosting |
| search_configurations | 8 |
| reused_audit_fraction | 0.2 |
| development_rows | 852 |
| reused_audit_rows | 214 |
| seasonal_backtests | 12 |
| minimum_training_days | 365 |
| inner_validation_months | 3 |
| tie_tolerance_percent | 0.5 |
| minimum_mae_improvement_percent | 2 |
| minimum_monthly_wins | 7 |
| maximum_season_regression_percent | 10 |
| maximum_absolute_bias_increase_raw_unit | 250,000 |
| maximum_audit_regression_percent | 10 |
| trend_flat_threshold_rule | abs(consumption_slope_7_days) <= 0.001 * abs(consumption_rolling_mean_30) |
| bootstrap_iterations | 2000 |
| bootstrap_block_days | 7 |
| bootstrap_mae_difference_raw_unit | 156,717 |
| bootstrap_ci_lower_raw_unit | 46,736.1 |
| bootstrap_ci_upper_raw_unit | 288,847 |
| permutation_repeat_count | 5 |
| random_state | 42 |
| eligible_start_date | 2022-01-31 |
| eligible_end_date | 2024-12-31 |
| development_end_date | 2024-05-31 |
| reused_audit_start_date | 2024-06-01 |
| locked_direct_config | GBR-06 |
| locked_residual_config | GBR-06 |
| research_conclusion | residual_challenger_not_supported |
| deployment_artifact_changed | False |
| numpy_version | 2.5.1 |
| pandas_version | 3.0.3 |
| scikit_learn_version | 1.9.0 |

## Generated Outputs

- `trend_boosting_modeling_table.csv`
- `trend_boosting_search_space.csv`
- `trend_boosting_inner_windows.csv`
- `trend_boosting_inner_metrics.csv`
- `trend_boosting_outer_choices.csv`
- `trend_boosting_predictions.csv`
- `trend_boosting_fold_metrics.csv`
- `trend_boosting_summary_metrics.csv`
- `trend_boosting_acceptance.csv`
- `trend_boosting_residual_diagnostics.csv`
- `trend_boosting_context_metrics.csv`
- `trend_boosting_permutation_importance.csv`
- `trend_boosting_run_manifest.csv`
- `trend_boosting_reused_audit_forecast_vs_actual.png`
- `trend_boosting_development_mae_comparison.png`
- `trend_boosting_residual_comparison.png`

Under the default report root, the thirteen detailed aggregate CSVs remain
local and ignored by Git. A custom output directory needs its own ignore
review. The three privacy-safe figures may be reviewed and tracked under the
repository reporting convention. This phase produces no model binary.

## Limitations

- The physical meter unit remains unconfirmed, so values are labelled raw units.
- Daily targets are reconstructed by evenly allocating cumulative-reading
  intervals.
- Source ingestion and release timestamps are unavailable.
- This is a retrospective experiment.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- The search space is fixed and deliberately limited rather than exhaustive.
- No deployment artifact or operational prediction command is changed.
- Any forecasting-improvement claim must be supported by the recorded
  development acceptance evidence; it remains retrospective research and is
  not deployment approval.
- Permutation importance is associative and does not establish causality.
