# Retrospective Fixed-Segment Forecasting Evaluation

## Experiment Metadata

- Evaluation date: `2026-07-28`
- Source commit: `e4a7833fb90831856890daec6d7e6ece996ab95e`
- Source working tree: `clean`
- System input file: `daily_system_consumption.csv`
- Fixed-segment input file: `daily_consumption_by_segment.csv`
- Target unit: raw units; the physical meter unit remains unconfirmed
- Experiment status: retrospective fixed-segment forecasting experiment

The results were produced from the committed source revision shown above with a
Git-verified clean working tree. Inputs and outputs are aggregate; no consumer,
account, or meter identifiers are included in this report.

## Target and Fixed Segment Definition

At the end of date **D**, each series predicts aggregate daily consumption on
**D+1**. The four evaluated series are the whole system and the fixed
**Low use**, **Medium use**, and **High use** groups.

Segment membership comes from the repository's retrospective full-period
consumer-behaviour quartiles and is held fixed for this experiment. Because
those labels use full-period information, they are descriptive research groups,
not point-in-time-safe operational assignments.

The three group actual totals are checked against the whole-system actual total
on every date. Selected group forecasts are also summed and compared with the
separately selected direct system forecast; no reconciliation constraint forces
the two forecast methods to agree.

## Models, Predictors, and Selection

Every series is evaluated with the same three candidates:

1. **Previous-Day Persistence:** the D+1 forecast equals consumption on D.
2. **Linear Regression:** standardized training data and the fixed past-only
   univariate predictor contract.
3. **Ridge Regression:** the same standardized predictors with fixed
   `alpha=1.0`.

The exact ordered predictor contract is:

1. `time_index`
2. `annual_sin_1`
3. `annual_cos_1`
4. `annual_sin_2`
5. `annual_cos_2`
6. `weekday_tuesday`
7. `weekday_wednesday`
8. `weekday_thursday`
9. `weekday_friday`
10. `weekday_saturday`
11. `weekday_sunday`
12. `consumption_lag_1`
13. `consumption_lag_7`
14. `consumption_lag_14`
15. `consumption_lag_30`
16. `consumption_rolling_mean_7`
17. `consumption_rolling_std_7`
18. `consumption_rolling_mean_30`
19. `consumption_rolling_std_30`

These predictors contain only calendar terms and completed-history lags and
rolling statistics. They exclude target-day consumption, observed weather,
consumer identifiers, and full-period segment attributes. Models and scalers
are fitted on training rows only. Selection is performed independently for each
aggregate series using pooled development MAE. When Linear and Ridge MAE differ
by no more than 0.5%, Linear Regression is preferred for simplicity. If
Previous-Day Persistence has the lowest development MAE, the fixed baseline is
retained.

## Chronological Evaluation

The ordered eligible dates use a
80% development period and a
20% reused historical audit. Development
uses the final 12 complete monthly expanding windows,
with at least 365 training dates. All four series and
all three candidates use identical dates. Dates are never shuffled.

| Window | Scope | Train start | Train end | Test start | Test end | Training rows | Test rows |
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

The reused historical audit is retained for transparent comparison, but it has
already been used by earlier project phases and is not a fresh unseen test.

## Development Selection Results

MAE values are in million raw units. Candidate selection uses development MAE
only; the other metrics are supporting diagnostics.

| Series | Candidate | Role | Development MAE (million) | Development WAPE | Development R² | MAE rank | Selected | Selection reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Whole system | Previous-Day Persistence | fixed_baseline | 3.478 | 3.643% | 0.9405 | 3 | No |  |
| Whole system | Linear Regression | trained_candidate | 3.285 | 3.440% | 0.9487 | 1 | Yes | Linear and Ridge development MAE differed by no more than 0.5%; Linear Regression was preferred for simplicity. |
| Whole system | Ridge Regression | trained_candidate | 3.289 | 3.445% | 0.9485 | 2 | No |  |
| Low use | Previous-Day Persistence | fixed_baseline | 0.142 | 3.201% | 0.9174 | 3 | No |  |
| Low use | Linear Regression | trained_candidate | 0.133 | 3.011% | 0.9311 | 2 | Yes | Linear and Ridge development MAE differed by no more than 0.5%; Linear Regression was preferred for simplicity. |
| Low use | Ridge Regression | trained_candidate | 0.133 | 3.007% | 0.9309 | 1 | No |  |
| Medium use | Previous-Day Persistence | fixed_baseline | 1.544 | 4.071% | 0.9332 | 3 | No |  |
| Medium use | Linear Regression | trained_candidate | 1.458 | 3.844% | 0.9422 | 1 | Yes | Linear and Ridge development MAE differed by no more than 0.5%; Linear Regression was preferred for simplicity. |
| Medium use | Ridge Regression | trained_candidate | 1.460 | 3.850% | 0.9420 | 2 | No |  |
| High use | Previous-Day Persistence | fixed_baseline | 1.848 | 3.479% | 0.9497 | 3 | No |  |
| High use | Linear Regression | trained_candidate | 1.777 | 3.344% | 0.9558 | 1 | Yes | Linear and Ridge development MAE differed by no more than 0.5%; Linear Regression was preferred for simplicity. |
| High use | Ridge Regression | trained_candidate | 1.783 | 3.356% | 0.9556 | 2 | No |  |

## Selected-Series Results

| Scope | Series | Selected model | Rows | MAE (million) | RMSE (million) | MAPE | WAPE | Mean error (million) | R² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | Whole system | Linear Regression | 366 | 3.285 | 4.774 | 3.360% | 3.440% | 0.227 | 0.9487 |
| development | Low use | Linear Regression | 366 | 0.133 | 0.184 | 2.901% | 3.011% | -0.013 | 0.9311 |
| development | Medium use | Linear Regression | 366 | 1.458 | 2.134 | 3.739% | 3.844% | 0.127 | 0.9422 |
| development | High use | Linear Regression | 366 | 1.777 | 2.560 | 3.287% | 3.344% | 0.107 | 0.9558 |
| reused_historical_audit | Whole system | Linear Regression | 214 | 3.810 | 5.416 | 3.569% | 3.712% | -0.416 | 0.9554 |
| reused_historical_audit | Low use | Linear Regression | 214 | 0.201 | 0.277 | 3.496% | 3.667% | -0.112 | 0.9467 |
| reused_historical_audit | Medium use | Linear Regression | 214 | 1.706 | 2.416 | 3.830% | 4.034% | -0.277 | 0.9467 |
| reused_historical_audit | High use | Linear Regression | 214 | 2.003 | 2.936 | 3.550% | 3.652% | -0.069 | 0.9599 |

Raw MAE differs partly because the series have different scales. WAPE and MAPE
are scale-normalized supporting diagnostics. R² is relative to each series'
variance and is not directly commensurate across differently volatile groups.
Segment results remain retrospective because membership uses full-period
consumer behaviour.

## Direct-System vs Group-Sum Results

| Scope | Forecast method | Rows | MAE (million) | RMSE (million) | MAPE | WAPE | Mean error (million) | R² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | Direct system forecast | 366 | 3.285 | 4.774 | 3.360% | 3.440% | 0.227 | 0.9487 |
| development | Sum of selected group forecasts | 366 | 3.281 | 4.770 | 3.357% | 3.436% | 0.221 | 0.9488 |
| reused_historical_audit | Direct system forecast | 214 | 3.810 | 5.416 | 3.569% | 3.712% | -0.416 | 0.9554 |
| reused_historical_audit | Sum of selected group forecasts | 214 | 3.803 | 5.405 | 3.561% | 3.705% | -0.457 | 0.9555 |

In development, the group-sum MAE is approximately **0.12% lower** than the
direct-system MAE. In the reused historical audit, the group-sum MAE is
approximately **0.20% lower** than the direct-system MAE.

These relative differences provide no material aggregate accuracy improvement.
The retrospective groups add diagnostic value only; this evidence does not
justify replacing the direct system forecast. Because membership uses
full-period behaviour, the segmentation is not operational point-in-time safe.

## Metric Definitions

- **MAE:** mean absolute error.
- **RMSE:** square root of mean squared error.
- **MAPE:** mean absolute percentage error, excluding only zero actual values.
- **WAPE:** sum of absolute errors divided by sum of absolute actual values.
- **Mean error:** prediction minus actual; positive means overprediction.
- **R²:** `sklearn.metrics.r2_score`; it may be negative and does not by itself
  prove forecast quality.

## Run Manifest

| Manifest field | Value |
| --- | --- |
| experiment_name | retrospective_fixed_segment_forecasting |
| experiment_status | retrospective fixed-segment forecasting experiment |
| system_input_filename | daily_system_consumption.csv |
| segment_input_filename | daily_consumption_by_segment.csv |
| target | target_consumption_raw_unit |
| unit_description | raw meter units |
| prediction_horizon_days | 1 |
| forecast_mode | rolling_one_day_ahead |
| segment_definition | fixed_full_period_consumer_behavior |
| segment_labels | Low use,Medium use,High use |
| series | system,low_use,medium_use,high_use |
| models | previous_day_persistence,linear_regression,ridge_regression |
| predictors | time_index,annual_sin_1,annual_cos_1,annual_sin_2,annual_cos_2,weekday_tuesday,weekday_wednesday,weekday_thursday,weekday_friday,weekday_saturday,weekday_sunday,consumption_lag_1,consumption_lag_7,consumption_lag_14,consumption_lag_30,consumption_rolling_mean_7,consumption_rolling_std_7,consumption_rolling_mean_30,consumption_rolling_std_30 |
| predictor_count | 19 |
| selection_scope | pooled_development_mae_only |
| selection_metric | mae_raw_unit |
| linear_ridge_tolerance_percent | 0.5 |
| ridge_alpha | 1 |
| reused_audit_fraction | 0.2 |
| development_rows | 852 |
| development_end_date | 2024-05-31 |
| reused_audit_rows | 214 |
| seasonal_backtests | 12 |
| minimum_training_days | 365 |
| eligible_start_date | 2022-01-31 |
| eligible_end_date | 2024-12-31 |
| reused_audit_start_date | 2024-06-01 |
| selected_system_model | linear_regression |
| selected_low_use_model | linear_regression |
| selected_medium_use_model | linear_regression |
| selected_high_use_model | linear_regression |
| numpy_version | 2.5.1 |
| pandas_version | 3.0.3 |
| scikit_learn_version | 1.9.0 |

## Generated Outputs

- `group_forecasting_modeling_table.csv`
- `group_forecasting_evaluation_windows.csv`
- `group_forecasting_predictions.csv`
- `group_forecasting_fold_metrics.csv`
- `group_forecasting_summary_metrics.csv`
- `group_forecasting_selection.csv`
- `group_forecasting_selected_predictions.csv`
- `group_forecasting_selected_series_metrics.csv`
- `group_forecasting_system_comparison_predictions.csv`
- `group_forecasting_system_comparison_metrics.csv`
- `group_forecasting_run_manifest.csv`
- `group_reused_audit_forecast_vs_actual.png`
- `system_direct_vs_group_sum_reused_audit.png`
- `selected_series_wape_comparison.png`

The detailed aggregate CSVs are generated locally and remain ignored by Git.
The three privacy-safe figures may be reviewed and tracked under the repository
reporting convention.

## Limitations

- The physical meter unit remains unconfirmed, so values are labelled raw units.
- Daily targets are reconstructed by evenly allocating cumulative-reading
  intervals.
- Source ingestion and release timestamps are unavailable.
- Fixed Low/Medium/High membership is derived from full-period behaviour, so it
  is retrospective and not safe for operational point-in-time assignment.
- Historical point-in-time membership snapshots are unavailable.
- This experiment evaluates aggregate fixed segments only; it does not produce
  or report consumer-level forecasts.
- Raw-unit MAE is scale-dependent, so values are not directly comparable across
  series with materially different consumption scales.
- Independently selected series may use different model families.
- Group membership and forecast differences are associative descriptions, not
  causal or fairness conclusions.
- The direct system forecast and sum of selected group forecasts are not
  constrained to reconcile.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- Weather is excluded, and this retrospective experiment does not establish
  operational future accuracy.
