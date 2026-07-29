# Classical Multi-Horizon Forecast Evaluation

## Experiment Metadata

- Evaluation date: `2026-07-27`
- Source commit: `9cb87a02e8cbcf9208f92c298737717b01916ee7`
- Source working tree: `clean`
- Input file: `daily_system_consumption.csv`
- Target unit: raw units; the physical meter unit remains unconfirmed

The reported results were produced from the committed source revision shown
above with a Git-verified clean working tree.

## Target and Horizons

At forecast origin **D**, the direct target at horizon **h** is total daily
system consumption on **D+h**. Supported horizons are **1, 3, 6, 7, 14, 30, 60 days**.
Each model generates one complete 60-day path, and the requested horizon values
are extracted from that path. This is direct daily multi-horizon evaluation,
not a monthly forecast and not the existing rolling next-seven-day total target.

## Fixed Research Models

1. **Previous-Day Persistence:** every step equals the last observation on D.
2. **Weekly Seasonal Persistence:** repeats the completed D-6 through D block;
   h=1 uses D-6, h=7 uses D, and the pattern repeats.
3. **ARIMA:** `order=(2, 1, 2)`, no seasonal component, `trend=None`,
   `enforce_stationarity=False`, and `enforce_invertibility=False`.
4. **Weekly SARIMA:** `order=(1, 1, 1)`,
   `seasonal_order=(1, 0, 1, 7)`, `trend=None`,
   `enforce_stationarity=False`, and `enforce_invertibility=False`.

The classical specifications are fixed for this research phase. There is no
order search, tuning, exogenous regression, or weather input.

## Chronological Evaluation Origins

The ordered daily series uses a 80% development period
and a 20% reused historical audit. Development origins are
the final 12 qualifying month ends, with at least
365 completed training days. Every development
origin requires its D+60 target to remain inside development. Reused-audit
origins begin on or after the chronological audit boundary and also require a
complete D+60 target. Dates are never shuffled.

| Scope | Origin | Forecast origin | Training start | Training end | Training rows | Maximum target date | Reused-audit start |
| --- | --- | --- | --- | --- | --- | --- | --- |
| development | 1 | 2023-03-31 | 2022-01-01 | 2023-03-31 | 455 | 2023-05-30 | 2024-05-26 |
| development | 2 | 2023-04-30 | 2022-01-01 | 2023-04-30 | 485 | 2023-06-29 | 2024-05-26 |
| development | 3 | 2023-05-31 | 2022-01-01 | 2023-05-31 | 516 | 2023-07-30 | 2024-05-26 |
| development | 4 | 2023-06-30 | 2022-01-01 | 2023-06-30 | 546 | 2023-08-29 | 2024-05-26 |
| development | 5 | 2023-07-31 | 2022-01-01 | 2023-07-31 | 577 | 2023-09-29 | 2024-05-26 |
| development | 6 | 2023-08-31 | 2022-01-01 | 2023-08-31 | 608 | 2023-10-30 | 2024-05-26 |
| development | 7 | 2023-09-30 | 2022-01-01 | 2023-09-30 | 638 | 2023-11-29 | 2024-05-26 |
| development | 8 | 2023-10-31 | 2022-01-01 | 2023-10-31 | 669 | 2023-12-30 | 2024-05-26 |
| development | 9 | 2023-11-30 | 2022-01-01 | 2023-11-30 | 699 | 2024-01-29 | 2024-05-26 |
| development | 10 | 2023-12-31 | 2022-01-01 | 2023-12-31 | 730 | 2024-02-29 | 2024-05-26 |
| development | 11 | 2024-01-31 | 2022-01-01 | 2024-01-31 | 761 | 2024-03-31 | 2024-05-26 |
| development | 12 | 2024-02-29 | 2022-01-01 | 2024-02-29 | 790 | 2024-04-29 | 2024-05-26 |
| reused_historical_audit | 1 | 2024-05-31 | 2022-01-01 | 2024-05-31 | 882 | 2024-07-30 | 2024-05-26 |
| reused_historical_audit | 2 | 2024-06-30 | 2022-01-01 | 2024-06-30 | 912 | 2024-08-29 | 2024-05-26 |
| reused_historical_audit | 3 | 2024-07-31 | 2022-01-01 | 2024-07-31 | 943 | 2024-09-29 | 2024-05-26 |
| reused_historical_audit | 4 | 2024-08-31 | 2022-01-01 | 2024-08-31 | 974 | 2024-10-30 | 2024-05-26 |
| reused_historical_audit | 5 | 2024-09-30 | 2022-01-01 | 2024-09-30 | 1004 | 2024-11-29 | 2024-05-26 |
| reused_historical_audit | 6 | 2024-10-31 | 2022-01-01 | 2024-10-31 | 1035 | 2024-12-30 | 2024-05-26 |

## Leakage Controls

- Training ends on D for every origin.
- No observation after D is passed to persistence history or model fitting.
- Each ARIMA/SARIMA model is instantiated and fitted once per origin, then
  forecasts the complete 60-step path.
- The stored horizon-h prediction corresponds exactly to D+h.
- Actual values are joined only after predictions are generated.
- All four models use identical origins and horizons.

## Metrics

- **MAE:** mean absolute forecast error.
- **RMSE:** square root of mean squared forecast error.
- **MAPE:** mean absolute percentage error, excluding only zero actuals and
  recording the excluded-row count.
- **WAPE:** sum of absolute errors divided by the sum of absolute actuals.
- **Mean error:** prediction minus actual; positive values mean overprediction.
- **R²:** `sklearn.metrics.r2_score` for each scope/model/horizon group. R² may
  be negative, and a high R² alone does not prove forecast quality. It can be
  unstable when only a few forecast origins are available.

## Horizon Results

MAE, RMSE, and mean error are shown in million raw units. These tables are
rendered from the in-memory evaluation artifacts.

| Scope | Model | h | Origins | MAE (million) | RMSE (million) | MAPE | WAPE | Mean error (million) | R² | MAPE rows | Zero actuals excluded | Negative predictions | Fit warnings | Nonconverged fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | Previous-Day Persistence | 1 | 12 | 2.422 | 3.147 | 2.735% | 2.670% | -1.577 | 0.9824 | 12 | 0 | 0 | 0 | 0 |
| development | Previous-Day Persistence | 3 | 12 | 5.536 | 7.025 | 5.851% | 5.930% | -4.206 | 0.9136 | 12 | 0 | 0 | 0 | 0 |
| development | Previous-Day Persistence | 6 | 12 | 8.489 | 10.476 | 8.952% | 9.212% | -3.011 | 0.7358 | 12 | 0 | 0 | 0 | 0 |
| development | Previous-Day Persistence | 7 | 12 | 10.309 | 14.307 | 11.082% | 11.600% | 0.267 | 0.2408 | 12 | 0 | 0 | 0 | 0 |
| development | Previous-Day Persistence | 14 | 12 | 21.947 | 29.417 | 20.581% | 22.782% | -7.202 | -0.4393 | 12 | 0 | 0 | 0 | 0 |
| development | Previous-Day Persistence | 30 | 12 | 18.841 | 27.519 | 21.788% | 20.631% | -2.190 | -0.3796 | 12 | 0 | 0 | 0 | 0 |
| development | Previous-Day Persistence | 60 | 12 | 29.226 | 35.435 | 32.623% | 31.107% | -4.816 | -1.4612 | 12 | 0 | 0 | 0 | 0 |
| development | Weekly Seasonal Persistence | 1 | 12 | 9.023 | 12.048 | 11.325% | 9.947% | 3.258 | 0.7417 | 12 | 0 | 0 | 0 | 0 |
| development | Weekly Seasonal Persistence | 3 | 12 | 9.356 | 11.900 | 10.849% | 10.024% | 0.178 | 0.7520 | 12 | 0 | 0 | 0 | 0 |
| development | Weekly Seasonal Persistence | 6 | 12 | 6.900 | 8.854 | 7.267% | 7.488% | -2.286 | 0.8112 | 12 | 0 | 0 | 0 | 0 |
| development | Weekly Seasonal Persistence | 7 | 12 | 10.309 | 14.307 | 11.082% | 11.600% | 0.267 | 0.2408 | 12 | 0 | 0 | 0 | 0 |
| development | Weekly Seasonal Persistence | 14 | 12 | 21.947 | 29.417 | 20.581% | 22.782% | -7.202 | -0.4393 | 12 | 0 | 0 | 0 | 0 |
| development | Weekly Seasonal Persistence | 30 | 12 | 21.686 | 27.108 | 25.792% | 23.745% | 0.917 | -0.3386 | 12 | 0 | 0 | 0 | 0 |
| development | Weekly Seasonal Persistence | 60 | 12 | 31.778 | 38.146 | 35.466% | 33.824% | -2.562 | -1.8522 | 12 | 0 | 0 | 0 | 0 |
| development | ARIMA (2, 1, 2) | 1 | 12 | 2.596 | 3.490 | 2.866% | 2.862% | -1.688 | 0.9783 | 12 | 0 | 0 | 12 | 0 |
| development | ARIMA (2, 1, 2) | 3 | 12 | 5.559 | 7.148 | 5.911% | 5.955% | -4.179 | 0.9105 | 12 | 0 | 0 | 12 | 0 |
| development | ARIMA (2, 1, 2) | 6 | 12 | 8.297 | 10.087 | 8.987% | 9.004% | -2.838 | 0.7550 | 12 | 0 | 0 | 12 | 0 |
| development | ARIMA (2, 1, 2) | 7 | 12 | 9.781 | 13.397 | 10.517% | 11.006% | 0.469 | 0.3343 | 12 | 0 | 0 | 12 | 0 |
| development | ARIMA (2, 1, 2) | 14 | 12 | 21.131 | 28.193 | 19.771% | 21.934% | -6.797 | -0.3220 | 12 | 0 | 0 | 12 | 0 |
| development | ARIMA (2, 1, 2) | 30 | 12 | 17.908 | 25.710 | 20.668% | 19.609% | -1.804 | -0.2041 | 12 | 0 | 0 | 12 | 0 |
| development | ARIMA (2, 1, 2) | 60 | 12 | 28.832 | 34.624 | 32.218% | 30.689% | -4.428 | -1.3497 | 12 | 0 | 0 | 12 | 0 |
| development | Weekly SARIMA | 1 | 12 | 2.705 | 3.507 | 2.831% | 2.981% | -1.432 | 0.9781 | 12 | 0 | 0 | 12 | 0 |
| development | Weekly SARIMA | 3 | 12 | 4.794 | 6.418 | 5.103% | 5.136% | -3.939 | 0.9279 | 12 | 0 | 0 | 12 | 0 |
| development | Weekly SARIMA | 6 | 12 | 8.432 | 10.330 | 9.013% | 9.151% | -3.531 | 0.7430 | 12 | 0 | 0 | 12 | 0 |
| development | Weekly SARIMA | 7 | 12 | 10.806 | 14.542 | 11.636% | 12.159% | 0.162 | 0.2156 | 12 | 0 | 0 | 12 | 0 |
| development | Weekly SARIMA | 14 | 12 | 22.598 | 29.628 | 21.307% | 23.457% | -6.929 | -0.4600 | 12 | 0 | 0 | 12 | 0 |
| development | Weekly SARIMA | 30 | 12 | 19.495 | 27.511 | 22.990% | 21.347% | -1.141 | -0.3788 | 12 | 0 | 0 | 12 | 0 |
| development | Weekly SARIMA | 60 | 12 | 31.515 | 37.538 | 36.388% | 33.544% | -1.643 | -1.7620 | 12 | 0 | 0 | 12 | 0 |
| reused_historical_audit | Previous-Day Persistence | 1 | 6 | 3.097 | 5.147 | 3.065% | 3.288% | 2.540 | 0.9563 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Previous-Day Persistence | 3 | 6 | 9.120 | 16.376 | 9.975% | 9.950% | 5.078 | 0.4318 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Previous-Day Persistence | 6 | 6 | 8.650 | 13.835 | 9.361% | 9.630% | 6.913 | 0.5732 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Previous-Day Persistence | 7 | 6 | 7.442 | 12.147 | 8.021% | 8.017% | 3.912 | 0.6692 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Previous-Day Persistence | 14 | 6 | 12.783 | 18.643 | 13.592% | 13.404% | 1.370 | -0.0748 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Previous-Day Persistence | 30 | 6 | 31.595 | 39.924 | 31.839% | 30.631% | -6.412 | -1.3735 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Previous-Day Persistence | 60 | 6 | 44.336 | 47.913 | 49.383% | 43.509% | -5.164 | -2.5324 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Weekly Seasonal Persistence | 1 | 6 | 6.021 | 8.528 | 6.794% | 6.392% | 0.139 | 0.8799 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Weekly Seasonal Persistence | 3 | 6 | 8.915 | 10.004 | 9.238% | 9.726% | 2.261 | 0.7879 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Weekly Seasonal Persistence | 6 | 6 | 11.087 | 15.718 | 11.560% | 12.343% | 7.873 | 0.4491 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Weekly Seasonal Persistence | 7 | 6 | 7.442 | 12.147 | 8.021% | 8.017% | 3.912 | 0.6692 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Weekly Seasonal Persistence | 14 | 6 | 12.783 | 18.643 | 13.592% | 13.404% | 1.370 | -0.0748 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Weekly Seasonal Persistence | 30 | 6 | 32.915 | 41.965 | 34.066% | 31.911% | -7.680 | -1.6225 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | Weekly Seasonal Persistence | 60 | 6 | 47.639 | 50.445 | 53.197% | 46.751% | -5.498 | -2.9156 | 6 | 0 | 0 | 0 | 0 |
| reused_historical_audit | ARIMA (2, 1, 2) | 1 | 6 | 3.725 | 5.349 | 3.671% | 3.955% | 2.468 | 0.9527 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | ARIMA (2, 1, 2) | 3 | 6 | 9.819 | 15.614 | 10.590% | 10.713% | 4.318 | 0.4834 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | ARIMA (2, 1, 2) | 6 | 6 | 9.171 | 13.408 | 9.798% | 10.210% | 5.945 | 0.5992 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | ARIMA (2, 1, 2) | 7 | 6 | 7.960 | 11.895 | 8.433% | 8.576% | 3.125 | 0.6828 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | ARIMA (2, 1, 2) | 14 | 6 | 12.722 | 18.059 | 13.536% | 13.340% | 0.698 | -0.0084 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | ARIMA (2, 1, 2) | 30 | 6 | 30.274 | 38.798 | 30.271% | 29.350% | -7.056 | -1.2415 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | ARIMA (2, 1, 2) | 60 | 6 | 43.236 | 46.607 | 47.901% | 42.429% | -5.806 | -2.3425 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | Weekly SARIMA | 1 | 6 | 3.270 | 5.821 | 2.991% | 3.471% | 2.460 | 0.9440 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | Weekly SARIMA | 3 | 6 | 7.659 | 14.898 | 8.156% | 8.356% | 4.644 | 0.5297 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | Weekly SARIMA | 6 | 6 | 8.480 | 13.221 | 9.158% | 9.441% | 5.963 | 0.6103 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | Weekly SARIMA | 7 | 6 | 7.768 | 12.239 | 8.273% | 8.368% | 3.591 | 0.6641 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | Weekly SARIMA | 14 | 6 | 12.970 | 19.158 | 13.740% | 13.600% | 1.222 | -0.1349 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | Weekly SARIMA | 30 | 6 | 33.370 | 41.449 | 33.527% | 32.352% | -6.077 | -1.5583 | 6 | 0 | 0 | 6 | 0 |
| reused_historical_audit | Weekly SARIMA | 60 | 6 | 47.701 | 52.559 | 53.744% | 46.811% | -4.213 | -3.2507 | 6 | 0 | 0 | 6 | 0 |

## Interpretation

D+1 is the strongest horizon in the aggregate development results. D+3 to D+7
forecasts are progressively less reliable than D+1. They may remain useful as
short-range research estimates, but uncertainty and error increase with
horizon. This does not claim strict monotonic degradation for every model or
every audit origin.

Fixed-origin D+14 to D+60 forecasts are weak. No model dominates every horizon,
and negative long-horizon R-squared results remain visible. These fixed-origin
paths must not be confused with rolling one-day operation.

## Run Manifest

| Manifest field | Value |
| --- | --- |
| target | total_consumption_raw_unit |
| unit_description | raw meter units |
| forecast_mode | direct_multi_horizon_daily |
| horizons | 1,3,6,7,14,30,60 |
| maximum_horizon_days | 60 |
| reused_audit_fraction | 0.2 |
| development_rows | 876 |
| reused_audit_rows | 220 |
| development_origin_count | 12 |
| reused_audit_origin_count | 6 |
| minimum_training_days | 365 |
| data_start_date | 2022-01-01 |
| data_end_date | 2024-12-31 |
| development_end_date | 2024-05-25 |
| reused_audit_start_date | 2024-05-26 |
| representative_development_origin | 2024-02-29 |
| representative_reused_audit_origin | 2024-10-31 |
| models | previous_day_persistence,weekly_seasonal_persistence,arima,sarima_weekly |
| arima_order | (2, 1, 2) |
| sarima_weekly_order | (1, 1, 1) x (1, 0, 1, 7) |
| statsmodels_version | 0.14.6 |

## Generated Outputs

- `classical_evaluation_origins.csv`
- `classical_predictions.csv`
- `classical_origin_metrics.csv`
- `classical_horizon_metrics.csv`
- `classical_representative_paths.csv`
- `classical_fit_diagnostics.csv`
- `classical_run_manifest.csv`
- `horizon_mae_curve.png`
- `horizon_wape_curve.png`
- `development_forecast_vs_actual_60d.png`
- `reused_audit_forecast_vs_actual_60d.png`

## Limitations

- The physical meter unit remains unconfirmed, so values are labelled raw units.
- Daily targets are reconstructed by allocating cumulative-reading intervals.
- Source ingestion and release timestamps are unavailable.
- ARIMA and SARIMA orders are fixed research specifications, not optimized.
- Weekly seasonality is an assumed research baseline, not a proven mechanism.
- R² can be unstable when calculated from few forecast origins.
- Long-horizon forecast errors are correlated because target dates and training
  histories overlap.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- This retrospective experiment does not create an operational 2025 accuracy
  claim.
