# Classical Multi-Horizon Forecasting

This phase evaluates fixed classical time-series models and persistence
benchmarks for direct daily system-consumption targets at several forecast
horizons. It is a retrospective research workflow and does not create an
operational future forecast.

## Prediction Contract

- Input: `data/processed/daily_system_consumption.csv`.
- Required columns: `date` and `total_consumption_raw_unit`.
- Forecast origin: date D, the final date included in model fitting.
- Direct target at horizon h: total system consumption on calendar date D + h.
- Supported horizons, in order: 1, 3, 6, 7, 14, 30, and 60 days.
- Maximum forecast path: 60 daily steps.
- Unit: raw units; the physical meter unit remains unconfirmed.

Every model produces one 60-step daily path from each forecast origin. The
stored prediction for horizon h is the path value for exactly D + h. Actual
values are joined only after the forecast path has been produced.

This contract differs from the weekly Phase W1 target. The weekly workflow
predicts one cumulative total for D + 1 through D + 7. The classical workflow
instead predicts the individual daily value on D + h and evaluates the seven
declared horizons separately. It is not a monthly, cumulative weekly, or annual
forecast.

## Input Validation

The evaluator uses only the two required system-series columns even when the
input contains additional fields. It rejects:

- missing required columns or an empty table;
- invalid, missing, timezone-aware, or time-bearing dates;
- duplicate, unordered, or nonconsecutive daily dates;
- nonnumeric target values, including booleans;
- missing, infinite, or negative target values.

Rows are never sorted, filled, clipped, or otherwise silently repaired.

## Chronological Origin Design

The first `floor(N * (1 - reused_audit_fraction))` daily rows form
`development`. The remaining ordered rows form the
`reused_historical_audit`. The default reused-audit fraction is 0.20.

Development forecast origins are calendar month-end dates. An origin qualifies
only when:

- at least 365 daily observations are available through D;
- all supported targets through D + 60 exist; and
- D + 60 is no later than the final development date.

The final twelve qualifying development month-end origins are selected by
default. Reused-audit origins are every qualifying calendar month end on or
after the reused-audit boundary whose D + 60 target remains within the
available series. The evaluator fails when it cannot form twelve development
origins or at least one reused-audit origin.

Training always starts at the beginning of the validated series and ends on D.
No value after D is passed to model fitting or to either persistence rule.
All four models use identical origins, horizons, and target dates. Dates are
never randomly shuffled.

The D + 60 development constraint is an explicit leakage boundary: no
development forecast is scored using a target from the reused historical audit.

## Fixed Models

The phase compares exactly four predeclared models.

### Previous-Day Persistence

`previous_day_persistence` uses the observation on D for every forecast step.
Its full 60-day forecast path is constant.

### Weekly Seasonal Persistence

`weekly_seasonal_persistence` repeats the final seven completed observations.
Step 1 uses D - 6, step 7 uses D, step 8 again uses D - 6, and step 14 uses D.
The pattern continues without reading any target after D.

### ARIMA

`arima` uses the modern `statsmodels.tsa.arima.model.ARIMA` interface with:

```text
order = (2, 1, 2)
seasonal_order = (0, 0, 0, 0)
trend = None
enforce_stationarity = False
enforce_invertibility = False
```

### Weekly SARIMA

`sarima_weekly` uses:

```text
order = (1, 1, 1)
seasonal_order = (1, 0, 1, 7)
trend = None
enforce_stationarity = False
enforce_invertibility = False
```

There are no exogenous regressors, parameter grids, automatic order selection,
or adjustments after results are observed. These are fixed research
specifications, not optimized orders.

Each ARIMA or SARIMA model is instantiated from the training observations for
one origin, fitted once, and used to forecast all 60 steps. Fitting and
numerical warnings are recorded rather than silently suppressed. A failed fit,
invalid forecast length, or nonfinite forecast stops evaluation with the model
and origin identified. Negative forecasts are retained and counted; they are
not clipped.

## Metrics

Signed error is prediction minus actual. Positive values mean overprediction
and negative values mean underprediction.

- MAE is the mean absolute error in raw units.
- RMSE is the square root of mean squared error in raw units.
- MAPE is the mean absolute percentage error over nonzero actual values.
- WAPE is total absolute error divided by total absolute actual consumption,
  multiplied by 100.
- Mean error is the average signed error in raw units.
- R-squared is calculated with `sklearn.metrics.r2_score`.

Zero actuals remain in MAE, RMSE, mean error, and R-squared. They are excluded
only from MAPE, and each metric row records the number used and excluded. A
metric group with all-zero actuals is rejected because neither MAPE nor WAPE
has a usable denominator. Negative R-squared values remain valid and are not
replaced with zero. R-squared is reported with its sample count and is not
treated as proof of forecast quality; it can be unstable when only a few
forecast origins are available.

Metrics are reported for every evaluation scope, model, and horizon. Fit
warning counts, nonconverged-fit counts, and negative-prediction counts are
reported alongside the forecast metrics.

## Forecast-versus-Actual Paths

Full D + 1 through D + 60 trajectories are retained for:

- the final development origin; and
- the final reused-audit origin.

Each trajectory contains the actual daily series and all four forecast paths.
These paths support visual explanation only and do not alter model
specifications, origin selection, or metrics.

## Command and Outputs

After the implementation is committed and the working tree is clean, the
official command is:

```bash
energy-evaluate-classical
```

The default report root is
`reports/generated/classical-multi-horizon/`, and the default experiment report
is `docs/experiments/classical-multi-horizon-evaluation.md`. The command writes:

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

The horizon curves show all seven horizons for all four models in development.
The two trajectory figures compare actual values with every full 60-day
forecast path. Figures use native Matplotlib output and deterministic project
styling.

The official command uses the shared Git provenance check. It requires a clean,
committed working tree and records the source commit and verified clean-tree
state before writing outputs. During implementation, tests use only synthetic
data and temporary output directories. The seven detailed CSVs remain local
and are ignored by Git. Privacy-safe figures and the populated experiment
Markdown are reviewed separately under the existing report conventions.

## Limitations

- The physical meter unit remains unconfirmed, so results remain labelled as
  raw units.
- Daily targets are reconstructed by evenly allocating cumulative-reading
  intervals.
- Source ingestion and release timestamps are unavailable, so full
  point-in-time target availability cannot be verified.
- ARIMA and SARIMA orders are fixed research specifications, not optimized
  orders.
- Weekly seasonality is assumed as a research baseline.
- R-squared can be unstable when calculated from few forecast origins.
- Long-horizon errors are correlated because target dates and expanding
  training histories overlap.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data is available.
- The experiment is retrospective and does not create an operational 2025
  accuracy claim.
- This phase does not include consumer-group forecasts, weather predictors,
  residual boosting, Prophet, parameter search, uncertainty intervals, or
  operational future prediction.
