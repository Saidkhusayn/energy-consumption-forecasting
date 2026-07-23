# Baseline Modeling Methods

This document defines the first daily model evaluation. Change the split,
predictors, metrics, or model settings only together with focused tests.

## Prediction Contract

- Target: `total_consumption_raw_unit` in unconfirmed raw meter units.
- Task: regression.
- Horizon: one calendar day ahead.
- Mode: rolling one-day-ahead prediction.
- Known history: shifted target, reporting, and optional observed-weather values
  from dates before the target date.
- Known calendar: date-derived weekday, annual cycle, and reviewed holiday flags.

This is not a recursive forecast made once for every remaining date. For each
target date, the previous completed day may be used as history. The evaluation
remains retrospective because target and weather release timestamps are absent.

## Leakage Controls

- Training tables must exactly match the explicit predictor contracts.
- Dates must be unique, increasing, and form a complete daily timeline.
- Rows are never shuffled.
- Every training date is earlier than its corresponding validation/test dates.
- `StandardScaler` and each regression model are fitted on training rows only.
- Same-day target, reporting diagnostics, observed weather, centered anomaly
  fields, current-inclusive EDA trends, and full-period consumer segments are
  excluded.
- Baseline and weather-augmented tables must have identical dates and targets.

Changing a test target cannot change its prediction because labels are not used
while fitting or predicting that evaluation window.

## 80/20 Holdout

The ordered training table is split by row position:

| Partition | Dates | Rows | Purpose |
|---|---|---:|---|
| Development | 2022-01-31 to 2024-05-31 | 852 | Monthly backtesting and comparison |
| Final holdout | 2024-06-01 to 2024-12-31 | 214 | Final chronological audit |

The development boundary uses `floor(0.8 * row_count)`. The holdout is evaluated
after the model set and fixed ridge parameter have been declared. Holdout
results must not be used to repeatedly redesign the same models.

## Monthly Backtests

The development period uses twelve expanding-window validation folds. Each
model trains on all available earlier rows and predicts one complete month from
June 2023 through May 2024. This covers every calendar month and all four
project seasons while preserving time order.

The model is not refitted within a validation month. Lagged target values from
earlier days in that month are valid only under the rolling one-day-ahead
contract: those prior days have completed before the next forecast is issued.

The month is an evaluation container, not the forecast frequency. Every test
date receives its own daily prediction. Monthly and seasonal results aggregate
those daily errors to show when model performance changes.

## Models

- Previous-day persistence: `consumption_lag_1`.
- Previous-week persistence: `consumption_lag_7`.
- Ordinary least squares with training-only standardization.
- Ridge regression with training-only standardization and predeclared
  `alpha=1.0`.

Linear and ridge regressions are evaluated with the 33-feature weather-free
contract and the 40-feature weather-augmented contract. No broad hyperparameter
search is performed in this baseline phase.

## Weather Interpretation

The weather experiment uses only one-day, seven-day, and trailing historical
weather fields. Realized weather for the target date is never a predictor in a
backtest or holdout row.

This addresses the manager's warning: a future target day's realized weather is
unknown when forecasting. Previous observed weather may be usable, but the
current export cannot prove it was finalized before the forecast cutoff. The
weather model therefore remains a retrospective research comparison. A future
operational weather model requires archived forecasts with issue and valid
times.

## Metrics and Outputs

- MAE in raw units is the primary metric.
- RMSE in raw units emphasizes larger misses.
- WAPE expresses total absolute error relative to total actual consumption.
- Mean error measures directional bias.
- R-squared is diagnostic and may be negative for weak models.

`energy-train-baselines` writes one versioned run directory under
`reports/generated/baseline-modeling/`. Its `artifacts/` subdirectory contains
exact windows, predictions, fold metrics, pooled summary metrics, month/season
metrics, and the run manifest. The same run directory contains a plain-language
Markdown summary, simplified tables, and four PNG figures. Fitted estimators are
not persisted in this phase.

There is no 2025 target, so 2025 predictions cannot be scored and are not test
evidence. The last verified accuracy period remains the 2024 holdout.

## Controlled Model Selection

`energy-select-model` repeats the same twelve development windows for the
baseline candidates and one fixed histogram gradient boosting candidate. It
selects only among trained weather-free models using pooled development MAE.
Persistence is a benchmark, and historical-weather candidates are reported but
cannot be selected.

After selection, only the fixed winner and previous-day benchmark are evaluated
on the final holdout. The selected estimator is then retrained on every eligible
row and saved with its explicit inference contract. Full settings and operating
instructions are in [operational-forecasting.md](operational-forecasting.md).

## Stronger Model Phase

`energy-train-stronger` adds one `GradientBoostingRegressor` family without
changing the chronological partition or predictor contract. Eight fixed
configurations are tuned using three inner monthly windows inside each of the
twelve outer development folds. Outer predictions therefore measure the full
tuning procedure rather than a configuration chosen on the same month.

Promotion requires every predeclared development rule to pass. The historical
June-December 2024 holdout is labeled as a reused audit because it was already
opened during baseline work. It may veto a serious regression but cannot be
used to add or retune configurations. Full settings, thresholds, current
results, and limitations are in
[stronger-modeling.md](stronger-modeling.md).
