# Forecasting Dataset Handoff

The feature-engineering stage is complete when `energy-analysis` creates these files:

- `daily_forecasting_features.csv` for feature review, diagnostics, and optional experiments.
- `baseline_training_dataset.csv` for the first regression baseline.
- `weather_augmented_training_dataset.csv` for the controlled baseline-plus-weather comparison; it has headers and no rows when weather is unavailable.

## Prediction Contract

- Target: `total_consumption_raw_unit`, a continuous daily system-consumption value.
- Prediction horizon: one day ahead.
- Baseline model family: linear regression or regularized linear regression.
- Split method: chronological only. Never randomly shuffle daily rows.
- Date handling: use `date` to split and evaluate; do not pass the raw date string to the model.
- Predictors: import `BASELINE_PREDICTOR_COLUMNS` for the baseline or `WEATHER_AUGMENTED_PREDICTOR_COLUMNS` for the temperature experiment. Do not infer predictors by selecting every numeric column.

## Baseline Feature Groups

| Group | What it captures |
|---|---|
| Time and season | Linear trend plus two annual sine/cosine harmonics |
| Weekly calendar | Tuesday-Sunday indicators; Monday is the reference |
| Holidays | Public holiday, religious holiday, and adjacent-day flags |
| Recent demand | 1-, 7-, 14-, and 28-day lags |
| Local behavior | Prior 7/30-day means, standard deviations, and medians |
| Direction | Prior-day change, same-week change, and 7-day versus 30-day trend |
| Reporting history | Prior reporting counts, rolling means, and reporting trend |

The full feature table also includes optional 2-, 3-, 30-, and 365-day lags plus rolling minima and maxima. They are leakage-safe but excluded from the conservative baseline to reduce redundancy and preserve more complete training rows. Its schema always includes one-day and seven-day observed average-temperature lags, prior-day heating/cooling degrees, one-day and seven-day temperature-extreme intensity lags, and a complete prior-seven-day intensity mean; these fields are populated when weather is available. They are excluded from `BASELINE_PREDICTOR_COLUMNS`, so they do not change the baseline table's row or predictor contract. `has_complete_past_weather_features` identifies dates with all seven optional weather-history values.

The generic calendar, holiday, consumption-history, and reporting-history
feature engineering was already complete before this EDA-driven addition. The
temperature fields improve the retrospective development comparison under the
same chronological windows. They remain research-only because the current
export does not prove operational availability at the forecast issue time.

`weather_augmented_training_dataset.csv` makes that comparison explicit. It
contains the same date, target, and 33 baseline predictors plus the seven
past-weather predictors. With the current complete weather series, it has the
same 1,066 dates as the baseline table, so row differences cannot distort the
comparison.

## Excluded Inputs

- Same-day consumption, reporting counts, and quality flags
- Current-inclusive EDA rolling averages and centered anomaly fields
- Consumer segments calculated from the full observation period
- Same-day observed weather

Lagged observed weather is included only as a retrospective, past-dated forecasting experiment. Its station/location and original source remain unconfirmed, and observed target-date weather is not a valid forecast-time input. Even the prior-day fields assume that the observation was finalized before the forecast issue cutoff; the current export has no observation-release timestamp with which to verify that operational assumption. Production same-day or future weather features require archived forecasts with explicit issue and valid times. Consumer segments require training-period-only recalculation before predictive use.

## Modeling Handoff

The baseline evaluation is implemented by `energy-train-baselines`. It uses
twelve monthly expanding-window backtests, a final ordered 20% holdout,
training-only preprocessing, and identical dates for weather-free and weather
comparisons. See [modeling-methods.md](modeling-methods.md) for the complete
contract. `energy-analysis` still performs preparation only and never trains a
model implicitly.

Controlled selection and final fitting are implemented by
`energy-select-model`. Nested evaluation of the additional gradient-boosting
family is implemented by `energy-train-stronger`. Its accepted winner or linear
fallback becomes the artifact consumed by `energy-predict-next-day`. See
[stronger-modeling.md](stronger-modeling.md).

## Next-Day Inference

`build_next_day_baseline_features` creates the weather-free predictor row for
the day immediately after the latest completed daily record. It requires at
least 30 complete history days and a complete statutory-holiday reference for
the target year. A parity test verifies that this inference path produces the
same values as the historical feature-building path for the same date.
