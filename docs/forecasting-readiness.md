# Forecasting Dataset Handoff

The feature-engineering stage is complete when `energy-analysis` creates these files:

- `daily_forecasting_features.csv` for feature review, diagnostics, and optional experiments.
- `baseline_training_dataset.csv` for the first regression baseline.

## Prediction Contract

- Target: `total_consumption_raw_unit`, a continuous daily system-consumption value.
- Prediction horizon: one day ahead.
- Baseline model family: linear regression or regularized linear regression.
- Split method: chronological only. Never randomly shuffle daily rows.
- Date handling: use `date` to split and evaluate; do not pass the raw date string to the model.
- Predictors: import `BASELINE_PREDICTOR_COLUMNS` from `energy_analysis.forecasting`. Do not infer predictors by selecting every numeric column.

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

The full feature table also includes optional 2-, 3-, 30-, and 365-day lags plus rolling minima and maxima. They are leakage-safe but excluded from the conservative baseline to reduce redundancy and preserve more complete training rows.

## Excluded Inputs

- Same-day consumption, reporting counts, and quality flags
- Current-inclusive EDA rolling averages and centered anomaly fields
- Consumer segments calculated from the full observation period
- Same-day observed weather

Weather should be added only after confirming the station/location, source, and which forecast values would be available at prediction time. Consumer segments require training-period-only recalculation before predictive use.

## Next Modeling Step

When model training begins, use an earlier period for training and a later period for validation, keep the final period untouched for testing, fit preprocessing only on the training period, and compare against a simple persistence forecast such as the previous day or previous week. No model is trained by the current pipeline.
