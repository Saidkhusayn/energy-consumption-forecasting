# Operational Next-Day Forecasting

This document describes the selected model, when a prediction may be issued,
and how to reproduce the complete selection evidence.

## Current Decision

- Selected model: standardized linear regression.
- Feature contract: the 33 weather-free `BASELINE_PREDICTOR_COLUMNS`.
- Selection evidence: twelve expanding monthly development backtests.
- Primary selection metric: pooled development MAE.
- Final audit: the fixed selected model evaluated once on the chronological 20%
  holdout.
- Final fit: all 1,066 eligible rows through 2024-12-31.

The later nested stronger-model phase tested eight fixed
`GradientBoostingRegressor` configurations. Its locked challenger was 2.02%
worse than linear regression on pooled development MAE, won 5 of 12 months, and
failed four promotion rules. Linear regression therefore remains the current
operational model. See [stronger-modeling.md](stronger-modeling.md).

Histogram gradient boosting was the single predeclared nonlinear candidate. It
used `learning_rate=0.05`, `max_iter=200`, `max_leaf_nodes=15`,
`min_samples_leaf=20`, `l2_regularization=1.0`, `random_state=42`, and disabled
early stopping. Disabling early stopping prevents an internal random validation
split. Its development MAE was worse than linear regression, so it was not
selected.

Historical-weather models remain research-only. Their development results are
reported, but they cannot win operational selection until observation release
timing or archived weather forecasts are documented.

## Forecast Contract

For an issue date `D`:

1. Consumption and reporting information through `D` must be finalized.
2. The command builds the feature row for `D + 1` from past consumption,
   reporting history, calendar fields, and reviewed holiday flags.
3. The saved weather-free model produces one predicted system-consumption value
   for `D + 1`.
4. The actual value is not available to the prediction command and is never
   written into its output.

This is a rolling one-day-ahead process. It is not a month-ahead or year-ahead
forecast. A complete holiday reference is required for the target year so known
holiday effects are not silently encoded as regular days.

## Commands

Run these from the repository root after activating `.venv`:

```bash
energy-analysis
energy-train-baselines
energy-select-model
energy-train-stronger
energy-predict-next-day
```

- `energy-analysis` rebuilds private processed inputs.
- `energy-train-baselines` refreshes the tracked baseline evidence.
- `energy-select-model` compares fixed candidates, selects on development data,
  audits the selected model, retrains it on all eligible rows, and writes the
  fitted artifact.
- `energy-train-stronger` runs nested tuning for the locked stronger family and
  writes either the accepted challenger or the linear fallback as the current
  selected artifact.
- `energy-predict-next-day` loads that artifact and writes one auditable
  prediction row.

The baseline selection run is under `reports/generated/model-selection/`; the
current final decision is under `reports/generated/stronger-modeling/`.

## Saved Model

`reports/generated/stronger-modeling/artifacts/model/selected_model.joblib`
contains the fitted estimator and its
contract metadata: artifact version, model and feature set, ordered predictors,
target, horizon, history origin, training cutoff, weather requirement, and
scikit-learn version.

`artifacts/selected_model_feature_effects.csv` reports standardized linear
coefficients. A positive coefficient means the fitted model tends to predict a
higher value as that feature increases while the other included features are
held constant; a negative coefficient means the opposite. These are model
associations, not evidence that a feature causes consumption to change.

Joblib uses Python object deserialization. Never load an artifact from an
untrusted source.

## Monitoring and Retraining

The final 2024 holdout has already been opened and is now a reused audit, not a
fresh unseen test. Do not repeatedly change model settings based on it. When new
verified actual consumption becomes available:

1. Append and validate the new source data through the normal pipeline.
2. Score previously issued predictions before retraining.
3. Review overall, monthly, seasonal, holiday, and high-consumption errors.
4. Define a new chronological evaluation period before changing candidates.
5. Retrain only after the updated comparison is documented.

The generated 2025-01-01 prediction is unverified because this repository has
no 2025 actual consumption target.
