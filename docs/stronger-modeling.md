# Stronger Model Evaluation

This phase tests whether a more flexible model earns promotion over the linear
operational baseline. It does not assume that a more complex model is better.

## Why Gradient Boosting

The dataset has 1,066 eligible daily rows. `GradientBoostingRegressor` is
appropriate for small tabular datasets, can learn nonlinear interactions, and
supports Huber loss for reducing the influence of unusual spikes. It is part of
scikit-learn, so the workflow does not add another modeling dependency.

The earlier fixed histogram-gradient candidate remains in the comparison. It is
not retuned here.

## Locked Search

Eight configurations combine:

- `squared_error` or `huber` loss;
- 150 or 250 trees;
- learning rate `0.03` or `0.05`;
- maximum depth 2 or 3;
- minimum leaf size 10 or 20; and
- subsample `0.8` or `1.0`.

The exact combinations are defined by `GRADIENT_BOOSTING_SEARCH_SPACE` and
written to `artifacts/search_space.csv`. Every configuration uses
`alpha=0.9`, `max_features=None`, and `random_state=42`. The search cannot be
changed through the command line.

## Nested Chronological Evaluation

The existing ordered 80/20 partition remains unchanged. Within the first 80%,
the same twelve outer monthly backtests run from June 2023 through May 2024.

For each outer month:

1. Only dates before the outer month are available for fitting and tuning.
2. The latest three complete months inside that training history become inner
   validation windows.
3. All eight configurations are evaluated on those inner windows.
4. Pooled inner MAE chooses the configuration. Results within 0.5% of the best
   are treated as tied, with shallower trees, fewer trees, and full subsampling
   preferred in that order.
5. The chosen configuration is fitted on the complete outer training history
   and predicts the outer month.

This estimates the complete tuning procedure without using an outer month to
tune its own model. Target-day weather is never used, and all candidates use the
same 33 weather-free predictors.

## Acceptance Rules

The challenger is promotable only if every development rule passes:

- at least 2% lower pooled MAE than linear regression;
- lower pooled MAE than previous-day persistence;
- wins at least 7 of 12 months against linear;
- no season more than 10% worse than linear;
- absolute mean bias increases by no more than 0.25 million raw units;
- all predictions are finite and nonnegative; and
- repeated fixed-seed predictions are identical.

A seven-day paired block bootstrap, three fixed-seed sensitivity runs, residual
correlations, contextual errors, and permutation importance are diagnostics.
They are not additional tuning mechanisms.

## Holdout Limitation

June-December 2024 was opened during the earlier baseline phase. It cannot
become unseen again. The stronger phase locks its configuration and development
decision before auditing that period, performs no post-audit retuning, and
labels the output `reused_audit_not_fresh_unseen_test`.

A challenger that passes development also needs to avoid a holdout MAE
regression greater than 10% before promotion. This is a safety veto, not a
parameter-selection rule. Genuinely unseen confirmation requires future actual
consumption.

## Current Result

The final development lock chose `GBR-06`: Huber loss, 250 trees, learning rate
`0.03`, depth 2, minimum leaf size 20, and subsample `0.8`.

- Linear development MAE: 3.312 million raw units.
- Challenger development MAE: 3.379 million, 2.02% worse.
- Challenger monthly wins: 5 of 12.
- Challenger reused-holdout MAE: 3.942 million.
- Linear reused-holdout MAE: 3.724 million.

The challenger failed four development rules, so standardized linear
regression remains the selected operational model. The locked challenger is
saved for auditability but is not deployed.

## Commands and Outputs

```bash
energy-train-stronger
energy-predict-next-day
```

Tracked aggregate evidence is under
`reports/generated/stronger-modeling/`. The selected and challenger Joblib
files are trusted repository artifacts; never load Joblib files from an
untrusted source.
