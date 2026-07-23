# Stronger Model Evaluation

## Decision

The stronger challenger was **Nested gradient boosting**, locked as **GBR-06** after nested development-only tuning. The selected operational model is **Linear regression**.

| Model | MAE (million) | WAPE | Mean error (million) |
| --- | --- | --- | --- |
| Linear regression | 3.312 | 3.47% | -0.032 |
| Ridge regression | 3.325 | 3.48% | -0.030 |
| Nested gradient boosting | 3.379 | 3.54% | -0.398 |
| Previous day | 3.478 | 3.64% | 0.002 |
| Fixed histogram boosting | 4.139 | 4.33% | 0.163 |
| Previous week | 11.689 | 12.24% | -0.062 |

The challenger worsened pooled development MAE by **2.02%** versus linear regression. Every predeclared acceptance rule had to pass. Failed rules: `mae_improvement_vs_linear`, `monthly_wins_vs_linear`, `worst_season_regression`, `absolute_bias_increase`.

## Locked Configuration

- Loss: `huber`
- Trees: `250`
- Learning rate: `0.03`
- Maximum depth: `2`
- Minimum samples per leaf: `20`
- Subsample: `0.8`

Eight configurations were declared before the tracked run. Each outer development month selected a configuration using only three earlier complete inner months. The outer month was not used for its own tuning.

## Uncertainty and Robustness

The paired seven-day block-bootstrap estimate for challenger MAE minus linear MAE was **0.067 million**, with a 95% interval from **-0.243** to **0.411 million**. Negative values favor the challenger. The interval crosses zero, so these backtests do not show a clear advantage for either model. This interval is supporting evidence, not a tuning rule.

The three fixed-seed sensitivity runs ranged from **3.325** to **3.436 million MAE**. Seeds were diagnostic only; the best seed was not selected. Residual correlation, contextual errors, largest misses, and permutation importance are preserved under `artifacts/`. Permutation importance shows predictive reliance, not causality, and correlated predictors can share or distort importance.

## Reused Holdout Audit

The June-December 2024 holdout was already opened during baseline work. It is therefore a **reused audit, not a fresh unseen test**. The locked challenger reached **3.942 million MAE** and linear regression reached **3.724 million MAE**. No configuration was changed after this audit.

Genuinely unseen final confirmation requires future verified actual consumption.

## Operational Result

`artifacts/model/selected_model.joblib` contains the final selected model fitted on all eligible rows. `artifacts/model/locked_challenger.joblib` preserves the challenger even when it is not promoted. `energy-predict-next-day` uses the selected artifact and still excludes weather.

Never load an untrusted `.joblib` file.
