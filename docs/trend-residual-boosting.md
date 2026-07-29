# Trend and Residual Gradient Boosting

## Purpose and Status

Phase B is a comparative retrospective research experiment for the
one-calendar-day-ahead whole-system target. It asks whether explicit recent
trend signals and a gradient-boosting correction to the established Linear
Regression reference improve development error under the existing
chronological evaluation protocol.

The official private-data experiment is complete. Controlled regeneration
completed successfully and was independently verified: all 1,096
holiday-feature rows passed validation with zero mismatches, and the input and
holiday-reference SHA-256 fingerprints are recorded in the run manifest and
tracked
[experiment report](experiments/trend-residual-boosting-evaluation.md).
Development evidence remained unchanged: Linear MAE is approximately 3.312
million raw units, residual-challenger MAE is approximately 3.469 million raw
units, and the challenger is approximately 4.7317% worse with wins in only 3
of 12 development months. On the corrected reused historical audit, Linear MAE
is approximately 3.724 million raw units and residual-challenger MAE is
approximately 3.631 million raw units, so the challenger is approximately
2.4812% better. The reused historical audit is not a fresh unseen test, and
this corrected improvement does not override the failed development acceptance
rules. The conclusion remains `residual_challenger_not_supported`.
Weather-free Linear Regression remains the supported one-day model, and no
deployment artifact changed. This remains comparative retrospective research.
The physical meter unit remains unconfirmed, no verified 2025 actuals are
available, no production deployment occurred, and the evidence makes no causal
or consumer-level operational claim. The experiment does not replace, retrain,
or deploy the repository's selected operational model.

## Command and Defaults

Run the official experiment with:

```bash
energy-evaluate-trend-boosting
```

Defaults:

- Input: `data/processed/daily_forecasting_features.csv`
- Holiday reference:
  `data/reference/uzbekistan_public_holidays_2022_2025.csv`
- Output directory: `reports/generated/trend-residual-boosting/`
- Experiment report:
  `docs/experiments/trend-residual-boosting-evaluation.md`
- Reused-audit fraction: `0.20`
- Complete monthly outer development backtests: `12`
- Minimum training days: `365`
- Complete inner validation months: `3`
- Block-bootstrap iterations: `2000`

The supported overrides are `--input`, `--holiday-reference`, `--output-dir`,
`--experiment-report`, `--reused-audit-fraction`, `--seasonal-backtests`,
`--minimum-training-days`, `--inner-validation-months`, and
`--bootstrap-iterations`. Pair a custom input with the holiday reference used
to construct it. Model settings, thresholds, and search-space values are
deliberately not CLI tuning arguments.

The official private-data run requires committed source and a Git-verified
clean working tree. Before nested tuning or fitting starts, the command
stream-hashes both input files, reads them, and checks every input date against
the complete holiday reference. It then verifies the hashes again before
evaluation and once more after evaluation and Git provenance. No output
directory, CSV, figure, or report is created until all validation and final
content checks succeed.

## Holiday Consistency and Content Provenance

Phase B reconstructs these four columns with the same reference semantics as
the forecasting-feature pipeline:

- `is_public_holiday`
- `is_religious_holiday`
- `is_day_before_public_holiday`
- `is_day_after_public_holiday`

The full reviewed reference is used rather than clipping it to the input date
range. Consequently, a holiday immediately after the final input date still
sets the final date's day-before flag. Each stored value must be a Boolean,
numeric `1` or `0`, or a case-insensitive string `true`, `false`, `1`, or `0`;
surrounding whitespace is ignored. Missing values and alternatives such as
`yes`, `no`, `1.0` as a string, or any other number are rejected rather than
coerced.

Any mismatch aborts before tuning, model fitting, report construction,
output-directory creation, or file writes. The privacy-safe error reports only
the mismatch count, date, holiday column, and expected and observed flag; it
does not include the target, consumer data, or an absolute input path.

Both SHA-256 digests are calculated by streaming file bytes before evaluation.
The original verified lowercase digests and source basenames are carried into
the in-memory run manifest and report. Re-hashing after evaluation is a
change-detection gate only: it cannot replace the pre-evaluation provenance. A
changed input or holiday reference aborts before any result writer runs.

## Target and Predictor Timing

The target is `total_consumption_raw_unit` on D+1, forecast after date D is
complete. Meter units remain unconfirmed, so outputs use raw units.

The complete daily forecasting table is required as input. Trend history is
built on its full consecutive target timeline before rows are filtered by
`has_complete_baseline_features` and the exact predictor-completeness
contract. This preserves valid warm-up history for the first eligible row.

Five explicit trend predictors are appended to the existing ordered
`BASELINE_PREDICTOR_COLUMNS` contract for the two booster architectures:

| Predictor | Definition available at origin D |
|---|---|
| `consumption_change_1_day` | C(D) - C(D-1) |
| `consumption_change_7_days` | C(D) - C(D-7) |
| `consumption_mean_gap_7_30` | mean C(D-6...D) - mean C(D-29...D) |
| `consumption_slope_7_days` | OLS slope for x=0...6 and y=C(D-6...D) |
| `consumption_slope_30_days` | OLS slope for x=0...29 and y=C(D-29...D) |

Every target-derived input therefore ends on D. Same-day target values,
same-day observed weather, future values, consumer identifiers, balances, and
payments remain excluded.

## Fixed Comparators and Challenger Architectures

Exactly five model series are evaluated on identical dates:

1. `linear_reference`: the established `StandardScaler` plus
   `LinearRegression` reference using the original baseline predictors.
2. `local_linear_trend_7`: fit an ordinary least-squares line to C(D-6...D)
   against x=0...6 and extrapolate the fitted line to x=7.
3. `local_linear_trend_30`: fit an ordinary least-squares line to C(D-29...D)
   against x=0...29 and extrapolate the fitted line to x=30.
4. `direct_gradient_boosting`: fit `GradientBoostingRegressor` directly to the
   D+1 target using the baseline predictors plus the five trend predictors.
5. `trend_residual_gradient_boosting`: fit the fixed standardized Linear
   Regression reference, define in-sample training residuals as
   `actual - linear_prediction`, fit `GradientBoostingRegressor` to those
   residuals using the augmented predictors, and add its correction to the
   Linear prediction.

The two local trend forecasts are fixed comparator predictions, not additional
booster inputs. Their fitted intercept and slope define the extrapolation; the
forecast is not approximated as the final observation plus the slope. Negative
predictions are retained and counted rather than clipped.

## Nested Chronological Tuning

The ordered eligible dates use the existing 80% development and 20% reused
historical audit split. Development contains the final twelve qualifying
complete calendar months as expanding outer backtests. Dates are never
shuffled.

Direct and residual gradient boosting are tuned independently inside every
outer training partition. Each architecture uses the final three qualifying
complete inner months and the repository's locked eight
`GradientBoostingRegressor` configurations. The inner metric is pooled MAE,
weighted naturally by the number of prediction rows.

Configurations within 0.5% of the best pooled inner MAE are tied. The simpler
configuration is chosen deterministically by lower tree depth, fewer
estimators, higher subsample, and then configuration ID. Direct and residual
architectures may therefore lock different configurations.

For residual tuning, both stages are rebuilt inside every inner partition:

1. fit the scaler and Linear Regression on that partition's training rows;
2. calculate residual targets only on those same training rows;
3. fit the residual booster on those residuals;
4. score the untouched inner validation rows.

The same two-stage procedure is repeated when refitting each outer window.
Residual targets are never computed globally or reused across partitions.
Outer configurations and every development acceptance decision are frozen
before the reused historical audit is examined.

## Metrics and Acceptance

MAE is the primary comparison metric. RMSE, zero-safe MAPE, WAPE, mean error,
and R-squared are supporting diagnostics. Error is prediction minus actual.
Zero actuals remain in MAE and RMSE and are excluded only from MAPE; exclusion
counts are recorded. Negative R-squared values and negative predictions are
retained.

The residual challenger is supported on development only when every
predeclared condition passes:

- pooled development MAE improves by at least 2% over `linear_reference`;
- it wins at least 7 of the 12 monthly outer windows;
- no season's MAE is more than 10% worse than Linear Regression;
- its absolute-bias increase is no more than 250,000 raw units; and
- the repeated fixed-seed development fits are deterministic.

The determinism rule has a deliberately development-only scope. Every
development residual fit is repeated using that development window's own
selected configuration, and the final locked residual configuration is
additionally repeated on the last development window. The reused-audit refit is
not itself repeated as part of this development rule. The audit contributes
only its separate finite-prediction and MAE safety veto, so passing the
determinism rule is not evidence about the audit fit and is never a deployment
approval.

The reused historical audit then applies a safety veto: residual-challenger
predictions must be finite and its pooled audit MAE must be no more than 10%
worse than Linear Regression. The only supported conclusions are
`residual_challenger_supported` and
`residual_challenger_not_supported`. Neither conclusion authorizes deployment
or changes an operational model artifact.

Bootstrap, residual, context, and permutation-importance outputs are
diagnostics only. Permutation importance measures predictive reliance within
this experiment, not causality.

The paired seven-day block bootstrap pairs the two models' absolute errors by
development date. Its orientation is fixed and must be read as:

`bootstrap_mae_difference_raw_unit` = mean residual-challenger absolute error
minus mean Linear-reference absolute error.

A negative value therefore favours the trend-residual challenger and a positive
value favours Linear Regression. The recorded interval is descriptive only and
never alters tuning, configuration selection, or any acceptance rule.

In the aggregate permutation-importance CSV, `importance_mean_raw_unit` is the
mean across development folds of each fold's own mean MAE increase, and
`fold_std_raw_unit` is the sample standard deviation of those per-fold means
across development folds. The within-fold permutation-repeat standard deviation
is validated internally but is not published, so `repeat_count` describes only
the permutations drawn inside each fold and is not the source of
`fold_std_raw_unit`.

Residual context comparisons are reported by calendar month, season,
actual-consumption quartile, and seven-day trend direction. Trend direction is
fixed before evaluation: a row is `approximately_flat` when
`abs(consumption_slope_7_days) <= 0.001 *
abs(consumption_rolling_mean_30)`; otherwise the sign of the slope identifies
`falling` or `rising`. If the 30-day mean is zero, only an exactly zero slope is
flat. This rule is descriptive and is not tuned from evaluation results.

## Generated Outputs

The default output directory receives thirteen ignored aggregate CSVs:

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

It also creates three aggregate figures:

- `trend_boosting_reused_audit_forecast_vs_actual.png`
- `trend_boosting_development_mae_comparison.png`
- `trend_boosting_residual_comparison.png`

The completed
[experiment report](experiments/trend-residual-boosting-evaluation.md) contains
the unchanged development evidence and corrected reused-audit evidence.
Controlled regeneration completed successfully and was independently verified.
The corrected reused historical audit records Linear MAE of approximately 3.724
million raw units and residual-challenger MAE of approximately 3.631 million
raw units, so the challenger is approximately 2.4812% better. This reused
historical audit is not a fresh unseen test and does not override the failed
development acceptance rules; the conclusion remains
`residual_challenger_not_supported`, and no deployment artifact changed.
Detailed generated CSVs remain ignored. When `--output-dir` points elsewhere,
verify that destination's ignore policy before running and never stage private
generated data.

## Limitations

- The physical meter unit is unconfirmed.
- Daily targets are reconstructed by allocating cumulative-reading intervals.
- Source ingestion and release timestamps are unavailable.
- The five trend signals summarize association in completed history and do not
  establish causality.
- The eight booster configurations and acceptance thresholds are fixed
  research choices, not proof of globally optimal settings.
- Inner and outer evaluation windows overlap in training history, so errors are
  correlated.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- Controlled regeneration completed successfully. The corrected reused
  historical audit records Linear MAE of approximately 3.724 million raw units
  and residual-challenger MAE of approximately 3.631 million raw units, so the
  challenger is approximately 2.4812% better. This is not a fresh unseen test
  and does not override the failed development acceptance rules; the conclusion
  remains `residual_challenger_not_supported`, and no deployment artifact
  changed.
- Phase B does not modify any tracked model artifact and does not deploy a
  model or create an operational forecast. No challenger is promoted;
  weather-free Linear Regression remains the supported D+1 model.
