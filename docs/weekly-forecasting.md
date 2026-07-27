# Weekly Forecasting

Phase W1 evaluates fixed baselines for the rolling total system consumption
over the next seven calendar days. It is separate from the existing one-day
naive evaluation and from the trained daily-model workflow.

The official Phase W1 weekly baseline evaluation is complete and recorded in
the [verified weekly experiment report](experiments/weekly-baseline-evaluation.md).
Previous Seven-Day Total was the strongest fixed baseline in both the
development and reused historical audit scopes. Phase W1 contains no trained
weekly model.

## Prediction Contract

- Forecast mode: rolling next-seven-calendar-day total.
- Forecast origin: the latest completed daily record available when the
  forecast is issued.
- Target start: the calendar day after the forecast origin.
- Target end: seven calendar days after the forecast origin.
- Target: `target_7_day_total_raw_unit`, the sum of
  `total_consumption_raw_unit` from target start through target end.
- Unit: raw meter units; the physical meter unit remains unconfirmed.

Adjacent forecast origins have overlapping targets. For example, forecasts
issued on consecutive origins share six target dates. Their errors are
therefore correlated and must not be interpreted as independent observations.

## Fixed Baseline Rules

The Phase W1 rules are deterministic benchmarks, not trained models:

| Rule | Prediction |
|---|---|
| `previous_7_day_total` | Total consumption from origin minus six days through the origin |
| `previous_14_to_8_day_total` | Total consumption from target start minus 14 days through target start minus 8 days |
| `previous_4_week_mean_total` | Mean of the four non-overlapping seven-day totals immediately before target start |

The four blocks used by `previous_4_week_mean_total` cover target start minus
7 through minus 1, minus 14 through minus 8, minus 21 through minus 15, and
minus 28 through minus 22.

The source is the complete `daily_forecasting_features.csv` timeline. A weekly
row is eligible only when the daily baseline-availability flag is true on its
target start, all 28 historical days needed by the baselines exist, and the
complete future seven-day target exists. Missing or invalid dates are rejected;
the builder does not sort, fill, or repair the timeline.

## Chronological Evaluation

For N eligible forecast origins, the first
`floor(N * (1 - reused_audit_fraction))` rows form development. The remaining
ordered rows form the `reused_historical_audit`. With the default fraction of
0.20, this is a chronological 80/20 division.

Development evaluation uses the final twelve qualifying complete calendar
months. Each test month must begin on day 1 and end on that month's real final
calendar day. Training expands from the first eligible origin and must contain
at least 365 origins after the horizon embargo is applied.

## Seven-Day Target-Availability Embargo

A training row cannot be used when its seven-day target would finish after the
first test forecast origin. For a test window beginning at row position
`test_start`:

```text
train_stop = test_start - 6
training = rows [0:train_stop]
embargo = rows [train_stop:test_start]
```

The six origins immediately before every test window are therefore embargoed.
The last included training origin is seven rows before the first test origin,
so its `target_end_date` is no later than that first test origin. The same rule
applies to every monthly seasonal backtest and to the reused historical audit.

The reused historical audit has already been exposed through earlier project
work. It is retained for a comparable historical audit and is not a fresh
unseen test.

## Metrics

- MAE is the mean absolute prediction error in raw meter units.
- RMSE is the square root of mean squared error in raw meter units.
- MAPE is the mean absolute percentage error over nonzero actual targets.
  Zero actuals remain in MAE and RMSE and are excluded only from MAPE.
- WAPE is total absolute error divided by total absolute actual consumption,
  multiplied by 100. It is undefined when every actual target is zero, so that
  metric scope is rejected.

Signed error is prediction minus actual. Positive values indicate
overprediction; negative values indicate underprediction.

## Command and Generated Outputs

The supported evaluation command is:

```bash
energy-evaluate-weekly
```

It reads `data/processed/daily_forecasting_features.csv` by default and writes
these ignored generated files under `data/processed/`:

- `weekly_forecasting_dataset.csv`
- `weekly_baseline_evaluation_windows.csv`
- `weekly_baseline_predictions.csv`
- `weekly_baseline_fold_metrics.csv`
- `weekly_baseline_summary_metrics.csv`
- `weekly_baseline_run_manifest.csv`

The command also writes
`docs/experiments/weekly-baseline-evaluation.md` from the same in-memory
artifacts. The official run requires a clean working tree and records the full
source commit and Git-verified clean state. The populated, independently
verified report is recorded at that path. Future official reruns retain the
same provenance requirement.

## Phase W1 Scope and Limitations

Phase W1 includes only the three fixed historical baselines. It does not add
Linear Regression, Ridge Regression, weather features, gradient boosting,
recursive daily forecasting, or hyperparameter search.

The evaluation remains retrospective. Daily targets are reconstructed by
evenly allocating cumulative-reading intervals, and the source files do not
contain ingestion or release timestamps needed to prove point-in-time target
availability. No verified 2025 target data is available.

A later Phase W2 may compare predeclared Linear or Ridge models against these
fixed weekly reference scores while preserving the same chronological windows
and horizon embargo.
