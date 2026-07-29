# Retrospective Fixed-Segment Forecasting

## Purpose and Status

Phase A is a **retrospective fixed-segment forecasting experiment**. It asks
whether separate one-day-ahead forecasts for the existing Low use, Medium use,
and High use aggregate series provide a useful alternative to forecasting the
whole system directly.

The official private-data experiment is complete. The tracked
[experiment report](experiments/group-forecasting-evaluation.md) shows that
these retrospective full-period quartile groups add diagnostic value, but the
group-sum forecast did not materially improve aggregate accuracy. The evidence
does not justify replacing the direct system forecast or the selected
operational system model, and it makes no operational point-in-time
segmentation or consumer-level claim.

## Command and Defaults

Run the official experiment with:

```bash
energy-evaluate-groups
```

Defaults:

- System input: `data/processed/daily_system_consumption.csv`
- Fixed-segment input: `data/processed/daily_consumption_by_segment.csv`
- Output directory: `reports/generated/group-forecasting/`
- Experiment report: `docs/experiments/group-forecasting-evaluation.md`
- Reused-audit fraction: `0.20`
- Complete monthly development backtests: `12`
- Minimum training days: `365`

The supported overrides are `--system-input`, `--segment-input`,
`--output-dir`, `--experiment-report`, `--reused-audit-fraction`,
`--seasonal-backtests`, and `--minimum-training-days`. The official private-data
run requires committed source and a Git-verified clean working tree before any
result file is written.

## Target Contract

The forecast is issued after date D is complete. Each target is the aggregate
consumption in raw meter units on D + 1 for one of four series:

- Whole system
- Low use
- Medium use
- High use

The three segment totals come from `daily_consumption_by_segment.csv`; the
direct system total comes from `daily_system_consumption.csv`. The input dates
must be complete, unique, consecutive, and identical. On every date, the three
segment actuals must sum to the direct system actual within the declared
floating-point tolerance.

The segment labels are fixed from full-period consumer-use quartiles. They are
used only to define retrospective aggregate target series and are never model
predictors. Because future observations contribute to the fixed membership
assignment, this experiment is not a point-in-time-safe operational consumer
segmentation method.

## Predictor Contract

Every series uses the same explicit 19 predictors, in this order:

1. `time_index`
2. `annual_sin_1`
3. `annual_cos_1`
4. `annual_sin_2`
5. `annual_cos_2`
6. `weekday_tuesday`
7. `weekday_wednesday`
8. `weekday_thursday`
9. `weekday_friday`
10. `weekday_saturday`
11. `weekday_sunday`
12. `consumption_lag_1`
13. `consumption_lag_7`
14. `consumption_lag_14`
15. `consumption_lag_30`
16. `consumption_rolling_mean_7`
17. `consumption_rolling_std_7`
18. `consumption_rolling_mean_30`
19. `consumption_rolling_std_30`

Monday is the weekday reference. The annual terms are deterministic calendar
encodings. Each lag and rolling statistic is calculated independently from
that series' complete daily target history before incomplete feature rows are
removed. Rolling means and standard deviations use
`target.shift(1).rolling(window, min_periods=window)`. For the target on
D+1, consumption through D is available, while consumption on D+1 is never
used as its own predictor.

The group contract is intentionally separate from the 33-column
`BASELINE_PREDICTOR_COLUMNS` system contract. It excludes reporting, weather,
holiday, balance, payment, consumer-identity, and segment-label fields.

## Chronological Evaluation

All four series share one eligible date spine and one set of evaluation
windows. Dates are never shuffled.

1. The first `floor(N * 0.80)` eligible dates form development.
2. The remaining dates form the `reused_historical_audit`.
3. Development uses the final twelve qualifying complete calendar months as
   expanding-window backtests.
4. Every test window has at least 365 earlier training dates.
5. Scalers and regression models are fitted on training rows only.
6. Model selection is completed from pooled development predictions before the
   reused historical audit is evaluated.

The audit period has already been used by earlier project phases. It is not a
fresh unseen test and must not influence the model selected for any series.

## Models and Selection

Each series compares:

- `previous_day_persistence`: predicts D+1 from that series' value on D.
- `linear_regression`: `StandardScaler` followed by `LinearRegression`.
- `ridge_regression`: `StandardScaler` followed by
  `Ridge(alpha=1.0)`.

Selection uses pooled development MAE separately for Whole system, Low use,
Medium use, and High use:

1. Select Previous-Day Persistence when its MAE is no greater than both trained
   candidates.
2. Otherwise, if Linear and Ridge MAE differ by no more than 0.5% of the lower
   MAE, select Linear Regression for simplicity.
3. Otherwise, select the lower-MAE trained candidate.

Exactly one model is locked per series before audit evaluation. No settings are
retuned after audit results are visible.

## Direct-System and Group-Sum Comparison

The direct method uses the model selected for the Whole system series. The
group-sum method adds the predictions from the separately selected Low use,
Medium use, and High use models. The two methods are compared only after an
exact join on evaluation scope, window, and date. They must use identical
actual system targets and prediction dates.

This comparison can reveal whether the fixed segments are descriptively useful;
it does not establish that full-period segment membership is deployable.

## Metrics

Metrics are calculated from error `prediction - actual`:

- MAE in raw meter units
- RMSE in raw meter units
- MAPE over nonzero actuals only
- WAPE as total absolute error divided by total absolute actual consumption
- Mean error in raw meter units
- R-squared

Zero actuals remain in MAE and RMSE and are excluded only from MAPE. MAPE
exclusion counts are recorded. R-squared may be negative and is not sufficient
on its own to establish forecast quality.

Raw MAE differs partly because the four series have different scales. WAPE and
MAPE are scale-normalized supporting diagnostics. R-squared is relative to each
series' variance and is not directly commensurate across differently volatile
groups. Segment results remain retrospective because membership uses
full-period consumer behaviour.

## Generated Outputs

At the default output directory, the evaluator writes these ignored, aggregate
CSVs:

- `group_forecasting_modeling_table.csv`
- `group_forecasting_evaluation_windows.csv`
- `group_forecasting_predictions.csv`
- `group_forecasting_fold_metrics.csv`
- `group_forecasting_summary_metrics.csv`
- `group_forecasting_selection.csv`
- `group_forecasting_selected_predictions.csv`
- `group_forecasting_selected_series_metrics.csv`
- `group_forecasting_system_comparison_predictions.csv`
- `group_forecasting_system_comparison_metrics.csv`
- `group_forecasting_run_manifest.csv`

It also creates these three aggregate figures:

- `group_reused_audit_forecast_vs_actual.png`
- `system_direct_vs_group_sum_reused_audit.png`
- `selected_series_wape_comparison.png`

Privacy-safe summary tables and figures are written under
`reports/generated/group-forecasting/`. The tracked experiment report is
`docs/experiments/group-forecasting-evaluation.md`. Neither the generated
artifacts nor the report may contain consumer identifiers or raw source
records.

The official private-data command must run from a clean, committed working tree
and record the source commit and Git-verified clean state. Generated detailed
CSVs remain ignored at the default output directory; the populated aggregate
report and figures are reviewed separately. When `--output-dir` points
elsewhere, verify the destination's Git ignore status before running and never
stage the generated CSVs.

## Limitations

- The physical meter unit is unconfirmed, so values remain labelled raw meter
  units.
- Daily targets are reconstructed by allocating cumulative-reading intervals.
- Source ingestion and release timestamps are unavailable.
- Segment membership uses full-period behavior and can change when the
  observation period changes.
- The groups are descriptive consumption bands, not income, tariff,
  credit-risk, or causal categories.
- The evaluation is retrospective.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- Phase A does not establish operational group assignment or future accuracy.
