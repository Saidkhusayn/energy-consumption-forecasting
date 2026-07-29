# Forecasting Dataset Handoff

The feature-engineering stage is complete when `energy-analysis` creates these files:

- `daily_forecasting_features.csv` for feature review, diagnostics, and optional experiments.
- `baseline_training_dataset.csv` for Step 1 naive evaluation and later baseline regression.
- `weather_augmented_training_dataset.csv` for the controlled baseline-plus-weather comparison; it has headers and no rows when weather is unavailable.

## Prediction Contract

- Target: `total_consumption_raw_unit`, the continuous daily total for the whole system.
- Unit: raw meter units; the physical meter unit has not been confirmed.
- Prediction horizon: one day ahead.
- Step 1 benchmark family: three fixed naive rules; no model is fitted.
- Trained baseline model family: linear regression or regularized linear regression.
- Split method: chronological only. Never randomly shuffle daily rows.
- Date handling: use `date` to split and evaluate; do not pass the raw date string to the model.
- Predictors: import `BASELINE_PREDICTOR_COLUMNS` for the baseline or `WEATHER_AUGMENTED_PREDICTOR_COLUMNS` for the temperature experiment. Do not infer predictors by selecting every numeric column.

## Step 1: Fixed Naive Baselines

The first evaluation uses exactly three rules already represented in the
baseline training table:

| Rule | Forecast for target date D |
|---|---|
| `previous_day` | `consumption_lag_1`, the system total on D - 1 |
| `previous_week` | `consumption_lag_7`, the system total on D - 7 |
| `previous_7_day_mean` | `consumption_rolling_mean_7`, the complete mean from D - 7 through D - 1 |

The evaluator reads those stored columns directly. It does not refit the rules,
select an alternative lag, optimize a rolling window, or add weather. These
benchmarks establish reproducible reference scores for the trained-model
phases.

## Evaluation Command and Defaults

`energy-analysis` prepares forecasting artifacts but does not evaluate them.
Run the separate command after preparation:

```bash
energy-evaluate-naive
```

Its defaults are:

| Setting | Default |
|---|---|
| Input | `data/processed/baseline_training_dataset.csv` |
| Predictions | `data/processed/naive_baseline_predictions.csv` |
| Metrics | `data/processed/naive_baseline_metrics.csv` |
| Split audit | `data/processed/naive_baseline_splits.csv` |
| Tracked report | `docs/experiments/naive-baseline-evaluation.md` |

The locations can be changed with `--input-file`, `--output-dir`, and
`--experiment-report`. The command writes the prediction, metric, and split
CSVs, then regenerates the Markdown report from the same in-memory evaluation
artifacts so its ranges, counts, and metrics agree with the CSVs.

The official private-data experiment must use a committed implementation and a
clean working tree. The command records the full source commit and verified
clean state, and refuses to write outputs when tracked or untracked changes are
present. Its generated CSVs remain ignored; the populated Markdown report is
reviewed and committed separately.

The official naive evaluation has been completed and independently audited. The
tracked report contains its measured split boundaries and metrics and records
source commit `8c3a80eea8c983ae714110e0f99c5c7e24e9d05c` with a verified clean
working tree.

## Chronological Evaluation Protocol

Let N be the number of validated, consecutive eligible rows in the input table.
The first `floor(N * 0.80)` rows are the development period; the remaining rows
are the final holdout. The holdout is not used to choose, revise, or compare the
rules during development.

Within the development period:

1. The first 365 rows form the initial training history.
2. All remaining development rows are divided into four consecutive,
   near-equal validation blocks.
3. Fold 1 trains on the initial history and validates on the first block.
4. Each later fold expands training through all preceding validation dates and
   validates on the next block.
5. After the four validation folds are summarized, the unchanged rules are
   evaluated once on the untouched final holdout.

The naive rules do not estimate parameters from their training windows, but the
same split structure is recorded so their validation and holdout results can be
compared fairly with later models. No row is shuffled, and every validation or
holdout prediction comes from its already shifted lag or rolling feature.

This implements Sardor's seasonal-window guidance as deterministic
chronological walk-forward validation, not random seasonal sampling. The
holdout evaluation is rolling one day ahead: once an earlier holdout target has
become historical, the stored lag columns may use it for a later holdout date.
It is not a fixed-origin recursive forecast for the whole holdout.

## Evaluation Metrics

For actual value A and prediction P, the row error is `P - A`.

- MAE is the mean of `abs(P - A)` over every row in the metric scope.
- RMSE is the square root of the mean of `(P - A) ** 2` over every row in the
  metric scope.
- MAPE is `100 * mean(abs(P - A) / abs(A))` over rows where A is not zero.

Zero actual values remain valid observations for MAE and RMSE. They are excluded
only from MAPE because percentage error has no defined zero denominator. Every
metric record reports `mape_rows_used` and
`mape_zero_actual_rows_excluded`. If a scope contains no nonzero actual values,
`mape_percent` is missing (`NaN`), not infinity, zero, or an epsilon-adjusted
estimate.

## Next-Horizon Workflow: Weekly Fixed Baselines

Phase W1 implements `energy-evaluate-weekly` as a separate next-horizon
workflow. It builds one eligible row per forecast origin from the complete
`daily_forecasting_features.csv` timeline. The target is
`target_7_day_total_raw_unit`, the total system consumption over the seven
calendar days immediately after the origin.

The weekly evaluator compares only three fixed historical rules:

- the total over the seven days ending on the forecast origin;
- the total from 14 through 8 days before the target starts;
- the mean of four non-overlapping seven-day totals before the target starts.

The first `floor(N * 0.80)` eligible origins form development, and the remainder
form the reused historical audit. The final twelve qualifying complete
development months are seasonal backtests. Before every test window, the six
immediately preceding origins are embargoed because their seven-day targets
extend beyond the test boundary. Consequently, the last included training
target ends no later than the first test forecast origin. The reused historical
audit uses the same six-origin embargo.

Adjacent origins have overlapping seven-day targets, so their errors are
correlated. MAE, RMSE, zero-safe MAPE, and WAPE with explicit all-zero
denominator rejection are reported for each monthly window and for pooled
seasonal and reused-audit scopes. Full definitions and generated schemas are in
[weekly-forecasting.md](weekly-forecasting.md).

The official private-data weekly evaluation has been completed from committed
code with a Git-verified clean working tree. The tracked
[weekly experiment report](experiments/weekly-baseline-evaluation.md) records
the measured origins, windows, and metrics. Phase W1 does not include a trained
weekly model or weather comparison.

## Direct Multi-Horizon Classical Workflow

`energy-evaluate-classical` evaluates direct daily targets at D + 1, D + 3,
D + 6, D + 7, D + 14, D + 30, and D + 60. Each target is the daily system
total on that exact future date. It is not the cumulative next-seven-day total
used by the weekly workflow.

The evaluator uses chronological month-end origins. Training ends on origin D,
and persistence, ARIMA, and SARIMA produce a full 60-day path without receiving
future actual values. Development origins are permitted only when D + 60
remains before the reused-audit boundary. The final twelve qualifying
development origins and every qualifying reused-audit month end are evaluated
on identical model/horizon dates.

ARIMA `(2, 1, 2)` and weekly SARIMA `(1, 1, 1) x (1, 0, 1, 7)` are fixed
research specifications with no search or tuning. They are compared with
constant previous-day persistence and repeated weekly seasonal persistence.
Metrics include MAE, RMSE, zero-safe MAPE, WAPE, mean error, and R-squared.

The official private-data experiment is complete. The tracked
[experiment report](experiments/classical-multi-horizon-evaluation.md) shows
that D+1 is the strongest horizon in the aggregate development results. D+3 to
D+7 forecasts are progressively less reliable than D+1. They may remain useful
as short-range research estimates, but uncertainty and error increase with
horizon; this does not claim strict monotonic degradation for every model or
every audit origin. Fixed-origin D+14 to D+60 forecasts are weak. No model
dominates every horizon, and negative long-horizon R-squared results remain
visible. These fixed-origin paths must not be confused with rolling one-day
operation. Results remain in raw meter units, the reused historical audit is
not a fresh unseen test, and the workflow creates no verified 2025 accuracy
claim. See
[classical-multi-horizon-forecasting.md](classical-multi-horizon-forecasting.md).

## Retrospective Fixed-Segment Workflow

Phase A adds a **retrospective fixed-segment forecasting experiment** for
one-day-ahead Whole system, Low use, Medium use, and High use aggregate targets.
It uses a dedicated 19-column calendar and per-series consumption-history
contract rather than changing the 33-column operational system predictor
contract.

Every lag and rolling feature is built separately from its series' complete
daily history before eligibility filtering. All four series share the same
ordered 80/20 split and twelve complete monthly development windows.
Previous-Day Persistence, standardized Linear Regression, and standardized
Ridge Regression are compared with pooled development MAE. Persistence is
selected when it is lowest; otherwise Linear is preferred when Linear and Ridge
are within 0.5%. The locked selections are then described on the reused
historical audit.

The selected direct-system forecast is compared with the date-aligned sum of
the three selected group forecasts. Full-period segment membership defines
retrospective target series only; it is excluded from model inputs and does not
provide a point-in-time-safe operational group assignment. The official
private-data experiment is complete. The tracked
[experiment report](experiments/group-forecasting-evaluation.md) shows that
these retrospective groups add diagnostic value, but the group-sum forecast did
not materially improve aggregate accuracy. The evidence does not justify
replacing the direct system forecast or support an operational consumer-level
claim. See [group-forecasting.md](group-forecasting.md).

## Trend and Residual Boosting Research Workflow

`energy-evaluate-trend-boosting` is a separate comparative retrospective
research workflow for the whole-system target on D+1. It does not change the
existing 33-column baseline contract or the selected operational model.

Five completed-history features are constructed on the full daily target
timeline before eligibility filtering: one-day and seven-day changes, the
completed 7-day versus 30-day mean gap, and OLS slopes over completed 7-day and
30-day windows. Direct and residual boosters receive those five fields in
addition to `BASELINE_PREDICTOR_COLUMNS`. The fixed local-trend comparators use
the fitted 7-day or 30-day OLS line and extrapolate it one day; they do not
receive target-day values.

Both booster architectures use the existing locked eight-configuration search
space and are tuned independently within chronological inner months of every
outer development training partition. The residual architecture refits
StandardScaler and Linear Regression, reconstructs its in-sample residual
target, and fits the residual booster separately inside every partition. No
global residual vector, audit result, or future value can affect development
tuning.

Development support requires at least 2% pooled MAE improvement over Linear
Regression, at least 7 monthly wins, no season more than 10% worse, absolute
bias increase no greater than 250,000 raw units, and deterministic output. The
reused historical audit then applies a finite-prediction and no-more-than-10%
MAE-regression safety veto. Negative predictions are counted, not clipped.
The workflow can report only `residual_challenger_supported` or
`residual_challenger_not_supported`; neither is a deployment approval.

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
or consumer-level operational claim. See
[trend-residual-boosting.md](trend-residual-boosting.md).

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
- Consumer segment labels calculated from the full observation period
- Same-day observed weather

The Step 1 naive evaluation is narrower still: it uses only `date`, the target,
and the three fixed past-target columns listed above. It does not use any
calendar, holiday, reporting, quality, balance, payment, or weather feature.

Lagged observed weather is included only as a retrospective, past-dated forecasting experiment. Its station/location and original source remain unconfirmed, and observed target-date weather is not a valid forecast-time input. Even the prior-day fields assume that the observation was finalized before the forecast issue cutoff; the current export has no observation-release timestamp with which to verify that operational assumption. Production same-day or future weather features require archived forecasts with explicit issue and valid times. Phase A uses fixed full-period segments only to define retrospective aggregate targets, never as predictors. Operational group assignment would require training-period-only or otherwise point-in-time-safe segment calculation.

## Interpretation and Current Modeling Status

All evaluations remain retrospective evaluations of a reconstructed target.
Daily consumption is allocated evenly across
`(previous_date, reading_date]` only after the later cumulative-reading endpoint
is available. The source files do not provide ingestion or release timestamps,
so the historical evaluation cannot prove that each target value was
operationally available on its assigned calendar date.

The project has no verified 2025 actual system consumption, so no 2025 forecast
accuracy can be reported. The separate naive experiment establishes reference
scores for its three fixed rules.

The fixed-segment experiment is complete. Its retrospective groups add
diagnostic value, but the group-sum forecast did not materially improve
aggregate accuracy. These results do not justify replacing the direct system
forecast. Full-period group membership uses information beyond earlier
forecast dates, so it does not support an operational point-in-time
segmentation or consumer-level claim.

The modeling workflow now includes twelve complete monthly expanding-window
development backtests, standardized Linear Regression and Ridge Regression
baselines, a retrospective historical-weather comparison, controlled model
selection, nested gradient-boosting evaluation, and next-day inference.
Weather-free standardized Linear Regression remains the selected operational
model. Historical-weather results remain research-only because forecast-time
availability has not been established.

The June-December 2024 holdout has already been opened. It is now a reused audit
for later comparisons, not a fresh unseen test. New verified actual consumption
is required for genuinely unseen performance evidence.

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
