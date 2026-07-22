# Naive Baseline Evaluation

> Status: **Pending.** The evaluator was not run against the private processed
> data as part of this implementation change. This file contains the approved
> protocol only; it does not contain measured date ranges, split counts, or
> accuracy metrics.

## Experiment contract

- Experiment: `naive_baseline_evaluation`
- Input target: `total_consumption_raw_unit`, the daily total for the whole
  system
- Unit description: raw meter units; the physical meter unit is unconfirmed
- Forecast horizon: one day ahead
- Input artifact: `data/processed/baseline_training_dataset.csv` by default
- Model status: fixed benchmark rules only; no machine-learning model is trained
- Weather status: excluded from Step 1

## Fixed baseline rules

| Baseline rule | Prediction for target date D |
|---|---|
| `previous_day` | `consumption_lag_1`, the target from D - 1 |
| `previous_week` | `consumption_lag_7`, the target from D - 7 |
| `previous_7_day_mean` | `consumption_rolling_mean_7`, the complete mean from D - 7 through D - 1 |

## Planned chronological evaluation

Dates will never be shuffled. For N validated eligible rows, the first
`floor(N * 0.80)` rows will form the development period and all remaining rows
will form the final holdout. Within development, the first 365 rows will be the
initial training history. The remaining development rows will be divided into
four consecutive, near-equal validation blocks, and the training history will
expand before each block. The final holdout will not be used to choose or revise
the rules and will be evaluated once after walk-forward validation.

The evaluation is rolling one day ahead. Once an earlier holdout target has
become historical, its stored lag may be used for a later holdout date; this is
not a fixed-origin recursive forecast for the entire holdout.

## Planned metrics

MAE and RMSE will use every evaluated row. MAPE will use only rows with nonzero
actual consumption. Each metric scope will report the number of MAPE rows used
and the number of zero-actual rows excluded. If every actual in a scope is zero,
MAPE will be recorded as missing rather than infinity, zero, or an
epsilon-adjusted estimate.

## Results

Pending. No date range, row count, split boundary, MAE, RMSE, or MAPE value is
reported here because the real evaluation has not been run.

## Reproduction and generated outputs

After preparing the approved local data with `energy-analysis`, run:

```bash
energy-evaluate-naive
```

The official run requires the evaluator implementation to be committed and the
working tree to be clean. Before writing outputs, the command verifies tracked
and untracked state and records the full committed source revision plus the
verified `clean` state. Generated CSVs remain ignored; review and commit this
populated Markdown report separately after the run.

By default, the command will write these ignored generated files under
`data/processed/`:

- `naive_baseline_predictions.csv`
- `naive_baseline_metrics.csv`
- `naive_baseline_splits.csv`

It will also regenerate this Markdown file from the same in-memory evaluation
artifacts. The generated report will replace the pending status with actual
provenance, eligible date range, split table, and metrics. Custom locations can
be supplied with `--input-file`, `--output-dir`, and `--experiment-report`.

## Limitations to disclose

- The evaluation is retrospective and does not establish prospective
  operational performance.
- Daily consumption is reconstructed by evenly allocating cumulative-reading
  intervals across `(previous_date, reading_date]`; the allocated daily values
  may not have been observable until the later endpoint reading arrived.
- The source files do not contain ingestion or release timestamps, so full
  point-in-time availability cannot be verified.
- The physical meter unit remains unconfirmed, so results must stay labelled as
  raw meter units.
- The available project data ends in 2024. Accuracy for 2025 cannot be reported
  without actual 2025 consumption.
- Step 1 trains no model and makes no weather comparison.
