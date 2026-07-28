# Group Forecasting Evaluation

## Status

Official results are pending. This file is the tracked destination for the
**retrospective fixed-segment forecasting experiment** and intentionally
contains no private-data dates, counts, or metrics.

The official command must run only after the implementation is committed and
the working tree is Git-verified as clean. The populated report will record the
exact source commit and clean-tree state used to produce the measured results.

## Experiment Contract

| Item | Definition |
|---|---|
| Target | Separate one-day-ahead aggregate consumption for Whole system, Low use, Medium use, and High use |
| Unit | Raw meter units; physical unit unconfirmed |
| Segment definition | Fixed full-period consumer-use quartiles used only to define retrospective target series |
| Forecast horizon | One calendar day ahead |
| Models | Previous-Day Persistence, standardized Linear Regression, standardized Ridge Regression with `alpha=1.0` |
| Predictors | Explicit 19-column calendar and per-series past-consumption contract |
| Split | Ordered 80% development and 20% reused historical audit |
| Development evaluation | Twelve complete monthly expanding-window backtests |
| Selection | Pooled development MAE, independently for each series |
| Simplicity rule | Prefer Linear when Linear and Ridge MAE are within 0.5%, unless persistence has the lowest MAE |
| System comparison | Selected direct-system prediction versus the sum of the three selected group predictions on identical dates |
| Official source commit | Pending |
| Source working tree | Pending clean-tree verification |

The exact predictor list, leakage controls, selection rule, and metric
definitions are documented in
[group-forecasting.md](../group-forecasting.md).

## Results

Results have not been generated. The official report will populate:

- pooled development metrics for every series and candidate;
- the selected model for each series and its development-only reason;
- reused historical audit metrics using the locked selections;
- direct-system versus selected-group-sum metrics on identical dates;
- presentation figures derived from the same in-memory artifacts.

No result may be entered manually or inferred from another forecasting
workflow.

## Generated Outputs

At the default `reports/generated/group-forecasting/` output directory, the
official run will create the ignored `group_forecasting_*.csv` artifacts
documented in [data-dictionary.md](../data-dictionary.md), plus privacy-safe
figures. A custom `--output-dir` is not automatically covered by that
path-specific ignore rule; verify its Git ignore status and never stage the
generated CSVs.

The aggregate figures are:

- `group_reused_audit_forecast_vs_actual.png`
- `system_direct_vs_group_sum_reused_audit.png`
- `selected_series_wape_comparison.png`

## Required Interpretation

- Full-period segment membership is retrospective target-definition
  information, not a model predictor or an operational assignment method.
- The experiment produces aggregate segment forecasts, not consumer-level
  predictions.
- Raw MAE is scale-dependent. WAPE and MAPE are scale-normalized supporting
  diagnostics; R-squared is relative to each series' variance and is not
  directly commensurate across differently volatile groups.
- Separately selected group forecasts may use different model families.
- The physical meter unit remains unconfirmed.
- Daily targets are reconstructed from cumulative readings.
- Source ingestion and release timestamps are unavailable.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- A lower retrospective error would not by itself prove operational value.
