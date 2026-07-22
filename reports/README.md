# Local Reports

Generated modeling reports are written under `reports/generated/` and tracked
by Git so the team can review the same model results and presentation figures.
Only aggregate system-level artifacts belong here; never add consumer-level
predictions or identifiers.

Run the baseline evaluation to rebuild the current report:

```bash
energy-train-baselines
```

The default report is saved to `reports/generated/baseline-modeling/`:

```text
executive-summary.md
artifacts/
  modeling_evaluation_windows.csv
  modeling_predictions.csv
  modeling_fold_metrics.csv
  modeling_summary_metrics.csv
  modeling_period_metrics.csv
  modeling_run_manifest.csv
figures/
  01_holdout_wape_comparison.png
  02_monthly_mae.png
  03_seasonal_mae.png
  04_holdout_actual_vs_predicted.png
tables/
  model_comparison.csv
  monthly_performance.csv
  seasonal_performance.csv
```

The Markdown summary and PNG figures are intended for review and presentation.
The `artifacts/` directory contains the complete machine-readable evaluation,
including prediction-level results.

## Model Selection

`reports/generated/model-selection/` is the complete tracked decision record:

```text
executive-summary.md
artifacts/       # Development evidence, holdout audit, errors, manifest, model
figures/         # Five presentation-ready charts
tables/          # Simplified review tables
predictions/     # Auditable next-day prediction rows
```

Rebuild it with `energy-select-model`, then create the next prediction with
`energy-train-stronger` and `energy-predict-next-day`.

## Stronger Model Evaluation

`reports/generated/stronger-modeling/` is the latest operational decision:

```text
executive-summary.md
artifacts/       # Nested tuning, comparisons, diagnostics, models, manifest
figures/         # Six reviewed presentation figures
tables/          # Simplified comparison and decision tables
predictions/     # Auditable next-day prediction rows
```

Rebuild it with `energy-train-stronger`. The directory preserves both the
locked challenger and the final selected model. When the challenger fails any
acceptance rule, the selected artifact is the retrained linear fallback.
