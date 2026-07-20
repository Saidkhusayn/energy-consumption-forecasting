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
