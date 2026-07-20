# Processed Data

Run `energy-analysis` from the repository root to create this folder's CSV outputs. They are reproducible local artifacts and are ignored by Git.

The notebooks read these files directly:

```text
daily_consumption_features.csv
daily_forecasting_features.csv
baseline_training_dataset.csv
weather_augmented_training_dataset.csv
modeling_evaluation_windows.csv
modeling_predictions.csv
modeling_fold_metrics.csv
modeling_summary_metrics.csv
modeling_period_metrics.csv
modeling_run_manifest.csv
consumer_profiles.csv
daily_consumption_by_segment.csv
monthly_consumption_by_segment.csv
daily_consumption_holidays.csv
holiday_event_effects.csv
holiday_effect_summary.csv
holiday_event_window.csv
```

When `data/raw/` contains `weather_daily_*.csv`, the pipeline also creates
`daily_weather.csv`, `daily_consumption_weather.csv`, and
`daily_segment_weather.csv`. A no-weather run removes stale copies of those
generated weather tables while retaining the forecasting table's empty optional
weather-history columns.

Additional files contain system summaries and data-quality review records. See `docs/data-dictionary.md` for their columns and privacy level.
