# Notebooks

Run `energy-analysis` before opening the notebooks, then execute them in order:

1. `01_system_consumption_trends.ipynb` - rolling, monthly, seasonal, year, and weekday patterns
2. `02_spike_drop_detection.ipynb` - anomaly candidates and reporting coverage
3. `03_consumer_segments.ipynb` - stable use categories and their changes over time
4. `04_temperature_effects.ipynb` - optional system and consumer-segment response to temperature; requires a daily weather input
5. `05_holiday_effects.ipynb` - public-holiday comparisons, yearly consistency, and event windows

The notebooks expect `data/processed/` below the repository root and work whether Jupyter starts from the root or from `notebooks/`. Skip notebook 04 when no `weather_daily_*.csv` input was available for the pipeline run.

Reusable cleaning and feature logic belongs in `src/energy_analysis/`, with tests. Keep notebook cells focused on selecting data, plotting, and interpreting results.
