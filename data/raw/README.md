# Raw Data

Store the unchanged team source CSVs here. Expected filename patterns are:

```text
meter_readings_*.csv
account_balances_*.csv
confirmed_payments_*.csv
weather_daily_*.csv
```

Do not clean, rename, or manually combine the files in this folder. Header normalization and type conversion happen in the pipeline so the original evidence remains available for debugging.

The current weather source is `weather_daily_provided_2022_2024.csv`. It is the CSV equivalent of the supplied Excel export. The file does not contain station/location metadata, so record that information here once it is confirmed.
