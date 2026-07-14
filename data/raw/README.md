# Raw Data

Store the unchanged team source CSVs here. Expected filename patterns are:

```text
meter_readings_*.csv
account_balances_*.csv
confirmed_payments_*.csv
```

Do not clean, rename, or manually combine the files in this folder. Header normalization and type conversion happen in the pipeline so the original evidence remains available for debugging.
