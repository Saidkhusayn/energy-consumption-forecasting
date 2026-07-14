# Local Data

The repository tracks the folder instructions but not the project CSV files. Obtain the approved dataset from the team's private shared storage; do not use GitHub as the data transfer mechanism.

## Folder Layout

```text
data/
|-- raw/         # Unchanged files received from the team
`-- processed/   # Outputs created by energy-analysis
```

Place these source families in `data/raw/`:

```text
meter_readings_*.csv
account_balances_*.csv
confirmed_payments_*.csv
weather_daily_*.csv
```

Keep source filenames unchanged. The loader uses the filename patterns to combine date-partitioned files and records each source filename for traceability.

Build or refresh processed outputs from the repository root:

```bash
energy-analysis
```

If a teammate receives new source files, replace or add them in `data/raw/`, rerun the command, and tell the team exactly which source-file version changed. Processed files should be rebuilt rather than manually edited.

All CSVs below `data/` are ignored by Git. `consumer_profiles.csv` and the anomaly reports contain consumer identifiers, while even aggregate tables may be sensitive operational data.
