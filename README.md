# Energy Consumption Forecasting

This project loads utility CSV files and builds a daily system-level electricity consumption series from cumulative meter readings.

The GitHub repo should contain the code and documentation. The real CSV files should stay outside Git and be shared with the team through a private cloud folder.

## What Goes In Git

Commit these:

- Python scripts
- README files and project notes
- `requirements.txt`
- Small anonymized sample data, only if the team intentionally creates it

Do not commit these by default:

- Raw CSV files in `data/`
- Cleaned or processed CSV files that still contain real consumer-level data
- Generated result CSVs in `consumption_results/`
- Local virtual environments such as `venv/` or `.venv/`

The `.gitignore` is set up for this workflow.

## Data Workflow

Each teammate should get the same CSV files from the shared cloud folder and place them in `data/`.

Expected local files:

```text
data/meter_readings_*.csv
data/account_balances_*.csv
data/confirmed_payments_*.csv
```

Cleaned data should also stay out of Git unless it is clearly anonymized or fully aggregated. Some generated outputs are safe-looking at first, but anomaly reports can include `consumer_id`, so this repo ignores all result CSVs by default.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Load the raw datasets:

```bash
python load_energy_data.py
```

Build the daily and monthly consumption outputs:

```bash
python build_daily_system_consumption.py
```

Outputs are written to `consumption_results/`.

## Build Daily Forecasting Features

After the daily system series has been generated, build the enhanced daily
feature dataset with:

```bash
python build_daily_features.py
```

The script reads
`consumption_results/daily_system_consumption_v1.csv` and writes
`consumption_results/daily_features_v1.csv`. It preserves the full daily
timeline and original columns, uses `total_consumption_raw_unit` as the
canonical target, and adds:

- calendar fields;
- descriptive current-day EDA ratios;
- target lags and 7-day/30-day target rolling statistics;
- lagged and rolling raw-reporting-consumer fields;
- anomaly flags and feature-availability flags.

All rolling forecasting features are shifted by one day, so a date's features
use only prior dates and do not include that date's target. The
`raw_reporting_consumers` field counts consumers that supplied a raw reading on
a date; it is not a confirmed active-consumer count. Consequently,
`consumption_per_reporting_consumer` and `reporting_coverage_index` are
current-day descriptive EDA fields and must not be used to predict the same
day's target.

Holiday and weather features are planned but intentionally excluded until
verified external calendars and weather data are available.

Create exploratory chart PNGs from the daily system consumption output:

```bash
python create_eda_charts.py
```

or:

```bash
.venv/bin/python create_eda_charts.py
```

`create_eda_charts.py` reads `consumption_results/daily_system_consumption_v1.csv`. That CSV must exist locally, but it is ignored by Git. The script saves PNG charts into `notebooks/figures/`:

- `daily_total_consumption.png`
- `rolling_average_7_day.png`
- `rolling_average_30_day.png`
- `monthly_average_consumption.png`
- `weekday_average_consumption.png`

## Running Notebooks

Use the project virtual environment:

```bash
source .venv/bin/activate
jupyter notebook
```

Then open:

```text
notebooks/01_daily_consumption_eda.ipynb
```

If VS Code asks for an interpreter, choose:

```text
.venv/bin/python
```

The first notebook uses `data/processed/daily_system_consumption_v1.csv`. If that file is missing, run `build_daily_system_consumption.py` and copy the generated daily file into `data/processed/`.

## Before Sharing

Before the first push, run:

```bash
git status --ignored
```

The real CSV files, `venv/`, cache folders, and generated result CSVs should appear as ignored files, not files ready to commit.
