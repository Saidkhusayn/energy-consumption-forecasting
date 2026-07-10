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
