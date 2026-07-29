# Energy Consumption Analysis

Reproducible preparation, exploratory analysis, leakage-safe forecasting, and
operational prediction for cumulative electricity meter readings. The project
converts raw consumer readings into a daily system series, adds quality and
anomaly signals, creates stable consumer-use segments, and records results in
executed notebooks and reviewed model reports.

The current dataset covers **2022-01-01 through 2024-12-31**. Meter units have not been confirmed, so the code and charts intentionally report **raw units** rather than assuming Wh or kWh.

## What Is Included

- Daily consumption with 7-day and 30-day rolling averages
- Leakage-safe calendar, holiday, lag, rolling, trend, and optional observed-weather-history features for forecasting
- A complete-row baseline training table with an explicit predictor contract
- A separate chronological evaluation command for three fixed one-day-ahead naive baselines
- A separate fixed-baseline evaluator for rolling next-seven-calendar-day totals
- Fixed classical ARIMA/SARIMA and persistence evaluation at seven direct daily horizons
- A retrospective fixed-segment forecasting experiment for system and Low/Medium/High use targets
- Nested direct and trend-residual gradient-boosting research for the one-day system target
- Rolling-origin evaluation of persistence, linear, and ridge regression baselines
- Development-only comparison with histogram gradient boosting and explicit model selection
- Nested chronological tuning of a small-data gradient-boosting challenger with strict linear fallback
- Saved weather-free operational model and one-day-ahead prediction command
- Monthly, seasonal, year-to-year, and day-of-week comparisons
- Robust spike and drop candidates with reporting-quality context
- Low-, medium-, and high-use consumer segments tracked over time
- Temperature bands, heating/cooling signals, and segment sensitivity
- Uzbekistan public-holiday comparisons with year and event-window context
- Data-quality reports for duplicates, negative deltas, long gaps, and low coverage

## Repository Layout

```text
.
|-- data/
|   |-- raw/                 # Local source CSVs; ignored by Git
|   |-- processed/           # Rebuilt analysis tables; ignored by Git
|   `-- reference/           # Reviewed public reference tables; tracked in Git
|-- docs/
|   |-- experiments/
|   |   |-- naive-baseline-evaluation.md
|   |   |-- weekly-baseline-evaluation.md
|   |   |-- classical-multi-horizon-evaluation.md
|   |   |-- group-forecasting-evaluation.md
|   |   `-- trend-residual-boosting-evaluation.md
|   |-- analysis-methods.md
|   |-- classical-multi-horizon-forecasting.md
|   |-- data-dictionary.md
|   |-- forecasting-readiness.md
|   |-- group-forecasting.md
|   |-- modeling-methods.md
|   |-- trend-residual-boosting.md
|   |-- weekly-forecasting.md
|   |-- stronger-modeling.md
|   `-- operational-forecasting.md
|-- notebooks/
|   |-- 01_system_consumption_trends.ipynb
|   |-- 02_spike_drop_detection.ipynb
|   |-- 03_consumer_segments.ipynb
|   |-- 04_temperature_effects.ipynb
|   |-- 05_holiday_effects.ipynb
|   `-- figures/             # Reviewed chart exports
|-- reports/
|   `-- generated/           # Versioned model artifacts, summaries, and charts
|-- src/energy_analysis/     # Loading, preparation, features, and CLI
|-- tests/                   # Fast tests using synthetic data
|-- AGENTS.md                # Repository rules for AI coding agents
|-- CONTRIBUTING.md
|-- create_eda_charts.py     # Optional standalone chart exports
|-- pyproject.toml
`-- requirements.txt
```

## Quick Start

Requirements: Python 3.11 or newer and the project CSV files from the team data share.

```bash
git clone <private-repository-url>
cd energy-consumption-forecasting

python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the shared CSV files in `data/raw/`, then build every processed table:

```bash
energy-analysis
```

The command reads the local raw files and the committed public-holiday reference table, then writes outputs to `data/processed/`. It does not download or modify source data.

The generated forecasting outputs are:

- `data/processed/daily_forecasting_features.csv`: the complete timeline, target, diagnostics, all past-only features, and availability flags.
- `data/processed/baseline_training_dataset.csv`: complete rows containing `date`, the continuous target, and the conservative predictors listed in `BASELINE_PREDICTOR_COLUMNS`.
- `data/processed/weather_augmented_training_dataset.csv`: the same baseline rows and predictors plus the seven past-weather fields listed in `WEATHER_AUGMENTED_PREDICTOR_COLUMNS`; it is empty when weather is unavailable.

The full forecasting table always includes optional columns for one-day and
seven-day average-temperature lags,
prior-day heating and cooling degrees, and lagged/rolling temperature-extreme
intensity. They are populated when daily weather is available, and a separate
flag marks dates on which the complete weather-history set is available. These
optional columns are not added to the conservative baseline training table.
Instead, the separate weather-augmented table provides an explicit comparison
contract, so modeling can test temperature features without silently changing
the original baseline. A run without weather writes that table with headers and
zero rows and removes stale generated weather EDA tables from the selected
processed output directory.

The generic calendar, holiday, consumption-history, and reporting-history
feature engineering predates this addition. The weather-history fields improve
the retrospective development comparison, but remain operationally ineligible
until their release timing or archived forecasts are documented.

With the current data, both training tables contain 1,066 dates from 2022-01-31
through 2024-12-31. The baseline has 33 predictors and the weather-augmented
comparison has 40. Their aligned dates support the controlled trained-model
weather comparison; `energy-analysis` itself prepares data and does not train a
model.

## Naive Baseline Evaluation

Step 1 evaluates three fixed one-day-ahead benchmark rules for the daily system
target `total_consumption_raw_unit`:

- `previous_day` predicts from `consumption_lag_1`.
- `previous_week` predicts from `consumption_lag_7`.
- `previous_7_day_mean` predicts from `consumption_rolling_mean_7`, the complete
  mean for days D - 7 through D - 1.

These rules use only stored past-target features. They are not trained
machine-learning models, do not use weather, and keep the unconfirmed physical
unit labelled as raw meter units.

Run the evaluation separately after `energy-analysis` has created the baseline
training table:

```bash
energy-evaluate-naive
```

By default, the command reads
`data/processed/baseline_training_dataset.csv`, writes
`naive_baseline_predictions.csv`, `naive_baseline_metrics.csv`, and
`naive_baseline_splits.csv` under `data/processed/`, and regenerates
`docs/experiments/naive-baseline-evaluation.md` from the same evaluated
artifacts. Use `--input-file`, `--output-dir`, or `--experiment-report` to
override those locations. `energy-analysis` remains the preparation command and
does not run this evaluation automatically.

Commit the evaluator implementation before the official private-data run and
start that run from a clean working tree. The command refuses tracked or
untracked changes and records both the full source commit and the Git-verified
clean state in the report. Generated CSVs remain ignored; review and commit the
populated experiment Markdown separately after the run.

The chronological protocol puts the first `floor(N * 0.80)` eligible rows in
development and reserves the remaining rows as the final holdout. Within
development, the first 365 rows are the initial training history; the rest are
divided into four consecutive, near-equal validation blocks, with training
expanding before each block. Dates are never shuffled. The final holdout is not
used to select or revise the rules and is evaluated once after walk-forward
validation.

The metrics are MAE, RMSE, and MAPE. MAE and RMSE use every evaluated row. MAPE
excludes rows whose actual consumption is zero, and the outputs report both the
number of rows used and the number excluded. If every actual in a metric scope
is zero, MAPE is missing rather than infinite or artificially replaced with
zero. MAE is the average absolute error in raw meter units, RMSE gives larger
errors more weight before returning to raw meter units, and MAPE expresses the
average eligible absolute error as a percentage of the actual value.

This is a rolling one-day-ahead retrospective evaluation, not a fixed-origin
forecast of the entire holdout. Its daily targets were reconstructed from later
cumulative-reading endpoints, and source ingestion or release timestamps are
unavailable, so the experiment cannot prove full operational point-in-time
availability.

The official naive evaluation has been completed and independently audited. Its
tracked [experiment report](docs/experiments/naive-baseline-evaluation.md)
contains the measured split boundaries and metrics. The previous-day rule was
the strongest of the three naive rules; on the final holdout it achieved
approximately 4.151 million raw units MAE, 5.778 million raw units RMSE, and
3.983% MAPE.

The separate evaluator verifies a clean working tree before creating outputs
and records both the full source commit and the Git-verified clean-tree state.
The tracked report identifies commit
`8c3a80eea8c983ae714110e0f99c5c7e24e9d05c` as the implementation that
produced the measured results. Its generated CSVs remain ignored.

## Weekly Baseline Evaluation

Phase W1 implements a separate evaluator for the rolling total system
consumption over the next seven calendar days:

```bash
energy-evaluate-weekly
```

The three fixed rules use the immediately previous seven-day total, the total
from days 14 through 8 before the target starts, and the mean of four
non-overlapping prior seven-day totals. Evaluation uses a chronological 80/20
division, twelve complete development months, and a six-origin embargo that
prevents training targets from extending past each test boundary. See
[docs/weekly-forecasting.md](docs/weekly-forecasting.md) for the exact target,
split, metric, and output contracts.

The official private-data weekly evaluation has been completed from a committed
implementation and a Git-verified clean working tree. Its tracked
[experiment report](docs/experiments/weekly-baseline-evaluation.md) records the
measured origins, windows, and metrics. Detailed weekly CSVs remain local and
ignored. Phase W1 still contains no trained weekly model or weather comparison.

## Classical Multi-Horizon Evaluation

The classical evaluator compares previous-day persistence, repeated weekly
persistence, fixed ARIMA, and fixed weekly SARIMA for direct daily targets at
1, 3, 6, 7, 14, 30, and 60 days:

```bash
energy-evaluate-classical
```

Each model fits through forecast origin D and creates a complete 60-day path;
the prediction for horizon h is the daily system total on D + h. This is
separate from the cumulative next-seven-day weekly target. Development origins
must keep their D + 60 targets before the reused-audit boundary, and all models
use identical chronological month-end origins.

The official private-data classical experiment is complete. Its tracked
[experiment report](docs/experiments/classical-multi-horizon-evaluation.md)
shows that D+1 is the strongest horizon in the aggregate development results.
D+3 to D+7 forecasts are progressively less reliable than D+1. They may remain
useful as short-range research estimates, but uncertainty and error increase
with horizon; this does not claim strict monotonic degradation for every model
or every audit origin. Fixed-origin D+14 to D+60 forecasts are weak. No model
dominates every horizon, and negative long-horizon R-squared results remain
visible. These fixed-origin paths must not be confused with rolling one-day
operation. The error values remain labelled in raw meter units, and the reused
historical audit is not a fresh unseen test. No verified 2025 actuals are
available. Detailed classical CSVs remain local and ignored. See
[docs/classical-multi-horizon-forecasting.md](docs/classical-multi-horizon-forecasting.md)
for the fixed model, origin, metric, output, and limitation contracts.

## Retrospective Fixed-Segment Forecasting

Phase A evaluates separate one-day-ahead aggregate series for Whole system, Low
use, Medium use, and High use:

```bash
energy-evaluate-groups
```

This is a **retrospective fixed-segment forecasting experiment**. It compares
Previous-Day Persistence, standardized Linear Regression, and standardized
Ridge Regression on the same chronological 80/20 split and twelve complete
monthly development windows. Each series uses the same dedicated 19-predictor
calendar and past-consumption contract. Selections use pooled development MAE
only: persistence is retained when it is lowest; otherwise Linear is preferred
when Linear and Ridge are within 0.5%.

The final comparison uses identical dates for the selected direct-system
forecast and the sum of the three selected group forecasts. Full-period segment
membership defines the retrospective target series but is never a predictor.
It is not an operational point-in-time-safe assignment method.

The official private-data experiment is complete. Its tracked
[experiment report](docs/experiments/group-forecasting-evaluation.md) shows
that the retrospective full-period quartile groups add diagnostic value, but
the group-sum forecast did not materially improve aggregate accuracy. The
evidence does not justify replacing the direct system forecast and makes no
operational point-in-time segmentation or consumer-level claim. Values remain
labelled in raw meter units, the reused historical audit is not a fresh unseen
test, and no verified 2025 actuals are available. Detailed CSVs remain local
and ignored. See [docs/group-forecasting.md](docs/group-forecasting.md).

## Trend and Residual Boosting Research

Phase B implements a separate whole-system, one-day-ahead comparison:

```bash
energy-evaluate-trend-boosting
```

The workflow retains the established weather-free Linear Regression reference,
adds fixed 7-day and 30-day local-linear-trend comparators, and tunes direct
and trend-residual `GradientBoostingRegressor` architectures independently.
The boosters use the existing 33 baseline predictors plus five past-only trend
signals. Every outer development month contains a separate chronological inner
search over the repository's locked eight configurations; residual targets are
rebuilt inside each training partition.

Acceptance is fixed before the reused historical audit: at least 2% pooled
development MAE improvement over Linear Regression, at least 7 monthly wins,
no seasonal MAE regression above 10%, no absolute-bias increase above 250,000
raw units, and deterministic results. The reused audit adds a finite-prediction
and 10% MAE safety veto. This is comparative retrospective research only; it
does not change the saved operational model.

The official private-data Phase B experiment is complete. Controlled
regeneration completed successfully and was independently verified: all 1,096
holiday-feature rows passed validation with zero mismatches, and the input and
holiday-reference SHA-256 fingerprints are recorded in the run manifest and
tracked
[experiment report](docs/experiments/trend-residual-boosting-evaluation.md).
Development evidence remained unchanged: Linear MAE is approximately 3.312
million raw units, residual-challenger MAE is approximately 3.469 million raw
units, and the challenger is approximately 4.7317% worse with wins in only 3
of 12 development months. On the corrected reused historical audit, Linear MAE
is approximately 3.724 million raw units and residual-challenger MAE is
approximately 3.631 million raw units, so the challenger is approximately
2.4812% better. The reused historical audit is not a fresh unseen test, and
this corrected improvement does not override the failed development acceptance
rules. The conclusion remains `residual_challenger_not_supported`.
Weather-free Linear Regression remains the supported one-day model, and no
deployment artifact changed. This remains comparative retrospective research.
The physical meter unit remains unconfirmed, no verified 2025 actuals are
available, no production deployment occurred, and the evidence makes no causal
or consumer-level operational claim. See
[docs/trend-residual-boosting.md](docs/trend-residual-boosting.md).

## Trained Modeling and Operational Forecasting

### Baseline Model Evaluation

Train and evaluate the declared baseline models after rebuilding the processed
tables:

```bash
energy-train-baselines
```

This uses twelve monthly expanding-window backtests inside the first 80% of the
timeline and a final chronological 20% holdout. It evaluates previous-day,
previous-week, linear regression, and ridge regression baselines. Modeling
artifacts, a plain-language summary, simplified tables, and presentation-ready
charts are written to `reports/generated/baseline-modeling/`. These aggregate
modeling results are intentionally tracked so the team shares the same reviewed
baseline evidence. See
[docs/modeling-methods.md](docs/modeling-methods.md) for the exact leakage and
weather rules.

The models predict one daily value at a time. A "monthly backtest" means the
daily prediction errors are evaluated over one complete month; it does not mean
the model predicts one monthly total.

This trained-model protocol uses twelve complete monthly development windows;
it is separate from the naive evaluator's four near-equal validation blocks.
The two workflows are chronological but do not use identical development-window
structures.

### Model Selection, Stronger Modeling, and Next-Day Inference

Complete controlled model selection, save the fitted operational model, and
create the next-day prediction:

```bash
energy-select-model
energy-train-stronger
energy-predict-next-day
```

The selection command compares the existing baselines with one fixed histogram
gradient boosting candidate. It selects using development-month MAE only,
audits the fixed choice on the final holdout, and retrains the winner on all
eligible rows. Outputs are tracked under
`reports/generated/model-selection/`. See
[docs/operational-forecasting.md](docs/operational-forecasting.md).

`energy-train-stronger` then tests one additional small-data gradient-boosting
family using nested chronological tuning inside the same development period.
The exact eight configurations and acceptance rules are fixed in code. The
challenger is compared with linear, ridge, histogram boosting, and persistence
on identical outer months. Current results keep linear regression because the
challenger was 2.02% worse on pooled development MAE and won only 5 of 12
months. Full evidence is tracked under
`reports/generated/stronger-modeling/`; see
[docs/stronger-modeling.md](docs/stronger-modeling.md).

Weather results remain retrospective research only because their forecast-time
availability has not been established. Weather-free Linear Regression remains
the selected operational model saved for `energy-predict-next-day`.

## Notebooks

Run the notebooks:

```bash
jupyter notebook
```

Open them in numerical order. In VS Code, select `.venv/bin/python` if prompted for a notebook kernel.

## Expected Raw Files

```text
data/raw/meter_readings_*.csv
data/raw/account_balances_*.csv
data/raw/confirmed_payments_*.csv
data/raw/weather_daily_*.csv
```

Only meter readings are required by the base EDA pipeline. Weather is optional; when present, it creates the temperature-analysis outputs. Balance and payment files are reserved for later analyses. See [data/README.md](data/README.md) for the team data workflow.

## Common Commands

```bash
# Build processed data in the default locations
energy-analysis

# Use different local directories
energy-analysis --raw-dir /path/to/raw --output-dir /path/to/processed

# Run the test suite
python -m pytest

# Evaluate the fixed naive baselines after preparing processed data
energy-evaluate-naive

# Evaluate rolling seven-day-total fixed baselines from a clean committed tree
energy-evaluate-weekly

# Evaluate fixed classical models at direct daily horizons
energy-evaluate-classical

# Evaluate the retrospective fixed-segment one-day workflow
energy-evaluate-groups

# Evaluate direct and trend-residual boosting research
energy-evaluate-trend-boosting

# Run chronological baseline model evaluation
energy-train-baselines

# Select, audit, and fit the operational model
energy-select-model

# Run nested stronger-model evaluation and preserve the accepted fallback
energy-train-stronger

# Predict the day after the latest completed daily record
energy-predict-next-day

# Regenerate the coworker's standalone chart exports
python create_eda_charts.py

# Check that private data remains ignored
git status --ignored --short
```

## Local-Only Folders

Some hidden folders are created by Git, Python, Jupyter, or the editor and are not pushed to GitHub:

| Folder | Keep locally? | Purpose |
|---|---|---|
| `.git/` | Yes | Repository history and branches |
| `.venv/` | Yes | Project Python environment; recreate only when needed |
| `.vscode/` | Yes | Shared interpreter and notebook settings |
| `.jupyter/`, `.local/`, `.matplotlib/` | Optional | Regenerated Jupyter and plotting caches |
| `.pytest_cache/`, `__pycache__/`, `*.egg-info/` | Optional | Regenerated test, Python, and package build caches |

Deleting an optional cache is safe. It may reappear the next time the related tool runs.

## Analysis Notes

Cumulative meter readings are converted into interval consumption by subtracting consecutive readings for each consumer. When readings are several days apart, the interval total is distributed evenly across those days. Duplicate consumer-date rows and negative deltas are excluded and written to review reports.

The first 30 days are marked as pipeline warm-up because earlier readings are unavailable. Spike/drop labels are review candidates, not confirmed demand events. Full definitions and limitations are in [docs/analysis-methods.md](docs/analysis-methods.md).

The EDA and forecasting tables serve different purposes. In
`daily_consumption_features.csv`, `rolling_7d_average` and
`rolling_30d_average` include the current date, while centered anomaly fields
can use surrounding future dates. Consumer segments are also assigned from
full-period behavior. These are retrospective descriptive fields and must not
be used as predictors for the same target date. Phase A uses the fixed labels
only to define aggregate target series for retrospective research; operational
group assignment would require point-in-time-safe segmentation.

`daily_forecasting_features.csv` keeps `total_consumption_raw_unit` as the target and derives calendar encodings, holiday flags, target lags, 7-day and 30-day rolling statistics, change features, and reporting-history features. Historical target and reporting features start from `shift(1)`, so the current day's target is never used as its own predictor. Current-day reporting, interval, and quality fields remain available for filtering and diagnostics but are excluded from the baseline training dataset. Feature-availability flags identify complete rows without dropping earlier history from the full feature table.

The forecasting target is continuous. The project first establishes fixed naive
reference scores, then evaluates trained linear, ridge, and controlled nonlinear
regressors. Logistic regression is for categorical outcomes and is not
appropriate here. Weather-free Linear Regression remains the selected
operational model. See
[docs/forecasting-readiness.md](docs/forecasting-readiness.md) for the baseline
protocol, feature groups, and modeling handoff.

Trained-model baseline evaluation never randomly splits or shuffles the daily
series. It uses monthly rolling-origin backtests across all seasons, followed by
a June-December 2024 holdout. The separate naive evaluation uses its documented
four-block development protocol. Target-day observed weather is excluded; the
weather comparison uses lagged observations only and remains retrospective
until source and release timing are confirmed.

The retrospective weather EDA uses exploratory heating and cooling bases of 18 C
and 22 C. Its combined nonlinear feature is:

```text
temperature_extreme_intensity_c =
    max(18 - temperature_avg_c, 0)
    + max(temperature_avg_c - 22, 0)
```

The intensity is zero between the two bases and increases in either colder or
hotter conditions. These are current exploratory defaults derived from the EDA
setup, not proven optimal thresholds, and the observed association is not a
causal result.

Same-day temperature, heating/cooling degrees, and extreme intensity remain in
the retrospective weather outputs. Only shifted observed-weather features enter
the leakage-safe forecasting contract, and their seven-day mean uses a complete
window from `temperature_extreme_intensity_c.shift(1)`. Lagged observed weather
is a past-dated candidate for this retrospective experiment. Its use assumes the
prior observation was finalized before the forecast issue cutoff, which cannot
be verified from the current export because it lacks release timestamps. A
production target-date temperature feature requires archived weather forecasts
rather than realized weather.

The provided weather file covers every project date and its standard temperature
fields are interpreted as Celsius. Its exact station/location and original
source are not embedded in the export; confirm that provenance before production
use.

Holiday comparisons use the median of nearby dates on the same weekday. Low meter-reading coverage is retained and shown because it occurs on most holiday dates. With only two or three eligible observations per holiday and evenly allocated interval consumption, the results are exploratory associations rather than causal effect estimates.

## Data and Git

Raw and processed CSVs remain outside Git even though the repository is private. They contain consumer identifiers or can reveal individual usage behavior. Share one controlled copy through the team's private cloud storage and use the same file set locally.

Code, documentation, notebooks, reviewed aggregate chart images, and aggregate
model reports belong in Git. Raw and processed CSVs must remain untracked.
Before pushing, inspect staged paths:

```bash
git status --short
```

Contribution and commit conventions are documented in [CONTRIBUTING.md](CONTRIBUTING.md).
