# Repository Agent Guide

This file defines how AI coding agents should work in this repository. Keep it concise and update it when architecture, commands, or analytical rules change.

## Read First

Before editing:

1. Read `README.md`, `CONTRIBUTING.md`, and the relevant file under `docs/`.
2. Run `git status --short --branch`; preserve unrelated or user-authored changes.
3. Inspect the existing module, tests, and notebook affected by the request.
4. Confirm whether requested source data exists locally under `data/raw/`.

## Architecture

- `src/energy_analysis/io.py`: source CSV normalization, typing, and validation.
- `src/energy_analysis/consumption.py`: cumulative-reading interval logic and system aggregation.
- `src/energy_analysis/features.py`: calendar, anomaly, and stable consumer-segment features.
- `src/energy_analysis/forecasting.py`: past-only features, explicit baseline predictors, and training-table preparation.
- `src/energy_analysis/weekly_forecasting.py`: rolling seven-day target construction and fixed historical weekly baselines.
- `src/energy_analysis/weekly_evaluation.py`: embargoed monthly weekly-baseline evaluation, metrics, and reports.
- `src/energy_analysis/weekly_evaluation_cli.py`: weekly evaluation entry point, installed as `energy-evaluate-weekly`.
- `src/energy_analysis/classical_forecasting.py`: fixed persistence, ARIMA, and SARIMA evaluation for direct daily horizons.
- `src/energy_analysis/classical_forecasting_reporting.py`: classical horizon summaries, 60-day trajectory figures, and experiment reports.
- `src/energy_analysis/classical_forecasting_cli.py`: classical evaluation entry point, installed as `energy-evaluate-classical`.
- `src/energy_analysis/group_forecasting.py`: retrospective fixed-segment target preparation, evaluation, selection, and direct-system comparison.
- `src/energy_analysis/group_forecasting_reporting.py`: aggregate fixed-segment tables, figures, and experiment reports.
- `src/energy_analysis/group_forecasting_cli.py`: fixed-segment evaluation entry point, installed as `energy-evaluate-groups`.
- `src/energy_analysis/trend_residual_boosting.py`: past-only trend features, nested direct/residual boosting evaluation, acceptance, and diagnostics.
- `src/energy_analysis/trend_residual_boosting_reporting.py`: aggregate Phase B tables, figures, and experiment reports.
- `src/energy_analysis/trend_residual_boosting_cli.py`: provenance-gated Phase B entry point, installed as `energy-evaluate-trend-boosting`.
- `src/energy_analysis/provenance.py`: shared clean-tree and source-commit verification for official evaluation commands.
- `src/energy_analysis/modeling.py`: chronological backtests, baseline regressors, metrics, and evaluation artifacts.
- `src/energy_analysis/model_reporting.py`: local presentation summaries, tables, and figures from model artifacts.
- `src/energy_analysis/modeling_cli.py`: the supported model-evaluation entry point, installed as `energy-train-baselines`.
- `src/energy_analysis/model_selection.py`: development-only candidate comparison, selection, holdout audit, and fitted artifact.
- `src/energy_analysis/model_selection_reporting.py`: tracked selection summaries, tables, and figures.
- `src/energy_analysis/stronger_modeling.py`: nested gradient-boosting tuning, acceptance, reused-holdout audit, and fallback fitting.
- `src/energy_analysis/stronger_model_diagnostics.py`: stronger-model acceptance, uncertainty, contextual diagnostics, and artifact metadata.
- `src/energy_analysis/stronger_model_reporting.py`: tracked stronger-model summaries, tables, and figures.
- `src/energy_analysis/prediction.py`: validated next-day inference with the selected weather-free model.
- `src/energy_analysis/weather.py`: optional weather validation and date-based joins.
- `src/energy_analysis/holidays.py`: public-holiday validation, local controls, and event windows.
- `src/energy_analysis/cli.py`: the single supported processing entry point, installed as `energy-analysis`.
- `notebooks/`: presentation and interpretation only; reusable business logic belongs in `src/`.
- `tests/`: fast synthetic tests for every source contract and analytical rule.

## Data Rules

- Never commit CSVs from `data/raw/` or `data/processed/`.
- Treat consumer IDs, readings, balances, payments, profiles, and anomaly records as sensitive even in a private repository.
- Aggregate model reports under `reports/generated/` are intentionally tracked; never place consumer-level predictions or identifiers there.
- Keep raw files unchanged. Normalize headers and types in `io.py`.
- Preserve `date` as the daily join key and validate join cardinality explicitly.
- Do not invent meter units, weather locations, tariff meanings, or business explanations.
- The provided weather series is complete for 2022-2024, but its station/location and original source are unconfirmed.
- New external datasets require documented source, coverage, unit, timezone, location, and license before production use.
- Public reference tables under `data/reference/` may be committed when their source and scope are documented and they contain no consumer or operational data.

## Analytical Invariants

- Consumption is the difference between consecutive cumulative readings per consumer.
- Allocate each interval evenly to `(previous_date, reading_date]`.
- Exclude every row in a duplicate consumer-date group pending domain confirmation.
- Exclude negative deltas and retain them in a review output.
- Mark the first 30 days as pipeline warm-up.
- Low reporting coverage means fewer than 80% of the median daily reporting consumers.
- Consumer segments are fixed full-period quartiles: low 25%, middle 50%, high 25%.
- Phase A is a retrospective fixed-segment forecasting experiment. Full-period
  membership may define its aggregate target series, but segment labels are
  never predictors or operational point-in-time assignments.
- Group forecasting uses only the explicit 19-column
  `GROUP_PREDICTOR_COLUMNS` contract. Build every lag and rolling statistic
  independently from each series' complete daily history before filtering
  eligible dates.
- Whole system and all three group series share one chronological split and
  identical monthly windows. Select each series from pooled development MAE
  across persistence, Linear, and Ridge; retain persistence when it is lowest,
  otherwise prefer Linear when Linear and Ridge are within 0.5%.
- Compare the selected direct-system prediction with the sum of the three
  selected group predictions only on exactly aligned scope, window, and date
  rows.
- Phase B predicts the whole-system target on D+1. Build its five trend
  predictors from the complete target history through D before filtering
  eligible rows, then append them explicitly to `BASELINE_PREDICTOR_COLUMNS`
  for direct and residual gradient boosting.
- Phase B tunes direct and residual boosting independently with the locked
  eight configurations and chronological inner months. Refit the standardized
  Linear reference and reconstruct in-sample residual targets separately
  inside every residual-model partition; never reuse global residuals.
- Phase B development acceptance requires at least 2% pooled MAE improvement
  over Linear, 7 monthly wins, no seasonal MAE regression above 10%, absolute
  bias increase no greater than 250,000 raw units, and deterministic results.
  The reused-audit safety veto permits at most 10% MAE regression and requires
  finite predictions.
- Phase B is comparative retrospective research only. Retain and count
  negative predictions without clipping, use only the two supported conclusion
  labels, and never change or write a deployment artifact.
- Spike/drop candidates use a centered 29-day rolling median, rolling MAD, and a 4.5 score threshold.
- Forecasting target and reporting rolling features use `shift(1)` and complete 7-day or 30-day windows.
- Baseline predictors are the explicit `BASELINE_PREDICTOR_COLUMNS` contract; do not select every numeric column automatically.
- Weather comparisons append only `PAST_WEATHER_FEATURE_COLUMNS` through the explicit `WEATHER_AUGMENTED_PREDICTOR_COLUMNS` contract and must use the same eligible dates and chronological split as the baseline.
- Forecasting calendar features use annual Fourier terms and weekday indicators with Monday as the reference.
- Holiday and adjacent-day flags are known-in-advance predictors loaded from the committed reference table.
- Next-day inference must use `build_next_day_baseline_features` and require complete holiday coverage for the target year.
- Current-inclusive EDA trends, centered anomalies, and full-period segments are not same-day predictors.
- Primary temperature comparisons exclude warm-up and low-coverage days and treat the response as nonlinear.
- Temperature-extreme intensity is heating degrees below 18 C plus cooling degrees above 22 C; these are exploratory defaults, not optimized thresholds.
- Forecasting weather features align observations to the daily spine before shifting; their seven-day intensity mean uses `shift(1)` and a complete window, and missing weather never drops dates.
- Lagged observed weather is past-dated but requires a documented forecast issue cutoff and observation-release assumption before operational use.
- Holiday baselines use the median of the same weekday one to four weeks before and after the event, excluding warm-up and all holiday-centered windows.
- Holiday events require at least four control days. Low meter-reading coverage is retained and reported because it may be part of the holiday operating pattern.
- Model validation must split chronologically; never randomly shuffle daily time-series rows.
- Weekly evaluation predicts the total for the seven days after each forecast origin and uses only completed history for its fixed baseline rules.
- Weekly test windows embargo the six preceding origins so no included training target ends after the first test origin.
- The default weekly 20% period is a reused historical audit, not a fresh unseen test.
- Classical multi-horizon evaluation predicts the direct daily target on D + h for horizons 1, 3, 6, 7, 14, 30, and 60; it is not the cumulative weekly target.
- Classical training ends on forecast origin D, full 60-step paths are generated before actuals are joined, and development D + 60 targets must remain before the reused-audit boundary.
- Classical specifications are fixed ARIMA `(2, 1, 2)` with
  `seasonal_order=(0, 0, 0, 0)` and weekly SARIMA `(1, 1, 1)` with
  `seasonal_order=(1, 0, 1, 7)`. Both use `trend=None`,
  `enforce_stationarity=False`, and `enforce_invertibility=False`, with no
  order search or exogenous regressors.
- Baseline modeling reserves the final 20% by ordered rows and uses twelve complete monthly expanding-window backtests in the development period.
- Fit scalers and models on training rows only. Target-day observed weather is never a model predictor.
- Baseline models are previous-day persistence, previous-week persistence, standardized linear regression, and standardized ridge regression with predeclared `alpha=1.0`.
- The earlier operational system-model selection uses pooled development MAE
  only; benchmarks and historical-weather candidates are not eligible in that
  workflow. Phase A follows its separate fixed-segment selection rule above.
- The nonlinear candidate is histogram gradient boosting with fixed documented settings and `early_stopping=False`.
- Open the final holdout only after selection, then fit the unchanged winner on all eligible rows.
- Stronger-model tuning uses the locked eight `GradientBoostingRegressor` configurations and three inner complete months inside every outer development fold.
- Stronger-model promotion requires every rule in `docs/stronger-modeling.md`; never expand the search after seeing results.
- June-December 2024 is a reused audit for models introduced after baseline selection, not a fresh unseen test.
- `energy-predict-next-day` uses the stronger-model phase's selected artifact, which remains linear when promotion fails.

Change an invariant only when the task explicitly requires it. Update code, tests, `docs/analysis-methods.md`, and affected notebooks in the same logical change.

## Working Method

1. Make the smallest coherent change that solves the request.
2. Prefer existing package boundaries and vectorized pandas/numpy operations.
3. Add an abstraction only when it removes real duplication or isolates a stable responsibility.
4. Add focused synthetic tests before running the full private dataset.
5. Run `energy-analysis` when source contracts or processed features change.
6. Execute changed notebooks from top to bottom and visually inspect every new or changed figure.
7. Update the README, data dictionary, or methods document only where behavior changed.
8. Visually inspect every changed report figure before committing generated reports.
9. Commit each verified logical unit using Conventional Commits. Do not push unless asked.

## Verification

Use the project environment:

```bash
source .venv/bin/activate
python -m pytest -q
python -m compileall -q src tests
energy-analysis
energy-evaluate-classical
energy-evaluate-groups
energy-evaluate-trend-boosting
energy-train-baselines
energy-select-model
energy-train-stronger
energy-predict-next-day
git diff --check
git status --short
```

For notebook changes, also confirm every code cell has an execution count, no error output exists, and saved chart labels are readable.

## Commit Types

- `fix:` incorrect behavior or data handling
- `feat:` new analysis or capability
- `refactor:` structural change without intended behavior change
- `test:` test-only change
- `docs:` documentation-only change
- `chore:` local tooling or maintenance

Keep commits reviewable and never mix unrelated cleanup with behavioral changes.
