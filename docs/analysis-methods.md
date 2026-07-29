# Analysis Methods

This document records choices that affect how results should be interpreted. Change the code, tests, and this document together when a rule changes.

## Daily Consumption

Meter readings are cumulative. For each consumer, records are sorted by date and interval consumption is calculated as:

```text
current reading - previous reading
```

A valid interval has a positive date gap and a non-negative consumption delta. Its consumption is assigned evenly to `(previous_date, reading_date]`. The difference-array implementation performs this allocation without creating millions of consumer-day rows.

Known limitations:

- The physical meter unit is unconfirmed; values remain in raw units.
- Even allocation hides real within-interval daily variation.
- The first observation for each consumer cannot produce consumption.
- The first 30 dataset days are marked as pipeline warm-up.

## Quality Rules

- All rows in a duplicated `consumer_id` and `reading_date` group are excluded pending confirmation of the business rule.
- Negative consumption deltas are excluded and written for review because they may indicate a meter reset, replacement, or correction.
- Gaps longer than seven days are counted in quality outputs.
- A day is low coverage when reporting consumers are below 80% of the full-series daily median.

Quality flags provide context; they should not be silently removed from an EDA chart.

## Trend Features

- Rolling means: trailing 7-day and 30-day averages.
- Monthly charts: average daily consumption, avoiding month-length bias.
- Seasons: winter Dec-Feb, spring Mar-May, summer Jun-Aug, autumn Sep-Nov.
- Year comparison: average daily consumption for each calendar month and year.
- Weekday comparison: daily consumption relative to its local 30-day average.

These trend fields are retrospective EDA features. The rolling averages include the current date and are not predictors for that same date.

## Forecasting Features

The forecasting table is derived directly from the complete daily system series and keeps `total_consumption_raw_unit` as the target. Duplicate dates or gaps in the daily date spine are rejected so row shifts retain calendar-day meaning.

Target lags use 1, 2, 3, 7, 14, 28, 30, and 365 prior days. Target rolling means, standard deviations, medians, minima, and maxima use `total_consumption_raw_unit.shift(1)` with complete 7-day and 30-day windows. Change features compare prior-day, prior-week, and recent 7-day versus 30-day behavior. Reporting lags, rolling means, and the recent reporting trend follow the same past-only rule using `raw_reporting_consumers`.

Known-in-advance features include a linear time index, annual sine/cosine terms at one and two cycles per year, weekday indicators, and public-holiday flags. Monday is the omitted weekday reference for the baseline linear model. Holiday flags cover the holiday date, religious holidays, and the day before and after any public holiday.

`BASELINE_PREDICTOR_COLUMNS` is the supported first-model contract. It excludes raw ordinal calendar values, the optional 365-day lag, rolling minima/maxima, current-day diagnostics, and other highly correlated optional fields. `baseline_training_dataset.csv` keeps only complete rows for this contract. The full feature table retains early dates with missing historical features and provides short-term, baseline, and yearly availability flags.

Current-day reporting and quality fields are retained as diagnostic context, not treated as past-only predictors. Current-day reporting ratios are omitted. Centered anomaly features, current-inclusive EDA rolling averages, and consumer segments assigned from full-period behavior are also excluded. Phase A may use the fixed segment labels to define retrospective aggregate target series, but the labels remain excluded from predictors. Operational group assignment would require training-period-only or otherwise point-in-time-safe recalculation.

Same-day observed weather is not in the forecasting predictor contract or the
baseline training table. When the optional weather file is present, observed
average temperature is aligned to the complete daily spine before creating
one-day and seven-day lags. Prior-day heating and cooling degrees use the same
18 C and 22 C exploratory bases as the EDA. Extreme-intensity lags use one and
seven days, and the seven-day extreme-intensity mean is calculated from
`temperature_extreme_intensity_c.shift(1)` with a complete seven-day window.
Missing weather dates or average-temperature values remain missing and do not
remove forecasting rows. A separate availability flag identifies dates on
which every optional weather-history field is complete. These past-observation
features are part of
`LEAKAGE_SAFE_PREDICTOR_COLUMNS` but remain outside the conservative
`BASELINE_PREDICTOR_COLUMNS` contract. The explicit
`WEATHER_AUGMENTED_PREDICTOR_COLUMNS` contract appends only these seven fields
to the baseline, and `weather_augmented_training_dataset.csv` keeps rows where
both feature groups are complete. This supports a controlled ablation without
changing the original baseline definition.

The weather station/location and original source are unconfirmed. Lagged
observed weather is acceptable for the current retrospective experiment, but
operational use assumes each prior-day observation was finalized before the
forecast issue cutoff. The export has no weather observation-release timestamp
with which to verify that assumption, and observed weather for a target date is
not necessarily known at forecast time.
A production same-day or future temperature feature requires archived weather
forecasts with issue-time and valid-time metadata; realized target-date weather
must not be substituted.

These features are past-only relative to the completed daily table. Daily consumption is allocated retrospectively when a cumulative interval endpoint reading is available, so a production forecast must also confirm when each allocated target became observable. The current source contract has reading dates but no separate ingestion or release timestamps for reconstructing point-in-time snapshots.

## Baseline Model Evaluation

Model evaluation uses an ordered 80% development and 20% final-holdout split.
Within development, twelve expanding-window folds validate complete calendar
months from June 2023 through May 2024. Preprocessing and regression parameters
are fitted on earlier training rows only. Persistence, ordinary linear, and
fixed-alpha ridge baselines are compared with MAE, RMSE, WAPE, mean error, and
R-squared. Full definitions are in [modeling-methods.md](modeling-methods.md).

The weather-augmented comparison uses the same dates and folds but only lagged
observations. It remains retrospective research until the source, station, and
observation release timing are confirmed. No target-day realized weather is a
model predictor.

## Classical Multi-Horizon Evaluation

The classical workflow predicts the individual daily system total on D + h for
horizons 1, 3, 6, 7, 14, 30, and 60 days. It is distinct from the weekly Phase
W1 target, which is one cumulative total over D + 1 through D + 7.

Forecast origins are chronological calendar month ends. Training ends on D,
and every model creates a complete 60-step path before actual targets are
joined. A development origin is eligible only when its D + 60 target remains
within development and before the reused historical audit. All models use the
same origins and horizons.

The fixed research specifications are previous-day persistence, repeated
weekly seasonal persistence, ARIMA `(2, 1, 2)`, and weekly SARIMA with
nonseasonal order `(1, 1, 1)` and seasonal order `(1, 0, 1, 7)`. There is no
order search, tuning, weather input, or exogenous regressor. Results include
MAE, RMSE, zero-safe MAPE, WAPE, mean error, and R-squared. Full definitions are
in
[classical-multi-horizon-forecasting.md](classical-multi-horizon-forecasting.md).

## Retrospective Fixed-Segment Forecasting

Phase A is a **retrospective fixed-segment forecasting experiment** for the
Whole system, Low use, Medium use, and High use daily aggregate series. The
target for every series is consumption on D + 1. All four series use the same
eligible dates, ordered 80/20 split, and twelve complete monthly development
windows.

The experiment uses an explicit 19-predictor contract: a time index, two annual
sine/cosine harmonics, Tuesday-Sunday indicators, 1/7/14/30-day lags, and
shifted complete 7/30-day rolling means and standard deviations. Target-derived
features are built independently from each series' complete daily history
before incomplete rows are removed. No consumer identity, segment label,
reporting, weather, holiday, balance, or payment field is a predictor.

Previous-Day Persistence, standardized Linear Regression, and standardized
Ridge Regression are compared separately for each series. Selection uses
pooled development MAE only. Persistence is retained when it has the lowest
MAE; otherwise Linear is preferred when the Linear and Ridge MAEs differ by no
more than 0.5%, and the lower-MAE trained candidate is used outside that
tolerance. Selections are frozen before the reused historical audit.

The selected Whole system forecast is compared with the sum of the selected
Low use, Medium use, and High use forecasts on identical dates. Segment
membership comes from fixed full-period quartiles and is used only to define
retrospective target series. It is not an operational point-in-time-safe
assignment method. Full contracts are in
[group-forecasting.md](group-forecasting.md).

## Trend and Residual Gradient Boosting

Phase B evaluates the whole-system target on D+1 without changing the existing
baseline predictor contract. Five explicit signals are derived from the full
completed target history through D before eligible-row filtering:
C(D)-C(D-1), C(D)-C(D-7), the difference between completed 7-day and 30-day
means, and OLS slopes over the completed 7-day and 30-day windows. The two
slopes also define fixed local-linear-trend comparator forecasts by
extrapolating their fitted lines one step.

Direct and trend-residual `GradientBoostingRegressor` architectures receive the
33 baseline predictors plus these five signals. Direct boosting predicts the
target. Residual boosting first fits the fixed standardized Linear Regression
reference, calculates in-sample residual targets within that training
partition, and fits the booster to the residual. Both stages are reconstructed
inside every chronological inner fold and outer refit; no future or globally
precomputed residual enters training.

Each architecture searches the existing locked eight configurations
independently inside every outer training partition. Pooled inner MAE chooses
the configuration, with a 0.5% near-tie resolved by the fixed simpler-model
ordering. Development acceptance and the reused-audit safety veto are
predeclared. Negative predictions are reported without clipping. The only
conclusions are `residual_challenger_supported` and
`residual_challenger_not_supported`; this research workflow does not update the
operational model. Full details are in
[trend-residual-boosting.md](trend-residual-boosting.md).

## Spike and Drop Candidates

The detector uses a centered 29-day rolling median. Deviation is divided by `1.4826 * rolling MAD`, where MAD is the rolling median absolute deviation. Scores of at least `4.5` are spikes and scores of at most `-4.5` are drops.

Candidates in the warm-up period or on low-coverage days are labeled as possible data-quality anomalies. Remaining candidates still require domain review; the method does not establish a cause.

## Consumer Segments

Each consumer's average daily use is total valid interval consumption divided by total observed interval days. Segments are assigned once using full-period quartiles:

- Low use: at or below the 25th percentile
- Medium use: between the 25th and 75th percentiles
- High use: above the 75th percentile

Fixed segments allow meaningful retrospective comparisons over time. They are
descriptive consumption groups, not income, tariff, or payment-risk
categories. Phase A may use these labels to define aggregate target series, but
never as predictors; operational group forecasting would require an as-of
segment-assignment policy.

## Temperature Analysis

The provided weather series has one complete row for every date from 2022-01-01 through 2024-12-31. Standard `tavg`, `tmin`, and `tmax` fields are interpreted as degrees Celsius. The export does not embed its exact station/location or original source; those must be confirmed before production forecasting.

Primary temperature charts exclude pipeline warm-up and low-reporting days. They compare:

- Average consumption across cold (below 5 C), cool (5-15 C), mild (15-25 C), and hot (25 C or above) days.
- Consumption deviation from its trailing 30-day average, reducing long seasonal trend effects.
- Exploratory heating degrees below 18 C and cooling degrees above 22 C.
- Average daily consumption per contributing consumer for each stable segment.

The EDA also combines its cold and hot terms as:

```text
temperature_extreme_intensity_c =
    max(18 - temperature_avg_c, 0)
    + max(temperature_avg_c - 22, 0)
```

The value is zero from 18 C through 22 C, increases below 18 C, and increases
above 22 C. The bases are the repository's current exploratory defaults; they
have not been optimized or proven to be the best thresholds.

Temperature response is expected to be nonlinear, so a single Pearson correlation is not treated as the main conclusion. The notebook includes a quadratic descriptive fit and temperature-bin averages. These describe association, not causation.

## Holiday Analysis

The committed reference table contains Uzbekistan's nine statutory non-working holiday dates for each year from 2022 through 2024. Fixed holidays come from government labor guidance. Year-specific presidential decisions provide the Gregorian dates for Ramadan Hayit and Qurbon Hayit. The table records the holiday date itself, not transferred weekends or additional non-working days.

Each exact holiday date is compared with the median consumption of the same weekday one to four weeks before and after it. This local baseline reduces weekday and short-term seasonal differences. Dates within three days of any public holiday are excluded as controls so nearby holiday activity does not define the baseline.

The event is eligible when it is outside the 30-day pipeline warm-up and has at least four control dates. Low meter-reading coverage does not remove a holiday event because reduced reading activity may be part of the holiday operating pattern; it remains an explicit quality flag. The notebook also examines the three days before and after each holiday.

Interpretation limits:

- There are only two eligible New Year observations and three observations for every other holiday.
- Most holiday dates have low raw meter-reading coverage.
- Even interval allocation smooths real day-level changes when readings span a holiday.
- The baseline controls for weekday and nearby season, but not temperature, tariffs, outages, or extra days off.
- Results describe associations in this meter dataset and do not estimate a causal holiday effect.

Do not interpret weather or holiday associations as causation without controlling for seasonality, long-term trend, reporting coverage, and their overlap.
