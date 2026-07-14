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

Target lags use 1, 7, 14, 30, and 365 prior days. Target rolling means and standard deviations use `total_consumption_raw_unit.shift(1)` with complete 7-day and 30-day windows. Reporting lags and rolling means follow the same past-only rule using `raw_reporting_consumers`. Early rows remain present with missing features; availability flags identify complete short-term and yearly histories.

Current-day reporting and quality fields are retained as diagnostic context, not treated as past-only predictors. Current-day reporting ratios are omitted. Centered anomaly features, current-inclusive EDA rolling averages, and consumer segments assigned from full-period behavior are also excluded. Consumer segments would require recalculation using training-period-only information before predictive use.

These features are past-only relative to the completed daily table. Daily consumption is allocated retrospectively when a cumulative interval endpoint reading is available, so a production forecast must also confirm when each allocated target became observable. The current source contract has reading dates but no separate ingestion or release timestamps for reconstructing point-in-time snapshots.

## Spike and Drop Candidates

The detector uses a centered 29-day rolling median. Deviation is divided by `1.4826 * rolling MAD`, where MAD is the rolling median absolute deviation. Scores of at least `4.5` are spikes and scores of at most `-4.5` are drops.

Candidates in the warm-up period or on low-coverage days are labeled as possible data-quality anomalies. Remaining candidates still require domain review; the method does not establish a cause.

## Consumer Segments

Each consumer's average daily use is total valid interval consumption divided by total observed interval days. Segments are assigned once using full-period quartiles:

- Low use: at or below the 25th percentile
- Medium use: between the 25th and 75th percentiles
- High use: above the 75th percentile

Fixed segments allow meaningful comparisons over time. They are descriptive consumption groups, not income, tariff, or payment-risk categories.

## Temperature Analysis

The provided weather series has one complete row for every date from 2022-01-01 through 2024-12-31. Standard `tavg`, `tmin`, and `tmax` fields are interpreted as degrees Celsius. The export does not embed its exact station/location or original source; those must be confirmed before production forecasting.

Primary temperature charts exclude pipeline warm-up and low-reporting days. They compare:

- Average consumption across cold (below 5 C), cool (5-15 C), mild (15-25 C), and hot (25 C or above) days.
- Consumption deviation from its trailing 30-day average, reducing long seasonal trend effects.
- Exploratory heating degrees below 18 C and cooling degrees above 22 C.
- Average daily consumption per contributing consumer for each stable segment.

Temperature response is expected to be nonlinear, so a single Pearson correlation is not treated as the main conclusion. The notebook includes a quadratic descriptive fit and temperature-bin averages. These describe association, not causation.

## Future Holiday Data

`daily_consumption_features.csv` provides one ISO date row per day plus calendar fields. Future Uzbekistan holiday tables should retain source metadata and normalize to the same `date` key.

Do not interpret weather correlation as causation without controlling for seasonality, long-term trend, reporting coverage, and holidays.
