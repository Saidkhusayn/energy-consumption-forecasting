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

## Spike and Drop Candidates

The detector uses a centered 29-day rolling median. Deviation is divided by `1.4826 * rolling MAD`, where MAD is the rolling median absolute deviation. Scores of at least `4.5` are spikes and scores of at most `-4.5` are drops.

Candidates in the warm-up period or on low-coverage days are labeled as possible data-quality anomalies. Remaining candidates still require domain review; the method does not establish a cause.

## Consumer Segments

Each consumer's average daily use is total valid interval consumption divided by total observed interval days. Segments are assigned once using full-period quartiles:

- Low use: at or below the 25th percentile
- Medium use: between the 25th and 75th percentiles
- High use: above the 75th percentile

Fixed segments allow meaningful comparisons over time. They are descriptive consumption groups, not income, tariff, or payment-risk categories.

## Future Holiday and Weather Data

`daily_consumption_features.csv` provides one ISO date row per day plus calendar fields. Future Uzbekistan holiday and temperature tables should retain their source metadata, normalize to the same daily date key, and join on `date` only after location coverage and timezone are verified.

Do not interpret weather correlation as causation without controlling for seasonality, long-term trend, reporting coverage, and holidays.
