"""
Build a daily system-level electricity consumption series from cumulative meter readings.

Assumptions:
- Reading CSVs contain columns: consumer_id, reading_date, reading
- reading is cumulative, so consumption is current reading - previous reading per consumer
- If two readings for the same consumer are separated by a gap, consumption is spread evenly
  over the days between the readings.
- Negative deltas and duplicate consumer-date records are flagged and excluded from the
  first clean daily series. They are written to separate reports for review.

Run from the project root, or edit INPUT_DIR.
"""

from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "consumption_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

reading_files = sorted(INPUT_DIR.glob("meter_readings_*.csv"))
if not reading_files:
    raise FileNotFoundError(
        "No meter reading CSV files found. Expected files matching meter_readings_*.csv"
    )

print(f'Reading {len(reading_files)} files...')
parts = []
for path in reading_files:
    df = pd.read_csv(
        path,
        dtype={'consumer_id': 'int64', 'reading': 'int64'},
        parse_dates=['reading_date']
    )
    df['source_file'] = Path(path).name
    parts.append(df)
    print(f'  {Path(path).name}: {len(df):,} rows')

raw = pd.concat(parts, ignore_index=True)
raw.sort_values(['consumer_id', 'reading_date'], inplace=True, kind='mergesort')

# Basic coverage counts from raw readings
raw_daily_reporting = (
    raw.groupby('reading_date')
       .agg(raw_reading_rows=('consumer_id', 'size'),
            raw_reporting_consumers=('consumer_id', 'nunique'))
       .reset_index()
       .rename(columns={'reading_date': 'date'})
)

# Duplicate consumer-date records: flagged and removed from the first clean calculation
# because they create zero-day intervals and often represent replacement/reset situations.
dup_mask = raw.duplicated(['consumer_id', 'reading_date'], keep=False)
duplicate_rows = raw.loc[dup_mask].copy()
duplicate_rows.to_csv(OUTPUT_DIR / 'duplicate_consumer_date_rows.csv', index=False)

clean_base = raw.loc[~dup_mask, ['consumer_id', 'reading_date', 'reading']].copy()
clean_base.sort_values(['consumer_id', 'reading_date'], inplace=True, kind='mergesort')

# Compute per-consumer intervals
clean_base['previous_date'] = clean_base.groupby('consumer_id')['reading_date'].shift()
clean_base['previous_reading'] = clean_base.groupby('consumer_id')['reading'].shift()
intervals = clean_base.dropna(subset=['previous_date']).copy()
intervals['days_between'] = (intervals['reading_date'] - intervals['previous_date']).dt.days.astype('int32')
intervals['consumption_delta'] = intervals['reading'] - intervals['previous_reading']

# Save negative intervals for manual review
negative_cases = intervals.loc[intervals['consumption_delta'] < 0, [
    'consumer_id', 'previous_date', 'reading_date', 'previous_reading', 'reading',
    'days_between', 'consumption_delta'
]].copy()
negative_cases.to_csv(OUTPUT_DIR / 'negative_delta_cases.csv', index=False)

# First clean daily system series: valid interval = positive/zero delta and positive date gap
valid = intervals.loc[(intervals['days_between'] > 0) & (intervals['consumption_delta'] >= 0)].copy()
valid['daily_allocated_consumption'] = valid['consumption_delta'] / valid['days_between']

# Create date index for system series
start_date = raw['reading_date'].min()
end_date = raw['reading_date'].max()
all_dates = pd.date_range(start_date, end_date, freq='D')
date_to_idx = pd.Series(np.arange(len(all_dates), dtype=np.int32), index=all_dates)

# Difference-array aggregation without exploding intervals into daily rows.
# Consumption interval is assigned to days (previous_date, reading_date], i.e. previous_date+1 through reading_date.
starts = valid['previous_date'] + pd.Timedelta(days=1)
ends = valid['reading_date']
start_idx = date_to_idx.loc[starts].to_numpy()
end_idx = date_to_idx.loc[ends].to_numpy()

n = len(all_dates)
cons_diff = np.zeros(n + 1, dtype='float64')
count_diff = np.zeros(n + 1, dtype='int64')
zero_count_diff = np.zeros(n + 1, dtype='int64')

rates = valid['daily_allocated_consumption'].to_numpy(dtype='float64')
np.add.at(cons_diff, start_idx, rates)
np.add.at(cons_diff, end_idx + 1, -rates)

ones = np.ones(len(valid), dtype='int64')
np.add.at(count_diff, start_idx, ones)
np.add.at(count_diff, end_idx + 1, -ones)

zero_mask = valid['consumption_delta'].to_numpy() == 0
np.add.at(zero_count_diff, start_idx[zero_mask], 1)
np.add.at(zero_count_diff, end_idx[zero_mask] + 1, -1)

system_daily = pd.DataFrame({
    'date': all_dates,
    'total_consumption_raw_unit': np.cumsum(cons_diff[:-1]),
    'intervals_contributing': np.cumsum(count_diff[:-1]),
    'zero_delta_intervals_contributing': np.cumsum(zero_count_diff[:-1]),
})

# Merge raw reporting coverage and anomaly counts by current reading date
neg_by_date = negative_cases.groupby('reading_date').size().rename('negative_delta_count').reset_index().rename(columns={'reading_date': 'date'})
dup_by_date = duplicate_rows.groupby('reading_date').size().rename('duplicate_key_rows').reset_index().rename(columns={'reading_date': 'date'})
long_gap_by_date = intervals.loc[intervals['days_between'] > 7].groupby('reading_date').size().rename('long_gap_gt_7_count').reset_index().rename(columns={'reading_date': 'date'})

system_daily = system_daily.merge(raw_daily_reporting, on='date', how='left')
system_daily = system_daily.merge(neg_by_date, on='date', how='left')
system_daily = system_daily.merge(dup_by_date, on='date', how='left')
system_daily = system_daily.merge(long_gap_by_date, on='date', how='left')
for col in ['raw_reading_rows', 'raw_reporting_consumers', 'negative_delta_count', 'duplicate_key_rows', 'long_gap_gt_7_count']:
    system_daily[col] = system_daily[col].fillna(0).astype('int64')

# Useful if the unit is confirmed as Wh later.
system_daily['total_consumption_kwh_if_raw_is_wh'] = system_daily['total_consumption_raw_unit'] / 1000.0

median_reporting = system_daily['raw_reporting_consumers'].median()
system_daily['low_reporting_coverage_flag'] = system_daily['raw_reporting_consumers'] < (0.8 * median_reporting)

system_daily.to_csv(OUTPUT_DIR / 'daily_system_consumption_v1.csv', index=False)

monthly = system_daily.copy()
monthly['month'] = monthly['date'].dt.to_period('M').astype(str)
monthly_series = monthly.groupby('month').agg(
    total_consumption_raw_unit=('total_consumption_raw_unit', 'sum'),
    total_consumption_kwh_if_raw_is_wh=('total_consumption_kwh_if_raw_is_wh', 'sum'),
    avg_daily_consumption_raw_unit=('total_consumption_raw_unit', 'mean'),
    avg_raw_reporting_consumers=('raw_reporting_consumers', 'mean'),
    max_raw_reporting_consumers=('raw_reporting_consumers', 'max'),
    low_reporting_days=('low_reporting_coverage_flag', 'sum'),
    negative_delta_count=('negative_delta_count', 'sum'),
    duplicate_key_rows=('duplicate_key_rows', 'sum'),
    long_gap_gt_7_count=('long_gap_gt_7_count', 'sum')
).reset_index()
monthly_series.to_csv(OUTPUT_DIR / 'monthly_system_consumption_v1.csv', index=False)

missing_global_dates = pd.Index(all_dates).difference(pd.Index(raw_daily_reporting['date']))
summary = pd.DataFrame([
    ['reading_files', len(reading_files)],
    ['raw_rows', len(raw)],
    ['unique_consumers', raw['consumer_id'].nunique()],
    ['date_min', str(start_date.date())],
    ['date_max', str(end_date.date())],
    ['duplicate_consumer_date_rows', int(dup_mask.sum())],
    ['duplicate_consumer_date_groups', int(duplicate_rows.groupby(['consumer_id','reading_date']).ngroups) if len(duplicate_rows) else 0],
    ['computed_intervals_after_duplicate_removal', len(intervals)],
    ['valid_nonnegative_intervals_used', len(valid)],
    ['negative_delta_intervals_excluded', len(negative_cases)],
    ['zero_delta_intervals_kept', int((valid['consumption_delta'] == 0).sum())],
    ['positive_delta_intervals_kept', int((valid['consumption_delta'] > 0).sum())],
    ['long_gap_gt_7_intervals', int((intervals['days_between'] > 7).sum())],
    ['long_gap_gt_30_intervals', int((intervals['days_between'] > 30).sum())],
    ['max_days_between_readings', int(intervals['days_between'].max())],
    ['median_raw_reporting_consumers_per_day', float(median_reporting)],
    ['low_reporting_days_lt_80pct_median', int(system_daily['low_reporting_coverage_flag'].sum())],
    ['global_dates_with_no_raw_readings', len(missing_global_dates)],
    ['global_missing_dates_list', ', '.join(d.strftime('%Y-%m-%d') for d in missing_global_dates[:20])],
])
summary.columns = ['metric', 'value']
summary.to_csv(OUTPUT_DIR / 'data_quality_summary_v1.csv', index=False)

print('\nSaved outputs to:', OUTPUT_DIR)
print(summary.to_string(index=False))
print('\nDaily series head:')
print(system_daily.head().to_string(index=False))
print('\nMonthly series tail:')
print(monthly_series.tail().to_string(index=False))
