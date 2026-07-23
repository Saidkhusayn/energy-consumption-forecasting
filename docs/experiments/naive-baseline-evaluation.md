# Naive Baseline Evaluation

## Experiment metadata

- Experiment name: `naive_baseline_evaluation`
- Evaluation date: `2026-07-22`
- Git commit: `8c3a80eea8c983ae714110e0f99c5c7e24e9d05c`
- Source working tree: `clean`
- Input filename: `baseline_training_dataset.csv`
- Target: `total_consumption_raw_unit`
- Unit description: raw meter units
- Forecast horizon: one day ahead
- Eligible rows: 1,066
- Eligible date range: 2022-01-31 through 2024-12-31

Git verified the source working tree as `clean` before any evaluation output was created, so the commit above identifies the implementation used for these results.

## Baseline rules

These are fixed benchmark rules, not trained machine-learning models. Predictions use the lag and rolling columns created from the complete daily timeline.

| Baseline rule | Definition |
| --- | --- |
| previous_day | Use consumption_lag_1 (consumption on D - 1). |
| previous_week | Use consumption_lag_7 (consumption on D - 7). |
| previous_7_day_mean | Use consumption_rolling_mean_7 (mean from D - 7 through D - 1). |

## Chronological evaluation

The first `floor(N * 0.80)` eligible rows form the development period (852 rows), and the remaining 214 rows form the untouched final holdout. Walk-forward validation uses exactly 365 initial training rows and 4 consecutive, near-equal validation blocks. Dates are never shuffled.

This is a rolling one-day-ahead retrospective evaluation: each prediction uses the already-built lag or prior-seven-day mean for its target date. Later holdout dates can therefore use observations from earlier holdout dates after those observations would have become historical; this is not a fixed-origin recursive forecast of the entire holdout.

| Split | Fold | Role | Start | End | Rows |
| --- | --- | --- | --- | --- | --- |
| development_period |  | development | 2022-01-31 | 2024-05-31 | 852 |
| fold_1_training | 1 | training | 2022-01-31 | 2023-01-30 | 365 |
| fold_1_validation | 1 | validation | 2023-01-31 | 2023-06-01 | 122 |
| fold_2_training | 2 | training | 2022-01-31 | 2023-06-01 | 487 |
| fold_2_validation | 2 | validation | 2023-06-02 | 2023-10-01 | 122 |
| fold_3_training | 3 | training | 2022-01-31 | 2023-10-01 | 609 |
| fold_3_validation | 3 | validation | 2023-10-02 | 2024-01-31 | 122 |
| fold_4_training | 4 | training | 2022-01-31 | 2024-01-31 | 731 |
| fold_4_validation | 4 | validation | 2024-02-01 | 2024-05-31 | 121 |
| final_holdout |  | test | 2024-06-01 | 2024-12-31 | 214 |

## Results

MAE and RMSE use every evaluated row. MAPE excludes only rows whose actual target is zero; the final two columns make those exclusions explicit.

| Stage | Fold | Rule | Start | End | Rows | MAE | RMSE | MAPE (%) | MAPE rows | Zero actuals excluded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| walk_forward_validation | 1 | previous_day | 2023-01-31 | 2023-06-01 | 122 | 2802129.514955 | 4466010.380037 | 3.433463 | 122 | 0 |
| walk_forward_validation | 1 | previous_week | 2023-01-31 | 2023-06-01 | 122 | 8790236.724456 | 13961402.982672 | 10.020625 | 122 | 0 |
| walk_forward_validation | 1 | previous_7_day_mean | 2023-01-31 | 2023-06-01 | 122 | 5944459.973955 | 8732851.937217 | 6.888808 | 122 | 0 |
| walk_forward_validation | 2 | previous_day | 2023-06-02 | 2023-10-01 | 122 | 3936723.873105 | 5664814.078469 | 4.305848 | 122 | 0 |
| walk_forward_validation | 2 | previous_week | 2023-06-02 | 2023-10-01 | 122 | 14199381.135826 | 17934441.025673 | 15.586799 | 122 | 0 |
| walk_forward_validation | 2 | previous_7_day_mean | 2023-06-02 | 2023-10-01 | 122 | 8784085.240474 | 11610546.402286 | 9.791934 | 122 | 0 |
| walk_forward_validation | 3 | previous_day | 2023-10-02 | 2024-01-31 | 122 | 3375913.181229 | 5028086.252347 | 3.240422 | 122 | 0 |
| walk_forward_validation | 3 | previous_week | 2023-10-02 | 2024-01-31 | 122 | 11220002.866323 | 16257392.476846 | 10.473062 | 122 | 0 |
| walk_forward_validation | 3 | previous_7_day_mean | 2023-10-02 | 2024-01-31 | 122 | 7219477.501265 | 10442913.927161 | 6.773262 | 122 | 0 |
| walk_forward_validation | 4 | previous_day | 2024-02-01 | 2024-05-31 | 121 | 3117398.789483 | 4681001.022025 | 3.110824 | 121 | 0 |
| walk_forward_validation | 4 | previous_week | 2024-02-01 | 2024-05-31 | 121 | 9657366.193968 | 13231323.538790 | 9.559377 | 121 | 0 |
| walk_forward_validation | 4 | previous_7_day_mean | 2024-02-01 | 2024-05-31 | 121 | 6351936.358039 | 8731211.721831 | 6.279503 | 121 | 0 |
| walk_forward_overall |  | previous_day | 2023-01-31 | 2024-05-31 | 487 | 3308432.802835 | 4981279.226426 | 3.523485 | 487 | 0 |
| walk_forward_overall |  | previous_week | 2023-01-31 | 2024-05-31 | 487 | 10969435.396542 | 15463349.073499 | 11.413766 | 487 | 0 |
| walk_forward_overall |  | previous_7_day_mean | 2023-01-31 | 2024-05-31 | 487 | 7076474.477695 | 9956702.772512 | 7.435746 | 487 | 0 |
| final_holdout |  | previous_day | 2024-06-01 | 2024-12-31 | 214 | 4151381.113156 | 5777933.547409 | 3.982935 | 214 | 0 |
| final_holdout |  | previous_week | 2024-06-01 | 2024-12-31 | 214 | 11043030.370314 | 15308601.545363 | 10.393329 | 214 | 0 |
| final_holdout |  | previous_7_day_mean | 2024-06-01 | 2024-12-31 | 214 | 7328903.892095 | 10080036.790788 | 6.950897 | 214 | 0 |

## Generated outputs

- `naive_baseline_predictions.csv`
- `naive_baseline_metrics.csv`
- `naive_baseline_splits.csv`

## Known limitations

- The physical meter unit is unconfirmed, so values remain labelled as raw meter units.
- This evaluation is retrospective and does not establish prospective operational performance.
- The daily target was reconstructed by evenly allocating cumulative-reading intervals across `(previous_date, reading_date]`.
- The source data lacks ingestion and release timestamps needed to verify full point-in-time operational availability.
- No 2025 accuracy can be calculated without actual 2025 consumption.
- Step 1 contains no trained model and no weather comparison.
