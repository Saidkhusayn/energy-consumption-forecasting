# Baseline Modeling Results

## What Was Predicted

The models predict **one daily system-consumption value for the next day**. The monthly windows are evaluation periods, not monthly consumption predictions. Each backtest month contains one prediction for every day in that month.

- Data range: 2022-01-31 to 2024-12-31
- Final holdout begins: 2024-06-01
- Target unit: unconfirmed raw meter unit

## Final Holdout Results

| Model | MAE | WAPE |
| --- | --- | --- |
| Previous day | 4.151 million | 4.04% |
| Ridge - baseline | 3.700 million | 3.60% |
| Linear - historical weather | 3.115 million | 3.04% |

## Main Findings

- The best weather-free holdout result was **Ridge - baseline**, with MAE of **3.700 million raw units** and WAPE of **3.60%**.
- Its MAE was 10.9% lower than the previous-day benchmark.

- The lowest historical-weather holdout MAE was **3.115 million raw units**, 15.8% below the best weather-free result.
- This weather result is retrospective research. It is not yet an operational forecast because the source release timing and archived target-date forecasts are not documented.

## How to Read the Charts

1. `figures/01_holdout_wape_comparison.png` compares final error across all models. Lower bars are better.
2. `figures/02_monthly_mae.png` shows whether daily forecast accuracy changes between evaluation months.
3. `figures/03_seasonal_mae.png` groups the same daily errors into seasons.
4. `figures/04_holdout_actual_vs_predicted.png` compares seven-day averages of actual and predicted daily consumption so the overall fit is readable.

## Decision and Limitations

The baseline phase is complete enough to establish a benchmark. The next step is error analysis and a controlled comparison with one stronger nonlinear model, while keeping the same monthly windows and final holdout rules. The final holdout should not be reused repeatedly for tuning.

These results measure one-day-ahead forecasting with newly completed history available each day. They do not measure a forecast made months in advance. Daily operational predictions for 2025 cannot be verified until actual 2025 consumption is available.
