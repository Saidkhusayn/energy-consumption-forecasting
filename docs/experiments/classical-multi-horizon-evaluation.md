# Classical Multi-Horizon Evaluation

## Status

The evaluator is implemented for synthetic verification, but the official
private-data experiment has not been run. This pending report intentionally
contains no measured dates, origin counts, or forecast metrics.

The official command must be run only after the implementation is committed and
the Git working tree is clean:

```bash
energy-evaluate-classical
```

The command will regenerate this report from the same in-memory artifacts used
for its CSV and figure outputs. It will record the full source commit and the
Git-verified clean-tree state before writing any official result. Detailed
classical CSVs remain local and ignored by Git; privacy-safe figures and this
populated report are reviewed separately.

## Evaluation Contract

- Target: daily total system consumption on D + h.
- Unit: raw units; the physical meter unit is unconfirmed.
- Horizons: 1, 3, 6, 7, 14, 30, and 60 days.
- Scopes: `development` and `reused_historical_audit`.
- Origins: chronological month-end dates with complete training history and
  complete D + 60 targets.
- Models: `previous_day_persistence`, `weekly_seasonal_persistence`, fixed
  `arima`, and fixed `sarima_weekly`.
- Metrics: MAE, RMSE, MAPE, WAPE, mean error, and R-squared.

The future populated report will include the exact origin table,
scope/model/horizon metrics, fit-warning diagnostics, negative-prediction
counts, representative 60-day paths, and generated-output filenames. It will
not describe the reused historical audit as a fresh unseen test.

## Leakage Controls

Training ends on forecast origin D. No value after D is supplied to fitting or
to the persistence baselines. Every model produces its complete 60-step path
before actual targets are joined. Development origins are eligible only when
their D + 60 target remains within development, before the reused-audit
boundary. All models use the same origins and horizons, and dates are never
shuffled.

## Known Limitations

- The physical meter unit remains unconfirmed.
- Daily targets are reconstructed from cumulative readings.
- Source ingestion and release timestamps are unavailable.
- The classical orders are fixed research specifications, not optimized.
- Weekly seasonality is assumed as a research baseline.
- R-squared may be unstable with few forecast origins.
- Overlapping target dates and training histories correlate long-horizon
  errors.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- This retrospective experiment does not establish operational 2025 forecast
  accuracy.
