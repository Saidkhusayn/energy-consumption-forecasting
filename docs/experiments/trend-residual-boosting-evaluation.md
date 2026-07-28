# Trend and Residual Gradient Boosting Evaluation

## Status

Official private-data evaluation has not yet been run. This tracked file is a
pending report template and contains no measured dates, metrics, selections, or
improvement claims.

The official command must run from a clean working tree after the
implementation is committed. The populated report will record the full source
commit, Git-verified clean-tree state, evaluation date, and input basename. The
detailed generated CSVs remain local and ignored by Git.

## Experiment Contract

- Target: whole-system `total_consumption_raw_unit` on D+1
- Unit: raw units; the physical meter unit is unconfirmed
- Scope: comparative retrospective research experiment
- Split: ordered development period and reused historical audit
- Outer evaluation: twelve complete expanding monthly development windows
- Inner tuning: three complete months inside each outer training partition
- Candidate search: the repository's locked eight gradient-boosting
  configurations
- Primary metric: pooled development MAE
- Audit status: reused historical audit, not a fresh unseen test

The report generated from official artifacts will include the exact predictor
contract, split ranges, independently selected direct and residual booster
configurations, model metrics, acceptance rules, diagnostics, and output
filenames.

## Models

- `linear_reference`
- `local_linear_trend_7`
- `local_linear_trend_30`
- `direct_gradient_boosting`
- `trend_residual_gradient_boosting`

The residual challenger will be described only as
`residual_challenger_supported` or
`residual_challenger_not_supported`. This experiment cannot approve deployment
or replace the current operational artifact.

## Required Limitations

- The physical meter unit remains unconfirmed.
- Daily consumption is reconstructed from cumulative readings.
- Source ingestion and release timestamps are unavailable.
- Evaluation is retrospective.
- The reused historical audit is not a fresh unseen test.
- No verified 2025 actual target data exists.
- Trend features and permutation importance do not establish causality.
- The fixed search space and thresholds are not proof of optimality.
- No official private-data improvement has yet been demonstrated.
