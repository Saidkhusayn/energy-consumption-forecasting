"""Leakage-safe naive-baseline evaluation for the daily system target."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import floor
from numbers import Integral, Real
from pathlib import Path
from typing import Final, Iterable

import numpy as np
import pandas as pd


EXPERIMENT_NAME: Final = "naive_baseline_evaluation"
DATE_COLUMN: Final = "date"
TARGET_COLUMN: Final = "total_consumption_raw_unit"
UNIT_DESCRIPTION: Final = "raw meter units"
FORECAST_HORIZON: Final = "one day ahead"

BASELINE_RULE_COLUMNS: Final = (
    ("previous_day", "consumption_lag_1"),
    ("previous_week", "consumption_lag_7"),
    ("previous_7_day_mean", "consumption_rolling_mean_7"),
)
BASELINE_RULE_NAMES: Final = tuple(rule for rule, _ in BASELINE_RULE_COLUMNS)
REQUIRED_INPUT_COLUMNS: Final = (
    DATE_COLUMN,
    TARGET_COLUMN,
    *(column for _, column in BASELINE_RULE_COLUMNS),
)

DEFAULT_DEVELOPMENT_FRACTION: Final = 0.80
DEFAULT_INITIAL_TRAINING_ROWS: Final = 365
DEFAULT_FOLD_COUNT: Final = 4

PREDICTIONS_FILENAME: Final = "naive_baseline_predictions.csv"
METRICS_FILENAME: Final = "naive_baseline_metrics.csv"
SPLITS_FILENAME: Final = "naive_baseline_splits.csv"

PREDICTION_COLUMNS: Final = (
    "experiment_name",
    "evaluation_stage",
    "fold",
    "date",
    "baseline_rule",
    "actual_total_consumption_raw_unit",
    "predicted_total_consumption_raw_unit",
    "error_raw_unit",
    "absolute_error_raw_unit",
    "squared_error_raw_unit_squared",
    "absolute_percentage_error_percent",
    "mape_eligible",
)
METRIC_COLUMNS: Final = (
    "experiment_name",
    "evaluation_stage",
    "fold",
    "baseline_rule",
    "evaluation_start_date",
    "evaluation_end_date",
    "rows_evaluated",
    "mae_raw_unit",
    "rmse_raw_unit",
    "mape_percent",
    "mape_rows_used",
    "mape_zero_actual_rows_excluded",
)
SPLIT_COLUMNS: Final = (
    "split_name",
    "fold",
    "role",
    "start_date",
    "end_date",
    "row_count",
)


@dataclass(frozen=True)
class WalkForwardFold:
    """One expanding training window and its consecutive validation block."""

    fold: int
    training: pd.DataFrame
    validation: pd.DataFrame


@dataclass(frozen=True)
class ChronologicalEvaluationSplit:
    """Development, walk-forward, and final-holdout partitions."""

    development: pd.DataFrame
    holdout: pd.DataFrame
    folds: tuple[WalkForwardFold, ...]


@dataclass(frozen=True)
class EvaluationArtifacts:
    """All in-memory artifacts produced by one baseline evaluation."""

    experiment_name: str
    development_fraction: float
    initial_training_rows: int
    fold_count: int
    eligible_data: pd.DataFrame
    chronological_split: ChronologicalEvaluationSplit
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    splits: pd.DataFrame


def validate_evaluation_input(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the eligible table without sorting or repairing its rows."""

    missing_columns = [
        column for column in REQUIRED_INPUT_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Evaluation input is missing required columns: "
            + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("Evaluation input must contain at least one row.")

    validated = data.loc[:, REQUIRED_INPUT_COLUMNS].copy()
    if validated[DATE_COLUMN].isna().any():
        raise ValueError("Evaluation dates must not be missing.")

    try:
        parsed_dates = pd.to_datetime(
            validated[DATE_COLUMN], errors="raise", format="mixed"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Evaluation dates must be valid calendar dates.") from exc

    if parsed_dates.isna().any():
        raise ValueError("Evaluation dates must not be missing.")
    if parsed_dates.dt.tz is not None:
        raise ValueError("Evaluation dates must be timezone-naive calendar dates.")
    if not parsed_dates.eq(parsed_dates.dt.normalize()).all():
        raise ValueError("Evaluation dates must not include time-of-day values.")
    if parsed_dates.duplicated().any():
        raise ValueError("Evaluation dates must not contain duplicates.")
    if not parsed_dates.is_monotonic_increasing:
        raise ValueError(
            "Evaluation dates must already be in strictly ascending order."
        )
    date_differences = parsed_dates.diff().iloc[1:]
    if not date_differences.eq(pd.Timedelta(days=1)).all():
        raise ValueError("Evaluation dates must be consecutive calendar days.")
    validated[DATE_COLUMN] = parsed_dates

    for column in REQUIRED_INPUT_COLUMNS[1:]:
        try:
            numeric_values = pd.to_numeric(validated[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Evaluation column {column!r} must contain numeric values."
            ) from exc
        numeric_array = numeric_values.to_numpy(dtype=float)
        if not np.isfinite(numeric_array).all():
            raise ValueError(
                f"Evaluation column {column!r} must contain only finite values."
            )
        validated[column] = numeric_array

    return validated.reset_index(drop=True)


def chronological_development_holdout_split(
    data: pd.DataFrame,
    *,
    development_fraction: float = DEFAULT_DEVELOPMENT_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ordered eligible rows using a floor-based chronological cutoff."""

    if isinstance(development_fraction, bool) or not isinstance(
        development_fraction, Real
    ):
        raise ValueError("Development fraction must be a finite number.")
    if not np.isfinite(development_fraction):
        raise ValueError("Development fraction must be a finite number.")
    if development_fraction <= 0 or development_fraction > 1:
        raise ValueError("Development fraction must be greater than 0 and at most 1.")

    development_row_count = floor(len(data) * development_fraction)
    development = data.iloc[:development_row_count].copy()
    holdout = data.iloc[development_row_count:].copy()
    if development.empty:
        raise ValueError("The chronological development period is empty.")
    if holdout.empty:
        raise ValueError("The final chronological holdout must not be empty.")
    return development, holdout


def build_expanding_window_folds(
    development: pd.DataFrame,
    *,
    initial_training_rows: int = DEFAULT_INITIAL_TRAINING_ROWS,
    fold_count: int = DEFAULT_FOLD_COUNT,
) -> tuple[WalkForwardFold, ...]:
    """Create consecutive array-split validation blocks with expanding history."""

    if isinstance(initial_training_rows, bool) or not isinstance(
        initial_training_rows, Integral
    ):
        raise ValueError("Initial training rows must be a positive integer.")
    if initial_training_rows <= 0:
        raise ValueError("Initial training rows must be a positive integer.")
    if isinstance(fold_count, bool) or not isinstance(fold_count, Integral):
        raise ValueError("Fold count must be a positive integer.")
    if fold_count <= 0:
        raise ValueError("Fold count must be a positive integer.")

    validation_row_count = len(development) - initial_training_rows
    if validation_row_count < fold_count:
        raise ValueError(
            "Insufficient rows: the development period must contain at least "
            f"{initial_training_rows} initial training rows plus {fold_count} "
            "non-empty validation rows."
        )

    validation_positions = np.arange(initial_training_rows, len(development))
    validation_blocks = np.array_split(validation_positions, fold_count)
    folds: list[WalkForwardFold] = []
    for fold_number, validation_block in enumerate(validation_blocks, start=1):
        validation_start = int(validation_block[0])
        folds.append(
            WalkForwardFold(
                fold=fold_number,
                training=development.iloc[:validation_start].copy(),
                validation=development.iloc[validation_block].copy(),
            )
        )
    return tuple(folds)


def create_chronological_evaluation_split(
    data: pd.DataFrame,
    *,
    development_fraction: float = DEFAULT_DEVELOPMENT_FRACTION,
    initial_training_rows: int = DEFAULT_INITIAL_TRAINING_ROWS,
    fold_count: int = DEFAULT_FOLD_COUNT,
) -> ChronologicalEvaluationSplit:
    """Create the complete development, fold, and untouched holdout plan."""

    development, holdout = chronological_development_holdout_split(
        data,
        development_fraction=development_fraction,
    )
    folds = build_expanding_window_folds(
        development,
        initial_training_rows=initial_training_rows,
        fold_count=fold_count,
    )
    return ChronologicalEvaluationSplit(
        development=development,
        holdout=holdout,
        folds=folds,
    )


def _build_prediction_rows(
    evaluation_rows: pd.DataFrame,
    *,
    experiment_name: str,
    evaluation_stage: str,
    fold_number: int | None,
) -> pd.DataFrame:
    rule_count = len(BASELINE_RULE_COLUMNS)
    actual = np.repeat(
        evaluation_rows[TARGET_COLUMN].to_numpy(dtype=float), rule_count
    )
    prediction_matrix = evaluation_rows.loc[
        :, [column for _, column in BASELINE_RULE_COLUMNS]
    ].to_numpy(dtype=float)
    predicted = prediction_matrix.reshape(-1)
    error = predicted - actual
    mape_eligible = actual != 0
    absolute_percentage_error = np.full(len(actual), np.nan, dtype=float)
    absolute_percentage_error[mape_eligible] = (
        np.abs(error[mape_eligible]) / np.abs(actual[mape_eligible]) * 100
    )

    result = pd.DataFrame(
        {
            "experiment_name": experiment_name,
            "evaluation_stage": evaluation_stage,
            "fold": fold_number,
            DATE_COLUMN: np.repeat(
                evaluation_rows[DATE_COLUMN].to_numpy(), rule_count
            ),
            "baseline_rule": np.tile(BASELINE_RULE_NAMES, len(evaluation_rows)),
            "actual_total_consumption_raw_unit": actual,
            "predicted_total_consumption_raw_unit": predicted,
            "error_raw_unit": error,
            "absolute_error_raw_unit": np.abs(error),
            "squared_error_raw_unit_squared": np.square(error),
            "absolute_percentage_error_percent": absolute_percentage_error,
            "mape_eligible": mape_eligible,
        },
        columns=PREDICTION_COLUMNS,
    )
    result["fold"] = pd.array(result["fold"], dtype="Int64")
    return result


def build_long_format_predictions(
    chronological_split: ChronologicalEvaluationSplit,
    *,
    experiment_name: str = EXPERIMENT_NAME,
) -> pd.DataFrame:
    """Build stable date-major predictions directly from stored lag columns."""

    prediction_tables = [
        _build_prediction_rows(
            fold.validation,
            experiment_name=experiment_name,
            evaluation_stage="walk_forward_validation",
            fold_number=fold.fold,
        )
        for fold in chronological_split.folds
    ]
    prediction_tables.append(
        _build_prediction_rows(
            chronological_split.holdout,
            experiment_name=experiment_name,
            evaluation_stage="final_holdout",
            fold_number=None,
        )
    )
    predictions = pd.concat(prediction_tables, ignore_index=True)
    predictions["fold"] = pd.array(predictions["fold"], dtype="Int64")
    return predictions.loc[:, PREDICTION_COLUMNS]


def calculate_metrics(
    actual: Iterable[float], predicted: Iterable[float]
) -> dict[str, float | int]:
    """Calculate MAE, RMSE, and zero-safe MAPE for one prediction scope."""

    actual_array = np.asarray(list(actual), dtype=float)
    predicted_array = np.asarray(list(predicted), dtype=float)
    if len(actual_array) == 0:
        raise ValueError("Metrics require at least one evaluated row.")
    if actual_array.shape != predicted_array.shape:
        raise ValueError("Actual and predicted values must have the same shape.")
    if not np.isfinite(actual_array).all() or not np.isfinite(predicted_array).all():
        raise ValueError("Metric inputs must contain only finite values.")

    error = predicted_array - actual_array
    absolute_error = np.abs(error)
    mape_eligible = actual_array != 0
    mape_rows_used = int(mape_eligible.sum())
    zero_rows_excluded = int((~mape_eligible).sum())
    if mape_rows_used:
        mape_percent = float(
            np.mean(
                absolute_error[mape_eligible]
                / np.abs(actual_array[mape_eligible])
            )
            * 100
        )
    else:
        mape_percent = float("nan")

    return {
        "mae_raw_unit": float(np.mean(absolute_error)),
        "rmse_raw_unit": float(np.sqrt(np.mean(np.square(error)))),
        "mape_percent": mape_percent,
        "mape_rows_used": mape_rows_used,
        "mape_zero_actual_rows_excluded": zero_rows_excluded,
    }


def _metric_rows_for_scope(
    predictions: pd.DataFrame,
    *,
    evaluation_stage: str,
    fold_number: int | None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for baseline_rule in BASELINE_RULE_NAMES:
        rule_predictions = predictions.loc[
            predictions["baseline_rule"].eq(baseline_rule)
        ]
        metric_values = calculate_metrics(
            rule_predictions["actual_total_consumption_raw_unit"],
            rule_predictions["predicted_total_consumption_raw_unit"],
        )
        rows.append(
            {
                "experiment_name": rule_predictions["experiment_name"].iloc[0],
                "evaluation_stage": evaluation_stage,
                "fold": fold_number,
                "baseline_rule": baseline_rule,
                "evaluation_start_date": rule_predictions[DATE_COLUMN].iloc[0],
                "evaluation_end_date": rule_predictions[DATE_COLUMN].iloc[-1],
                "rows_evaluated": len(rule_predictions),
                **metric_values,
            }
        )
    return rows


def build_metrics_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize every fold, all validation rows, and the final holdout."""

    rows: list[dict[str, object]] = []
    validation_predictions = predictions.loc[
        predictions["evaluation_stage"].eq("walk_forward_validation")
    ]
    for fold_number in sorted(
        int(value) for value in validation_predictions["fold"].dropna().unique()
    ):
        fold_predictions = validation_predictions.loc[
            validation_predictions["fold"].eq(fold_number)
        ]
        rows.extend(
            _metric_rows_for_scope(
                fold_predictions,
                evaluation_stage="walk_forward_validation",
                fold_number=fold_number,
            )
        )
    rows.extend(
        _metric_rows_for_scope(
            validation_predictions,
            evaluation_stage="walk_forward_overall",
            fold_number=None,
        )
    )
    holdout_predictions = predictions.loc[
        predictions["evaluation_stage"].eq("final_holdout")
    ]
    rows.extend(
        _metric_rows_for_scope(
            holdout_predictions,
            evaluation_stage="final_holdout",
            fold_number=None,
        )
    )
    metrics = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    metrics["fold"] = pd.array(metrics["fold"], dtype="Int64")
    return metrics


def _split_row(
    *,
    split_name: str,
    fold_number: int | None,
    role: str,
    rows: pd.DataFrame,
) -> dict[str, object]:
    return {
        "split_name": split_name,
        "fold": fold_number,
        "role": role,
        "start_date": rows[DATE_COLUMN].iloc[0],
        "end_date": rows[DATE_COLUMN].iloc[-1],
        "row_count": len(rows),
    }


def build_split_table(
    chronological_split: ChronologicalEvaluationSplit,
) -> pd.DataFrame:
    """Describe the development, expanding folds, and final test period."""

    rows = [
        _split_row(
            split_name="development_period",
            fold_number=None,
            role="development",
            rows=chronological_split.development,
        )
    ]
    for fold in chronological_split.folds:
        rows.extend(
            [
                _split_row(
                    split_name=f"fold_{fold.fold}_training",
                    fold_number=fold.fold,
                    role="training",
                    rows=fold.training,
                ),
                _split_row(
                    split_name=f"fold_{fold.fold}_validation",
                    fold_number=fold.fold,
                    role="validation",
                    rows=fold.validation,
                ),
            ]
        )
    rows.append(
        _split_row(
            split_name="final_holdout",
            fold_number=None,
            role="test",
            rows=chronological_split.holdout,
        )
    )
    splits = pd.DataFrame(rows, columns=SPLIT_COLUMNS)
    splits["fold"] = pd.array(splits["fold"], dtype="Int64")
    return splits


def evaluate_naive_baselines(
    data: pd.DataFrame,
    *,
    experiment_name: str = EXPERIMENT_NAME,
    development_fraction: float = DEFAULT_DEVELOPMENT_FRACTION,
    initial_training_rows: int = DEFAULT_INITIAL_TRAINING_ROWS,
    fold_count: int = DEFAULT_FOLD_COUNT,
) -> EvaluationArtifacts:
    """Validate and evaluate all three fixed naive one-day-ahead rules."""

    validated = validate_evaluation_input(data)
    chronological_split = create_chronological_evaluation_split(
        validated,
        development_fraction=development_fraction,
        initial_training_rows=initial_training_rows,
        fold_count=fold_count,
    )
    predictions = build_long_format_predictions(
        chronological_split,
        experiment_name=experiment_name,
    )
    metrics = build_metrics_table(predictions)
    splits = build_split_table(chronological_split)
    return EvaluationArtifacts(
        experiment_name=experiment_name,
        development_fraction=float(development_fraction),
        initial_training_rows=int(initial_training_rows),
        fold_count=int(fold_count),
        eligible_data=validated,
        chronological_split=chronological_split,
        predictions=predictions,
        metrics=metrics,
        splits=splits,
    )


def write_evaluation_outputs(
    artifacts: EvaluationArtifacts, output_dir: Path
) -> dict[str, Path]:
    """Write the three generated CSV artifacts with stable schemas."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "predictions": output_dir / PREDICTIONS_FILENAME,
        "metrics": output_dir / METRICS_FILENAME,
        "splits": output_dir / SPLITS_FILENAME,
    }
    artifacts.predictions.to_csv(
        output_paths["predictions"], index=False, date_format="%Y-%m-%d"
    )
    artifacts.metrics.to_csv(
        output_paths["metrics"], index=False, date_format="%Y-%m-%d"
    )
    artifacts.splits.to_csv(
        output_paths["splits"], index=False, date_format="%Y-%m-%d"
    )
    return output_paths


def _markdown_table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    header_values = [str(header) for header in headers]
    lines = [
        "| " + " | ".join(header_values) + " |",
        "| " + " | ".join("---" for _ in header_values) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _format_report_number(value: object) -> str:
    if pd.isna(value):
        return "NA"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6f}"
    return str(value)


def build_experiment_markdown(
    artifacts: EvaluationArtifacts,
    *,
    git_commit: str,
    source_working_tree_state: str,
    input_filename: str | Path,
    evaluation_date: date,
) -> str:
    """Build the tracked experiment report from the evaluated artifacts."""

    if not git_commit.strip():
        raise ValueError("Git commit must not be blank.")
    if source_working_tree_state != "clean":
        raise ValueError("Source working-tree state must be 'clean'.")
    eligible = artifacts.eligible_data
    split = artifacts.chronological_split

    baseline_rows = [
        ("previous_day", "Use consumption_lag_1 (consumption on D - 1)."),
        ("previous_week", "Use consumption_lag_7 (consumption on D - 7)."),
        (
            "previous_7_day_mean",
            "Use consumption_rolling_mean_7 (mean from D - 7 through D - 1).",
        ),
    ]
    split_rows = []
    for row in artifacts.splits.itertuples(index=False):
        split_rows.append(
            (
                row.split_name,
                "" if pd.isna(row.fold) else int(row.fold),
                row.role,
                pd.Timestamp(row.start_date).date().isoformat(),
                pd.Timestamp(row.end_date).date().isoformat(),
                row.row_count,
            )
        )
    metric_rows = []
    for row in artifacts.metrics.itertuples(index=False):
        metric_rows.append(
            (
                row.evaluation_stage,
                "" if pd.isna(row.fold) else int(row.fold),
                row.baseline_rule,
                pd.Timestamp(row.evaluation_start_date).date().isoformat(),
                pd.Timestamp(row.evaluation_end_date).date().isoformat(),
                row.rows_evaluated,
                _format_report_number(row.mae_raw_unit),
                _format_report_number(row.rmse_raw_unit),
                _format_report_number(row.mape_percent),
                row.mape_rows_used,
                row.mape_zero_actual_rows_excluded,
            )
        )

    return f"""# Naive Baseline Evaluation

## Experiment metadata

- Experiment name: `{artifacts.experiment_name}`
- Evaluation date: `{evaluation_date.isoformat()}`
- Git commit: `{git_commit}`
- Source working tree: `{source_working_tree_state}`
- Input filename: `{Path(input_filename).name}`
- Target: `{TARGET_COLUMN}`
- Unit description: {UNIT_DESCRIPTION}
- Forecast horizon: {FORECAST_HORIZON}
- Eligible rows: {len(eligible):,}
- Eligible date range: {eligible[DATE_COLUMN].iloc[0].date().isoformat()} through {eligible[DATE_COLUMN].iloc[-1].date().isoformat()}

Git verified the source working tree as `{source_working_tree_state}` before any evaluation output was created, so the commit above identifies the implementation used for these results.

## Baseline rules

These are fixed benchmark rules, not trained machine-learning models. Predictions use the lag and rolling columns created from the complete daily timeline.

{_markdown_table(("Baseline rule", "Definition"), baseline_rows)}

## Chronological evaluation

The first `floor(N * {artifacts.development_fraction:.2f})` eligible rows form the development period ({len(split.development):,} rows), and the remaining {len(split.holdout):,} rows form the untouched final holdout. Walk-forward validation uses exactly {artifacts.initial_training_rows} initial training rows and {artifacts.fold_count} consecutive, near-equal validation blocks. Dates are never shuffled.

This is a rolling one-day-ahead retrospective evaluation: each prediction uses the already-built lag or prior-seven-day mean for its target date. Later holdout dates can therefore use observations from earlier holdout dates after those observations would have become historical; this is not a fixed-origin recursive forecast of the entire holdout.

{_markdown_table(("Split", "Fold", "Role", "Start", "End", "Rows"), split_rows)}

## Results

MAE and RMSE use every evaluated row. MAPE excludes only rows whose actual target is zero; the final two columns make those exclusions explicit.

{_markdown_table(("Stage", "Fold", "Rule", "Start", "End", "Rows", "MAE", "RMSE", "MAPE (%)", "MAPE rows", "Zero actuals excluded"), metric_rows)}

## Generated outputs

- `{PREDICTIONS_FILENAME}`
- `{METRICS_FILENAME}`
- `{SPLITS_FILENAME}`

## Known limitations

- The physical meter unit is unconfirmed, so values remain labelled as raw meter units.
- This evaluation is retrospective and does not establish prospective operational performance.
- The daily target was reconstructed by evenly allocating cumulative-reading intervals across `(previous_date, reading_date]`.
- The source data lacks ingestion and release timestamps needed to verify full point-in-time operational availability.
- No 2025 accuracy can be calculated without actual 2025 consumption.
- Step 1 contains no trained model and no weather comparison.
"""


def write_experiment_report(
    artifacts: EvaluationArtifacts,
    report_path: Path,
    *,
    git_commit: str,
    source_working_tree_state: str,
    input_filename: str | Path,
    evaluation_date: date,
) -> Path:
    """Write the Markdown report generated from the same evaluation artifacts."""

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        build_experiment_markdown(
            artifacts,
            git_commit=git_commit,
            source_working_tree_state=source_working_tree_state,
            input_filename=input_filename,
            evaluation_date=evaluation_date,
        ),
        encoding="utf-8",
    )
    return report_path
