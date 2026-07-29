"""Trend-aware direct and residual boosting research for daily system demand."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from numbers import Integral, Real
from pathlib import Path
from typing import Final, Iterable

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .classical_forecasting import validate_daily_system_series
from .forecasting import (
    BASELINE_PREDICTOR_COLUMNS,
    DATE_COLUMN,
    HOLIDAY_FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from .holidays import prepare_public_holidays
from .modeling import EvaluationWindow, ModelingConfig, build_evaluation_windows
from .stronger_model_diagnostics import season_from_month
from .stronger_modeling import (
    GRADIENT_BOOSTING_SEARCH_SPACE,
    GradientBoostingConfig,
    build_inner_monthly_windows,
)


BASELINE_AVAILABILITY_COLUMN: Final = "has_complete_baseline_features"
FORECAST_MODE: Final = "rolling_one_day_ahead"
EXPERIMENT_NAME: Final = "trend_residual_boosting_evaluation"
EXPERIMENT_STATUS: Final = "comparative retrospective research experiment"
UNIT_DESCRIPTION: Final = "raw meter units"
SHA256_HEX_LENGTH: Final = 64
SHA256_READ_CHUNK_BYTES: Final = 1024 * 1024

DEVELOPMENT_SCOPE: Final = "development"
REUSED_AUDIT_SCOPE: Final = "reused_historical_audit"
DIRECT_ARCHITECTURE: Final = "direct_target_prediction"
RESIDUAL_ARCHITECTURE: Final = "residual_correction"

LINEAR_REFERENCE_MODEL: Final = "linear_reference"
LOCAL_TREND_7_MODEL: Final = "local_linear_trend_7"
LOCAL_TREND_30_MODEL: Final = "local_linear_trend_30"
DIRECT_BOOSTING_MODEL: Final = "direct_gradient_boosting"
RESIDUAL_BOOSTING_MODEL: Final = "trend_residual_gradient_boosting"
MODEL_ORDER: Final = (
    LINEAR_REFERENCE_MODEL,
    LOCAL_TREND_7_MODEL,
    LOCAL_TREND_30_MODEL,
    DIRECT_BOOSTING_MODEL,
    RESIDUAL_BOOSTING_MODEL,
)
MODEL_LABELS: Final = {
    LINEAR_REFERENCE_MODEL: "Linear Regression",
    LOCAL_TREND_7_MODEL: "Local Linear Trend — 7 Days",
    LOCAL_TREND_30_MODEL: "Local Linear Trend — 30 Days",
    DIRECT_BOOSTING_MODEL: "Direct Gradient Boosting",
    RESIDUAL_BOOSTING_MODEL: "Trend + Residual Gradient Boosting",
}

TREND_PREDICTOR_COLUMNS: Final = (
    "consumption_change_1_day",
    "consumption_change_7_days",
    "consumption_mean_gap_7_30",
    "consumption_slope_7_days",
    "consumption_slope_30_days",
)
BOOSTING_PREDICTOR_COLUMNS: Final = (
    *BASELINE_PREDICTOR_COLUMNS,
    *TREND_PREDICTOR_COLUMNS,
)
BOOLEAN_BASELINE_PREDICTOR_COLUMNS: Final = tuple(
    column for column in BASELINE_PREDICTOR_COLUMNS if column.startswith("is_")
)
LOCAL_TREND_7_PREDICTION_COLUMN: Final = (
    "local_linear_trend_7_prediction_raw_unit"
)
LOCAL_TREND_30_PREDICTION_COLUMN: Final = (
    "local_linear_trend_30_prediction_raw_unit"
)
MODELING_TABLE_COLUMNS: Final = (
    DATE_COLUMN,
    TARGET_COLUMN,
    *BASELINE_PREDICTOR_COLUMNS,
    *TREND_PREDICTOR_COLUMNS,
    LOCAL_TREND_7_PREDICTION_COLUMN,
    LOCAL_TREND_30_PREDICTION_COLUMN,
)

EVALUATION_WINDOW_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    "train_start",
    "train_end",
    "test_start",
    "test_end",
    "training_rows",
    "test_rows",
)
SEARCH_SPACE_COLUMNS: Final = tuple(asdict(GRADIENT_BOOSTING_SEARCH_SPACE[0]))
INNER_WINDOW_COLUMNS: Final = (
    "outer_window",
    "inner_window",
    "train_start",
    "train_end",
    "test_start",
    "test_end",
    "training_rows",
    "test_rows",
)
METRIC_VALUE_COLUMNS: Final = (
    "prediction_rows",
    "mae_raw_unit",
    "rmse_raw_unit",
    "mape_percent",
    "wape_percent",
    "mean_error_raw_unit",
    "r2",
    "mape_rows_used",
    "mape_zero_actual_rows_excluded",
    "negative_prediction_rows",
)
INNER_METRIC_COLUMNS: Final = (
    "outer_window",
    "architecture",
    "inner_window",
    "config_id",
    "training_rows",
    "test_rows",
    *METRIC_VALUE_COLUMNS,
    "pooled_inner_mae_raw_unit",
    "selected_for_outer_fit",
)
OUTER_CHOICE_COLUMNS: Final = (
    "outer_window",
    "evaluation_scope",
    "architecture",
    "selected_config_id",
    *tuple(
        column for column in SEARCH_SPACE_COLUMNS if column != "config_id"
    ),
    "pooled_inner_mae_raw_unit",
    "tie_tolerance_fraction",
)
PREDICTION_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    "model",
    "config_id",
    DATE_COLUMN,
    "actual_consumption_raw_unit",
    "predicted_consumption_raw_unit",
    "linear_component_raw_unit",
    "residual_correction_raw_unit",
    "error_raw_unit",
    "absolute_error_raw_unit",
    "squared_error_raw_unit_squared",
    "absolute_percentage_error_percent",
    "mape_eligible",
)
FOLD_METRIC_COLUMNS: Final = (
    "window",
    "evaluation_scope",
    "model",
    "config_id",
    "training_rows",
    "test_rows",
    "train_start",
    "train_end",
    "test_start",
    "test_end",
    *METRIC_VALUE_COLUMNS,
)
SUMMARY_METRIC_COLUMNS: Final = (
    "evaluation_scope",
    "model",
    "windows",
    *METRIC_VALUE_COLUMNS,
)
ACCEPTANCE_COLUMNS: Final = (
    "rule",
    "threshold",
    "observed",
    "passed",
    "development_accepted",
    "audit_safety_passed",
    "conclusion",
)
RESIDUAL_DIAGNOSTIC_COLUMNS: Final = (
    "evaluation_scope",
    "model",
    "prediction_rows",
    "residual_autocorrelation_lag_1",
    "residual_autocorrelation_lag_7",
    "overprediction_days",
    "underprediction_days",
    "mean_absolute_residual_raw_unit",
    "residual_standard_deviation_raw_unit",
)
CONTEXT_METRIC_COLUMNS: Final = (
    "context_type",
    "context_value",
    "prediction_rows",
    "linear_mae_raw_unit",
    "residual_mae_raw_unit",
    "mae_improvement_raw_unit",
    "mae_improvement_percent",
    "linear_wape_percent",
    "residual_wape_percent",
    "linear_mean_error_raw_unit",
    "residual_mean_error_raw_unit",
)
# ``importance_mean_raw_unit`` averages each development fold's own mean MAE
# increase, and ``fold_std_raw_unit`` is the sample standard deviation of those
# per-fold means across development folds. This matches the established
# repository naming, where ``fold_std_raw_unit`` denotes across-fold spread. The
# within-fold sklearn permutation-repeat standard deviation is validated
# internally but is deliberately not published here, so ``repeat_count`` must
# not be read as the source of ``fold_std_raw_unit``.
PERMUTATION_IMPORTANCE_COLUMNS: Final = (
    "architecture",
    "feature",
    "evaluated_folds",
    "importance_mean_raw_unit",
    "fold_std_raw_unit",
    "importance_rank",
    "scoring",
    "random_state",
    "repeat_count",
    "interpretation",
)
RUN_MANIFEST_COLUMNS: Final = (
    "experiment_name",
    "experiment_status",
    "input_filename",
    "input_sha256",
    "holiday_reference_filename",
    "holiday_reference_sha256",
    "holiday_feature_rows_checked",
    "holiday_feature_mismatch_count",
    "target",
    "unit_description",
    "prediction_horizon_days",
    "forecast_mode",
    "baseline_predictors",
    "trend_predictors",
    "boosting_predictor_count",
    "models",
    "search_configurations",
    "reused_audit_fraction",
    "development_rows",
    "reused_audit_rows",
    "seasonal_backtests",
    "minimum_training_days",
    "inner_validation_months",
    "tie_tolerance_percent",
    "minimum_mae_improvement_percent",
    "minimum_monthly_wins",
    "maximum_season_regression_percent",
    "maximum_absolute_bias_increase_raw_unit",
    "maximum_audit_regression_percent",
    "trend_flat_threshold_rule",
    "bootstrap_iterations",
    "bootstrap_block_days",
    "bootstrap_mae_difference_raw_unit",
    "bootstrap_ci_lower_raw_unit",
    "bootstrap_ci_upper_raw_unit",
    "permutation_repeat_count",
    "random_state",
    "eligible_start_date",
    "eligible_end_date",
    "development_end_date",
    "reused_audit_start_date",
    "locked_direct_config",
    "locked_residual_config",
    "research_conclusion",
    "deployment_artifact_changed",
    "numpy_version",
    "pandas_version",
    "scikit_learn_version",
)

MODELING_TABLE_FILENAME: Final = "trend_boosting_modeling_table.csv"
SEARCH_SPACE_FILENAME: Final = "trend_boosting_search_space.csv"
INNER_WINDOWS_FILENAME: Final = "trend_boosting_inner_windows.csv"
INNER_METRICS_FILENAME: Final = "trend_boosting_inner_metrics.csv"
OUTER_CHOICES_FILENAME: Final = "trend_boosting_outer_choices.csv"
PREDICTIONS_FILENAME: Final = "trend_boosting_predictions.csv"
FOLD_METRICS_FILENAME: Final = "trend_boosting_fold_metrics.csv"
SUMMARY_METRICS_FILENAME: Final = "trend_boosting_summary_metrics.csv"
ACCEPTANCE_FILENAME: Final = "trend_boosting_acceptance.csv"
RESIDUAL_DIAGNOSTICS_FILENAME: Final = (
    "trend_boosting_residual_diagnostics.csv"
)
CONTEXT_METRICS_FILENAME: Final = "trend_boosting_context_metrics.csv"
PERMUTATION_IMPORTANCE_FILENAME: Final = (
    "trend_boosting_permutation_importance.csv"
)
RUN_MANIFEST_FILENAME: Final = "trend_boosting_run_manifest.csv"
TREND_BOOSTING_OUTPUT_FILENAMES: Final = (
    MODELING_TABLE_FILENAME,
    SEARCH_SPACE_FILENAME,
    INNER_WINDOWS_FILENAME,
    INNER_METRICS_FILENAME,
    OUTER_CHOICES_FILENAME,
    PREDICTIONS_FILENAME,
    FOLD_METRICS_FILENAME,
    SUMMARY_METRICS_FILENAME,
    ACCEPTANCE_FILENAME,
    RESIDUAL_DIAGNOSTICS_FILENAME,
    CONTEXT_METRICS_FILENAME,
    PERMUTATION_IMPORTANCE_FILENAME,
    RUN_MANIFEST_FILENAME,
)

TREND_FLAT_FRACTION: Final = 0.001
PERMUTATION_REPEAT_COUNT: Final = 5
BOOTSTRAP_BLOCK_DAYS: Final = 7
RANDOM_STATE: Final = 42


@dataclass(frozen=True)
class TrendResidualBoostingConfig:
    """Predeclared evaluation, tuning, and research-acceptance settings."""

    reused_audit_fraction: float = 0.20
    seasonal_backtests: int = 12
    minimum_training_days: int = 365
    inner_validation_months: int = 3
    bootstrap_iterations: int = 2_000
    tie_tolerance_fraction: float = 0.005
    minimum_mae_improvement_fraction: float = 0.02
    minimum_monthly_wins: int = 7
    maximum_season_regression_fraction: float = 0.10
    maximum_absolute_bias_increase_raw_unit: float = 250_000.0
    maximum_audit_regression_fraction: float = 0.10
    bootstrap_block_days: int = BOOTSTRAP_BLOCK_DAYS
    permutation_repeat_count: int = PERMUTATION_REPEAT_COUNT
    random_state: int = RANDOM_STATE


@dataclass(frozen=True)
class PhaseBFileFingerprint:
    """A content fingerprint that never retains an absolute source path."""

    filename: str
    sha256: str


@dataclass(frozen=True)
class HolidayFeatureValidation:
    """Privacy-safe summary of the Phase B holiday consistency check."""

    rows_checked: int
    mismatch_count: int


@dataclass(frozen=True)
class PhaseBInputProvenance:
    """Verified source metadata carried unchanged into Phase B outputs."""

    input_filename: str
    input_sha256: str
    holiday_reference_filename: str
    holiday_reference_sha256: str
    holiday_feature_rows_checked: int
    holiday_feature_mismatch_count: int


@dataclass(frozen=True)
class TrendEvaluationWindow:
    """One common expanding train/test window with current terminology."""

    name: str
    evaluation_scope: str
    train_start: int
    train_stop: int
    test_start: int
    test_stop: int


@dataclass(frozen=True)
class FittedBoostingCandidate:
    """One fitted booster family and its decomposed test prediction."""

    estimator: GradientBoostingRegressor
    predicted: np.ndarray
    linear_component: np.ndarray
    residual_correction: np.ndarray
    training_residual_target: np.ndarray | None


@dataclass(frozen=True)
class TrendResidualBoostingArtifacts:
    """All in-memory evidence produced by the Phase B experiment."""

    modeling_table: pd.DataFrame
    search_space: pd.DataFrame
    evaluation_windows: pd.DataFrame
    inner_windows: pd.DataFrame
    inner_metrics: pd.DataFrame
    outer_choices: pd.DataFrame
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    summary_metrics: pd.DataFrame
    acceptance: pd.DataFrame
    residual_diagnostics: pd.DataFrame
    context_metrics: pd.DataFrame
    permutation_importance: pd.DataFrame
    run_manifest: pd.DataFrame
    config: TrendResidualBoostingConfig


def _validated_basename(value: str, description: str) -> str:
    text = str(value)
    if (
        not text
        or Path(text).name != text
        or text in {".", ".."}
        or "/" in text
        or "\\" in text
    ):
        raise ValueError(
            f"{description} filename must be a basename without a path"
        )
    return text


def _validated_sha256(value: str, description: str) -> str:
    text = str(value)
    if (
        len(text) != SHA256_HEX_LENGTH
        or text != text.lower()
        or any(character not in "0123456789abcdef" for character in text)
    ):
        raise ValueError(
            f"{description} SHA-256 must be 64 lowercase hexadecimal characters"
        )
    return text


def fingerprint_phase_b_file(path: Path) -> PhaseBFileFingerprint:
    """Stream one source file into a privacy-safe SHA-256 fingerprint."""

    source = Path(path)
    filename = _validated_basename(source.name, "Phase B source")
    digest = hashlib.sha256()
    try:
        with source.open("rb") as handle:
            while chunk := handle.read(SHA256_READ_CHUNK_BYTES):
                digest.update(chunk)
    except OSError:
        raise RuntimeError(
            f"Unable to fingerprint Phase B source file {filename!r}"
        ) from None
    return PhaseBFileFingerprint(filename=filename, sha256=digest.hexdigest())


def verify_phase_b_file_unchanged(
    path: Path,
    expected: PhaseBFileFingerprint,
) -> None:
    """Reject a source that no longer matches its verified preflight bytes."""

    expected_filename = _validated_basename(
        expected.filename,
        "Phase B source",
    )
    expected_sha256 = _validated_sha256(
        expected.sha256,
        "Phase B source",
    )
    observed = fingerprint_phase_b_file(path)
    if (
        observed.filename != expected_filename
        or observed.sha256 != expected_sha256
    ):
        raise RuntimeError(
            f"Phase B source file {expected_filename!r} changed after "
            "preflight validation; refusing to write results"
        )


def validate_phase_b_input_provenance(
    provenance: PhaseBInputProvenance,
    *,
    expected_rows: int | None = None,
) -> PhaseBInputProvenance:
    """Validate content provenance before it is attached to model evidence."""

    _validated_basename(provenance.input_filename, "Input")
    _validated_sha256(provenance.input_sha256, "Input")
    _validated_basename(
        provenance.holiday_reference_filename,
        "Holiday reference",
    )
    _validated_sha256(
        provenance.holiday_reference_sha256,
        "Holiday reference",
    )
    rows_checked = provenance.holiday_feature_rows_checked
    if (
        isinstance(rows_checked, (bool, np.bool_))
        or not isinstance(rows_checked, Integral)
        or int(rows_checked) < 1
    ):
        raise ValueError(
            "holiday_feature_rows_checked must be a positive integer"
        )
    mismatch_count = provenance.holiday_feature_mismatch_count
    if (
        isinstance(mismatch_count, (bool, np.bool_))
        or not isinstance(mismatch_count, Integral)
        or int(mismatch_count) != 0
    ):
        raise ValueError(
            "holiday_feature_mismatch_count must be zero after validation"
        )
    if expected_rows is not None and int(rows_checked) != int(expected_rows):
        raise ValueError(
            "holiday_feature_rows_checked must equal the Phase B input row count"
        )
    return provenance


def build_phase_b_input_provenance(
    *,
    input_fingerprint: PhaseBFileFingerprint,
    holiday_reference_fingerprint: PhaseBFileFingerprint,
    holiday_validation: HolidayFeatureValidation,
) -> PhaseBInputProvenance:
    """Combine verified file identities with a successful holiday check."""

    provenance = PhaseBInputProvenance(
        input_filename=input_fingerprint.filename,
        input_sha256=input_fingerprint.sha256,
        holiday_reference_filename=holiday_reference_fingerprint.filename,
        holiday_reference_sha256=holiday_reference_fingerprint.sha256,
        holiday_feature_rows_checked=holiday_validation.rows_checked,
        holiday_feature_mismatch_count=holiday_validation.mismatch_count,
    )
    return validate_phase_b_input_provenance(provenance)


def validate_trend_residual_boosting_config(
    config: TrendResidualBoostingConfig,
) -> None:
    """Validate all immutable Phase B controls."""

    fraction = config.reused_audit_fraction
    if (
        isinstance(fraction, (bool, np.bool_))
        or not isinstance(fraction, Real)
        or not np.isfinite(float(fraction))
        or not 0 < float(fraction) < 1
    ):
        raise ValueError(
            "reused_audit_fraction must be a finite number between 0 and 1"
        )
    integer_minima = (
        ("seasonal_backtests", config.seasonal_backtests, 1),
        ("minimum_training_days", config.minimum_training_days, 2),
        ("inner_validation_months", config.inner_validation_months, 1),
        ("bootstrap_iterations", config.bootstrap_iterations, 1),
        ("bootstrap_block_days", config.bootstrap_block_days, 1),
        ("permutation_repeat_count", config.permutation_repeat_count, 1),
        ("minimum_monthly_wins", config.minimum_monthly_wins, 1),
    )
    for name, value, minimum in integer_minima:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral)
            or int(value) < minimum
        ):
            raise ValueError(
                f"{name} must be an integer of at least {minimum}"
            )
    if config.minimum_monthly_wins > config.seasonal_backtests:
        raise ValueError(
            "minimum_monthly_wins cannot exceed seasonal_backtests"
        )
    bounded_fractions = (
        ("tie_tolerance_fraction", config.tie_tolerance_fraction),
        (
            "minimum_mae_improvement_fraction",
            config.minimum_mae_improvement_fraction,
        ),
        (
            "maximum_season_regression_fraction",
            config.maximum_season_regression_fraction,
        ),
        (
            "maximum_audit_regression_fraction",
            config.maximum_audit_regression_fraction,
        ),
    )
    for name, value in bounded_fractions:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
            or not np.isfinite(float(value))
            or not 0 <= float(value) < 1
        ):
            raise ValueError(f"{name} must be a finite fraction in [0, 1)")
    bias_limit = config.maximum_absolute_bias_increase_raw_unit
    if (
        isinstance(bias_limit, (bool, np.bool_))
        or not isinstance(bias_limit, Real)
        or not np.isfinite(float(bias_limit))
        or float(bias_limit) < 0
    ):
        raise ValueError(
            "maximum_absolute_bias_increase_raw_unit must be finite and "
            "nonnegative"
        )
    if (
        isinstance(config.random_state, (bool, np.bool_))
        or not isinstance(config.random_state, Integral)
        or not 0 <= int(config.random_state) <= 2**32 - 1
    ):
        raise ValueError(
            "random_state must be an integer between 0 and 2**32 - 1"
        )


def _documented_boolean_value(value: object) -> bool:
    """Return one strict boolean from the documented CSV representations."""

    if pd.isna(value):
        raise ValueError("missing")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        numeric = float(value)
        if np.isfinite(numeric) and numeric in (0.0, 1.0):
            return bool(int(numeric))
        raise ValueError("invalid numeric")
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "false", "1", "0"}:
            return normalized in {"true", "1"}
    raise ValueError("invalid representation")


def _holiday_observed_text(value: object) -> str:
    try:
        normalized = _documented_boolean_value(value)
    except ValueError:
        return "invalid"
    return str(normalized).lower()


def validate_holiday_feature_consistency(
    features: pd.DataFrame,
    holiday_reference: pd.DataFrame,
) -> HolidayFeatureValidation:
    """Require every stored holiday flag to match the reviewed reference."""

    required = (DATE_COLUMN, *HOLIDAY_FEATURE_COLUMNS)
    missing = [column for column in required if column not in features.columns]
    if missing:
        raise ValueError(
            "Holiday feature validation is missing required columns: "
            + ", ".join(missing)
        )
    if features.empty:
        raise ValueError("Holiday feature validation requires at least one row")

    try:
        dates = pd.to_datetime(features[DATE_COLUMN], errors="raise")
    except (TypeError, ValueError):
        raise ValueError(
            "Holiday feature validation requires parseable input dates"
        ) from None
    if dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError(
            "Holiday feature validation requires timezone-naive calendar dates"
        )

    prepared = prepare_public_holidays(holiday_reference)
    holiday_dates = pd.DatetimeIndex(prepared[DATE_COLUMN])
    religious_dates = pd.DatetimeIndex(
        prepared.loc[
            prepared["holiday_type"].eq("religious_variable_date"),
            DATE_COLUMN,
        ]
    )
    expected = pd.DataFrame(
        {
            "is_public_holiday": dates.isin(holiday_dates),
            "is_religious_holiday": dates.isin(religious_dates),
            "is_day_before_public_holiday": dates.add(
                pd.Timedelta(days=1)
            ).isin(holiday_dates),
            "is_day_after_public_holiday": dates.sub(
                pd.Timedelta(days=1)
            ).isin(holiday_dates),
        },
        index=features.index,
    )

    mismatches: list[tuple[str, str, bool, str]] = []
    for column in HOLIDAY_FEATURE_COLUMNS:
        for position, value in enumerate(features[column].tolist()):
            expected_value = bool(expected[column].iloc[position])
            try:
                observed_value = _documented_boolean_value(value)
            except ValueError:
                mismatches.append(
                    (
                        dates.iloc[position].date().isoformat(),
                        column,
                        expected_value,
                        _holiday_observed_text(value),
                    )
                )
                continue
            if observed_value != expected_value:
                mismatches.append(
                    (
                        dates.iloc[position].date().isoformat(),
                        column,
                        expected_value,
                        str(observed_value).lower(),
                    )
                )

    if mismatches:
        details = "; ".join(
            (
                f"date={affected_date}, column={column}, "
                f"expected={str(expected_value).lower()}, observed={observed}"
            )
            for affected_date, column, expected_value, observed in mismatches[:10]
        )
        if len(mismatches) > 10:
            details += f"; {len(mismatches) - 10} additional mismatch(es)"
        raise ValueError(
            f"Holiday feature mismatch count: {len(mismatches)}; {details}. "
            "Accepted flag representations are true/false or 1/0."
        )

    return HolidayFeatureValidation(
        rows_checked=len(features),
        mismatch_count=0,
    )


def _coerce_availability(values: pd.Series) -> pd.Series:
    if values.isna().any():
        raise ValueError(
            f"{BASELINE_AVAILABILITY_COLUMN!r} must not contain missing values"
        )
    result: list[bool] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            result.append(bool(value))
        elif isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
            numeric = float(value)
            if not np.isfinite(numeric) or numeric not in (0.0, 1.0):
                raise ValueError(
                    f"{BASELINE_AVAILABILITY_COLUMN!r} accepts only true/false "
                    "or 1/0"
                )
            result.append(bool(int(numeric)))
        elif isinstance(value, str) and value.strip().lower() in {
            "true",
            "false",
            "1",
            "0",
        }:
            result.append(value.strip().lower() in {"true", "1"})
        else:
            raise ValueError(
                f"{BASELINE_AVAILABILITY_COLUMN!r} accepts only true/false "
                "or 1/0"
            )
    return pd.Series(result, index=values.index, dtype=bool)


def _numeric_predictor(
    values: pd.Series,
    *,
    column_name: str,
    binary_flag: bool = False,
) -> pd.Series:
    if binary_flag:
        converted: list[float] = []
        for value in values:
            try:
                converted.append(float(_documented_boolean_value(value)))
            except ValueError:
                raise ValueError(
                    f"Boolean predictor {column_name!r} accepts only "
                    "true/false or 1/0"
                ) from None
        return pd.Series(converted, index=values.index, dtype="float64")

    contains_boolean = values.map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).any()
    if contains_boolean and not binary_flag:
        raise ValueError(
            f"Predictor {column_name!r} must be numeric, not boolean"
        )
    try:
        numeric = pd.to_numeric(values, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Predictor {column_name!r} must be numeric") from exc
    if np.iscomplexobj(numeric.to_numpy()):
        raise ValueError(f"Predictor {column_name!r} must be real numeric")
    array = numeric.to_numpy(dtype="float64")
    if np.isinf(array).any():
        raise ValueError(f"Predictor {column_name!r} must not contain infinity")
    return pd.Series(array, index=values.index, dtype="float64")


def validate_trend_residual_input(features: pd.DataFrame) -> pd.DataFrame:
    """Validate the complete daily feature spine without sorting or repair."""

    required = (
        DATE_COLUMN,
        TARGET_COLUMN,
        BASELINE_AVAILABILITY_COLUMN,
        *BASELINE_PREDICTOR_COLUMNS,
    )
    missing = [column for column in required if column not in features.columns]
    if missing:
        raise ValueError(
            "Trend-boosting input is missing required columns: "
            + ", ".join(missing)
        )
    if features.empty:
        raise ValueError("Trend-boosting input must not be empty")

    canonical = features.loc[:, required].copy()
    validated_series = validate_daily_system_series(
        canonical.loc[:, [DATE_COLUMN, TARGET_COLUMN]]
    )
    canonical[DATE_COLUMN] = validated_series[DATE_COLUMN].to_numpy()
    canonical[TARGET_COLUMN] = validated_series[TARGET_COLUMN].to_numpy()
    availability = _coerce_availability(
        canonical[BASELINE_AVAILABILITY_COLUMN]
    )
    canonical[BASELINE_AVAILABILITY_COLUMN] = availability.to_numpy()
    for column in BASELINE_PREDICTOR_COLUMNS:
        canonical[column] = _numeric_predictor(
            canonical[column],
            column_name=column,
            binary_flag=column in BOOLEAN_BASELINE_PREDICTOR_COLUMNS,
        )
    eligible_predictors = canonical.loc[
        availability, BASELINE_PREDICTOR_COLUMNS
    ].to_numpy(dtype="float64")
    if not len(eligible_predictors):
        raise ValueError("Trend-boosting input has no baseline-eligible dates")
    if not np.isfinite(eligible_predictors).all():
        raise ValueError(
            "Baseline-eligible rows must contain complete finite predictors"
        )
    return canonical.reset_index(drop=True)


def _rolling_ols_slope(past: pd.Series, window: int) -> pd.Series:
    x = np.arange(window, dtype="float64")
    centered = x - x.mean()
    denominator = float(np.square(centered).sum())

    def slope(values: np.ndarray) -> float:
        return float(np.dot(centered, values) / denominator)

    return past.rolling(window, min_periods=window).apply(slope, raw=True)


def _rolling_ols_forecast(
    past: pd.Series,
    *,
    window: int,
    slope: pd.Series,
) -> pd.Series:
    mean = past.rolling(window, min_periods=window).mean()
    return mean + slope * (window - (window - 1) / 2)


def build_trend_residual_modeling_table(
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Build past-only trend features before applying final eligibility."""

    validated = validate_trend_residual_input(features)
    target = validated[TARGET_COLUMN].astype("float64")
    past = target.shift(1)
    slope_7 = _rolling_ols_slope(past, 7)
    slope_30 = _rolling_ols_slope(past, 30)

    enriched = validated.copy()
    enriched["consumption_change_1_day"] = target.shift(1) - target.shift(2)
    enriched["consumption_change_7_days"] = target.shift(1) - target.shift(8)
    enriched["consumption_mean_gap_7_30"] = (
        past.rolling(7, min_periods=7).mean()
        - past.rolling(30, min_periods=30).mean()
    )
    enriched["consumption_slope_7_days"] = slope_7
    enriched["consumption_slope_30_days"] = slope_30
    enriched[LOCAL_TREND_7_PREDICTION_COLUMN] = _rolling_ols_forecast(
        past,
        window=7,
        slope=slope_7,
    )
    enriched[LOCAL_TREND_30_PREDICTION_COLUMN] = _rolling_ols_forecast(
        past,
        window=30,
        slope=slope_30,
    )

    eligible = enriched[BASELINE_AVAILABILITY_COLUMN].astype(bool)
    newly_constructed = (
        *TREND_PREDICTOR_COLUMNS,
        LOCAL_TREND_7_PREDICTION_COLUMN,
        LOCAL_TREND_30_PREDICTION_COLUMN,
    )
    if not np.isfinite(
        enriched.loc[eligible, newly_constructed].to_numpy(dtype="float64")
    ).all():
        raise ValueError(
            "Every baseline-eligible date must have complete finite trend and "
            "local-trend history"
        )
    result = enriched.loc[eligible, MODELING_TABLE_COLUMNS].reset_index(
        drop=True
    )
    if result.empty:
        raise ValueError(
            "No rows have complete baseline and trend-feature history"
        )
    result = validate_trend_residual_modeling_table(result)
    return result


def validate_trend_residual_modeling_table(
    modeling_table: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the exact Phase B modeling-table contract."""

    if modeling_table.columns.tolist() != list(MODELING_TABLE_COLUMNS):
        raise ValueError(
            "Trend-boosting modeling columns must exactly match the supported "
            "contract"
        )
    if modeling_table.empty:
        raise ValueError("Trend-boosting modeling table must not be empty")
    prepared = modeling_table.copy()
    validated_dates = validate_daily_system_series(
        prepared.loc[:, [DATE_COLUMN, TARGET_COLUMN]]
    )
    prepared[DATE_COLUMN] = validated_dates[DATE_COLUMN].to_numpy()
    prepared[TARGET_COLUMN] = validated_dates[TARGET_COLUMN].to_numpy()
    for column in MODELING_TABLE_COLUMNS[2:]:
        numeric = _numeric_predictor(
            prepared[column],
            column_name=column,
            binary_flag=column in BOOLEAN_BASELINE_PREDICTOR_COLUMNS,
        )
        if not np.isfinite(numeric.to_numpy(dtype="float64")).all():
            raise ValueError(
                f"Modeling column {column!r} must be complete and finite"
            )
        prepared[column] = numeric.to_numpy()
    return prepared


def build_trend_residual_evaluation_windows(
    dates: Iterable[pd.Timestamp],
    config: TrendResidualBoostingConfig = TrendResidualBoostingConfig(),
) -> tuple[TrendEvaluationWindow, ...]:
    """Create common daily windows while exposing current audit terminology."""

    validate_trend_residual_boosting_config(config)
    parsed = pd.Series(dates).reset_index(drop=True)
    base_windows = build_evaluation_windows(
        parsed,
        ModelingConfig(
            final_holdout_fraction=config.reused_audit_fraction,
            seasonal_backtests=config.seasonal_backtests,
            minimum_training_days=config.minimum_training_days,
            ridge_alpha=1.0,
        ),
    )
    windows: list[TrendEvaluationWindow] = []
    for window in base_windows:
        if window.evaluation_scope == "seasonal_backtest":
            scope = DEVELOPMENT_SCOPE
            name = window.name
        elif window.evaluation_scope == "final_holdout":
            scope = REUSED_AUDIT_SCOPE
            name = REUSED_AUDIT_SCOPE
        else:
            raise ValueError(
                f"Unexpected shared evaluation scope: {window.evaluation_scope}"
            )
        windows.append(
            TrendEvaluationWindow(
                name=name,
                evaluation_scope=scope,
                train_start=window.train_start,
                train_stop=window.train_stop,
                test_start=window.test_start,
                test_stop=window.test_stop,
            )
        )
    if sum(
        window.evaluation_scope == DEVELOPMENT_SCOPE for window in windows
    ) != config.seasonal_backtests:
        raise ValueError("The requested development windows were not created")
    if sum(
        window.evaluation_scope == REUSED_AUDIT_SCOPE for window in windows
    ) != 1:
        raise ValueError(
            "Exactly one reused historical audit window is required"
        )
    return tuple(windows)


def _evaluation_window_table(
    windows: tuple[TrendEvaluationWindow, ...],
    dates: pd.Series,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for window in windows:
        if (
            window.train_start != 0
            or window.train_stop <= window.train_start
            or window.test_stop <= window.test_start
            or window.train_stop > window.test_start
        ):
            raise ValueError(f"Invalid evaluation window {window.name!r}")
        train = dates.iloc[window.train_start : window.train_stop]
        test = dates.iloc[window.test_start : window.test_stop]
        if train.empty or test.empty or train.iloc[-1] >= test.iloc[0]:
            raise ValueError(
                f"Window {window.name!r} must train strictly before testing"
            )
        rows.append(
            {
                "window": window.name,
                "evaluation_scope": window.evaluation_scope,
                "train_start": train.iloc[0],
                "train_end": train.iloc[-1],
                "test_start": test.iloc[0],
                "test_end": test.iloc[-1],
                "training_rows": len(train),
                "test_rows": len(test),
            }
        )
    return pd.DataFrame(rows, columns=EVALUATION_WINDOW_COLUMNS)


def build_linear_reference_estimator():
    """Create the exact locked Linear Regression reference pipeline."""

    return make_pipeline(StandardScaler(), LinearRegression())


def build_gradient_boosting_estimator(
    config: GradientBoostingConfig,
    *,
    random_state: int | None = None,
) -> GradientBoostingRegressor:
    """Create one estimator from the repository's locked search specification."""

    if config not in GRADIENT_BOOSTING_SEARCH_SPACE:
        raise ValueError(
            "Gradient Boosting configuration must come from the locked "
            "repository search space"
        )
    settings = asdict(config)
    settings.pop("config_id")
    if random_state is not None:
        settings["random_state"] = random_state
    return GradientBoostingRegressor(**settings)


def _validate_prediction_vector(
    predicted: Iterable[float],
    *,
    expected_rows: int,
    model_name: str,
) -> np.ndarray:
    values = np.asarray(predicted, dtype="float64")
    if values.shape != (expected_rows,) or not np.isfinite(values).all():
        raise ValueError(
            f"Model {model_name!r} produced a wrong-length or nonfinite "
            "prediction vector"
        )
    return values


def fit_boosting_candidate(
    *,
    architecture: str,
    config: GradientBoostingConfig,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> FittedBoostingCandidate:
    """Fit one direct or two-stage residual candidate using training rows only."""

    train = validate_trend_residual_modeling_table(train.reset_index(drop=True))
    test = validate_trend_residual_modeling_table(test.reset_index(drop=True))
    if train[DATE_COLUMN].iloc[-1] >= test[DATE_COLUMN].iloc[0]:
        raise ValueError("Booster training rows must end before test rows")
    y_train = train[TARGET_COLUMN].to_numpy(dtype="float64")
    booster = build_gradient_boosting_estimator(config)

    if architecture == DIRECT_ARCHITECTURE:
        booster.fit(train.loc[:, BOOSTING_PREDICTOR_COLUMNS], y_train)
        predicted = _validate_prediction_vector(
            booster.predict(test.loc[:, BOOSTING_PREDICTOR_COLUMNS]),
            expected_rows=len(test),
            model_name=DIRECT_BOOSTING_MODEL,
        )
        nan_values = np.full(len(test), np.nan, dtype="float64")
        return FittedBoostingCandidate(
            estimator=booster,
            predicted=predicted,
            linear_component=nan_values.copy(),
            residual_correction=nan_values,
            training_residual_target=None,
        )

    if architecture != RESIDUAL_ARCHITECTURE:
        raise ValueError(f"Unsupported boosting architecture: {architecture}")
    linear = build_linear_reference_estimator()
    linear.fit(train.loc[:, BASELINE_PREDICTOR_COLUMNS], y_train)
    fitted_training = _validate_prediction_vector(
        linear.predict(train.loc[:, BASELINE_PREDICTOR_COLUMNS]),
        expected_rows=len(train),
        model_name=LINEAR_REFERENCE_MODEL,
    )
    training_residual = y_train - fitted_training
    if not np.isfinite(training_residual).all():
        raise ValueError("Residual-training targets must be finite")
    booster.fit(
        train.loc[:, BOOSTING_PREDICTOR_COLUMNS],
        training_residual,
    )
    linear_component = _validate_prediction_vector(
        linear.predict(test.loc[:, BASELINE_PREDICTOR_COLUMNS]),
        expected_rows=len(test),
        model_name=LINEAR_REFERENCE_MODEL,
    )
    correction = _validate_prediction_vector(
        booster.predict(test.loc[:, BOOSTING_PREDICTOR_COLUMNS]),
        expected_rows=len(test),
        model_name=RESIDUAL_BOOSTING_MODEL,
    )
    predicted = _validate_prediction_vector(
        linear_component + correction,
        expected_rows=len(test),
        model_name=RESIDUAL_BOOSTING_MODEL,
    )
    return FittedBoostingCandidate(
        estimator=booster,
        predicted=predicted,
        linear_component=linear_component,
        residual_correction=correction,
        training_residual_target=training_residual,
    )


def calculate_trend_boosting_metrics(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> dict[str, float | int]:
    """Calculate the complete zero-aware one-day-ahead metric contract."""

    actual_values = np.asarray(list(actual), dtype="float64")
    predicted_values = np.asarray(list(predicted), dtype="float64")
    if len(actual_values) == 0:
        raise ValueError("Metrics require at least one prediction")
    if actual_values.shape != predicted_values.shape:
        raise ValueError("Actual and predicted arrays must have the same shape")
    if (
        actual_values.ndim != 1
        or not np.isfinite(actual_values).all()
        or not np.isfinite(predicted_values).all()
    ):
        raise ValueError("Metric inputs must be one-dimensional and finite")

    error = predicted_values - actual_values
    absolute_error = np.abs(error)
    mape_eligible = actual_values != 0
    mape_rows = int(mape_eligible.sum())
    mape_excluded = int((~mape_eligible).sum())
    mape = (
        float(
            np.mean(
                absolute_error[mape_eligible]
                / np.abs(actual_values[mape_eligible])
            )
            * 100
        )
        if mape_rows
        else float("nan")
    )
    wape_denominator = float(np.abs(actual_values).sum())
    wape = (
        float(absolute_error.sum() / wape_denominator * 100)
        if wape_denominator
        else float("nan")
    )
    r2 = (
        float(r2_score(actual_values, predicted_values))
        if len(actual_values) >= 2
        else float("nan")
    )
    return {
        "prediction_rows": len(actual_values),
        "mae_raw_unit": float(absolute_error.mean()),
        "rmse_raw_unit": float(np.sqrt(np.square(error).mean())),
        "mape_percent": mape,
        "wape_percent": wape,
        "mean_error_raw_unit": float(error.mean()),
        "r2": r2,
        "mape_rows_used": mape_rows,
        "mape_zero_actual_rows_excluded": mape_excluded,
        "negative_prediction_rows": int((predicted_values < 0).sum()),
    }


def _prediction_frame(
    *,
    window: TrendEvaluationWindow,
    model: str,
    config_id: str,
    test: pd.DataFrame,
    predicted: np.ndarray,
    linear_component: np.ndarray | None = None,
    residual_correction: np.ndarray | None = None,
) -> pd.DataFrame:
    predicted = _validate_prediction_vector(
        predicted,
        expected_rows=len(test),
        model_name=model,
    )
    actual = test[TARGET_COLUMN].to_numpy(dtype="float64")
    error = predicted - actual
    mape_eligible = actual != 0
    percentage = np.full(len(actual), np.nan, dtype="float64")
    percentage[mape_eligible] = (
        np.abs(error[mape_eligible]) / np.abs(actual[mape_eligible]) * 100
    )
    if linear_component is None:
        linear_component = np.full(len(test), np.nan, dtype="float64")
    if residual_correction is None:
        residual_correction = np.full(len(test), np.nan, dtype="float64")
    if model == RESIDUAL_BOOSTING_MODEL and not np.allclose(
        predicted,
        linear_component + residual_correction,
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError(
            "Residual prediction must equal its Linear component plus its "
            "residual correction"
        )
    return pd.DataFrame(
        {
            "window": window.name,
            "evaluation_scope": window.evaluation_scope,
            "model": model,
            "config_id": config_id,
            DATE_COLUMN: test[DATE_COLUMN].to_numpy(),
            "actual_consumption_raw_unit": actual,
            "predicted_consumption_raw_unit": predicted,
            "linear_component_raw_unit": linear_component,
            "residual_correction_raw_unit": residual_correction,
            "error_raw_unit": error,
            "absolute_error_raw_unit": np.abs(error),
            "squared_error_raw_unit_squared": np.square(error),
            "absolute_percentage_error_percent": percentage,
            "mape_eligible": mape_eligible,
        },
        columns=PREDICTION_COLUMNS,
    )


def _metric_row(
    *,
    window: TrendEvaluationWindow,
    model: str,
    config_id: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    predicted: np.ndarray,
) -> dict[str, object]:
    return {
        "window": window.name,
        "evaluation_scope": window.evaluation_scope,
        "model": model,
        "config_id": config_id,
        "training_rows": len(train),
        "test_rows": len(test),
        "train_start": train[DATE_COLUMN].iloc[0],
        "train_end": train[DATE_COLUMN].iloc[-1],
        "test_start": test[DATE_COLUMN].iloc[0],
        "test_end": test[DATE_COLUMN].iloc[-1],
        **calculate_trend_boosting_metrics(
            test[TARGET_COLUMN],
            predicted,
        ),
    }


def select_gradient_boosting_config(
    inner_metrics: pd.DataFrame,
    *,
    search_space: tuple[
        GradientBoostingConfig, ...
    ] = GRADIENT_BOOSTING_SEARCH_SPACE,
    tie_tolerance_fraction: float = 0.005,
) -> tuple[GradientBoostingConfig, pd.DataFrame]:
    """Select by pooled inner MAE, then the established simplicity ordering."""

    if search_space != GRADIENT_BOOSTING_SEARCH_SPACE:
        raise ValueError("The locked Gradient Boosting search space changed")
    if not 0 <= tie_tolerance_fraction < 1:
        raise ValueError("tie_tolerance_fraction must be in [0, 1)")
    required = {"config_id", "test_rows", "mae_raw_unit"}
    if not required.issubset(inner_metrics.columns) or inner_metrics.empty:
        raise ValueError("Inner metrics are incomplete")
    expected_ids = {config.config_id for config in search_space}
    actual_ids = set(inner_metrics["config_id"])
    if actual_ids != expected_ids:
        raise ValueError(
            "Inner metrics must contain every locked Gradient Boosting "
            "configuration"
        )
    pooled = (
        inner_metrics.assign(
            absolute_error_sum=lambda frame: (
                frame["mae_raw_unit"].astype("float64")
                * frame["test_rows"].astype("int64")
            )
        )
        .groupby("config_id", as_index=False, sort=False)
        .agg(
            prediction_rows=("test_rows", "sum"),
            absolute_error_sum=("absolute_error_sum", "sum"),
        )
    )
    if (
        pooled["prediction_rows"].le(0).any()
        or not np.isfinite(
            pooled[["prediction_rows", "absolute_error_sum"]].to_numpy(
                dtype="float64"
            )
        ).all()
    ):
        raise ValueError("Pooled inner metrics must be finite and nonempty")
    pooled["pooled_inner_mae_raw_unit"] = (
        pooled["absolute_error_sum"] / pooled["prediction_rows"]
    )
    best = float(pooled["pooled_inner_mae_raw_unit"].min())
    tied_ids = set(
        pooled.loc[
            pooled["pooled_inner_mae_raw_unit"]
            <= best * (1 + tie_tolerance_fraction),
            "config_id",
        ]
    )
    tied = [config for config in search_space if config.config_id in tied_ids]
    selected = min(
        tied,
        key=lambda candidate: (
            candidate.max_depth,
            candidate.n_estimators,
            -candidate.subsample,
            candidate.config_id,
        ),
    )
    return selected, pooled


def tune_boosting_architecture(
    training_data: pd.DataFrame,
    *,
    outer_window_name: str,
    architecture: str,
    config: TrendResidualBoostingConfig,
    search_space: tuple[
        GradientBoostingConfig, ...
    ] = GRADIENT_BOOSTING_SEARCH_SPACE,
) -> tuple[GradientBoostingConfig, pd.DataFrame, pd.DataFrame]:
    """Tune one booster family strictly inside one outer training partition."""

    validate_trend_residual_boosting_config(config)
    if architecture not in {DIRECT_ARCHITECTURE, RESIDUAL_ARCHITECTURE}:
        raise ValueError(f"Unsupported boosting architecture: {architecture}")
    if search_space != GRADIENT_BOOSTING_SEARCH_SPACE:
        raise ValueError("The locked Gradient Boosting search space changed")
    validated = validate_trend_residual_modeling_table(
        training_data.reset_index(drop=True)
    )
    windows = build_inner_monthly_windows(
        validated[DATE_COLUMN],
        validation_months=config.inner_validation_months,
        minimum_training_days=config.minimum_training_days,
    )
    window_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    for window in windows:
        train = validated.iloc[window.train_start : window.train_stop]
        test = validated.iloc[window.test_start : window.test_stop]
        if train.empty or test.empty or train[DATE_COLUMN].iloc[-1] >= test[
            DATE_COLUMN
        ].iloc[0]:
            raise ValueError(
                f"Inner window {window.name!r} is not strictly chronological"
            )
        window_rows.append(
            {
                "outer_window": outer_window_name,
                "inner_window": window.name,
                "train_start": train[DATE_COLUMN].iloc[0],
                "train_end": train[DATE_COLUMN].iloc[-1],
                "test_start": test[DATE_COLUMN].iloc[0],
                "test_end": test[DATE_COLUMN].iloc[-1],
                "training_rows": len(train),
                "test_rows": len(test),
            }
        )
        actual = test[TARGET_COLUMN].to_numpy(dtype="float64")
        for candidate in search_space:
            fitted = fit_boosting_candidate(
                architecture=architecture,
                config=candidate,
                train=train,
                test=test,
            )
            metric_rows.append(
                {
                    "outer_window": outer_window_name,
                    "architecture": architecture,
                    "inner_window": window.name,
                    "config_id": candidate.config_id,
                    "training_rows": len(train),
                    "test_rows": len(test),
                    **calculate_trend_boosting_metrics(
                        actual,
                        fitted.predicted,
                    ),
                }
            )
    metrics = pd.DataFrame(metric_rows)
    selected, pooled = select_gradient_boosting_config(
        metrics,
        search_space=search_space,
        tie_tolerance_fraction=config.tie_tolerance_fraction,
    )
    metrics = metrics.merge(
        pooled.loc[:, ["config_id", "pooled_inner_mae_raw_unit"]],
        on="config_id",
        how="left",
        validate="many_to_one",
    )
    metrics["selected_for_outer_fit"] = metrics["config_id"].eq(
        selected.config_id
    )
    return (
        selected,
        pd.DataFrame(window_rows, columns=INNER_WINDOW_COLUMNS),
        metrics.loc[:, INNER_METRIC_COLUMNS],
    )


def _choice_row(
    *,
    outer_window: str,
    evaluation_scope: str,
    architecture: str,
    selected: GradientBoostingConfig,
    inner_metrics: pd.DataFrame,
    config: TrendResidualBoostingConfig,
) -> dict[str, object]:
    pooled = inner_metrics.loc[
        inner_metrics["config_id"].eq(selected.config_id),
        "pooled_inner_mae_raw_unit",
    ]
    if pooled.empty or pooled.nunique() != 1:
        raise ValueError("Selected configuration has inconsistent pooled MAE")
    settings = asdict(selected)
    settings.pop("config_id")
    return {
        "outer_window": outer_window,
        "evaluation_scope": evaluation_scope,
        "architecture": architecture,
        "selected_config_id": selected.config_id,
        **settings,
        "pooled_inner_mae_raw_unit": float(pooled.iloc[0]),
        "tie_tolerance_fraction": config.tie_tolerance_fraction,
    }


def _linear_prediction(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> np.ndarray:
    estimator = build_linear_reference_estimator()
    estimator.fit(
        train.loc[:, BASELINE_PREDICTOR_COLUMNS],
        train[TARGET_COLUMN],
    )
    return _validate_prediction_vector(
        estimator.predict(test.loc[:, BASELINE_PREDICTOR_COLUMNS]),
        expected_rows=len(test),
        model_name=LINEAR_REFERENCE_MODEL,
    )


def _evaluate_one_window(
    *,
    modeling_table: pd.DataFrame,
    window: TrendEvaluationWindow,
    direct_config: GradientBoostingConfig,
    residual_config: GradientBoostingConfig,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    FittedBoostingCandidate,
    FittedBoostingCandidate,
]:
    train = modeling_table.iloc[window.train_start : window.train_stop]
    test = modeling_table.iloc[window.test_start : window.test_stop]
    if train.empty or test.empty or train[DATE_COLUMN].iloc[-1] >= test[
        DATE_COLUMN
    ].iloc[0]:
        raise ValueError(
            f"Window {window.name!r} must train strictly before testing"
        )
    linear = _linear_prediction(train, test)
    local_7 = test[LOCAL_TREND_7_PREDICTION_COLUMN].to_numpy(
        dtype="float64"
    )
    local_30 = test[LOCAL_TREND_30_PREDICTION_COLUMN].to_numpy(
        dtype="float64"
    )
    direct = fit_boosting_candidate(
        architecture=DIRECT_ARCHITECTURE,
        config=direct_config,
        train=train,
        test=test,
    )
    residual = fit_boosting_candidate(
        architecture=RESIDUAL_ARCHITECTURE,
        config=residual_config,
        train=train,
        test=test,
    )
    definitions = (
        (LINEAR_REFERENCE_MODEL, "", linear, linear, np.zeros(len(test))),
        (LOCAL_TREND_7_MODEL, "", local_7, None, None),
        (LOCAL_TREND_30_MODEL, "", local_30, None, None),
        (
            DIRECT_BOOSTING_MODEL,
            direct_config.config_id,
            direct.predicted,
            direct.linear_component,
            direct.residual_correction,
        ),
        (
            RESIDUAL_BOOSTING_MODEL,
            residual_config.config_id,
            residual.predicted,
            residual.linear_component,
            residual.residual_correction,
        ),
    )
    predictions: list[pd.DataFrame] = []
    metrics: list[dict[str, object]] = []
    for model, config_id, predicted, linear_component, correction in definitions:
        predictions.append(
            _prediction_frame(
                window=window,
                model=model,
                config_id=config_id,
                test=test,
                predicted=np.asarray(predicted, dtype="float64"),
                linear_component=linear_component,
                residual_correction=correction,
            )
        )
        metrics.append(
            _metric_row(
                window=window,
                model=model,
                config_id=config_id,
                train=train,
                test=test,
                predicted=np.asarray(predicted, dtype="float64"),
            )
        )
    return (
        pd.concat(predictions, ignore_index=True).loc[:, PREDICTION_COLUMNS],
        pd.DataFrame(metrics, columns=FOLD_METRIC_COLUMNS),
        direct,
        residual,
    )


def _permutation_importance_for_window(
    *,
    architecture: str,
    fitted: FittedBoostingCandidate,
    test: pd.DataFrame,
    config: TrendResidualBoostingConfig,
) -> list[dict[str, object]]:
    if architecture == DIRECT_ARCHITECTURE:
        scoring_target = test[TARGET_COLUMN].to_numpy(dtype="float64")
    elif architecture == RESIDUAL_ARCHITECTURE:
        scoring_target = (
            test[TARGET_COLUMN].to_numpy(dtype="float64")
            - fitted.linear_component
        )
    else:
        raise ValueError(f"Unsupported importance architecture: {architecture}")
    result = permutation_importance(
        fitted.estimator,
        test.loc[:, BOOSTING_PREDICTOR_COLUMNS],
        scoring_target,
        scoring="neg_mean_absolute_error",
        n_repeats=config.permutation_repeat_count,
        random_state=config.random_state,
    )
    means = np.asarray(result.importances_mean, dtype="float64")
    standard_deviations = np.asarray(result.importances_std, dtype="float64")
    if (
        means.shape != (len(BOOSTING_PREDICTOR_COLUMNS),)
        or standard_deviations.shape != means.shape
        or not np.isfinite(means).all()
        or not np.isfinite(standard_deviations).all()
    ):
        raise ValueError("Permutation importance returned invalid values")
    # ``within_fold_repeat_std_raw_unit`` is sklearn's spread across the repeated
    # permutations inside this single fold. It is validated above and kept for
    # internal inspection only; the aggregate CSV publishes across-fold spread
    # instead, so the two quantities must never be conflated.
    return [
        {
            "architecture": architecture,
            "feature": feature,
            "importance_mean_raw_unit": means[index],
            "within_fold_repeat_std_raw_unit": standard_deviations[index],
        }
        for index, feature in enumerate(BOOSTING_PREDICTOR_COLUMNS)
    ]


def _aggregate_permutation_importance(
    rows: list[dict[str, object]],
    *,
    config: TrendResidualBoostingConfig,
) -> pd.DataFrame:
    raw = pd.DataFrame(rows)
    expected_rows = (
        config.seasonal_backtests * 2 * len(BOOSTING_PREDICTOR_COLUMNS)
    )
    if len(raw) != expected_rows:
        raise ValueError(
            "Permutation importance must cover both booster families, every "
            "development fold, and every predictor"
        )
    # Aggregate across development folds only. ``fold_std_raw_unit`` is the
    # sample standard deviation (ddof=1) of the per-fold mean importances, not
    # the within-fold permutation-repeat spread. A single fold leaves it NA
    # rather than pretending the across-fold spread is zero.
    aggregated = (
        raw.groupby(["architecture", "feature"], as_index=False, sort=False)
        .agg(
            evaluated_folds=("importance_mean_raw_unit", "size"),
            importance_mean_raw_unit=("importance_mean_raw_unit", "mean"),
            fold_std_raw_unit=("importance_mean_raw_unit", "std"),
        )
    )
    aggregated["importance_rank"] = (
        aggregated.groupby("architecture")["importance_mean_raw_unit"]
        .rank(method="first", ascending=False)
        .astype("int64")
    )
    aggregated["scoring"] = "negative_mean_absolute_error"
    aggregated["random_state"] = config.random_state
    aggregated["repeat_count"] = config.permutation_repeat_count
    aggregated["interpretation"] = aggregated["architecture"].map(
        {
            DIRECT_ARCHITECTURE: "direct_target_prediction_not_causal",
            RESIDUAL_ARCHITECTURE: "residual_correction_not_causal",
        }
    )
    architecture_order = {
        DIRECT_ARCHITECTURE: 0,
        RESIDUAL_ARCHITECTURE: 1,
    }
    feature_order = {
        feature: index
        for index, feature in enumerate(BOOSTING_PREDICTOR_COLUMNS)
    }
    aggregated["_architecture_order"] = aggregated["architecture"].map(
        architecture_order
    )
    aggregated["_feature_order"] = aggregated["feature"].map(feature_order)
    return (
        aggregated.sort_values(
            ["_architecture_order", "importance_rank", "_feature_order"],
            kind="stable",
        )
        .loc[:, PERMUTATION_IMPORTANCE_COLUMNS]
        .reset_index(drop=True)
    )


def _summary_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scope, model), group in predictions.groupby(
        ["evaluation_scope", "model"],
        sort=False,
    ):
        rows.append(
            {
                "evaluation_scope": scope,
                "model": model,
                "windows": group["window"].nunique(),
                **calculate_trend_boosting_metrics(
                    group["actual_consumption_raw_unit"],
                    group["predicted_consumption_raw_unit"],
                ),
            }
        )
    summary = pd.DataFrame(rows, columns=SUMMARY_METRIC_COLUMNS)
    expected = pd.MultiIndex.from_product(
        [[DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE], MODEL_ORDER],
        names=["evaluation_scope", "model"],
    )
    actual = pd.MultiIndex.from_frame(
        summary.loc[:, ["evaluation_scope", "model"]]
    )
    if not actual.equals(expected):
        raise ValueError(
            "Every model must have exactly one pooled row in both evaluation "
            "scopes"
        )
    return summary


def build_residual_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize development errors for Linear and residual boosting."""

    def safe_autocorrelation(values: np.ndarray, lag: int) -> float:
        if len(values) <= lag:
            return float("nan")
        earlier = values[:-lag]
        later = values[lag:]
        if np.std(earlier) == 0 or np.std(later) == 0:
            return float("nan")
        return float(np.corrcoef(earlier, later)[0, 1])

    rows: list[dict[str, object]] = []
    for model in (LINEAR_REFERENCE_MODEL, RESIDUAL_BOOSTING_MODEL):
        selected = predictions.loc[
            predictions["evaluation_scope"].eq(DEVELOPMENT_SCOPE)
            & predictions["model"].eq(model)
        ].sort_values(DATE_COLUMN, kind="stable")
        if selected.empty or selected[DATE_COLUMN].duplicated().any():
            raise ValueError(
                "Residual diagnostics require unique development predictions "
                f"for {model!r}"
            )
        error = selected["error_raw_unit"].to_numpy(dtype="float64")
        if not np.isfinite(error).all():
            raise ValueError("Residual diagnostics require finite errors")
        rows.append(
            {
                "evaluation_scope": DEVELOPMENT_SCOPE,
                "model": model,
                "prediction_rows": len(error),
                "residual_autocorrelation_lag_1": safe_autocorrelation(
                    error,
                    1,
                ),
                "residual_autocorrelation_lag_7": safe_autocorrelation(
                    error,
                    7,
                ),
                "overprediction_days": int((error > 0).sum()),
                "underprediction_days": int((error < 0).sum()),
                "mean_absolute_residual_raw_unit": float(
                    np.abs(error).mean()
                ),
                "residual_standard_deviation_raw_unit": (
                    float(np.std(error, ddof=1))
                    if len(error) > 1
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows, columns=RESIDUAL_DIAGNOSTIC_COLUMNS)


def classify_trend_direction(
    slope_7_days: Iterable[float],
    rolling_mean_30: Iterable[float],
) -> np.ndarray:
    """Classify seven-day slopes with the fixed scale-normalized flat rule."""

    slopes = np.asarray(list(slope_7_days), dtype="float64")
    rolling = np.asarray(list(rolling_mean_30), dtype="float64")
    if (
        slopes.shape != rolling.shape
        or slopes.ndim != 1
        or not np.isfinite(slopes).all()
        or not np.isfinite(rolling).all()
    ):
        raise ValueError(
            "Trend-direction inputs must be aligned, one-dimensional, and "
            "finite"
        )
    threshold = TREND_FLAT_FRACTION * np.abs(rolling)
    return np.select(
        [np.abs(slopes) <= threshold, slopes < 0],
        ["approximately_flat", "falling"],
        default="rising",
    )


def _context_metric_row(
    *,
    context_type: str,
    context_value: str,
    linear: pd.DataFrame,
    residual: pd.DataFrame,
) -> dict[str, object]:
    if not linear[DATE_COLUMN].reset_index(drop=True).equals(
        residual[DATE_COLUMN].reset_index(drop=True)
    ):
        raise ValueError("Context comparisons require identical model dates")
    linear_metrics = calculate_trend_boosting_metrics(
        linear["actual_consumption_raw_unit"],
        linear["predicted_consumption_raw_unit"],
    )
    residual_metrics = calculate_trend_boosting_metrics(
        residual["actual_consumption_raw_unit"],
        residual["predicted_consumption_raw_unit"],
    )
    linear_mae = float(linear_metrics["mae_raw_unit"])
    residual_mae = float(residual_metrics["mae_raw_unit"])
    if linear_mae == 0:
        improvement_percent = float("nan")
    else:
        improvement_percent = (linear_mae - residual_mae) / linear_mae * 100
    return {
        "context_type": context_type,
        "context_value": context_value,
        "prediction_rows": len(linear),
        "linear_mae_raw_unit": linear_mae,
        "residual_mae_raw_unit": residual_mae,
        "mae_improvement_raw_unit": linear_mae - residual_mae,
        "mae_improvement_percent": improvement_percent,
        "linear_wape_percent": linear_metrics["wape_percent"],
        "residual_wape_percent": residual_metrics["wape_percent"],
        "linear_mean_error_raw_unit": linear_metrics["mean_error_raw_unit"],
        "residual_mean_error_raw_unit": residual_metrics[
            "mean_error_raw_unit"
        ],
    }


def build_residual_context_metrics(
    predictions: pd.DataFrame,
    modeling_table: pd.DataFrame,
) -> pd.DataFrame:
    """Compare Linear and residual errors by fixed development contexts."""

    development = predictions.loc[
        predictions["evaluation_scope"].eq(DEVELOPMENT_SCOPE)
        & predictions["model"].isin(
            [LINEAR_REFERENCE_MODEL, RESIDUAL_BOOSTING_MODEL]
        )
    ].copy()
    if development.empty:
        raise ValueError("Development predictions are required for context")
    unique_actual = (
        development.loc[
            development["model"].eq(LINEAR_REFERENCE_MODEL),
            [DATE_COLUMN, "actual_consumption_raw_unit"],
        ]
        .sort_values(DATE_COLUMN, kind="stable")
        .reset_index(drop=True)
    )
    if unique_actual[DATE_COLUMN].duplicated().any():
        raise ValueError("Development context dates must be unique")
    context_source = modeling_table.loc[
        :,
        [
            DATE_COLUMN,
            "consumption_slope_7_days",
            "consumption_rolling_mean_30",
        ],
    ]
    context = unique_actual.merge(
        context_source,
        on=DATE_COLUMN,
        how="left",
        validate="one_to_one",
    )
    if context.isna().any().any():
        raise ValueError("Context features must be complete")
    dates = pd.to_datetime(context[DATE_COLUMN])
    context["calendar_month"] = dates.dt.strftime("%m-%B")
    context["season"] = season_from_month(dates.dt.month)
    rank_fraction = context["actual_consumption_raw_unit"].rank(
        method="first",
        pct=True,
    )
    context["actual_consumption_quartile"] = pd.cut(
        rank_fraction,
        bins=[0.0, 0.25, 0.5, 0.75, 1.0],
        labels=[
            "lowest_quartile",
            "lower_middle_quartile",
            "upper_middle_quartile",
            "highest_quartile",
        ],
        include_lowest=True,
    ).astype("string")
    context["seven_day_trend_direction"] = classify_trend_direction(
        context["consumption_slope_7_days"],
        context["consumption_rolling_mean_30"],
    )
    detailed = development.merge(
        context.drop(columns=["actual_consumption_raw_unit"]),
        on=DATE_COLUMN,
        how="left",
        validate="many_to_one",
    )
    rows: list[dict[str, object]] = []
    context_columns = (
        "calendar_month",
        "season",
        "actual_consumption_quartile",
        "seven_day_trend_direction",
    )
    for context_type in context_columns:
        for value in context[context_type].drop_duplicates():
            selected = detailed.loc[detailed[context_type].eq(value)]
            linear = selected.loc[
                selected["model"].eq(LINEAR_REFERENCE_MODEL)
            ].sort_values(DATE_COLUMN, kind="stable")
            residual = selected.loc[
                selected["model"].eq(RESIDUAL_BOOSTING_MODEL)
            ].sort_values(DATE_COLUMN, kind="stable")
            if linear.empty or len(linear) != len(residual):
                raise ValueError(
                    f"Context {context_type!r}={value!r} is not aligned"
                )
            rows.append(
                _context_metric_row(
                    context_type=context_type,
                    context_value=str(value),
                    linear=linear,
                    residual=residual,
                )
            )
    return pd.DataFrame(rows, columns=CONTEXT_METRIC_COLUMNS)


def _relative_improvement(reference: float, challenger: float) -> float:
    if reference == 0:
        return 0.0 if challenger == 0 else float("-inf")
    return (reference - challenger) / reference


def _relative_regression(reference: float, challenger: float) -> float:
    if reference == 0:
        return 0.0 if challenger == 0 else float("inf")
    return (challenger - reference) / reference


def build_trend_boosting_acceptance(
    *,
    predictions: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    summary_metrics: pd.DataFrame,
    context_metrics: pd.DataFrame,
    deterministic_predictions: bool,
    config: TrendResidualBoostingConfig,
) -> pd.DataFrame:
    """Apply the locked research-support rules without deployment semantics."""

    development_summary = summary_metrics.loc[
        summary_metrics["evaluation_scope"].eq(DEVELOPMENT_SCOPE)
    ].set_index("model")
    audit_summary = summary_metrics.loc[
        summary_metrics["evaluation_scope"].eq(REUSED_AUDIT_SCOPE)
    ].set_index("model")
    required_models = {LINEAR_REFERENCE_MODEL, RESIDUAL_BOOSTING_MODEL}
    if not required_models.issubset(development_summary.index) or not (
        required_models.issubset(audit_summary.index)
    ):
        raise ValueError("Acceptance requires Linear and residual summary rows")

    linear_development_mae = float(
        development_summary.loc[LINEAR_REFERENCE_MODEL, "mae_raw_unit"]
    )
    residual_development_mae = float(
        development_summary.loc[RESIDUAL_BOOSTING_MODEL, "mae_raw_unit"]
    )
    pooled_improvement = _relative_improvement(
        linear_development_mae,
        residual_development_mae,
    )

    monthly = fold_metrics.loc[
        fold_metrics["evaluation_scope"].eq(DEVELOPMENT_SCOPE)
        & fold_metrics["model"].isin(required_models),
        ["window", "model", "mae_raw_unit"],
    ].pivot(index="window", columns="model", values="mae_raw_unit")
    if (
        len(monthly) != config.seasonal_backtests
        or set(monthly.columns) != required_models
        or monthly.isna().any().any()
    ):
        raise ValueError(
            "Acceptance requires aligned Linear and residual monthly metrics"
        )
    monthly_wins = int(
        (
            monthly[RESIDUAL_BOOSTING_MODEL]
            < monthly[LINEAR_REFERENCE_MODEL]
        ).sum()
    )

    seasons = context_metrics.loc[
        context_metrics["context_type"].eq("season")
    ]
    if seasons.empty:
        raise ValueError("Acceptance requires season-level context metrics")
    season_regressions = [
        _relative_regression(
            float(row.linear_mae_raw_unit),
            float(row.residual_mae_raw_unit),
        )
        for row in seasons.itertuples(index=False)
    ]
    maximum_season_regression = max(season_regressions)
    linear_bias = abs(
        float(
            development_summary.loc[
                LINEAR_REFERENCE_MODEL, "mean_error_raw_unit"
            ]
        )
    )
    residual_bias = abs(
        float(
            development_summary.loc[
                RESIDUAL_BOOSTING_MODEL, "mean_error_raw_unit"
            ]
        )
    )
    absolute_bias_increase = residual_bias - linear_bias

    audit_predictions = predictions.loc[
        predictions["evaluation_scope"].eq(REUSED_AUDIT_SCOPE)
        & predictions["model"].eq(RESIDUAL_BOOSTING_MODEL),
        "predicted_consumption_raw_unit",
    ].to_numpy(dtype="float64")
    audit_finite = bool(
        len(audit_predictions) > 0 and np.isfinite(audit_predictions).all()
    )
    linear_audit_mae = float(
        audit_summary.loc[LINEAR_REFERENCE_MODEL, "mae_raw_unit"]
    )
    residual_audit_mae = float(
        audit_summary.loc[RESIDUAL_BOOSTING_MODEL, "mae_raw_unit"]
    )
    if linear_audit_mae == 0:
        audit_mae_safe = residual_audit_mae == 0
    else:
        audit_mae_safe = (
            residual_audit_mae
            <= linear_audit_mae
            * (1 + config.maximum_audit_regression_fraction)
        )
    audit_safety_passed = bool(audit_finite and audit_mae_safe)

    development_rules = (
        (
            "pooled_development_mae_improvement",
            f">={config.minimum_mae_improvement_fraction * 100:.2f}%",
            pooled_improvement * 100,
            pooled_improvement
            >= config.minimum_mae_improvement_fraction,
        ),
        (
            "monthly_development_wins",
            f">={config.minimum_monthly_wins}",
            monthly_wins,
            monthly_wins >= config.minimum_monthly_wins,
        ),
        (
            "maximum_seasonal_mae_regression",
            f"<={config.maximum_season_regression_fraction * 100:.2f}%",
            maximum_season_regression * 100,
            maximum_season_regression
            <= config.maximum_season_regression_fraction,
        ),
        (
            "absolute_bias_increase_raw_unit",
            (
                "<="
                f"{config.maximum_absolute_bias_increase_raw_unit:.6g}"
            ),
            absolute_bias_increase,
            absolute_bias_increase
            <= config.maximum_absolute_bias_increase_raw_unit,
        ),
        (
            "deterministic_development_predictions",
            "required",
            bool(deterministic_predictions),
            bool(deterministic_predictions),
        ),
    )
    development_accepted = bool(
        all(bool(rule[3]) for rule in development_rules)
    )
    conclusion = (
        "residual_challenger_supported"
        if development_accepted and audit_safety_passed
        else "residual_challenger_not_supported"
    )
    rows = [
        {
            "rule": rule,
            "threshold": threshold,
            "observed": observed,
            "passed": bool(passed),
            "development_accepted": development_accepted,
            "audit_safety_passed": audit_safety_passed,
            "conclusion": conclusion,
        }
        for rule, threshold, observed, passed in development_rules
    ]
    rows.append(
        {
            "rule": "reused_historical_audit_safety_veto",
            "threshold": (
                "finite and residual MAE no more than "
                f"{config.maximum_audit_regression_fraction * 100:.2f}% "
                "worse than Linear"
            ),
            "observed": (
                f"linear_mae={linear_audit_mae:.12g};"
                f"residual_mae={residual_audit_mae:.12g};"
                f"finite={audit_finite}"
            ),
            "passed": audit_safety_passed,
            "development_accepted": development_accepted,
            "audit_safety_passed": audit_safety_passed,
            "conclusion": conclusion,
        }
    )
    return pd.DataFrame(rows, columns=ACCEPTANCE_COLUMNS)


def _paired_block_bootstrap(
    predictions: pd.DataFrame,
    *,
    config: TrendResidualBoostingConfig,
) -> tuple[float, float, float]:
    selected = predictions.loc[
        predictions["evaluation_scope"].eq(DEVELOPMENT_SCOPE)
        & predictions["model"].isin(
            [LINEAR_REFERENCE_MODEL, RESIDUAL_BOOSTING_MODEL]
        ),
        [DATE_COLUMN, "model", "absolute_error_raw_unit"],
    ]
    paired = selected.pivot(
        index=DATE_COLUMN,
        columns="model",
        values="absolute_error_raw_unit",
    )
    if (
        paired.empty
        or paired.isna().any().any()
        or set(paired.columns)
        != {LINEAR_REFERENCE_MODEL, RESIDUAL_BOOSTING_MODEL}
    ):
        raise ValueError("Bootstrap requires aligned development predictions")
    differences = (
        paired[RESIDUAL_BOOSTING_MODEL]
        - paired[LINEAR_REFERENCE_MODEL]
    ).to_numpy(dtype="float64")
    block_days = min(config.bootstrap_block_days, len(differences))
    block_starts = np.arange(
        max(1, len(differences) - block_days + 1),
        dtype="int64",
    )
    blocks_needed = int(np.ceil(len(differences) / block_days))
    rng = np.random.default_rng(config.random_state)
    sampled = np.empty(config.bootstrap_iterations, dtype="float64")
    for index in range(config.bootstrap_iterations):
        starts = rng.choice(block_starts, size=blocks_needed, replace=True)
        sample = np.concatenate(
            [
                differences[start : start + block_days]
                for start in starts
            ]
        )[: len(differences)]
        sampled[index] = sample.mean()
    lower, upper = np.quantile(sampled, [0.025, 0.975])
    return float(differences.mean()), float(lower), float(upper)


def _run_manifest(
    *,
    modeling_table: pd.DataFrame,
    windows: tuple[TrendEvaluationWindow, ...],
    config: TrendResidualBoostingConfig,
    input_provenance: PhaseBInputProvenance,
    locked_direct: GradientBoostingConfig,
    locked_residual: GradientBoostingConfig,
    acceptance: pd.DataFrame,
    bootstrap: tuple[float, float, float],
) -> pd.DataFrame:
    validated_provenance = validate_phase_b_input_provenance(input_provenance)
    audit = next(
        window
        for window in windows
        if window.evaluation_scope == REUSED_AUDIT_SCOPE
    )
    bootstrap_observed, bootstrap_lower, bootstrap_upper = bootstrap
    return pd.DataFrame(
        [
            {
                "experiment_name": EXPERIMENT_NAME,
                "experiment_status": EXPERIMENT_STATUS,
                "input_filename": validated_provenance.input_filename,
                "input_sha256": validated_provenance.input_sha256,
                "holiday_reference_filename": (
                    validated_provenance.holiday_reference_filename
                ),
                "holiday_reference_sha256": (
                    validated_provenance.holiday_reference_sha256
                ),
                "holiday_feature_rows_checked": (
                    validated_provenance.holiday_feature_rows_checked
                ),
                "holiday_feature_mismatch_count": (
                    validated_provenance.holiday_feature_mismatch_count
                ),
                "target": TARGET_COLUMN,
                "unit_description": UNIT_DESCRIPTION,
                "prediction_horizon_days": 1,
                "forecast_mode": FORECAST_MODE,
                "baseline_predictors": ",".join(BASELINE_PREDICTOR_COLUMNS),
                "trend_predictors": ",".join(TREND_PREDICTOR_COLUMNS),
                "boosting_predictor_count": len(
                    BOOSTING_PREDICTOR_COLUMNS
                ),
                "models": ",".join(MODEL_ORDER),
                "search_configurations": len(
                    GRADIENT_BOOSTING_SEARCH_SPACE
                ),
                "reused_audit_fraction": config.reused_audit_fraction,
                "development_rows": audit.train_stop,
                "reused_audit_rows": audit.test_stop - audit.test_start,
                "seasonal_backtests": config.seasonal_backtests,
                "minimum_training_days": config.minimum_training_days,
                "inner_validation_months": config.inner_validation_months,
                "tie_tolerance_percent": (
                    config.tie_tolerance_fraction * 100
                ),
                "minimum_mae_improvement_percent": (
                    config.minimum_mae_improvement_fraction * 100
                ),
                "minimum_monthly_wins": config.minimum_monthly_wins,
                "maximum_season_regression_percent": (
                    config.maximum_season_regression_fraction * 100
                ),
                "maximum_absolute_bias_increase_raw_unit": (
                    config.maximum_absolute_bias_increase_raw_unit
                ),
                "maximum_audit_regression_percent": (
                    config.maximum_audit_regression_fraction * 100
                ),
                "trend_flat_threshold_rule": (
                    "abs(consumption_slope_7_days) <= 0.001 * "
                    "abs(consumption_rolling_mean_30)"
                ),
                "bootstrap_iterations": config.bootstrap_iterations,
                "bootstrap_block_days": config.bootstrap_block_days,
                "bootstrap_mae_difference_raw_unit": bootstrap_observed,
                "bootstrap_ci_lower_raw_unit": bootstrap_lower,
                "bootstrap_ci_upper_raw_unit": bootstrap_upper,
                "permutation_repeat_count": config.permutation_repeat_count,
                "random_state": config.random_state,
                "eligible_start_date": modeling_table[DATE_COLUMN].iloc[0],
                "eligible_end_date": modeling_table[DATE_COLUMN].iloc[-1],
                "development_end_date": modeling_table[DATE_COLUMN].iloc[
                    audit.train_stop - 1
                ],
                "reused_audit_start_date": modeling_table[DATE_COLUMN].iloc[
                    audit.test_start
                ],
                "locked_direct_config": locked_direct.config_id,
                "locked_residual_config": locked_residual.config_id,
                "research_conclusion": acceptance["conclusion"].iloc[0],
                "deployment_artifact_changed": False,
                "numpy_version": np.__version__,
                "pandas_version": pd.__version__,
                "scikit_learn_version": sklearn.__version__,
            }
        ],
        columns=RUN_MANIFEST_COLUMNS,
    )


def _search_space_table() -> pd.DataFrame:
    return pd.DataFrame(
        [asdict(config) for config in GRADIENT_BOOSTING_SEARCH_SPACE],
        columns=SEARCH_SPACE_COLUMNS,
    )


def _determinism_check(
    *,
    modeling_table: pd.DataFrame,
    window: TrendEvaluationWindow,
    selected_config: GradientBoostingConfig,
) -> bool:
    """Repeat one development-only residual fit with the fixed random state."""

    if window.evaluation_scope != DEVELOPMENT_SCOPE:
        raise ValueError("Determinism must be checked on development only")
    train = modeling_table.iloc[window.train_start : window.train_stop]
    test = modeling_table.iloc[window.test_start : window.test_stop]
    first = fit_boosting_candidate(
        architecture=RESIDUAL_ARCHITECTURE,
        config=selected_config,
        train=train,
        test=test,
    ).predicted
    second = fit_boosting_candidate(
        architecture=RESIDUAL_ARCHITECTURE,
        config=selected_config,
        train=train,
        test=test,
    ).predicted
    return bool(np.array_equal(first, second))


def evaluate_trend_residual_boosting(
    features: pd.DataFrame,
    config: TrendResidualBoostingConfig = TrendResidualBoostingConfig(),
    *,
    input_provenance: PhaseBInputProvenance,
    search_space: tuple[
        GradientBoostingConfig, ...
    ] = GRADIENT_BOOSTING_SEARCH_SPACE,
) -> TrendResidualBoostingArtifacts:
    """Run the complete nested retrospective Phase B evaluation in memory."""

    validate_phase_b_input_provenance(
        input_provenance,
        expected_rows=len(features),
    )
    validate_trend_residual_boosting_config(config)
    if search_space != GRADIENT_BOOSTING_SEARCH_SPACE:
        raise ValueError("The locked Gradient Boosting search space changed")
    modeling_table = build_trend_residual_modeling_table(features)
    windows = build_trend_residual_evaluation_windows(
        modeling_table[DATE_COLUMN],
        config,
    )
    development_windows = tuple(
        window
        for window in windows
        if window.evaluation_scope == DEVELOPMENT_SCOPE
    )
    audit_window = next(
        window
        for window in windows
        if window.evaluation_scope == REUSED_AUDIT_SCOPE
    )

    inner_window_frames: list[pd.DataFrame] = []
    inner_metric_frames: list[pd.DataFrame] = []
    choice_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    fold_metric_frames: list[pd.DataFrame] = []
    importance_rows: list[dict[str, object]] = []
    selected_residual_by_window: dict[str, GradientBoostingConfig] = {}

    for window in development_windows:
        outer_training = modeling_table.iloc[
            window.train_start : window.train_stop
        ].reset_index(drop=True)
        direct_config, direct_inner_windows, direct_inner_metrics = (
            tune_boosting_architecture(
                outer_training,
                outer_window_name=window.name,
                architecture=DIRECT_ARCHITECTURE,
                config=config,
                search_space=search_space,
            )
        )
        residual_config, residual_inner_windows, residual_inner_metrics = (
            tune_boosting_architecture(
                outer_training,
                outer_window_name=window.name,
                architecture=RESIDUAL_ARCHITECTURE,
                config=config,
                search_space=search_space,
            )
        )
        if not direct_inner_windows.equals(residual_inner_windows):
            raise ValueError(
                "Direct and residual tuning must use identical inner windows"
            )
        inner_window_frames.append(direct_inner_windows)
        inner_metric_frames.extend(
            [direct_inner_metrics, residual_inner_metrics]
        )
        choice_rows.extend(
            [
                _choice_row(
                    outer_window=window.name,
                    evaluation_scope=DEVELOPMENT_SCOPE,
                    architecture=DIRECT_ARCHITECTURE,
                    selected=direct_config,
                    inner_metrics=direct_inner_metrics,
                    config=config,
                ),
                _choice_row(
                    outer_window=window.name,
                    evaluation_scope=DEVELOPMENT_SCOPE,
                    architecture=RESIDUAL_ARCHITECTURE,
                    selected=residual_config,
                    inner_metrics=residual_inner_metrics,
                    config=config,
                ),
            ]
        )
        selected_residual_by_window[window.name] = residual_config
        predictions, fold_metrics, fitted_direct, fitted_residual = (
            _evaluate_one_window(
                modeling_table=modeling_table,
                window=window,
                direct_config=direct_config,
                residual_config=residual_config,
            )
        )
        prediction_frames.append(predictions)
        fold_metric_frames.append(fold_metrics)
        test = modeling_table.iloc[window.test_start : window.test_stop]
        importance_rows.extend(
            _permutation_importance_for_window(
                architecture=DIRECT_ARCHITECTURE,
                fitted=fitted_direct,
                test=test,
                config=config,
            )
        )
        importance_rows.extend(
            _permutation_importance_for_window(
                architecture=RESIDUAL_ARCHITECTURE,
                fitted=fitted_residual,
                test=test,
                config=config,
            )
        )

    development_data = modeling_table.iloc[
        audit_window.train_start : audit_window.train_stop
    ].reset_index(drop=True)
    lock_name = "development_configuration_lock"
    locked_direct, lock_inner_windows, lock_direct_metrics = (
        tune_boosting_architecture(
            development_data,
            outer_window_name=lock_name,
            architecture=DIRECT_ARCHITECTURE,
            config=config,
            search_space=search_space,
        )
    )
    locked_residual, lock_residual_windows, lock_residual_metrics = (
        tune_boosting_architecture(
            development_data,
            outer_window_name=lock_name,
            architecture=RESIDUAL_ARCHITECTURE,
            config=config,
            search_space=search_space,
        )
    )
    if not lock_inner_windows.equals(lock_residual_windows):
        raise ValueError(
            "Final direct and residual locks must use identical inner windows"
        )
    inner_window_frames.append(lock_inner_windows)
    inner_metric_frames.extend(
        [lock_direct_metrics, lock_residual_metrics]
    )
    choice_rows.extend(
        [
            _choice_row(
                outer_window=lock_name,
                evaluation_scope="development_configuration_lock",
                architecture=DIRECT_ARCHITECTURE,
                selected=locked_direct,
                inner_metrics=lock_direct_metrics,
                config=config,
            ),
            _choice_row(
                outer_window=lock_name,
                evaluation_scope="development_configuration_lock",
                architecture=RESIDUAL_ARCHITECTURE,
                selected=locked_residual,
                inner_metrics=lock_residual_metrics,
                config=config,
            ),
        ]
    )

    audit_predictions, audit_fold_metrics, _, _ = _evaluate_one_window(
        modeling_table=modeling_table,
        window=audit_window,
        direct_config=locked_direct,
        residual_config=locked_residual,
    )
    prediction_frames.append(audit_predictions)
    fold_metric_frames.append(audit_fold_metrics)

    predictions = pd.concat(prediction_frames, ignore_index=True).loc[
        :, PREDICTION_COLUMNS
    ]
    fold_metrics = pd.concat(fold_metric_frames, ignore_index=True).loc[
        :, FOLD_METRIC_COLUMNS
    ]
    expected_prediction_rows = sum(
        (window.test_stop - window.test_start) * len(MODEL_ORDER)
        for window in windows
    )
    if len(predictions) != expected_prediction_rows:
        raise ValueError("Prediction output does not cover every model/date")
    for window in windows:
        selected = predictions.loc[predictions["window"].eq(window.name)]
        dates_by_model = [
            selected.loc[selected["model"].eq(model), DATE_COLUMN]
            .reset_index(drop=True)
            for model in MODEL_ORDER
        ]
        if (
            any(series.empty for series in dates_by_model)
            or not all(
                series.equals(dates_by_model[0])
                for series in dates_by_model[1:]
            )
        ):
            raise ValueError(
                f"All models must use identical dates in {window.name!r}"
            )

    summary_metrics = _summary_metrics(predictions)
    residual_diagnostics = build_residual_diagnostics(predictions)
    context_metrics = build_residual_context_metrics(
        predictions,
        modeling_table,
    )
    last_development = development_windows[-1]
    deterministic = all(
        _determinism_check(
            modeling_table=modeling_table,
            window=window,
            selected_config=selected_residual_by_window[window.name],
        )
        for window in development_windows
    ) and _determinism_check(
        modeling_table=modeling_table,
        window=last_development,
        selected_config=locked_residual,
    )
    acceptance = build_trend_boosting_acceptance(
        predictions=predictions,
        fold_metrics=fold_metrics,
        summary_metrics=summary_metrics,
        context_metrics=context_metrics,
        deterministic_predictions=deterministic,
        config=config,
    )
    bootstrap = _paired_block_bootstrap(predictions, config=config)
    permutation = _aggregate_permutation_importance(
        importance_rows,
        config=config,
    )
    return TrendResidualBoostingArtifacts(
        modeling_table=modeling_table.loc[:, MODELING_TABLE_COLUMNS],
        search_space=_search_space_table(),
        evaluation_windows=_evaluation_window_table(
            windows,
            modeling_table[DATE_COLUMN],
        ),
        inner_windows=pd.concat(
            inner_window_frames,
            ignore_index=True,
        ).loc[:, INNER_WINDOW_COLUMNS],
        inner_metrics=pd.concat(
            inner_metric_frames,
            ignore_index=True,
        ).loc[:, INNER_METRIC_COLUMNS],
        outer_choices=pd.DataFrame(
            choice_rows,
            columns=OUTER_CHOICE_COLUMNS,
        ),
        predictions=predictions,
        fold_metrics=fold_metrics,
        summary_metrics=summary_metrics,
        acceptance=acceptance,
        residual_diagnostics=residual_diagnostics,
        context_metrics=context_metrics,
        permutation_importance=permutation,
        run_manifest=_run_manifest(
            modeling_table=modeling_table,
            windows=windows,
            config=config,
            input_provenance=input_provenance,
            locked_direct=locked_direct,
            locked_residual=locked_residual,
            acceptance=acceptance,
            bootstrap=bootstrap,
        ),
        config=config,
    )


def write_trend_residual_boosting_outputs(
    artifacts: TrendResidualBoostingArtifacts,
    output_dir: Path,
) -> dict[str, Path]:
    """Write exactly thirteen deterministic CSV artifacts and no model binary."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    frames = {
        MODELING_TABLE_FILENAME: artifacts.modeling_table,
        SEARCH_SPACE_FILENAME: artifacts.search_space,
        INNER_WINDOWS_FILENAME: artifacts.inner_windows,
        INNER_METRICS_FILENAME: artifacts.inner_metrics,
        OUTER_CHOICES_FILENAME: artifacts.outer_choices,
        PREDICTIONS_FILENAME: artifacts.predictions,
        FOLD_METRICS_FILENAME: artifacts.fold_metrics,
        SUMMARY_METRICS_FILENAME: artifacts.summary_metrics,
        ACCEPTANCE_FILENAME: artifacts.acceptance,
        RESIDUAL_DIAGNOSTICS_FILENAME: artifacts.residual_diagnostics,
        CONTEXT_METRICS_FILENAME: artifacts.context_metrics,
        PERMUTATION_IMPORTANCE_FILENAME: artifacts.permutation_importance,
        RUN_MANIFEST_FILENAME: artifacts.run_manifest,
    }
    expected_columns = {
        MODELING_TABLE_FILENAME: MODELING_TABLE_COLUMNS,
        SEARCH_SPACE_FILENAME: SEARCH_SPACE_COLUMNS,
        INNER_WINDOWS_FILENAME: INNER_WINDOW_COLUMNS,
        INNER_METRICS_FILENAME: INNER_METRIC_COLUMNS,
        OUTER_CHOICES_FILENAME: OUTER_CHOICE_COLUMNS,
        PREDICTIONS_FILENAME: PREDICTION_COLUMNS,
        FOLD_METRICS_FILENAME: FOLD_METRIC_COLUMNS,
        SUMMARY_METRICS_FILENAME: SUMMARY_METRIC_COLUMNS,
        ACCEPTANCE_FILENAME: ACCEPTANCE_COLUMNS,
        RESIDUAL_DIAGNOSTICS_FILENAME: RESIDUAL_DIAGNOSTIC_COLUMNS,
        CONTEXT_METRICS_FILENAME: CONTEXT_METRIC_COLUMNS,
        PERMUTATION_IMPORTANCE_FILENAME: PERMUTATION_IMPORTANCE_COLUMNS,
        RUN_MANIFEST_FILENAME: RUN_MANIFEST_COLUMNS,
    }
    for filename, expected in expected_columns.items():
        if frames[filename].columns.tolist() != list(expected):
            raise ValueError(
                f"{filename} columns must exactly match the stable schema"
            )
    paths: dict[str, Path] = {}
    for filename in TREND_BOOSTING_OUTPUT_FILENAMES:
        path = destination / filename
        frames[filename].to_csv(
            path,
            index=False,
            date_format="%Y-%m-%d",
        )
        paths[filename] = path
    return paths


__all__ = [
    "ACCEPTANCE_COLUMNS",
    "ACCEPTANCE_FILENAME",
    "BASELINE_AVAILABILITY_COLUMN",
    "BOOLEAN_BASELINE_PREDICTOR_COLUMNS",
    "BOOSTING_PREDICTOR_COLUMNS",
    "CONTEXT_METRIC_COLUMNS",
    "CONTEXT_METRICS_FILENAME",
    "DEVELOPMENT_SCOPE",
    "DIRECT_ARCHITECTURE",
    "DIRECT_BOOSTING_MODEL",
    "EVALUATION_WINDOW_COLUMNS",
    "EXPERIMENT_NAME",
    "EXPERIMENT_STATUS",
    "FOLD_METRIC_COLUMNS",
    "FOLD_METRICS_FILENAME",
    "FittedBoostingCandidate",
    "HolidayFeatureValidation",
    "INNER_METRIC_COLUMNS",
    "INNER_METRICS_FILENAME",
    "INNER_WINDOW_COLUMNS",
    "INNER_WINDOWS_FILENAME",
    "LINEAR_REFERENCE_MODEL",
    "LOCAL_TREND_7_MODEL",
    "LOCAL_TREND_7_PREDICTION_COLUMN",
    "LOCAL_TREND_30_MODEL",
    "LOCAL_TREND_30_PREDICTION_COLUMN",
    "METRIC_VALUE_COLUMNS",
    "MODELING_TABLE_COLUMNS",
    "MODELING_TABLE_FILENAME",
    "MODEL_LABELS",
    "MODEL_ORDER",
    "OUTER_CHOICE_COLUMNS",
    "OUTER_CHOICES_FILENAME",
    "PERMUTATION_IMPORTANCE_COLUMNS",
    "PERMUTATION_IMPORTANCE_FILENAME",
    "PhaseBFileFingerprint",
    "PhaseBInputProvenance",
    "PREDICTION_COLUMNS",
    "PREDICTIONS_FILENAME",
    "RESIDUAL_ARCHITECTURE",
    "RESIDUAL_BOOSTING_MODEL",
    "RESIDUAL_DIAGNOSTIC_COLUMNS",
    "RESIDUAL_DIAGNOSTICS_FILENAME",
    "REUSED_AUDIT_SCOPE",
    "RUN_MANIFEST_COLUMNS",
    "RUN_MANIFEST_FILENAME",
    "SEARCH_SPACE_COLUMNS",
    "SEARCH_SPACE_FILENAME",
    "SUMMARY_METRIC_COLUMNS",
    "SUMMARY_METRICS_FILENAME",
    "TREND_BOOSTING_OUTPUT_FILENAMES",
    "TREND_FLAT_FRACTION",
    "TREND_PREDICTOR_COLUMNS",
    "TrendEvaluationWindow",
    "TrendResidualBoostingArtifacts",
    "TrendResidualBoostingConfig",
    "build_gradient_boosting_estimator",
    "build_linear_reference_estimator",
    "build_residual_context_metrics",
    "build_residual_diagnostics",
    "build_trend_boosting_acceptance",
    "build_trend_residual_evaluation_windows",
    "build_trend_residual_modeling_table",
    "calculate_trend_boosting_metrics",
    "classify_trend_direction",
    "build_phase_b_input_provenance",
    "evaluate_trend_residual_boosting",
    "fingerprint_phase_b_file",
    "fit_boosting_candidate",
    "select_gradient_boosting_config",
    "tune_boosting_architecture",
    "validate_holiday_feature_consistency",
    "validate_phase_b_input_provenance",
    "validate_trend_residual_boosting_config",
    "validate_trend_residual_input",
    "validate_trend_residual_modeling_table",
    "verify_phase_b_file_unchanged",
    "write_trend_residual_boosting_outputs",
]
