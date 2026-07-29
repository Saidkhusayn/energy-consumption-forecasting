from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

import energy_analysis.trend_residual_boosting as trend
from energy_analysis.forecasting import (
    BASELINE_PREDICTOR_COLUMNS,
    DATE_COLUMN,
    TARGET_COLUMN,
    build_forecasting_features,
)
from energy_analysis.stronger_modeling import (
    GRADIENT_BOOSTING_SEARCH_SPACE,
    GradientBoostingConfig,
)


def _daily_source(
    periods: int = 800,
    *,
    target: np.ndarray | None = None,
) -> pd.DataFrame:
    row = np.arange(periods, dtype="float64")
    if target is None:
        generator = np.random.default_rng(20260728)
        target = (
            50_000_000
            + 7_500 * row
            + 0.5 * np.square(row)
            + 1_000_000 * np.sin(2 * np.pi * row / 7)
            + 300_000 * np.sin(row / 17)
            + generator.normal(0, 35_000, periods)
        )
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.date_range("2021-01-01", periods=periods, freq="D"),
            TARGET_COLUMN: np.asarray(target, dtype="float64"),
            "raw_reporting_consumers": 1_000 + (row % 13),
            "negative_delta_count": np.zeros(periods, dtype="int64"),
            "duplicate_key_rows": np.zeros(periods, dtype="int64"),
            "long_gap_gt_7_count": np.zeros(periods, dtype="int64"),
            "low_reporting_coverage_flag": np.zeros(periods, dtype=bool),
        }
    )


def _canonical_features(
    periods: int = 800,
    *,
    target: np.ndarray | None = None,
) -> pd.DataFrame:
    features = build_forecasting_features(
        _daily_source(periods, target=target)
    )
    features["ignored_diagnostic"] = np.arange(periods)
    return features


def _phase_b_provenance(
    rows: int,
    *,
    input_sha256: str = "a" * 64,
    holiday_sha256: str = "b" * 64,
) -> trend.PhaseBInputProvenance:
    return trend.PhaseBInputProvenance(
        input_filename="daily_forecasting_features.csv",
        input_sha256=input_sha256,
        holiday_reference_filename=(
            "uzbekistan_public_holidays_2022_2025.csv"
        ),
        holiday_reference_sha256=holiday_sha256,
        holiday_feature_rows_checked=rows,
        holiday_feature_mismatch_count=0,
    )


def _independent_holiday_reference() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-03"],
            "holiday_key": ["new_year", "religious_example"],
            "holiday_name": ["New Year", "Religious Example"],
            "holiday_type": ["fixed_date", "religious_variable_date"],
            "source_url": [
                "https://example.test/new-year",
                "https://example.test/religious",
            ],
        }
    )


def _independent_holiday_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-12-31", periods=5, freq="D"),
            "is_public_holiday": [False, True, False, True, False],
            "is_religious_holiday": [False, False, False, True, False],
            "is_day_before_public_holiday": [
                True,
                False,
                True,
                False,
                False,
            ],
            "is_day_after_public_holiday": [
                False,
                False,
                True,
                False,
                True,
            ],
            "total_consumption_raw_unit": [
                987_654_321.123,
                2.0,
                3.0,
                4.0,
                5.0,
            ],
        }
    )


def test_holiday_feature_consistency_accepts_independently_aligned_pair() -> None:
    validation = trend.validate_holiday_feature_consistency(
        _independent_holiday_features(),
        _independent_holiday_reference(),
    )

    assert validation == trend.HolidayFeatureValidation(
        rows_checked=5,
        mismatch_count=0,
    )


@pytest.mark.parametrize(
    ("column", "row_index", "affected_date", "expected", "observed"),
    [
        ("is_public_holiday", 1, "2025-01-01", "true", "false"),
        ("is_religious_holiday", 3, "2025-01-03", "true", "false"),
        (
            "is_day_before_public_holiday",
            0,
            "2024-12-31",
            "true",
            "false",
        ),
        (
            "is_day_after_public_holiday",
            2,
            "2025-01-02",
            "true",
            "false",
        ),
    ],
)
def test_each_holiday_column_independently_reports_exact_mismatch(
    column: str,
    row_index: int,
    affected_date: str,
    expected: str,
    observed: str,
) -> None:
    features = _independent_holiday_features()
    features.loc[row_index, column] = not bool(features.loc[row_index, column])

    with pytest.raises(ValueError) as exc_info:
        trend.validate_holiday_feature_consistency(
            features,
            _independent_holiday_reference(),
        )

    message = str(exc_info.value)
    assert "Holiday feature mismatch count: 1" in message
    assert f"date={affected_date}" in message
    assert f"column={column}" in message
    assert f"expected={expected}" in message
    assert f"observed={observed}" in message
    assert "987654321.123" not in message
    assert "total_consumption_raw_unit" not in message


@pytest.mark.parametrize(
    ("true_representation", "false_representation"),
    [
        (True, False),
        (1, 0),
        (1.0, 0.0),
        ("true", "false"),
        ("TRUE", "FALSE"),
        (" 1 ", " 0 "),
    ],
)
def test_holiday_validation_accepts_only_documented_boolean_representations(
    true_representation: object,
    false_representation: object,
) -> None:
    features = _independent_holiday_features()
    for column in (
        "is_public_holiday",
        "is_religious_holiday",
        "is_day_before_public_holiday",
        "is_day_after_public_holiday",
    ):
        features[column] = features[column].map(
            {
                True: true_representation,
                False: false_representation,
            }
        )

    validation = trend.validate_holiday_feature_consistency(
        features,
        _independent_holiday_reference(),
    )
    assert validation.mismatch_count == 0
    assert validation.rows_checked == len(features)


def test_documented_holiday_strings_remain_valid_in_phase_b_input() -> None:
    features = _canonical_features(80)
    for column in (
        "is_public_holiday",
        "is_religious_holiday",
        "is_day_before_public_holiday",
        "is_day_after_public_holiday",
    ):
        features[column] = features[column].map({True: "TRUE", False: "0"})

    validated = trend.validate_trend_residual_input(features)

    for column in (
        "is_public_holiday",
        "is_religious_holiday",
        "is_day_before_public_holiday",
        "is_day_after_public_holiday",
    ):
        assert validated[column].isin([0.0, 1.0]).all()


@pytest.mark.parametrize(
    "invalid_value",
    [2, -1, 0.5, "yes", "1.0", "", None, np.nan, "/private/raw/data.csv"],
)
def test_holiday_validation_rejects_invalid_values_without_echoing_them(
    invalid_value: object,
) -> None:
    features = _independent_holiday_features()
    features["is_public_holiday"] = features[
        "is_public_holiday"
    ].astype("object")
    features.loc[0, "is_public_holiday"] = invalid_value

    with pytest.raises(ValueError) as exc_info:
        trend.validate_holiday_feature_consistency(
            features,
            _independent_holiday_reference(),
        )

    message = str(exc_info.value)
    assert "Holiday feature mismatch count: 1" in message
    assert "date=2024-12-31" in message
    assert "column=is_public_holiday" in message
    assert "expected=false" in message
    assert "observed=invalid" in message
    assert "/private/raw/data.csv" not in message
    assert "987654321.123" not in message


def test_phase_b_file_sha256_is_streamed_deterministic_and_byte_sensitive(
    tmp_path: Path,
) -> None:
    source = tmp_path / "synthetic_features.csv"
    original_bytes = (b"date,is_public_holiday\n" + b"2025-01-01,1\n") * 70_000
    source.write_bytes(original_bytes)

    first = trend.fingerprint_phase_b_file(source)
    second = trend.fingerprint_phase_b_file(source)

    assert first == second
    assert first.filename == source.name
    assert first.sha256 == hashlib.sha256(original_bytes).hexdigest()
    assert len(first.sha256) == 64
    assert first.sha256 == first.sha256.lower()

    changed_bytes = original_bytes[:-1] + bytes([original_bytes[-1] ^ 1])
    source.write_bytes(changed_bytes)
    changed = trend.fingerprint_phase_b_file(source)

    assert changed.sha256 == hashlib.sha256(changed_bytes).hexdigest()
    assert changed.sha256 != first.sha256
    with pytest.raises(RuntimeError, match="changed after preflight"):
        trend.verify_phase_b_file_unchanged(source, first)


def test_phase_b_provenance_requires_basenames_zero_mismatches_and_all_rows() -> None:
    validated = trend.validate_phase_b_input_provenance(
        _phase_b_provenance(5),
        expected_rows=5,
    )
    assert validated.input_filename == "daily_forecasting_features.csv"
    assert validated.holiday_reference_filename == (
        "uzbekistan_public_holidays_2022_2025.csv"
    )

    with pytest.raises(ValueError, match="basename"):
        trend.validate_phase_b_input_provenance(
            replace(validated, input_filename="/private/features.csv")
        )
    with pytest.raises(ValueError, match="lowercase hexadecimal"):
        trend.validate_phase_b_input_provenance(
            replace(validated, input_sha256="A" * 64)
        )
    with pytest.raises(ValueError, match="must be zero"):
        trend.validate_phase_b_input_provenance(
            replace(validated, holiday_feature_mismatch_count=1)
        )
    with pytest.raises(ValueError, match="input row count"):
        trend.validate_phase_b_input_provenance(
            validated,
            expected_rows=6,
        )


def _compact_config(**changes: object) -> trend.TrendResidualBoostingConfig:
    defaults: dict[str, object] = {
        "reused_audit_fraction": 0.20,
        "seasonal_backtests": 2,
        "minimum_training_days": 180,
        "inner_validation_months": 1,
        "bootstrap_iterations": 10,
        "minimum_monthly_wins": 1,
        "permutation_repeat_count": 1,
    }
    defaults.update(changes)
    return trend.TrendResidualBoostingConfig(**defaults)


def _independent_ols(values: np.ndarray, forecast_x: int) -> tuple[float, float]:
    x = np.arange(len(values), dtype="float64")
    centered = x - x.mean()
    slope = float(
        np.dot(centered, values - values.mean())
        / np.dot(centered, centered)
    )
    intercept = float(values.mean() - slope * x.mean())
    return slope, intercept + slope * forecast_x


def _acceptance_inputs(
    *,
    residual_development_mae: float = 98.0,
    residual_audit_mae: float = 110.0,
    residual_bias: float = 250_000.0,
    losing_months: int = 0,
    seasonal_residual_mae: float = 110.0,
    audit_predictions: tuple[float, ...] = (-1.0, 2.0),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = pd.DataFrame(
        [
            {
                "evaluation_scope": trend.DEVELOPMENT_SCOPE,
                "model": trend.LINEAR_REFERENCE_MODEL,
                "mae_raw_unit": 100.0,
                "mean_error_raw_unit": 0.0,
            },
            {
                "evaluation_scope": trend.DEVELOPMENT_SCOPE,
                "model": trend.RESIDUAL_BOOSTING_MODEL,
                "mae_raw_unit": residual_development_mae,
                "mean_error_raw_unit": residual_bias,
            },
            {
                "evaluation_scope": trend.REUSED_AUDIT_SCOPE,
                "model": trend.LINEAR_REFERENCE_MODEL,
                "mae_raw_unit": 100.0,
                "mean_error_raw_unit": 0.0,
            },
            {
                "evaluation_scope": trend.REUSED_AUDIT_SCOPE,
                "model": trend.RESIDUAL_BOOSTING_MODEL,
                "mae_raw_unit": residual_audit_mae,
                "mean_error_raw_unit": 0.0,
            },
        ]
    )
    fold_rows: list[dict[str, object]] = []
    for month in range(7):
        fold_rows.extend(
            [
                {
                    "evaluation_scope": trend.DEVELOPMENT_SCOPE,
                    "window": f"month-{month + 1}",
                    "model": trend.LINEAR_REFERENCE_MODEL,
                    "mae_raw_unit": 100.0,
                },
                {
                    "evaluation_scope": trend.DEVELOPMENT_SCOPE,
                    "window": f"month-{month + 1}",
                    "model": trend.RESIDUAL_BOOSTING_MODEL,
                    "mae_raw_unit": (
                        101.0 if month < losing_months else 99.0
                    ),
                },
            ]
        )
    contexts = pd.DataFrame(
        [
            {
                "context_type": "season",
                "context_value": "winter",
                "linear_mae_raw_unit": 100.0,
                "residual_mae_raw_unit": seasonal_residual_mae,
            }
        ]
    )
    predictions = pd.DataFrame(
        {
            "evaluation_scope": [trend.REUSED_AUDIT_SCOPE]
            * len(audit_predictions),
            "model": [trend.RESIDUAL_BOOSTING_MODEL]
            * len(audit_predictions),
            "predicted_consumption_raw_unit": audit_predictions,
        }
    )
    return predictions, pd.DataFrame(fold_rows), summary, contexts


def test_public_constants_lock_models_trends_and_output_contracts() -> None:
    assert trend.MODEL_ORDER == (
        "linear_reference",
        "local_linear_trend_7",
        "local_linear_trend_30",
        "direct_gradient_boosting",
        "trend_residual_gradient_boosting",
    )
    assert trend.TREND_PREDICTOR_COLUMNS == (
        "consumption_change_1_day",
        "consumption_change_7_days",
        "consumption_mean_gap_7_30",
        "consumption_slope_7_days",
        "consumption_slope_30_days",
    )
    assert trend.BOOSTING_PREDICTOR_COLUMNS == (
        *BASELINE_PREDICTOR_COLUMNS,
        *trend.TREND_PREDICTOR_COLUMNS,
    )
    assert len(BASELINE_PREDICTOR_COLUMNS) == 33
    assert len(trend.BOOSTING_PREDICTOR_COLUMNS) == 38
    assert len(GRADIENT_BOOSTING_SEARCH_SPACE) == 8
    assert trend.SEARCH_SPACE_COLUMNS == tuple(
        asdict(GRADIENT_BOOSTING_SEARCH_SPACE[0])
    )
    assert trend.TREND_BOOSTING_OUTPUT_FILENAMES == (
        "trend_boosting_modeling_table.csv",
        "trend_boosting_search_space.csv",
        "trend_boosting_inner_windows.csv",
        "trend_boosting_inner_metrics.csv",
        "trend_boosting_outer_choices.csv",
        "trend_boosting_predictions.csv",
        "trend_boosting_fold_metrics.csv",
        "trend_boosting_summary_metrics.csv",
        "trend_boosting_acceptance.csv",
        "trend_boosting_residual_diagnostics.csv",
        "trend_boosting_context_metrics.csv",
        "trend_boosting_permutation_importance.csv",
        "trend_boosting_run_manifest.csv",
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("reused_audit_fraction", 0.0, "reused_audit_fraction"),
        ("reused_audit_fraction", True, "reused_audit_fraction"),
        ("seasonal_backtests", 0, "seasonal_backtests"),
        ("minimum_training_days", True, "minimum_training_days"),
        ("inner_validation_months", 0, "inner_validation_months"),
        ("bootstrap_iterations", 0, "bootstrap_iterations"),
        ("tie_tolerance_fraction", 1.0, "tie_tolerance_fraction"),
        ("minimum_mae_improvement_fraction", -0.1, "minimum_mae"),
        ("maximum_season_regression_fraction", np.inf, "maximum_season"),
        (
            "maximum_absolute_bias_increase_raw_unit",
            -1.0,
            "maximum_absolute_bias",
        ),
        ("maximum_audit_regression_fraction", 1.0, "maximum_audit"),
        ("permutation_repeat_count", 0, "permutation_repeat_count"),
        ("random_state", False, "random_state"),
        ("random_state", -1, "random_state"),
    ],
)
def test_invalid_config_values_are_rejected(
    field: str,
    value: object,
    message: str,
) -> None:
    config = replace(trend.TrendResidualBoostingConfig(), **{field: value})
    with pytest.raises(ValueError, match=message):
        trend.validate_trend_residual_boosting_config(config)


def test_monthly_win_threshold_cannot_exceed_development_windows() -> None:
    with pytest.raises(
        ValueError,
        match="minimum_monthly_wins cannot exceed seasonal_backtests",
    ):
        trend.validate_trend_residual_boosting_config(
            replace(
                _compact_config(),
                seasonal_backtests=2,
                minimum_monthly_wins=3,
            )
        )


def test_valid_input_is_canonical_does_not_sort_and_preserves_source() -> None:
    source = _canonical_features(80)
    original = source.copy(deep=True)
    source.loc[:29, "consumption_lag_1"] = np.nan
    source[trend.BASELINE_AVAILABILITY_COLUMN] = source[
        trend.BASELINE_AVAILABILITY_COLUMN
    ].astype(object)
    source.loc[:29, trend.BASELINE_AVAILABILITY_COLUMN] = [
        "false" if index % 2 else "0" for index in range(30)
    ]
    source.loc[30:, trend.BASELINE_AVAILABILITY_COLUMN] = [
        "true" if index % 2 else "1" for index in range(50)
    ]
    changed_before_validation = source.copy(deep=True)

    validated = trend.validate_trend_residual_input(source)

    assert validated.columns.tolist() == [
        DATE_COLUMN,
        TARGET_COLUMN,
        trend.BASELINE_AVAILABILITY_COLUMN,
        *BASELINE_PREDICTOR_COLUMNS,
    ]
    assert validated[trend.BASELINE_AVAILABILITY_COLUMN].dtype == bool
    assert not validated.loc[:29, trend.BASELINE_AVAILABILITY_COLUMN].any()
    assert validated.loc[30:, trend.BASELINE_AVAILABILITY_COLUMN].all()
    assert validated.loc[:29, "consumption_lag_1"].isna().all()
    pd.testing.assert_frame_equal(source, changed_before_validation)
    assert "ignored_diagnostic" in original.columns


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("empty", "must not be empty"),
        ("missing_column", "missing required columns"),
        ("invalid_date", "valid calendar dates"),
        ("duplicate_date", "duplicates"),
        ("unordered", "strictly ascending"),
        ("missing_day", "complete consecutive"),
        ("timezone", "timezone-naive"),
        ("time_of_day", "time-of-day"),
        ("boolean_target", "not booleans"),
        ("missing_target", "complete finite"),
        ("infinite_target", "complete finite"),
        ("negative_target", "nonnegative"),
        ("boolean_predictor", "not boolean"),
        ("infinite_predictor", "must not contain infinity"),
        ("missing_eligible_predictor", "complete finite predictors"),
        ("invalid_availability", "accepts only true/false"),
        ("no_eligible_rows", "no baseline-eligible"),
    ],
)
def test_strict_input_validation_rejects_malformed_sources(
    mutation: str,
    message: str,
) -> None:
    changed = _canonical_features(80)
    if mutation == "empty":
        changed = changed.iloc[0:0]
    elif mutation == "missing_column":
        changed = changed.drop(columns=BASELINE_PREDICTOR_COLUMNS[0])
    elif mutation == "invalid_date":
        changed[DATE_COLUMN] = changed[DATE_COLUMN].astype(object)
        changed.loc[4, DATE_COLUMN] = "not-a-date"
    elif mutation == "duplicate_date":
        changed.loc[4, DATE_COLUMN] = changed.loc[3, DATE_COLUMN]
    elif mutation == "unordered":
        changed = changed.iloc[[1, 0, *range(2, len(changed))]]
    elif mutation == "missing_day":
        changed = changed.drop(index=4).reset_index(drop=True)
    elif mutation == "timezone":
        changed[DATE_COLUMN] = pd.to_datetime(
            changed[DATE_COLUMN], utc=True
        )
    elif mutation == "time_of_day":
        changed.loc[4, DATE_COLUMN] += pd.Timedelta(hours=1)
    elif mutation == "boolean_target":
        changed[TARGET_COLUMN] = changed[TARGET_COLUMN].astype(object)
        changed.loc[4, TARGET_COLUMN] = True
    elif mutation == "missing_target":
        changed.loc[4, TARGET_COLUMN] = np.nan
    elif mutation == "infinite_target":
        changed.loc[4, TARGET_COLUMN] = np.inf
    elif mutation == "negative_target":
        changed.loc[4, TARGET_COLUMN] = -1
    elif mutation == "boolean_predictor":
        changed[BASELINE_PREDICTOR_COLUMNS[0]] = changed[
            BASELINE_PREDICTOR_COLUMNS[0]
        ].astype(object)
        changed.loc[30, BASELINE_PREDICTOR_COLUMNS[0]] = True
    elif mutation == "infinite_predictor":
        changed[BASELINE_PREDICTOR_COLUMNS[0]] = changed[
            BASELINE_PREDICTOR_COLUMNS[0]
        ].astype("float64")
        changed.loc[30, BASELINE_PREDICTOR_COLUMNS[0]] = np.inf
    elif mutation == "missing_eligible_predictor":
        changed[BASELINE_PREDICTOR_COLUMNS[0]] = changed[
            BASELINE_PREDICTOR_COLUMNS[0]
        ].astype("float64")
        changed.loc[30, BASELINE_PREDICTOR_COLUMNS[0]] = np.nan
    elif mutation == "invalid_availability":
        changed[trend.BASELINE_AVAILABILITY_COLUMN] = changed[
            trend.BASELINE_AVAILABILITY_COLUMN
        ].astype(object)
        changed.loc[30, trend.BASELINE_AVAILABILITY_COLUMN] = "yes"
    else:
        changed[trend.BASELINE_AVAILABILITY_COLUMN] = False

    with pytest.raises(ValueError, match=message):
        trend.validate_trend_residual_input(changed)


def test_linear_history_produces_exact_trend_features_and_local_forecasts() -> None:
    row = np.arange(50, dtype="float64")
    target = 100 + 2 * row
    source = _canonical_features(50, target=target)

    modeling = trend.build_trend_residual_modeling_table(source)

    assert modeling.columns.tolist() == list(trend.MODELING_TABLE_COLUMNS)
    assert modeling[DATE_COLUMN].iloc[0] == source[DATE_COLUMN].iloc[30]
    assert len(modeling) == 20
    first = modeling.iloc[0]
    assert first["consumption_change_1_day"] == pytest.approx(2.0)
    assert first["consumption_change_7_days"] == pytest.approx(14.0)
    assert first["consumption_mean_gap_7_30"] == pytest.approx(23.0)
    assert first["consumption_slope_7_days"] == pytest.approx(2.0)
    assert first["consumption_slope_30_days"] == pytest.approx(2.0)
    assert first[trend.LOCAL_TREND_7_PREDICTION_COLUMN] == pytest.approx(
        target[30]
    )
    assert first[trend.LOCAL_TREND_30_PREDICTION_COLUMN] == pytest.approx(
        target[30]
    )


def test_local_trend_uses_full_ols_extrapolation_not_last_value_plus_slope() -> None:
    row = np.arange(50, dtype="float64")
    target = 100 + np.square(row)
    modeling = trend.build_trend_residual_modeling_table(
        _canonical_features(50, target=target)
    )
    first = modeling.iloc[0]

    history_7 = target[23:30]
    slope_7, forecast_7 = _independent_ols(history_7, 7)
    history_30 = target[:30]
    slope_30, forecast_30 = _independent_ols(history_30, 30)

    assert first["consumption_slope_7_days"] == pytest.approx(slope_7)
    assert first["consumption_slope_30_days"] == pytest.approx(slope_30)
    assert first[trend.LOCAL_TREND_7_PREDICTION_COLUMN] == pytest.approx(
        forecast_7
    )
    assert first[trend.LOCAL_TREND_30_PREDICTION_COLUMN] == pytest.approx(
        forecast_30
    )
    assert forecast_7 != pytest.approx(history_7[-1] + slope_7)
    assert forecast_30 != pytest.approx(history_30[-1] + slope_30)


def test_negative_local_trend_extrapolation_is_retained() -> None:
    target = np.full(60, 100.0)
    target[10:40] = np.arange(29, -1, -1, dtype="float64")
    target[40:] = 0.0

    modeling = trend.build_trend_residual_modeling_table(
        _canonical_features(60, target=target)
    )
    row = modeling.loc[modeling[DATE_COLUMN].eq(pd.Timestamp("2021-02-10"))]

    assert len(row) == 1
    assert row[trend.LOCAL_TREND_30_PREDICTION_COLUMN].item() == pytest.approx(
        -1.0
    )
    assert row[trend.LOCAL_TREND_30_PREDICTION_COLUMN].item() < 0


def test_same_day_and_future_mutation_cannot_change_same_day_predictors() -> None:
    original_daily = _daily_source(100)
    target_date = original_daily.loc[45, DATE_COLUMN]
    changed_daily = original_daily.copy()
    changed_daily.loc[
        changed_daily[DATE_COLUMN].ge(target_date),
        TARGET_COLUMN,
    ] += 10_000_000

    original = trend.build_trend_residual_modeling_table(
        build_forecasting_features(original_daily)
    )
    rebuilt = trend.build_trend_residual_modeling_table(
        build_forecasting_features(changed_daily)
    )
    predictor_columns = [
        *trend.BOOSTING_PREDICTOR_COLUMNS,
        trend.LOCAL_TREND_7_PREDICTION_COLUMN,
        trend.LOCAL_TREND_30_PREDICTION_COLUMN,
    ]
    original_same_day = original.loc[original[DATE_COLUMN].eq(target_date)]
    rebuilt_same_day = rebuilt.loc[rebuilt[DATE_COLUMN].eq(target_date)]

    assert original_same_day[TARGET_COLUMN].item() != rebuilt_same_day[
        TARGET_COLUMN
    ].item()
    pd.testing.assert_frame_equal(
        original_same_day.loc[:, predictor_columns].reset_index(drop=True),
        rebuilt_same_day.loc[:, predictor_columns].reset_index(drop=True),
    )
    next_date = target_date + pd.Timedelta(days=1)
    assert not original.loc[
        original[DATE_COLUMN].eq(next_date), predictor_columns
    ].reset_index(drop=True).equals(
        rebuilt.loc[
            rebuilt[DATE_COLUMN].eq(next_date), predictor_columns
        ].reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        original.loc[original[DATE_COLUMN].lt(target_date)].reset_index(
            drop=True
        ),
        rebuilt.loc[rebuilt[DATE_COLUMN].lt(target_date)].reset_index(
            drop=True
        ),
    )


def test_windows_use_floor_split_complete_months_and_current_audit_terms() -> None:
    modeling = trend.build_trend_residual_modeling_table(
        _canonical_features(800)
    )
    config = _compact_config()

    windows = trend.build_trend_residual_evaluation_windows(
        modeling[DATE_COLUMN], config
    )

    assert len(windows) == config.seasonal_backtests + 1
    assert [window.evaluation_scope for window in windows] == [
        trend.DEVELOPMENT_SCOPE,
        trend.DEVELOPMENT_SCOPE,
        trend.REUSED_AUDIT_SCOPE,
    ]
    audit = windows[-1]
    expected_development_rows = int(
        np.floor(len(modeling) * (1 - config.reused_audit_fraction))
    )
    assert audit.name == trend.REUSED_AUDIT_SCOPE
    assert audit.train_stop == expected_development_rows
    assert audit.test_start == expected_development_rows
    assert audit.test_stop == len(modeling)
    assert all(window.train_stop == window.test_start for window in windows)
    for window in windows[:-1]:
        test_dates = modeling[DATE_COLUMN].iloc[
            window.test_start : window.test_stop
        ]
        assert test_dates.iloc[0].day == 1
        assert test_dates.iloc[-1].is_month_end
        assert modeling[DATE_COLUMN].iloc[window.train_stop - 1] < (
            test_dates.iloc[0]
        )


def test_model_constructors_preserve_locked_settings() -> None:
    linear = trend.build_linear_reference_estimator()
    assert isinstance(linear.steps[0][1], StandardScaler)
    assert isinstance(linear.steps[1][1], LinearRegression)
    assert linear.steps[0][1].get_params() == StandardScaler().get_params()
    assert linear.steps[1][1].get_params() == LinearRegression().get_params()

    config = GRADIENT_BOOSTING_SEARCH_SPACE[3]
    estimator = trend.build_gradient_boosting_estimator(config)
    expected = asdict(config)
    expected.pop("config_id")
    for name, value in expected.items():
        assert estimator.get_params()[name] == value
    overridden = trend.build_gradient_boosting_estimator(
        config, random_state=19
    )
    assert overridden.random_state == 19

    foreign = replace(config, config_id="UNLOCKED")
    with pytest.raises(ValueError, match="locked repository search space"):
        trend.build_gradient_boosting_estimator(foreign)


def test_real_direct_and_residual_smoke_fits_and_ignore_test_targets() -> None:
    modeling = trend.build_trend_residual_modeling_table(
        _canonical_features(150)
    )
    train = modeling.iloc[:80].reset_index(drop=True)
    test = modeling.iloc[80:100].reset_index(drop=True)
    changed_test = test.copy()
    changed_test[TARGET_COLUMN] += 100_000_000
    config = GRADIENT_BOOSTING_SEARCH_SPACE[0]

    direct = trend.fit_boosting_candidate(
        architecture=trend.DIRECT_ARCHITECTURE,
        config=config,
        train=train,
        test=test,
    )
    direct_changed = trend.fit_boosting_candidate(
        architecture=trend.DIRECT_ARCHITECTURE,
        config=config,
        train=train,
        test=changed_test,
    )
    residual = trend.fit_boosting_candidate(
        architecture=trend.RESIDUAL_ARCHITECTURE,
        config=config,
        train=train,
        test=test,
    )
    residual_changed = trend.fit_boosting_candidate(
        architecture=trend.RESIDUAL_ARCHITECTURE,
        config=config,
        train=train,
        test=changed_test,
    )

    assert direct.training_residual_target is None
    assert np.isnan(direct.linear_component).all()
    assert np.isnan(direct.residual_correction).all()
    np.testing.assert_allclose(direct.predicted, direct_changed.predicted)
    np.testing.assert_allclose(residual.predicted, residual_changed.predicted)
    np.testing.assert_allclose(
        residual.predicted,
        residual.linear_component + residual.residual_correction,
    )
    linear = trend.build_linear_reference_estimator()
    linear.fit(
        train.loc[:, BASELINE_PREDICTOR_COLUMNS],
        train[TARGET_COLUMN],
    )
    expected_residual_target = (
        train[TARGET_COLUMN].to_numpy(dtype="float64")
        - linear.predict(train.loc[:, BASELINE_PREDICTOR_COLUMNS])
    )
    np.testing.assert_allclose(
        residual.training_residual_target,
        expected_residual_target,
    )
    assert np.isfinite(direct.predicted).all()
    assert np.isfinite(residual.predicted).all()


def test_config_selection_pools_rows_instead_of_averaging_fold_maes() -> None:
    rows: list[dict[str, object]] = []
    for config in GRADIENT_BOOSTING_SEARCH_SPACE:
        if config.config_id == "GBR-01":
            maes = (0.0, 10.0)
        elif config.config_id == "GBR-02":
            maes = (4.9, 4.9)
        else:
            maes = (20.0, 20.0)
        for test_rows, mae in zip((31, 28), maes, strict=True):
            rows.append(
                {
                    "config_id": config.config_id,
                    "test_rows": test_rows,
                    "mae_raw_unit": mae,
                }
            )

    selected, pooled = trend.select_gradient_boosting_config(
        pd.DataFrame(rows), tie_tolerance_fraction=0.0
    )

    assert selected.config_id == "GBR-01"
    first = pooled.set_index("config_id").loc["GBR-01"]
    assert first["pooled_inner_mae_raw_unit"] == pytest.approx(280 / 59)
    assert np.mean([0.0, 10.0]) > np.mean([4.9, 4.9])


def test_config_tie_is_inclusive_and_uses_complexity_order() -> None:
    best = 100.0
    tolerance = 0.005
    boundary = best * (1 + tolerance)

    def metric_table(simple_value: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "config_id": [
                    config.config_id
                    for config in GRADIENT_BOOSTING_SEARCH_SPACE
                ],
                "test_rows": 1,
                "mae_raw_unit": [
                    (
                        simple_value
                        if config.config_id == "GBR-01"
                        else best
                        if config.config_id == "GBR-02"
                        else 200.0
                    )
                    for config in GRADIENT_BOOSTING_SEARCH_SPACE
                ],
            }
        )

    selected_at_boundary, _ = trend.select_gradient_boosting_config(
        metric_table(boundary),
        tie_tolerance_fraction=tolerance,
    )
    selected_outside, _ = trend.select_gradient_boosting_config(
        metric_table(np.nextafter(boundary, np.inf)),
        tie_tolerance_fraction=tolerance,
    )

    assert selected_at_boundary.config_id == "GBR-01"
    assert selected_outside.config_id == "GBR-02"
    with pytest.raises(ValueError, match="locked Gradient Boosting"):
        trend.select_gradient_boosting_config(
            metric_table(boundary),
            search_space=tuple(reversed(GRADIENT_BOOSTING_SEARCH_SPACE)),
        )


@pytest.mark.parametrize(
    "architecture",
    [trend.DIRECT_ARCHITECTURE, trend.RESIDUAL_ARCHITECTURE],
)
def test_nested_tuning_evaluates_all_configs_on_training_only(
    architecture: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modeling = trend.build_trend_residual_modeling_table(
        _canonical_features(620)
    )
    calls: list[tuple[str, str, pd.Timestamp, pd.Timestamp]] = []

    def fake_fit(
        *,
        architecture: str,
        config: GradientBoostingConfig,
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> trend.FittedBoostingCandidate:
        calls.append(
            (
                architecture,
                config.config_id,
                train[DATE_COLUMN].iloc[-1],
                test[DATE_COLUMN].iloc[0],
            )
        )
        rank = next(
            index
            for index, candidate in enumerate(
                GRADIENT_BOOSTING_SEARCH_SPACE
            )
            if candidate.config_id == config.config_id
        )
        predicted = (
            test[TARGET_COLUMN].to_numpy(dtype="float64") + rank * 10.0
        )
        nan = np.full(len(test), np.nan)
        return trend.FittedBoostingCandidate(
            estimator=SimpleNamespace(),
            predicted=predicted,
            linear_component=nan,
            residual_correction=nan,
            training_residual_target=None,
        )

    monkeypatch.setattr(trend, "fit_boosting_candidate", fake_fit)
    selected, inner_windows, metrics = trend.tune_boosting_architecture(
        modeling,
        outer_window_name="outer",
        architecture=architecture,
        config=_compact_config(),
    )

    assert selected.config_id == "GBR-01"
    assert inner_windows.columns.tolist() == list(trend.INNER_WINDOW_COLUMNS)
    assert metrics.columns.tolist() == list(trend.INNER_METRIC_COLUMNS)
    assert len(inner_windows) == 1
    assert len(metrics) == len(GRADIENT_BOOSTING_SEARCH_SPACE)
    assert {call[1] for call in calls} == {
        config.config_id for config in GRADIENT_BOOSTING_SEARCH_SPACE
    }
    assert all(call[0] == architecture for call in calls)
    assert all(train_end < test_start for _, _, train_end, test_start in calls)
    assert metrics.groupby("config_id").size().eq(1).all()
    assert metrics.loc[
        metrics["selected_for_outer_fit"], "config_id"
    ].unique().tolist() == ["GBR-01"]


def test_metric_contract_matches_independent_calculations() -> None:
    actual = np.array([0.0, 2.0, 4.0, 8.0])
    predicted = np.array([-1.0, 1.0, 3.0, 0.0])
    error = predicted - actual

    metrics = trend.calculate_trend_boosting_metrics(actual, predicted)

    assert tuple(metrics) == trend.METRIC_VALUE_COLUMNS
    assert metrics["prediction_rows"] == 4
    assert metrics["mae_raw_unit"] == pytest.approx(np.abs(error).mean())
    assert metrics["rmse_raw_unit"] == pytest.approx(
        np.sqrt(np.square(error).mean())
    )
    assert metrics["mape_percent"] == pytest.approx(
        np.mean(np.abs(error[1:]) / actual[1:]) * 100
    )
    assert metrics["wape_percent"] == pytest.approx(
        np.abs(error).sum() / np.abs(actual).sum() * 100
    )
    assert metrics["mean_error_raw_unit"] == pytest.approx(error.mean())
    assert metrics["r2"] == pytest.approx(r2_score(actual, predicted))
    assert metrics["r2"] < 0
    assert metrics["mape_rows_used"] == 3
    assert metrics["mape_zero_actual_rows_excluded"] == 1
    assert metrics["negative_prediction_rows"] == 1


def test_all_zero_actuals_return_missing_percentage_metrics_with_counts() -> None:
    metrics = trend.calculate_trend_boosting_metrics(
        [0.0, 0.0], [-1.0, 2.0]
    )

    assert np.isnan(metrics["mape_percent"])
    assert np.isnan(metrics["wape_percent"])
    assert metrics["mape_rows_used"] == 0
    assert metrics["mape_zero_actual_rows_excluded"] == 2
    assert metrics["negative_prediction_rows"] == 1
    assert metrics["mae_raw_unit"] == pytest.approx(1.5)

    one_row = trend.calculate_trend_boosting_metrics([2.0], [2.5])
    assert one_row["prediction_rows"] == 1
    assert np.isnan(one_row["r2"])

    positive_r2 = trend.calculate_trend_boosting_metrics(
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 3.5],
    )
    assert positive_r2["r2"] == pytest.approx(
        r2_score(
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, 3.5],
        )
    )
    assert positive_r2["r2"] > 0


def test_residual_diagnostics_and_trend_direction_are_exact() -> None:
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    linear_error = np.arange(-5, 5, dtype="float64")
    residual_error = np.array(
        [1, -1, 2, -2, 3, -3, 4, -4, 5, -5], dtype="float64"
    )
    predictions = pd.concat(
        [
            pd.DataFrame(
                {
                    "evaluation_scope": trend.DEVELOPMENT_SCOPE,
                    "model": model,
                    DATE_COLUMN: dates,
                    "error_raw_unit": error,
                }
            )
            for model, error in (
                (trend.LINEAR_REFERENCE_MODEL, linear_error),
                (trend.RESIDUAL_BOOSTING_MODEL, residual_error),
            )
        ],
        ignore_index=True,
    )

    diagnostics = trend.build_residual_diagnostics(predictions)

    assert diagnostics.columns.tolist() == list(
        trend.RESIDUAL_DIAGNOSTIC_COLUMNS
    )
    linear = diagnostics.set_index("model").loc[
        trend.LINEAR_REFERENCE_MODEL
    ]
    assert linear["prediction_rows"] == 10
    assert linear["residual_autocorrelation_lag_1"] == pytest.approx(
        pd.Series(linear_error).autocorr(lag=1)
    )
    assert linear["residual_autocorrelation_lag_7"] == pytest.approx(
        pd.Series(linear_error).autocorr(lag=7)
    )
    assert linear["overprediction_days"] == 4
    assert linear["underprediction_days"] == 5
    assert linear["mean_absolute_residual_raw_unit"] == pytest.approx(
        np.abs(linear_error).mean()
    )
    assert trend.classify_trend_direction(
        [0.0, 1.0, -2.0, 2.0],
        [1_000.0] * 4,
    ).tolist() == [
        "approximately_flat",
        "approximately_flat",
        "falling",
        "rising",
    ]
    assert trend.classify_trend_direction(
        [0.0, 0.0001, -0.0001, 0.00001, 0.000011],
        [0.0, 0.0, 0.0, 0.01, 0.01],
    ).tolist() == [
        "approximately_flat",
        "rising",
        "falling",
        "approximately_flat",
        "rising",
    ]


def test_context_metrics_compare_aligned_linear_and_residual_predictions() -> None:
    modeling = trend.build_trend_residual_modeling_table(
        _canonical_features(100)
    ).iloc[:20]
    actual = modeling[TARGET_COLUMN].to_numpy(dtype="float64")
    dates = modeling[DATE_COLUMN].to_numpy()
    predictions = pd.concat(
        [
            pd.DataFrame(
                {
                    "evaluation_scope": trend.DEVELOPMENT_SCOPE,
                    "model": model,
                    DATE_COLUMN: dates,
                    "actual_consumption_raw_unit": actual,
                    "predicted_consumption_raw_unit": actual + error,
                }
            )
            for model, error in (
                (trend.LINEAR_REFERENCE_MODEL, 10.0),
                (trend.RESIDUAL_BOOSTING_MODEL, 5.0),
            )
        ],
        ignore_index=True,
    )

    contexts = trend.build_residual_context_metrics(predictions, modeling)

    assert contexts.columns.tolist() == list(trend.CONTEXT_METRIC_COLUMNS)
    assert set(contexts["context_type"]) == {
        "calendar_month",
        "season",
        "actual_consumption_quartile",
        "seven_day_trend_direction",
    }
    assert contexts["prediction_rows"].sum() >= 20
    assert contexts["linear_mae_raw_unit"].eq(10.0).all()
    assert contexts["residual_mae_raw_unit"].eq(5.0).all()
    assert contexts["mae_improvement_raw_unit"].eq(5.0).all()
    assert contexts["mae_improvement_percent"].eq(50.0).all()


def test_acceptance_boundaries_are_inclusive_and_negatives_are_retained() -> None:
    predictions, folds, summary, contexts = _acceptance_inputs()
    config = replace(
        _compact_config(),
        seasonal_backtests=7,
        minimum_monthly_wins=7,
    )

    acceptance = trend.build_trend_boosting_acceptance(
        predictions=predictions,
        fold_metrics=folds,
        summary_metrics=summary,
        context_metrics=contexts,
        deterministic_predictions=True,
        config=config,
    )

    assert acceptance.columns.tolist() == list(trend.ACCEPTANCE_COLUMNS)
    assert len(acceptance) == 6
    assert acceptance["passed"].all()
    assert acceptance["development_accepted"].all()
    assert acceptance["audit_safety_passed"].all()
    assert acceptance["conclusion"].eq(
        "residual_challenger_supported"
    ).all()
    observed = acceptance.set_index("rule")["observed"]
    assert observed["pooled_development_mae_improvement"] == pytest.approx(
        2.0
    )
    assert observed["monthly_development_wins"] == 7
    assert observed["maximum_seasonal_mae_regression"] == pytest.approx(10.0)
    assert observed["absolute_bias_increase_raw_unit"] == pytest.approx(
        250_000.0
    )


@pytest.mark.parametrize(
    ("change", "failed_rule", "development_accepted", "audit_safe"),
    [
        (
            {"residual_development_mae": 98.0001},
            "pooled_development_mae_improvement",
            False,
            True,
        ),
        (
            {"losing_months": 1},
            "monthly_development_wins",
            False,
            True,
        ),
        (
            {"seasonal_residual_mae": 110.0001},
            "maximum_seasonal_mae_regression",
            False,
            True,
        ),
        (
            {"residual_bias": 250_000.1},
            "absolute_bias_increase_raw_unit",
            False,
            True,
        ),
        (
            {"residual_audit_mae": 110.0001},
            "reused_historical_audit_safety_veto",
            True,
            False,
        ),
    ],
)
def test_acceptance_fails_only_the_crossed_boundary(
    change: dict[str, object],
    failed_rule: str,
    development_accepted: bool,
    audit_safe: bool,
) -> None:
    predictions, folds, summary, contexts = _acceptance_inputs(**change)
    config = replace(
        _compact_config(),
        seasonal_backtests=7,
        minimum_monthly_wins=7,
    )

    acceptance = trend.build_trend_boosting_acceptance(
        predictions=predictions,
        fold_metrics=folds,
        summary_metrics=summary,
        context_metrics=contexts,
        deterministic_predictions=True,
        config=config,
    )

    failed = acceptance.loc[~acceptance["passed"], "rule"].tolist()
    assert failed_rule in failed
    assert acceptance["development_accepted"].eq(
        development_accepted
    ).all()
    assert acceptance["audit_safety_passed"].eq(audit_safe).all()


def test_determinism_is_a_required_development_rule() -> None:
    predictions, folds, summary, contexts = _acceptance_inputs()
    config = replace(
        _compact_config(),
        seasonal_backtests=7,
        minimum_monthly_wins=7,
    )

    acceptance = trend.build_trend_boosting_acceptance(
        predictions=predictions,
        fold_metrics=folds,
        summary_metrics=summary,
        context_metrics=contexts,
        deterministic_predictions=False,
        config=config,
    )

    row = acceptance.set_index("rule").loc[
        "deterministic_development_predictions"
    ]
    assert not row["passed"]
    assert not row["development_accepted"]
    assert row["audit_safety_passed"]


def test_reused_audit_target_mutation_cannot_change_development_tuning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _compact_config()

    class DummyEstimator:
        def predict(self, predictors: pd.DataFrame) -> np.ndarray:
            return np.zeros(len(predictors), dtype="float64")

    def fake_fit(
        *,
        architecture: str,
        config: GradientBoostingConfig,
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> trend.FittedBoostingCandidate:
        rank = next(
            index
            for index, candidate in enumerate(
                GRADIENT_BOOSTING_SEARCH_SPACE
            )
            if candidate.config_id == config.config_id
        )
        base = test["consumption_lag_1"].to_numpy(dtype="float64")
        predicted = base + rank * 100.0
        if architecture == trend.RESIDUAL_ARCHITECTURE:
            linear = base
            correction = np.full(len(test), rank * 100.0)
            residual_target = np.zeros(len(train), dtype="float64")
        else:
            linear = np.full(len(test), np.nan)
            correction = np.full(len(test), np.nan)
            residual_target = None
        return trend.FittedBoostingCandidate(
            estimator=DummyEstimator(),
            predicted=predicted,
            linear_component=linear,
            residual_correction=correction,
            training_residual_target=residual_target,
        )

    def fake_importance(*args: object, **kwargs: object) -> SimpleNamespace:
        values = np.zeros(
            len(trend.BOOSTING_PREDICTOR_COLUMNS),
            dtype="float64",
        )
        return SimpleNamespace(
            importances_mean=values,
            importances_std=values,
        )

    monkeypatch.setattr(trend, "fit_boosting_candidate", fake_fit)
    monkeypatch.setattr(trend, "permutation_importance", fake_importance)

    daily = _daily_source(800)
    original_features = build_forecasting_features(daily)
    modeling = trend.build_trend_residual_modeling_table(original_features)
    development_rows = int(
        np.floor(len(modeling) * (1 - config.reused_audit_fraction))
    )
    audit_start = modeling[DATE_COLUMN].iloc[development_rows]
    changed_daily = daily.copy()
    changed_daily.loc[
        changed_daily[DATE_COLUMN].ge(audit_start),
        TARGET_COLUMN,
    ] += 25_000_000
    changed_features = build_forecasting_features(changed_daily)

    original = trend.evaluate_trend_residual_boosting(
        original_features,
        config,
        input_provenance=_phase_b_provenance(
            len(original_features),
            input_sha256="c" * 64,
        ),
    )
    changed = trend.evaluate_trend_residual_boosting(
        changed_features,
        config,
        input_provenance=_phase_b_provenance(
            len(changed_features),
            input_sha256="d" * 64,
        ),
    )

    pd.testing.assert_frame_equal(
        original.inner_metrics,
        changed.inner_metrics,
    )
    pd.testing.assert_frame_equal(
        original.outer_choices,
        changed.outer_choices,
    )
    pd.testing.assert_frame_equal(
        original.predictions.loc[
            original.predictions["evaluation_scope"].eq(
                trend.DEVELOPMENT_SCOPE
            )
        ].reset_index(drop=True),
        changed.predictions.loc[
            changed.predictions["evaluation_scope"].eq(
                trend.DEVELOPMENT_SCOPE
            )
        ].reset_index(drop=True),
    )
    development_rules = original.acceptance["rule"].ne(
        "reused_historical_audit_safety_veto"
    )
    pd.testing.assert_frame_equal(
        original.acceptance.loc[
            development_rules,
            ["rule", "threshold", "observed", "passed", "development_accepted"],
        ].reset_index(drop=True),
        changed.acceptance.loc[
            development_rules,
            ["rule", "threshold", "observed", "passed", "development_accepted"],
        ].reset_index(drop=True),
    )
    assert (
        original.run_manifest.loc[0, "locked_direct_config"]
        == changed.run_manifest.loc[0, "locked_direct_config"]
    )
    assert (
        original.run_manifest.loc[0, "locked_residual_config"]
        == changed.run_manifest.loc[0, "locked_residual_config"]
    )


def test_full_fast_evaluation_schemas_importance_targets_and_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _compact_config()
    fit_calls: list[
        tuple[str, str, pd.Timestamp, pd.Timestamp, int, int]
    ] = []
    importance_calls: list[
        tuple[str, pd.DataFrame, np.ndarray, str, int, int]
    ] = []

    class DummyEstimator:
        def __init__(self, architecture: str) -> None:
            self.architecture = architecture

        def predict(self, predictors: pd.DataFrame) -> np.ndarray:
            return np.zeros(len(predictors), dtype="float64")

    def fake_fit(
        *,
        architecture: str,
        config: GradientBoostingConfig,
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> trend.FittedBoostingCandidate:
        fit_calls.append(
            (
                architecture,
                config.config_id,
                train[DATE_COLUMN].iloc[-1],
                test[DATE_COLUMN].iloc[0],
                len(train),
                len(test),
            )
        )
        rank = next(
            index
            for index, candidate in enumerate(
                GRADIENT_BOOSTING_SEARCH_SPACE
            )
            if candidate.config_id == config.config_id
        )
        actual = test[TARGET_COLUMN].to_numpy(dtype="float64")
        varying_error = np.linspace(
            -1.0,
            1.0,
            len(test),
            dtype="float64",
        )
        predicted = actual + rank * 100.0 + varying_error
        if architecture == trend.DIRECT_ARCHITECTURE:
            linear = np.full(len(test), np.nan)
            correction = np.full(len(test), np.nan)
            training_residual = None
        else:
            linear = actual - 5.0
            correction = 5.0 + rank * 100.0 + varying_error
            training_residual = np.zeros(len(train), dtype="float64")
        return trend.FittedBoostingCandidate(
            estimator=DummyEstimator(architecture),
            predicted=predicted,
            linear_component=linear,
            residual_correction=correction,
            training_residual_target=training_residual,
        )

    def fake_importance(
        estimator: DummyEstimator,
        predictors: pd.DataFrame,
        target: np.ndarray,
        *,
        scoring: str,
        n_repeats: int,
        random_state: int,
    ) -> SimpleNamespace:
        call_index = len(importance_calls)
        importance_calls.append(
            (
                estimator.architecture,
                predictors.copy(),
                np.asarray(target, dtype="float64").copy(),
                scoring,
                n_repeats,
                random_state,
            )
        )
        values = np.arange(
            1, len(trend.BOOSTING_PREDICTOR_COLUMNS) + 1, dtype="float64"
        ) + call_index
        return SimpleNamespace(
            importances_mean=values,
            importances_std=np.full(len(values), 0.25),
        )

    monkeypatch.setattr(trend, "fit_boosting_candidate", fake_fit)
    monkeypatch.setattr(trend, "permutation_importance", fake_importance)
    features = _canonical_features(800)
    artifacts = trend.evaluate_trend_residual_boosting(
        features,
        config,
        input_provenance=_phase_b_provenance(len(features)),
    )

    schemas = {
        "modeling_table": trend.MODELING_TABLE_COLUMNS,
        "search_space": trend.SEARCH_SPACE_COLUMNS,
        "evaluation_windows": trend.EVALUATION_WINDOW_COLUMNS,
        "inner_windows": trend.INNER_WINDOW_COLUMNS,
        "inner_metrics": trend.INNER_METRIC_COLUMNS,
        "outer_choices": trend.OUTER_CHOICE_COLUMNS,
        "predictions": trend.PREDICTION_COLUMNS,
        "fold_metrics": trend.FOLD_METRIC_COLUMNS,
        "summary_metrics": trend.SUMMARY_METRIC_COLUMNS,
        "acceptance": trend.ACCEPTANCE_COLUMNS,
        "residual_diagnostics": trend.RESIDUAL_DIAGNOSTIC_COLUMNS,
        "context_metrics": trend.CONTEXT_METRIC_COLUMNS,
        "permutation_importance": trend.PERMUTATION_IMPORTANCE_COLUMNS,
        "run_manifest": trend.RUN_MANIFEST_COLUMNS,
    }
    for attribute, columns in schemas.items():
        frame = getattr(artifacts, attribute)
        assert frame.columns.tolist() == list(columns), attribute
        assert not frame.empty, attribute
        assert not {
            "consumer_id",
            "account_id",
            "meter_id",
        }.intersection(frame.columns)

    expected_tuning_fits = (
        (config.seasonal_backtests + 1)
        * 2
        * len(GRADIENT_BOOSTING_SEARCH_SPACE)
        * config.inner_validation_months
    )
    expected_outer_and_audit_fits = (config.seasonal_backtests + 1) * 2
    expected_determinism_fits = (config.seasonal_backtests + 1) * 2
    assert len(fit_calls) == (
        expected_tuning_fits
        + expected_outer_and_audit_fits
        + expected_determinism_fits
    )
    assert all(train_end < test_start for _, _, train_end, test_start, _, _ in fit_calls)
    assert len(importance_calls) == config.seasonal_backtests * 2
    for architecture, predictors, target, scoring, repeats, seed in importance_calls:
        assert predictors.columns.tolist() == list(
            trend.BOOSTING_PREDICTOR_COLUMNS
        )
        assert scoring == "neg_mean_absolute_error"
        assert repeats == config.permutation_repeat_count
        assert seed == config.random_state
        if architecture == trend.RESIDUAL_ARCHITECTURE:
            np.testing.assert_allclose(target, 5.0)
        else:
            assert np.isfinite(target).all()
            assert (target > 0).all()
    assert set(artifacts.permutation_importance["architecture"]) == {
        trend.DIRECT_ARCHITECTURE,
        trend.RESIDUAL_ARCHITECTURE,
    }
    assert artifacts.permutation_importance.groupby("architecture").size().eq(
        len(trend.BOOSTING_PREDICTOR_COLUMNS)
    ).all()
    assert artifacts.permutation_importance["evaluated_folds"].eq(
        config.seasonal_backtests
    ).all()
    assert artifacts.permutation_importance["interpretation"].str.endswith(
        "_not_causal"
    ).all()
    importance = artifacts.permutation_importance.set_index(
        ["architecture", "feature"]
    )
    for architecture, expected_offset in (
        (trend.DIRECT_ARCHITECTURE, 1.0),
        (trend.RESIDUAL_ARCHITECTURE, 2.0),
    ):
        first = importance.loc[
            (architecture, trend.BOOSTING_PREDICTOR_COLUMNS[0])
        ]
        last = importance.loc[
            (architecture, trend.BOOSTING_PREDICTOR_COLUMNS[-1])
        ]
        assert first["importance_mean_raw_unit"] == pytest.approx(
            1.0 + expected_offset
        )
        # The published spread is the across-fold sample standard deviation of
        # the per-fold means. Each architecture sees per-fold means one and
        # three raw units apart, so ddof=1 gives sqrt(2). The fake within-fold
        # permutation-repeat spread is a constant 0.25 and must never surface.
        assert first["fold_std_raw_unit"] == pytest.approx(np.sqrt(2))
        assert first["fold_std_raw_unit"] != pytest.approx(0.25)
        assert (
            "importance_std_raw_unit"
            not in artifacts.permutation_importance.columns
        )
        assert (
            "within_fold_repeat_std_raw_unit"
            not in artifacts.permutation_importance.columns
        )
        assert int(first["importance_rank"]) == len(
            trend.BOOSTING_PREDICTOR_COLUMNS
        )
        assert int(last["importance_rank"]) == 1

    predictions = artifacts.predictions
    for (_, _), group in predictions.groupby(
        ["evaluation_scope", "window"], sort=False
    ):
        reference_dates = group.loc[
            group["model"].eq(trend.MODEL_ORDER[0]), DATE_COLUMN
        ].reset_index(drop=True)
        for model in trend.MODEL_ORDER[1:]:
            pd.testing.assert_series_equal(
                group.loc[group["model"].eq(model), DATE_COLUMN].reset_index(
                    drop=True
                ),
                reference_dates,
            )
    residual_rows = predictions.loc[
        predictions["model"].eq(trend.RESIDUAL_BOOSTING_MODEL)
    ]
    np.testing.assert_allclose(
        residual_rows["predicted_consumption_raw_unit"],
        residual_rows["linear_component_raw_unit"]
        + residual_rows["residual_correction_raw_unit"],
    )
    assert artifacts.outer_choices.groupby(
        ["outer_window", "architecture"]
    ).size().eq(1).all()
    assert not bool(
        artifacts.run_manifest.loc[0, "deployment_artifact_changed"]
    )
    assert artifacts.run_manifest.loc[
        0, "boosting_predictor_count"
    ] == len(trend.BOOSTING_PREDICTOR_COLUMNS)
    manifest = artifacts.run_manifest.iloc[0]
    assert manifest["input_filename"] == "daily_forecasting_features.csv"
    assert manifest["input_sha256"] == "a" * 64
    assert manifest["holiday_reference_filename"] == (
        "uzbekistan_public_holidays_2022_2025.csv"
    )
    assert manifest["holiday_reference_sha256"] == "b" * 64
    assert manifest["holiday_feature_rows_checked"] == len(features)
    assert manifest["holiday_feature_mismatch_count"] == 0
    assert "/" not in manifest["input_filename"]
    assert "/" not in manifest["holiday_reference_filename"]

    outputs = trend.write_trend_residual_boosting_outputs(
        artifacts, tmp_path
    )
    assert tuple(outputs) == trend.TREND_BOOSTING_OUTPUT_FILENAMES
    assert {path.name for path in tmp_path.iterdir()} == set(
        trend.TREND_BOOSTING_OUTPUT_FILENAMES
    )
    assert all(path.is_file() and path.stat().st_size > 0 for path in outputs.values())
    assert not list(tmp_path.rglob("*.joblib"))
    expected_csv_schemas = {
        trend.MODELING_TABLE_FILENAME: trend.MODELING_TABLE_COLUMNS,
        trend.SEARCH_SPACE_FILENAME: trend.SEARCH_SPACE_COLUMNS,
        trend.INNER_WINDOWS_FILENAME: trend.INNER_WINDOW_COLUMNS,
        trend.INNER_METRICS_FILENAME: trend.INNER_METRIC_COLUMNS,
        trend.OUTER_CHOICES_FILENAME: trend.OUTER_CHOICE_COLUMNS,
        trend.PREDICTIONS_FILENAME: trend.PREDICTION_COLUMNS,
        trend.FOLD_METRICS_FILENAME: trend.FOLD_METRIC_COLUMNS,
        trend.SUMMARY_METRICS_FILENAME: trend.SUMMARY_METRIC_COLUMNS,
        trend.ACCEPTANCE_FILENAME: trend.ACCEPTANCE_COLUMNS,
        trend.RESIDUAL_DIAGNOSTICS_FILENAME: (
            trend.RESIDUAL_DIAGNOSTIC_COLUMNS
        ),
        trend.CONTEXT_METRICS_FILENAME: trend.CONTEXT_METRIC_COLUMNS,
        trend.PERMUTATION_IMPORTANCE_FILENAME: (
            trend.PERMUTATION_IMPORTANCE_COLUMNS
        ),
        trend.RUN_MANIFEST_FILENAME: trend.RUN_MANIFEST_COLUMNS,
    }
    for filename, columns in expected_csv_schemas.items():
        output = pd.read_csv(tmp_path / filename)
        assert output.columns.tolist() == list(columns), filename
        assert not output.empty, filename


def _importance_rows(fold_means: dict[str, list[float]]) -> list[dict[str, object]]:
    """Build raw per-fold importance rows without calling production helpers."""

    rows: list[dict[str, object]] = []
    fold_count = len(next(iter(fold_means.values())))
    for fold in range(fold_count):
        for architecture, means in fold_means.items():
            for feature in trend.BOOSTING_PREDICTOR_COLUMNS:
                rows.append(
                    {
                        "architecture": architecture,
                        "feature": feature,
                        "importance_mean_raw_unit": means[fold],
                        # Deliberately large and constant so that publishing the
                        # within-fold repeat spread instead of the across-fold
                        # spread would be impossible to miss.
                        "within_fold_repeat_std_raw_unit": 99.0,
                    }
                )
    return rows


def test_permutation_importance_publishes_across_fold_spread_only() -> None:
    fold_means = {
        trend.DIRECT_ARCHITECTURE: [2.0, 4.0, 9.0],
        trend.RESIDUAL_ARCHITECTURE: [1.0, 1.0, 1.0],
    }
    config = _compact_config(seasonal_backtests=3, minimum_monthly_wins=3)

    aggregated = trend._aggregate_permutation_importance(
        _importance_rows(fold_means),
        config=config,
    )

    assert aggregated.columns.tolist() == list(
        trend.PERMUTATION_IMPORTANCE_COLUMNS
    )
    assert "importance_std_raw_unit" not in aggregated.columns
    assert "within_fold_repeat_std_raw_unit" not in aggregated.columns
    for architecture, means in fold_means.items():
        row = aggregated.loc[
            aggregated["architecture"].eq(architecture)
        ].iloc[0]
        # Independent expectations, not production-helper output.
        expected_mean = sum(means) / len(means)
        expected_variance = sum(
            (value - expected_mean) ** 2 for value in means
        ) / (len(means) - 1)
        assert row["evaluated_folds"] == len(means)
        assert row["importance_mean_raw_unit"] == pytest.approx(expected_mean)
        assert row["fold_std_raw_unit"] == pytest.approx(
            np.sqrt(expected_variance)
        )
        assert row["fold_std_raw_unit"] != pytest.approx(99.0)
        assert row["repeat_count"] == config.permutation_repeat_count


def test_single_fold_importance_spread_is_na_rather_than_zero() -> None:
    config = _compact_config(seasonal_backtests=1, minimum_monthly_wins=1)

    aggregated = trend._aggregate_permutation_importance(
        _importance_rows(
            {
                trend.DIRECT_ARCHITECTURE: [5.0],
                trend.RESIDUAL_ARCHITECTURE: [7.0],
            }
        ),
        config=config,
    )

    assert aggregated["evaluated_folds"].eq(1).all()
    assert aggregated["fold_std_raw_unit"].isna().all()
    assert not aggregated["fold_std_raw_unit"].eq(0.0).any()


def _bootstrap_predictions(
    *,
    dates: pd.DatetimeIndex,
    linear_absolute_errors: list[float],
    residual_absolute_errors: list[float],
    evaluation_scope: str = trend.DEVELOPMENT_SCOPE,
) -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "evaluation_scope": evaluation_scope,
                    "model": model,
                    DATE_COLUMN: dates,
                    "absolute_error_raw_unit": errors,
                }
            )
            for model, errors in (
                (trend.LINEAR_REFERENCE_MODEL, linear_absolute_errors),
                (trend.RESIDUAL_BOOSTING_MODEL, residual_absolute_errors),
            )
        ],
        ignore_index=True,
    )


def test_bootstrap_orientation_is_residual_minus_linear() -> None:
    dates = pd.date_range("2024-03-01", periods=28, freq="D")
    linear = [100.0] * 28
    better = [70.0] * 28
    worse = [130.0] * 28
    config = _compact_config(bootstrap_iterations=200)

    residual_better, lower_better, upper_better = trend._paired_block_bootstrap(
        _bootstrap_predictions(
            dates=dates,
            linear_absolute_errors=linear,
            residual_absolute_errors=better,
        ),
        config=config,
    )
    residual_worse, lower_worse, upper_worse = trend._paired_block_bootstrap(
        _bootstrap_predictions(
            dates=dates,
            linear_absolute_errors=linear,
            residual_absolute_errors=worse,
        ),
        config=config,
    )

    # Independent expectation: mean(residual) - mean(linear) = 70 - 100.
    assert residual_better == pytest.approx(-30.0)
    assert residual_better < 0
    assert lower_better == pytest.approx(-30.0)
    assert upper_better == pytest.approx(-30.0)
    assert residual_worse == pytest.approx(30.0)
    assert residual_worse > 0
    assert lower_worse == pytest.approx(30.0)
    assert upper_worse == pytest.approx(30.0)


def test_bootstrap_pairs_by_date_and_ignores_reused_audit_rows() -> None:
    dates = pd.date_range("2024-04-01", periods=21, freq="D")
    linear = list(np.linspace(10.0, 30.0, 21))
    residual = list(np.linspace(4.0, 24.0, 21))
    config = _compact_config(bootstrap_iterations=150)
    development = _bootstrap_predictions(
        dates=dates,
        linear_absolute_errors=linear,
        residual_absolute_errors=residual,
    )
    audit = _bootstrap_predictions(
        dates=pd.date_range("2024-09-01", periods=21, freq="D"),
        linear_absolute_errors=[0.0] * 21,
        residual_absolute_errors=[1_000_000.0] * 21,
        evaluation_scope=trend.REUSED_AUDIT_SCOPE,
    )
    shuffled = development.sample(frac=1.0, random_state=7).reset_index(
        drop=True
    )

    baseline = trend._paired_block_bootstrap(development, config=config)
    with_audit = trend._paired_block_bootstrap(
        pd.concat([development, audit], ignore_index=True),
        config=config,
    )
    from_shuffled = trend._paired_block_bootstrap(shuffled, config=config)

    # Independent expectation: every difference is exactly -6.0 raw units.
    assert baseline[0] == pytest.approx(-6.0)
    assert with_audit == pytest.approx(baseline)
    assert from_shuffled == pytest.approx(baseline)


def test_bootstrap_is_deterministic_and_uses_every_valid_block_start() -> None:
    dates = pd.date_range("2024-05-01", periods=30, freq="D")
    generator = np.random.default_rng(11)
    linear = list(generator.uniform(50.0, 150.0, 30))
    residual = list(generator.uniform(50.0, 150.0, 30))
    config = _compact_config(bootstrap_iterations=400)
    predictions = _bootstrap_predictions(
        dates=dates,
        linear_absolute_errors=linear,
        residual_absolute_errors=residual,
    )

    first = trend._paired_block_bootstrap(predictions, config=config)
    second = trend._paired_block_bootstrap(predictions, config=config)

    assert first == second
    assert first[1] <= first[0] <= first[2]

    # Independently reproduce the sampler to confirm that every start from 0
    # through n - block_days is eligible and that no block runs off the end.
    differences = np.asarray(residual, dtype="float64") - np.asarray(
        linear, dtype="float64"
    )
    block_days = config.bootstrap_block_days
    expected_starts = list(range(len(differences) - block_days + 1))
    rng = np.random.default_rng(config.random_state)
    blocks_needed = int(np.ceil(len(differences) / block_days))
    sampled = np.empty(config.bootstrap_iterations, dtype="float64")
    observed_starts: set[int] = set()
    for index in range(config.bootstrap_iterations):
        starts = rng.choice(
            np.arange(len(expected_starts), dtype="int64"),
            size=blocks_needed,
            replace=True,
        )
        observed_starts.update(int(start) for start in starts)
        sample = np.concatenate(
            [differences[start : start + block_days] for start in starts]
        )[: len(differences)]
        assert len(sample) == len(differences)
        sampled[index] = sample.mean()
    lower, upper = np.quantile(sampled, [0.025, 0.975])

    assert observed_starts == set(expected_starts)
    assert max(expected_starts) + block_days == len(differences)
    assert first[0] == pytest.approx(float(differences.mean()))
    assert first[1] == pytest.approx(float(lower))
    assert first[2] == pytest.approx(float(upper))


def test_bootstrap_handles_series_shorter_than_the_block() -> None:
    config = _compact_config(bootstrap_iterations=25)

    for periods in (1, 3, 7):
        observed, lower, upper = trend._paired_block_bootstrap(
            _bootstrap_predictions(
                dates=pd.date_range("2024-06-01", periods=periods, freq="D"),
                linear_absolute_errors=[20.0] * periods,
                residual_absolute_errors=[8.0] * periods,
            ),
            config=config,
        )

        assert observed == pytest.approx(-12.0)
        assert np.isfinite([observed, lower, upper]).all()
        assert lower <= observed <= upper


def test_bootstrap_result_cannot_change_acceptance_or_selection() -> None:
    predictions, folds, summary, contexts = _acceptance_inputs()
    config = replace(
        _compact_config(),
        seasonal_backtests=7,
        minimum_monthly_wins=7,
    )
    keywords = {
        "predictions": predictions,
        "fold_metrics": folds,
        "summary_metrics": summary,
        "context_metrics": contexts,
        "deterministic_predictions": True,
        "config": config,
    }

    acceptance = trend.build_trend_boosting_acceptance(**keywords)

    # Acceptance exposes no bootstrap input at all, and no rule mentions it.
    assert set(
        inspect.signature(trend.build_trend_boosting_acceptance).parameters
    ) == set(keywords)
    assert not acceptance["rule"].str.contains("bootstrap").any()
    assert not acceptance["threshold"].astype(str).str.contains(
        "bootstrap"
    ).any()
    # Configuration selection and tuning likewise never receive bootstrap input.
    for function in (
        trend.select_gradient_boosting_config,
        trend.tune_boosting_architecture,
    ):
        assert not any(
            "bootstrap" in name
            for name in inspect.signature(function).parameters
        )


def test_determinism_check_detects_repeated_and_differing_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modeling = trend.build_trend_residual_modeling_table(
        _canonical_features(400)
    )
    window = trend.TrendEvaluationWindow(
        name="monthly_backtest_probe",
        evaluation_scope=trend.DEVELOPMENT_SCOPE,
        train_start=0,
        train_stop=300,
        test_start=300,
        test_stop=330,
    )
    selected = GRADIENT_BOOSTING_SEARCH_SPACE[0]

    assert trend._determinism_check(
        modeling_table=modeling,
        window=window,
        selected_config=selected,
    )

    calls = {"count": 0}
    real_fit = trend.fit_boosting_candidate

    def drifting_fit(**keywords: object) -> trend.FittedBoostingCandidate:
        calls["count"] += 1
        fitted = real_fit(**keywords)
        if calls["count"] == 1:
            return fitted
        # Second repeat drifts by one raw unit on a single date.
        drifted = fitted.predicted.copy()
        drifted[0] += 1.0
        return trend.FittedBoostingCandidate(
            estimator=fitted.estimator,
            predicted=drifted,
            linear_component=fitted.linear_component,
            residual_correction=fitted.residual_correction,
            training_residual_target=fitted.training_residual_target,
        )

    monkeypatch.setattr(trend, "fit_boosting_candidate", drifting_fit)

    assert not trend._determinism_check(
        modeling_table=modeling,
        window=window,
        selected_config=selected,
    )
    assert calls["count"] == 2


def test_determinism_check_refuses_reused_audit_scope() -> None:
    modeling = trend.build_trend_residual_modeling_table(
        _canonical_features(400)
    )
    audit_window = trend.TrendEvaluationWindow(
        name=trend.REUSED_AUDIT_SCOPE,
        evaluation_scope=trend.REUSED_AUDIT_SCOPE,
        train_start=0,
        train_stop=300,
        test_start=300,
        test_stop=330,
    )

    with pytest.raises(ValueError, match="development only"):
        trend._determinism_check(
            modeling_table=modeling,
            window=audit_window,
            selected_config=GRADIENT_BOOSTING_SEARCH_SPACE[0],
        )


def test_residual_linear_component_matches_the_linear_reference_series() -> None:
    modeling = trend.build_trend_residual_modeling_table(
        _canonical_features(220)
    )
    window = trend.TrendEvaluationWindow(
        name="monthly_backtest_probe",
        evaluation_scope=trend.DEVELOPMENT_SCOPE,
        train_start=0,
        train_stop=150,
        test_start=150,
        test_stop=180,
    )
    config = GRADIENT_BOOSTING_SEARCH_SPACE[0]

    predictions, _, _, _ = trend._evaluate_one_window(
        modeling_table=modeling,
        window=window,
        direct_config=config,
        residual_config=config,
    )

    linear_rows = predictions.loc[
        predictions["model"].eq(trend.LINEAR_REFERENCE_MODEL)
    ].sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True)
    residual_rows = predictions.loc[
        predictions["model"].eq(trend.RESIDUAL_BOOSTING_MODEL)
    ].sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True)

    pd.testing.assert_series_equal(
        linear_rows[DATE_COLUMN],
        residual_rows[DATE_COLUMN],
    )
    # The residual challenger's Linear stage is fitted separately from the
    # standalone linear_reference series, so agreement is a real invariant.
    # The tolerance allows only floating-point noise, not a modelling change.
    np.testing.assert_allclose(
        residual_rows["linear_component_raw_unit"].to_numpy(dtype="float64"),
        linear_rows["predicted_consumption_raw_unit"].to_numpy(
            dtype="float64"
        ),
        rtol=1e-9,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        residual_rows["predicted_consumption_raw_unit"].to_numpy(
            dtype="float64"
        ),
        residual_rows["linear_component_raw_unit"].to_numpy(dtype="float64")
        + residual_rows["residual_correction_raw_unit"].to_numpy(
            dtype="float64"
        ),
        rtol=0.0,
        atol=1e-6,
    )
    assert (
        residual_rows["residual_correction_raw_unit"].abs().to_numpy() > 0
    ).any()
