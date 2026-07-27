from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

import energy_analysis.classical_forecasting as classical
from energy_analysis.classical_forecasting import (
    FIT_DIAGNOSTIC_COLUMNS,
    HORIZON_METRIC_COLUMNS,
    HORIZONS,
    MANIFEST_COLUMNS,
    MODEL_NAMES,
    ORIGIN_COLUMNS,
    ORIGIN_METRIC_COLUMNS,
    PREDICTION_COLUMNS,
    REPRESENTATIVE_PATH_COLUMNS,
    ClassicalForecastingConfig,
    ForecastPathResult,
    build_classical_evaluation_origins,
    calculate_classical_metrics,
    evaluate_classical_forecasts,
    forecast_model_path,
    validate_daily_system_series,
    write_classical_forecasting_outputs,
)


def synthetic_daily_series(rows: int = 1_100) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=rows, freq="D")
    index = np.arange(rows, dtype=float)
    target = (
        80_000_000
        + 9_000_000 * np.sin(2 * np.pi * index / 7)
        + 4_000_000 * np.sin(2 * np.pi * index / 365.25)
        + 10_000 * index
    )
    return pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": target,
            "ignored_extra_column": index,
        }
    )


def compact_config() -> ClassicalForecastingConfig:
    return ClassicalForecastingConfig(
        reused_audit_fraction=0.20,
        development_origin_count=12,
        minimum_training_days=120,
    )


def independently_expected_origin_positions(
    data: pd.DataFrame,
    config: ClassicalForecastingConfig,
) -> tuple[int, np.ndarray, np.ndarray]:
    dates = pd.to_datetime(data["date"], errors="raise")
    row_count = len(dates)
    development_rows = int(
        np.floor(row_count * (1 - config.reused_audit_fraction))
    )
    positions = np.arange(row_count, dtype=int)
    month_end = dates.dt.is_month_end.to_numpy(dtype=bool)
    development_positions = positions[
        month_end
        & (positions < development_rows)
        & (positions + 1 >= config.minimum_training_days)
        & (positions + 60 < development_rows)
    ][-config.development_origin_count :]
    reused_positions = positions[
        month_end
        & (positions >= development_rows)
        & (positions + 60 < row_count)
    ]
    return development_rows, development_positions, reused_positions


def deterministic_path(
    model_name: str,
    training_values,
    *,
    steps: int = 60,
) -> ForecastPathResult:
    training = np.asarray(list(training_values), dtype=float)
    if model_name == "previous_day_persistence":
        values = np.repeat(training[-1], steps)
    elif model_name == "weekly_seasonal_persistence":
        values = np.resize(training[-7:], steps)
    elif model_name == "arima":
        values = np.repeat(training[-1] + 1_000_000, steps)
    else:
        values = np.repeat(training[-1] - 1_000_000, steps)
    return ForecastPathResult(values=values, converged=True)


@pytest.fixture
def deterministic_artifacts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(classical, "forecast_model_path", deterministic_path)
    return evaluate_classical_forecasts(
        synthetic_daily_series(),
        compact_config(),
    )


def test_supported_horizons_and_model_order_are_exact() -> None:
    assert HORIZONS == (1, 3, 6, 7, 14, 30, 60)
    assert MODEL_NAMES == (
        "previous_day_persistence",
        "weekly_seasonal_persistence",
        "arima",
        "sarima_weekly",
    )


def test_valid_dense_input_returns_only_explicit_columns_without_mutation() -> None:
    source = synthetic_daily_series(400)
    original = source.copy(deep=True)

    validated = validate_daily_system_series(source)

    assert validated.columns.tolist() == [
        "date",
        "total_consumption_raw_unit",
    ]
    assert validated["date"].tolist() == original["date"].tolist()
    pd.testing.assert_frame_equal(source, original)


@pytest.mark.parametrize(
    "frame, message",
    [
        (
            pd.DataFrame({"date": ["2024-01-01"]}),
            "missing required columns",
        ),
        (
            pd.DataFrame(
                columns=["date", "total_consumption_raw_unit"]
            ),
            "must not be empty",
        ),
    ],
)
def test_missing_columns_and_empty_input_are_rejected(
    frame: pd.DataFrame, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_daily_system_series(frame)


@pytest.mark.parametrize(
    "mutator, message",
    [
        (
            lambda frame: frame.assign(
                date=frame["date"].astype(object).where(
                    frame.index != 2, "not-a-date"
                )
            ),
            "valid calendar dates",
        ),
        (
            lambda frame: frame.assign(
                date=frame["date"].astype(object).where(
                    frame.index != 2, None
                )
            ),
            "must not be missing",
        ),
        (
            lambda frame: frame.assign(
                date=frame["date"].where(
                    frame.index != 2, frame["date"].iloc[1]
                )
            ),
            "duplicates",
        ),
        (
            lambda frame: frame.iloc[[0, 2, 1, 3, 4]].reset_index(
                drop=True
            ),
            "strictly ascending",
        ),
        (
            lambda frame: frame.drop(index=2).reset_index(drop=True),
            "complete consecutive",
        ),
        (
            lambda frame: frame.assign(
                date=frame["date"].where(
                    frame.index != 2,
                    frame["date"].iloc[2] + pd.Timedelta(hours=1),
                )
            ),
            "time-of-day",
        ),
        (
            lambda frame: frame.assign(
                date=frame["date"].dt.tz_localize("UTC")
            ),
            "timezone-naive",
        ),
    ],
)
def test_invalid_date_contracts_are_rejected(mutator, message: str) -> None:
    frame = synthetic_daily_series(5).loc[
        :, ["date", "total_consumption_raw_unit"]
    ]
    with pytest.raises(ValueError, match=message):
        validate_daily_system_series(mutator(frame))


@pytest.mark.parametrize(
    "bad_value, message",
    [
        (True, "not booleans"),
        (None, "complete finite"),
        (np.inf, "complete finite"),
        (-1.0, "nonnegative"),
        ("not-numeric", "numeric values"),
        (2 + 1j, "real numeric values"),
    ],
)
def test_invalid_targets_are_rejected(bad_value: object, message: str) -> None:
    frame = synthetic_daily_series(5).loc[
        :, ["date", "total_consumption_raw_unit"]
    ]
    frame["total_consumption_raw_unit"] = frame[
        "total_consumption_raw_unit"
    ].astype(object)
    frame.loc[2, "total_consumption_raw_unit"] = bad_value
    with pytest.raises(ValueError, match=message):
        validate_daily_system_series(frame)


def test_zero_target_values_are_valid() -> None:
    frame = synthetic_daily_series(5)
    frame.loc[2, "total_consumption_raw_unit"] = 0
    validated = validate_daily_system_series(frame)
    assert validated.loc[2, "total_consumption_raw_unit"] == 0


def test_origin_split_uses_floor_boundary_and_exact_month_end_contract() -> None:
    data = synthetic_daily_series(1_100)
    origins = build_classical_evaluation_origins(data, compact_config())
    expected_development_rows = int(np.floor(len(data) * 0.80))
    boundary = pd.Timestamp(data["date"].iloc[expected_development_rows])
    development_end = pd.Timestamp(
        data["date"].iloc[expected_development_rows - 1]
    )

    assert origins.columns.tolist() == list(ORIGIN_COLUMNS)
    assert origins["reused_audit_start_date"].nunique() == 1
    assert origins["reused_audit_start_date"].iloc[0] == boundary
    development = origins.loc[
        origins["evaluation_scope"].eq("development")
    ]
    reused = origins.loc[
        origins["evaluation_scope"].eq("reused_historical_audit")
    ]
    assert len(development) == 12
    assert all(date.is_month_end for date in development["forecast_origin_date"])
    assert all(date.is_month_end for date in reused["forecast_origin_date"])
    assert development["maximum_target_date"].le(development_end).all()
    assert reused["forecast_origin_date"].ge(boundary).all()
    assert origins["maximum_target_date"].le(data["date"].iloc[-1]).all()
    assert development["training_rows"].ge(120).all()


def test_origin_lists_match_an_independent_calendar_derivation() -> None:
    dates = pd.date_range("2018-04-17", periods=1_400, freq="D")
    data = pd.DataFrame(
        {
            "date": dates,
            "total_consumption_raw_unit": np.arange(
                1, len(dates) + 1, dtype=float
            ),
        }
    )
    config = ClassicalForecastingConfig(
        reused_audit_fraction=0.20,
        development_origin_count=12,
        minimum_training_days=365,
    )
    development_rows, development_positions, reused_positions = (
        independently_expected_origin_positions(data, config)
    )
    reused_audit_start = pd.Timestamp(dates[development_rows])

    origins = build_classical_evaluation_origins(data, config)
    development = origins.loc[
        origins["evaluation_scope"].eq("development")
    ].reset_index(drop=True)
    reused = origins.loc[
        origins["evaluation_scope"].eq("reused_historical_audit")
    ].reset_index(drop=True)

    assert development["forecast_origin_date"].tolist() == [
        pd.Timestamp(dates[position]) for position in development_positions
    ]
    assert reused["forecast_origin_date"].tolist() == [
        pd.Timestamp(dates[position]) for position in reused_positions
    ]
    for scoped, positions in (
        (development, development_positions),
        (reused, reused_positions),
    ):
        assert scoped["origin_number"].tolist() == list(
            range(1, len(positions) + 1)
        )
        assert scoped["forecast_origin_date"].is_unique
        assert scoped["forecast_origin_date"].is_monotonic_increasing
        assert scoped["training_start_date"].eq(dates[0]).all()
        assert scoped["training_end_date"].tolist() == [
            pd.Timestamp(dates[position]) for position in positions
        ]
        assert scoped["maximum_target_date"].tolist() == [
            pd.Timestamp(dates[position + 60]) for position in positions
        ]
        assert scoped["reused_audit_start_date"].eq(
            reused_audit_start
        ).all()


def test_insufficient_origin_history_and_missing_audit_origins_fail() -> None:
    with pytest.raises(ValueError, match="Fewer than"):
        build_classical_evaluation_origins(
            synthetic_daily_series(500),
            ClassicalForecastingConfig(
                development_origin_count=12,
                minimum_training_days=365,
            ),
        )

    with pytest.raises(ValueError, match="No reused historical audit"):
        build_classical_evaluation_origins(
            synthetic_daily_series(800),
            ClassicalForecastingConfig(
                reused_audit_fraction=0.02,
                development_origin_count=1,
                minimum_training_days=60,
            ),
        )


@pytest.mark.parametrize(
    "config, message",
    [
        (
            ClassicalForecastingConfig(reused_audit_fraction=True),
            "finite number",
        ),
        (
            ClassicalForecastingConfig(reused_audit_fraction=1.0),
            "between 0 and 1",
        ),
        (
            ClassicalForecastingConfig(development_origin_count=0),
            "positive integer",
        ),
        (
            ClassicalForecastingConfig(minimum_training_days=6),
            "at least 7",
        ),
        (
            ClassicalForecastingConfig(horizons=(1, 7, 60)),
            "exactly 1, 3, 6",
        ),
        (
            ClassicalForecastingConfig(horizons=None),  # type: ignore[arg-type]
            "exactly 1, 3, 6",
        ),
    ],
)
def test_invalid_config_is_rejected(
    config: ClassicalForecastingConfig, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_classical_evaluation_origins(
            synthetic_daily_series(), config
        )


def test_previous_day_persistence_is_constant_at_every_horizon() -> None:
    history = np.arange(1, 101, dtype=float)
    result = forecast_model_path(
        "previous_day_persistence", history, steps=60
    )
    assert np.array_equal(result.values, np.repeat(history[-1], 60))


def test_weekly_seasonal_persistence_repeats_last_completed_week() -> None:
    history = np.arange(1, 101, dtype=float)
    result = forecast_model_path(
        "weekly_seasonal_persistence", history, steps=60
    )
    last_week = history[-7:]
    for horizon in (1, 7, 8, 14, 30, 60):
        expected = last_week[(horizon - 1) % 7]
        assert result.values[horizon - 1] == expected


def test_classical_constructor_settings_and_single_fit_are_locked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor_calls: list[tuple[np.ndarray, dict[str, object]]] = []
    fitted_models: list[object] = []

    class FakeFittedModel:
        def __init__(self) -> None:
            self.fit_calls = 0
            self.forecast_calls: list[int] = []
            self.mle_retvals = {"converged": True}

        def fit(self):
            self.fit_calls += 1
            return self

        def forecast(self, *, steps: int) -> np.ndarray:
            self.forecast_calls.append(steps)
            return np.arange(1, steps + 1, dtype=float)

    def fake_arima(endog, **kwargs):
        constructor_calls.append(
            (np.asarray(endog, dtype=float).copy(), dict(kwargs))
        )
        fitted = FakeFittedModel()
        fitted_models.append(fitted)
        return fitted

    monkeypatch.setattr(classical, "ARIMA", fake_arima)
    complete_series = np.arange(1, 501, dtype=float)
    origin_position = 399
    training_through_origin = complete_series[: origin_position + 1]

    for model_name in ("arima", "sarima_weekly"):
        result = forecast_model_path(
            model_name, training_through_origin, steps=60
        )
        assert result.values.shape == (60,)

    expected_settings = [
        {
            "order": (2, 1, 2),
            "seasonal_order": (0, 0, 0, 0),
            "trend": None,
            "enforce_stationarity": False,
            "enforce_invertibility": False,
        },
        {
            "order": (1, 1, 1),
            "seasonal_order": (1, 0, 1, 7),
            "trend": None,
            "enforce_stationarity": False,
            "enforce_invertibility": False,
        },
    ]
    assert len(constructor_calls) == 2
    for (endog, settings), expected in zip(
        constructor_calls, expected_settings, strict=True
    ):
        np.testing.assert_array_equal(endog, training_through_origin)
        assert endog[-1] == complete_series[origin_position]
        assert complete_series[origin_position + 1] not in endog
        assert settings == expected
    assert all(model.fit_calls == 1 for model in fitted_models)
    assert all(model.forecast_calls == [60] for model in fitted_models)


def test_all_models_share_identical_origins_horizons_and_target_dates(
    deterministic_artifacts,
) -> None:
    predictions = deterministic_artifacts.predictions
    expected_pairs = predictions.loc[
        predictions["model"].eq(MODEL_NAMES[0]),
        ["evaluation_scope", "forecast_origin_date", "horizon_days"],
    ].reset_index(drop=True)
    for model in MODEL_NAMES[1:]:
        actual_pairs = predictions.loc[
            predictions["model"].eq(model),
            ["evaluation_scope", "forecast_origin_date", "horizon_days"],
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual_pairs, expected_pairs)
    assert (
        predictions["target_date"]
        == predictions["forecast_origin_date"]
        + pd.to_timedelta(predictions["horizon_days"], unit="D")
    ).all()


def test_model_path_is_generated_once_per_model_and_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int]] = []

    def counting_path(model_name, training_values, *, steps=60):
        calls.append((model_name, len(training_values)))
        return deterministic_path(
            model_name, training_values, steps=steps
        )

    monkeypatch.setattr(classical, "forecast_model_path", counting_path)
    artifacts = evaluate_classical_forecasts(
        synthetic_daily_series(),
        compact_config(),
    )
    assert len(calls) == len(artifacts.origins) * len(MODEL_NAMES)
    assert all(steps == 60 for steps in artifacts.fit_diagnostics["forecast_steps"])


def test_future_values_are_not_passed_to_forecasting_and_do_not_change_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[tuple[str, float], np.ndarray] = {}

    def capturing_path(model_name, training_values, *, steps=60):
        training = np.asarray(list(training_values), dtype=float)
        captured[(model_name, training[-1])] = training.copy()
        return deterministic_path(model_name, training, steps=steps)

    data = synthetic_daily_series()
    config = compact_config()
    origins = build_classical_evaluation_origins(data, config)
    chosen_origin = pd.Timestamp(
        origins.loc[
            origins["evaluation_scope"].eq("development"),
            "forecast_origin_date",
        ].iloc[0]
    )
    origin_position = int(data["date"].eq(chosen_origin).idxmax())
    original_prefix = data["total_consumption_raw_unit"].iloc[
        : origin_position + 1
    ].to_numpy()
    changed = data.copy()
    changed.loc[
        origin_position + 1 :, "total_consumption_raw_unit"
    ] += 50_000_000

    monkeypatch.setattr(classical, "forecast_model_path", capturing_path)
    first = evaluate_classical_forecasts(data, config)
    first_predictions = first.predictions.loc[
        first.predictions["forecast_origin_date"].eq(chosen_origin),
        ["model", "horizon_days", "predicted_consumption_raw_unit"],
    ].reset_index(drop=True)
    captured.clear()
    second = evaluate_classical_forecasts(changed, config)
    second_predictions = second.predictions.loc[
        second.predictions["forecast_origin_date"].eq(chosen_origin),
        ["model", "horizon_days", "predicted_consumption_raw_unit"],
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(first_predictions, second_predictions)
    assert all(
        np.array_equal(values, original_prefix)
        for values in captured.values()
        if len(values) == len(original_prefix)
    )


def test_wrong_length_and_nonfinite_forecasts_fail_with_model_and_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def wrong_length(model_name, training_values, *, steps=60):
        result = deterministic_path(
            model_name, training_values, steps=steps
        )
        if model_name == "arima":
            return ForecastPathResult(result.values[:-1])
        return result

    monkeypatch.setattr(classical, "forecast_model_path", wrong_length)
    with pytest.raises(ValueError, match=r"arima.*origin.*expected 60"):
        evaluate_classical_forecasts(
            synthetic_daily_series(), compact_config()
        )

    def nonfinite(model_name, training_values, *, steps=60):
        result = deterministic_path(
            model_name, training_values, steps=steps
        )
        if model_name == "sarima_weekly":
            result.values[0] = np.nan
        return result

    monkeypatch.setattr(classical, "forecast_model_path", nonfinite)
    with pytest.raises(ValueError, match=r"sarima_weekly.*nonfinite"):
        evaluate_classical_forecasts(
            synthetic_daily_series(), compact_config()
        )


@pytest.mark.parametrize(
    "bad_values, message",
    [
        (1.0, r"arima.*origin.*forecast shape"),
        (["not-numeric"] * 60, r"arima.*origin.*nonnumeric"),
    ],
)
def test_malformed_forecast_shapes_keep_model_and_origin_context(
    monkeypatch: pytest.MonkeyPatch,
    bad_values: object,
    message: str,
) -> None:
    def malformed(model_name, training_values, *, steps=60):
        if model_name == "arima":
            return ForecastPathResult(bad_values)  # type: ignore[arg-type]
        return deterministic_path(
            model_name, training_values, steps=steps
        )

    monkeypatch.setattr(classical, "forecast_model_path", malformed)
    with pytest.raises(ValueError, match=message):
        evaluate_classical_forecasts(
            synthetic_daily_series(), compact_config()
        )


def test_fit_error_identifies_model_and_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(model_name, training_values, *, steps=60):
        if model_name == "arima":
            raise ArithmeticError("synthetic failure")
        return deterministic_path(
            model_name, training_values, steps=steps
        )

    monkeypatch.setattr(classical, "forecast_model_path", failing)
    with pytest.raises(RuntimeError, match=r"arima.*origin \d{4}-\d{2}-\d{2}"):
        evaluate_classical_forecasts(
            synthetic_daily_series(), compact_config()
        )


def test_warnings_convergence_and_negative_predictions_are_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def diagnostic_path(model_name, training_values, *, steps=60):
        result = deterministic_path(
            model_name, training_values, steps=steps
        )
        if model_name == "arima":
            values = result.values.copy()
            values[:2] = -1
            return ForecastPathResult(
                values=values,
                warning_categories=("ConvergenceWarning",),
                warning_messages=("synthetic warning",),
                converged=False,
            )
        return result

    monkeypatch.setattr(classical, "forecast_model_path", diagnostic_path)
    artifacts = evaluate_classical_forecasts(
        synthetic_daily_series(), compact_config()
    )
    arima_diagnostics = artifacts.fit_diagnostics.loc[
        artifacts.fit_diagnostics["model"].eq("arima")
    ]
    assert arima_diagnostics["warning_count"].eq(1).all()
    assert arima_diagnostics["converged"].eq(False).all()
    assert arima_diagnostics["negative_forecast_steps"].eq(2).all()
    arima_summary = artifacts.horizon_metrics.loc[
        artifacts.horizon_metrics["model"].eq("arima")
    ]
    assert arima_summary["fit_warning_count"].gt(0).all()
    assert arima_summary["nonconverged_fit_count"].gt(0).all()
    assert arima_summary["negative_prediction_rows"].gt(0).any()


def test_metrics_match_independent_calculations_and_preserve_negative_r2() -> None:
    actual = np.array([0.0, 2.0, 4.0, 8.0])
    predicted = np.array([1.0, 1.0, 3.0, 0.0])
    error = predicted - actual
    metrics = calculate_classical_metrics(actual, predicted)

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


def test_horizon_summary_matches_independent_grouped_calculations() -> None:
    rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    scope_origins = {
        "development": [
            pd.Timestamp("2022-01-31"),
            pd.Timestamp("2022-02-28"),
            pd.Timestamp("2022-03-31"),
        ],
        "reused_historical_audit": [
            pd.Timestamp("2023-01-31"),
            pd.Timestamp("2023-02-28"),
            pd.Timestamp("2023-03-31"),
        ],
    }
    for scope, origins in scope_origins.items():
        for model_name in MODEL_NAMES:
            for origin in origins:
                diagnostic_rows.append(
                    {
                        "evaluation_scope": scope,
                        "forecast_origin_date": origin,
                        "model": model_name,
                        "warning_count": 0,
                        "converged": True,
                    }
                )
            for horizon in HORIZONS:
                actual = np.array([10.0, 20.0, 30.0])
                predicted = np.array([11.0, 19.0, 31.0])
                if (
                    scope == "development"
                    and model_name == "arima"
                    and horizon == 3
                ):
                    predicted = np.array([30.0, 0.0, 50.0])
                if (
                    scope == "reused_historical_audit"
                    and model_name == "weekly_seasonal_persistence"
                    and horizon == 7
                ):
                    actual = np.array([0.0, 20.0, 30.0])
                    predicted = np.array([-5.0, 18.0, 31.0])
                for origin, actual_value, predicted_value in zip(
                    origins, actual, predicted, strict=True
                ):
                    rows.append(
                        {
                            "evaluation_scope": scope,
                            "forecast_origin_date": origin,
                            "model": model_name,
                            "horizon_days": horizon,
                            "actual_consumption_raw_unit": actual_value,
                            "predicted_consumption_raw_unit": predicted_value,
                        }
                    )

    predictions = pd.DataFrame(rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    summary = classical._build_horizon_metrics(predictions, diagnostics)

    group_columns = ["evaluation_scope", "model", "horizon_days"]
    for key, group in predictions.groupby(group_columns, sort=False):
        actual = group["actual_consumption_raw_unit"].to_numpy(dtype=float)
        predicted = group[
            "predicted_consumption_raw_unit"
        ].to_numpy(dtype=float)
        error = predicted - actual
        absolute_error = np.abs(error)
        mape_eligible = actual != 0
        expected = {
            "origins_evaluated": group[
                "forecast_origin_date"
            ].nunique(),
            "prediction_rows": len(group),
            "mae_raw_unit": absolute_error.mean(),
            "rmse_raw_unit": np.sqrt(np.square(error).mean()),
            "mape_percent": (
                np.mean(
                    absolute_error[mape_eligible]
                    / np.abs(actual[mape_eligible])
                )
                * 100
            ),
            "wape_percent": (
                absolute_error.sum() / np.abs(actual).sum() * 100
            ),
            "mean_error_raw_unit": error.mean(),
            "r2": r2_score(actual, predicted),
            "mape_rows_used": int(mape_eligible.sum()),
            "mape_zero_actual_rows_excluded": int(
                (~mape_eligible).sum()
            ),
            "negative_prediction_rows": int((predicted < 0).sum()),
        }
        actual_summary = summary.loc[
            summary["evaluation_scope"].eq(key[0])
            & summary["model"].eq(key[1])
            & summary["horizon_days"].eq(key[2])
        ].iloc[0]
        assert actual_summary["evaluation_start_origin"] == group[
            "forecast_origin_date"
        ].iloc[0]
        assert actual_summary["evaluation_end_origin"] == group[
            "forecast_origin_date"
        ].iloc[-1]
        for field in (
            "origins_evaluated",
            "prediction_rows",
            "mape_rows_used",
            "mape_zero_actual_rows_excluded",
            "negative_prediction_rows",
        ):
            assert actual_summary[field] == expected[field]
        for field in (
            "mae_raw_unit",
            "rmse_raw_unit",
            "mape_percent",
            "wape_percent",
            "mean_error_raw_unit",
            "r2",
        ):
            assert actual_summary[field] == pytest.approx(expected[field])

    positive_r2 = summary.loc[
        summary["evaluation_scope"].eq("development")
        & summary["model"].eq("previous_day_persistence")
        & summary["horizon_days"].eq(1),
        "r2",
    ].iloc[0]
    negative_r2 = summary.loc[
        summary["evaluation_scope"].eq("development")
        & summary["model"].eq("arima")
        & summary["horizon_days"].eq(3),
        "r2",
    ].iloc[0]
    zero_and_negative = summary.loc[
        summary["evaluation_scope"].eq("reused_historical_audit")
        & summary["model"].eq("weekly_seasonal_persistence")
        & summary["horizon_days"].eq(7)
    ].iloc[0]
    assert positive_r2 > 0
    assert negative_r2 < 0
    assert zero_and_negative["mape_rows_used"] == 2
    assert zero_and_negative["mape_zero_actual_rows_excluded"] == 1
    assert zero_and_negative["negative_prediction_rows"] == 1


def test_one_row_horizon_summary_records_nan_r2_and_sample_count() -> None:
    predictions = pd.DataFrame(
        [
            {
                "evaluation_scope": scope,
                "forecast_origin_date": pd.Timestamp("2024-01-31"),
                "model": model_name,
                "horizon_days": horizon,
                "actual_consumption_raw_unit": 10.0,
                "predicted_consumption_raw_unit": 9.0,
            }
            for scope in ("development", "reused_historical_audit")
            for model_name in MODEL_NAMES
            for horizon in HORIZONS
        ]
    )
    diagnostics = pd.DataFrame(
        [
            {
                "evaluation_scope": scope,
                "forecast_origin_date": pd.Timestamp("2024-01-31"),
                "model": model_name,
                "warning_count": 0,
                "converged": True,
            }
            for scope in ("development", "reused_historical_audit")
            for model_name in MODEL_NAMES
        ]
    )

    summary = classical._build_horizon_metrics(predictions, diagnostics)
    row = summary.loc[
        summary["evaluation_scope"].eq("development")
        & summary["model"].eq("arima")
        & summary["horizon_days"].eq(60)
    ].iloc[0]
    assert row["origins_evaluated"] == 1
    assert row["prediction_rows"] == 1
    assert pd.isna(row["r2"])


def test_all_zero_actuals_are_rejected() -> None:
    with pytest.raises(ValueError, match="every actual value is zero"):
        calculate_classical_metrics([0, 0], [1, 2])


def test_representative_paths_schemas_metrics_and_manifest_are_stable(
    deterministic_artifacts,
) -> None:
    artifacts = deterministic_artifacts
    assert artifacts.predictions.columns.tolist() == list(PREDICTION_COLUMNS)
    assert artifacts.origin_metrics.columns.tolist() == list(
        ORIGIN_METRIC_COLUMNS
    )
    assert artifacts.horizon_metrics.columns.tolist() == list(
        HORIZON_METRIC_COLUMNS
    )
    assert artifacts.representative_paths.columns.tolist() == list(
        REPRESENTATIVE_PATH_COLUMNS
    )
    assert artifacts.fit_diagnostics.columns.tolist() == list(
        FIT_DIAGNOSTIC_COLUMNS
    )
    assert artifacts.run_manifest.columns.tolist() == list(MANIFEST_COLUMNS)

    for scope in ("development", "reused_historical_audit"):
        path = artifacts.representative_paths.loc[
            artifacts.representative_paths["evaluation_scope"].eq(scope)
        ]
        assert len(path) == 60
        assert path["forecast_step"].tolist() == list(range(1, 61))
        assert path["forecast_origin_date"].nunique() == 1
        assert all(model in path.columns for model in MODEL_NAMES)

    assert len(artifacts.horizon_metrics) == 2 * len(MODEL_NAMES) * len(HORIZONS)
    assert artifacts.origin_metrics["prediction_rows"].eq(len(HORIZONS)).all()


def test_representative_paths_match_the_original_daily_series(
    deterministic_artifacts,
) -> None:
    source = synthetic_daily_series()
    config = compact_config()
    _, development_positions, reused_positions = (
        independently_expected_origin_positions(source, config)
    )

    for scope, origin_position in (
        ("development", int(development_positions[-1])),
        ("reused_historical_audit", int(reused_positions[-1])),
    ):
        expected_origin = pd.Timestamp(source["date"].iloc[origin_position])
        expected_dates = source["date"].iloc[
            origin_position + 1 : origin_position + 61
        ].reset_index(drop=True)
        expected_actual = source["total_consumption_raw_unit"].iloc[
            origin_position + 1 : origin_position + 61
        ].to_numpy()
        path = deterministic_artifacts.representative_paths.loc[
            deterministic_artifacts.representative_paths[
                "evaluation_scope"
            ].eq(scope)
        ].reset_index(drop=True)

        assert len(path) == 60
        pd.testing.assert_series_equal(
            path["date"],
            expected_dates,
            check_names=False,
        )
        assert path["forecast_step"].tolist() == list(range(1, 61))
        np.testing.assert_array_equal(
            path["actual_consumption_raw_unit"].to_numpy(),
            expected_actual,
        )
        assert path["forecast_origin_date"].eq(expected_origin).all()
        assert path["evaluation_scope"].eq(scope).all()
        assert all(model_name in path.columns for model_name in MODEL_NAMES)


def test_writer_emits_exact_seven_iso_dated_csvs(
    deterministic_artifacts, tmp_path: Path
) -> None:
    outputs = write_classical_forecasting_outputs(
        deterministic_artifacts, tmp_path
    )
    expected_names = {
        "classical_evaluation_origins.csv",
        "classical_predictions.csv",
        "classical_origin_metrics.csv",
        "classical_horizon_metrics.csv",
        "classical_representative_paths.csv",
        "classical_fit_diagnostics.csv",
        "classical_run_manifest.csv",
    }
    assert {path.name for path in outputs.values()} == expected_names
    assert {path.name for path in tmp_path.glob("*.csv")} == expected_names
    origins_text = outputs["origins"].read_text(encoding="utf-8")
    assert " 00:00:00" not in origins_text


@pytest.mark.parametrize("model_name", ["arima", "sarima_weekly"])
def test_one_statsmodels_fit_produces_a_finite_60_step_path(
    model_name: str,
) -> None:
    index = np.arange(420, dtype=float)
    history = (
        100.0
        + 0.02 * index
        + 8.0 * np.sin(2 * np.pi * index / 7)
        + 2.0 * np.sin(2 * np.pi * index / 30)
    )
    result = forecast_model_path(model_name, history, steps=60)
    assert result.values.shape == (60,)
    assert np.isfinite(result.values).all()
