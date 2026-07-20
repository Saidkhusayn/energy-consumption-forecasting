"""Leakage-safe rolling-origin evaluation for daily baseline forecasts."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .forecasting import (
    BASELINE_PREDICTOR_COLUMNS,
    DATE_COLUMN,
    TARGET_COLUMN,
    WEATHER_AUGMENTED_PREDICTOR_COLUMNS,
)


@dataclass(frozen=True)
class ModelingConfig:
    """Evaluation settings chosen before looking at model performance."""

    final_holdout_fraction: float = 0.20
    seasonal_backtests: int = 12
    minimum_training_days: int = 365
    ridge_alpha: float = 1.0


@dataclass(frozen=True)
class EvaluationWindow:
    """Integer positions for one expanding-window train/test evaluation."""

    name: str
    evaluation_scope: str
    train_start: int
    train_stop: int
    test_start: int
    test_stop: int


@dataclass(frozen=True)
class ModelingArtifacts:
    """Tabular outputs from one complete baseline evaluation run."""

    evaluation_windows: pd.DataFrame
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    summary_metrics: pd.DataFrame
    period_metrics: pd.DataFrame
    run_manifest: pd.DataFrame


def _validate_config(config: ModelingConfig) -> None:
    if not 0 < config.final_holdout_fraction < 1:
        raise ValueError("final_holdout_fraction must be between 0 and 1")
    if config.seasonal_backtests < 1:
        raise ValueError("seasonal_backtests must be at least 1")
    if config.minimum_training_days < 2:
        raise ValueError("minimum_training_days must be at least 2")
    if config.ridge_alpha <= 0:
        raise ValueError("ridge_alpha must be positive")


def _validate_dates(dates: pd.Series) -> pd.Series:
    try:
        parsed = pd.to_datetime(dates, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Training dates contain values that cannot be parsed") from exc
    if parsed.isna().any():
        raise ValueError("Training dates must not be missing")
    if not parsed.dt.normalize().eq(parsed).all():
        raise ValueError("Training dates must not contain time-of-day values")
    if parsed.duplicated().any() or not parsed.is_monotonic_increasing:
        raise ValueError("Training dates must be unique and increasing")
    expected = pd.date_range(parsed.iloc[0], parsed.iloc[-1], freq="D")
    if not pd.DatetimeIndex(parsed).equals(expected):
        raise ValueError("Training dates must form a complete daily timeline")
    return parsed


def _prepare_training_table(
    frame: pd.DataFrame,
    predictor_columns: tuple[str, ...],
    table_name: str,
) -> pd.DataFrame:
    expected_columns = [DATE_COLUMN, TARGET_COLUMN, *predictor_columns]
    if frame.columns.tolist() != expected_columns:
        raise ValueError(
            f"{table_name} columns must exactly match the supported contract"
        )
    if frame.empty:
        raise ValueError(f"{table_name} must not be empty")

    prepared = frame.copy()
    prepared[DATE_COLUMN] = _validate_dates(prepared[DATE_COLUMN])
    numeric_columns = [TARGET_COLUMN, *predictor_columns]
    for column in numeric_columns:
        try:
            prepared[column] = pd.to_numeric(prepared[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column '{column}' in {table_name} must be numeric") from exc
    values = prepared[numeric_columns].to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError(f"{table_name} must contain complete finite numeric values")
    return prepared


def build_evaluation_windows(
    dates: pd.Series,
    config: ModelingConfig = ModelingConfig(),
) -> tuple[EvaluationWindow, ...]:
    """Create monthly development backtests plus an untouched final 20% holdout."""
    _validate_config(config)
    parsed = _validate_dates(pd.Series(dates).reset_index(drop=True))
    row_count = len(parsed)
    development_rows = int(np.floor(row_count * (1 - config.final_holdout_fraction)))
    holdout_rows = row_count - development_rows
    if holdout_rows < 2 or development_rows <= config.minimum_training_days:
        raise ValueError(
            "Not enough rows for the requested minimum training history, "
            "seasonal backtests, and final holdout"
        )

    development_dates = parsed.iloc[:development_rows].reset_index(drop=True)
    positions = pd.Series(np.arange(development_rows), index=development_dates)
    complete_months: list[tuple[pd.Period, int, int]] = []
    for month, month_positions in positions.groupby(positions.index.to_period("M")):
        first_date = month_positions.index[0]
        last_date = month_positions.index[-1]
        start = int(month_positions.iloc[0])
        stop = int(month_positions.iloc[-1]) + 1
        if (
            first_date.day == 1
            and last_date == month.end_time.normalize()
            and start >= config.minimum_training_days
        ):
            complete_months.append((month, start, stop))
    if len(complete_months) < config.seasonal_backtests:
        raise ValueError("Not enough complete development months for backtesting")

    selected_months = complete_months[-config.seasonal_backtests :]
    windows = [
        EvaluationWindow(
            name=f"monthly_backtest_{month}",
            evaluation_scope="seasonal_backtest",
            train_start=0,
            train_stop=start,
            test_start=start,
            test_stop=stop,
        )
        for month, start, stop in selected_months
    ]
    windows.append(
        EvaluationWindow(
            name="final_holdout",
            evaluation_scope="final_holdout",
            train_start=0,
            train_stop=development_rows,
            test_start=development_rows,
            test_stop=row_count,
        )
    )
    return tuple(windows)


def _window_table(
    windows: tuple[EvaluationWindow, ...], dates: pd.Series
) -> pd.DataFrame:
    rows = []
    for window in windows:
        rows.append(
            {
                "window": window.name,
                "evaluation_scope": window.evaluation_scope,
                "train_start": dates.iloc[window.train_start],
                "train_end": dates.iloc[window.train_stop - 1],
                "test_start": dates.iloc[window.test_start],
                "test_end": dates.iloc[window.test_stop - 1],
                "training_rows": window.train_stop - window.train_start,
                "test_rows": window.test_stop - window.test_start,
            }
        )
    return pd.DataFrame(rows)


def _wape_percent(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual).sum()
    if denominator == 0:
        raise ValueError("WAPE is undefined when every actual target is zero")
    return float(np.abs(predicted - actual).sum() / denominator * 100)


def _metric_values(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae_raw_unit": float(mean_absolute_error(actual, predicted)),
        "rmse_raw_unit": float(np.sqrt(mean_squared_error(actual, predicted))),
        "wape_pct": _wape_percent(actual, predicted),
        "mean_error_raw_unit": float(np.mean(predicted - actual)),
        "r2": float(r2_score(actual, predicted)),
    }


def _season(month: pd.Series) -> pd.Series:
    return month.map(
        {
            12: "winter",
            1: "winter",
            2: "winter",
            3: "spring",
            4: "spring",
            5: "spring",
            6: "summer",
            7: "summer",
            8: "summer",
            9: "autumn",
            10: "autumn",
            11: "autumn",
        }
    )


def _period_metric_table(predictions: pd.DataFrame) -> pd.DataFrame:
    working = predictions.copy()
    dates = pd.to_datetime(working["date"])
    working["calendar_month"] = dates.dt.to_period("M").astype(str)
    working["season"] = _season(dates.dt.month)
    rows: list[dict[str, object]] = []
    group_columns = ["evaluation_scope", "model", "feature_set"]
    for period_type, period_column in (
        ("calendar_month", "calendar_month"),
        ("season", "season"),
    ):
        for keys, group in working.groupby(
            [*group_columns, period_column], sort=False
        ):
            scope, model, feature_set, period = keys
            actual = group["actual_consumption_raw_unit"].to_numpy(dtype="float64")
            predicted = group["predicted_consumption_raw_unit"].to_numpy(
                dtype="float64"
            )
            rows.append(
                {
                    "evaluation_scope": scope,
                    "model": model,
                    "feature_set": feature_set,
                    "period_type": period_type,
                    "period": period,
                    "prediction_rows": len(group),
                    **_metric_values(actual, predicted),
                }
            )
    return pd.DataFrame(rows)


def _run_manifest(
    *,
    config: ModelingConfig,
    baseline: pd.DataFrame,
    windows: tuple[EvaluationWindow, ...],
    weather_available: bool,
) -> pd.DataFrame:
    final_window = windows[-1]
    return pd.DataFrame(
        [
            {
                "target": TARGET_COLUMN,
                "prediction_horizon_days": 1,
                "forecast_mode": "rolling_one_day_ahead",
                "data_start": baseline[DATE_COLUMN].iloc[0],
                "data_end": baseline[DATE_COLUMN].iloc[-1],
                "development_end": baseline[DATE_COLUMN].iloc[
                    final_window.train_stop - 1
                ],
                "final_holdout_start": baseline[DATE_COLUMN].iloc[
                    final_window.test_start
                ],
                "final_holdout_fraction": config.final_holdout_fraction,
                "seasonal_backtests": config.seasonal_backtests,
                "minimum_training_days": config.minimum_training_days,
                "ridge_alpha": config.ridge_alpha,
                "baseline_predictors": len(BASELINE_PREDICTOR_COLUMNS),
                "weather_augmented_predictors": len(
                    WEATHER_AUGMENTED_PREDICTOR_COLUMNS
                ),
                "weather_experiment_available": weather_available,
                "scikit_learn_version": sklearn.__version__,
            }
        ]
    )


def _prediction_rows(
    *,
    window: EvaluationWindow,
    model: str,
    feature_set: str,
    dates: pd.Series,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "window": window.name,
            "evaluation_scope": window.evaluation_scope,
            "model": model,
            "feature_set": feature_set,
            "date": dates.to_numpy(),
            "actual_consumption_raw_unit": actual,
            "predicted_consumption_raw_unit": predicted,
            "error_raw_unit": predicted - actual,
            "absolute_error_raw_unit": np.abs(predicted - actual),
        }
    )


def _regression_predictions(
    *,
    train: pd.DataFrame,
    test: pd.DataFrame,
    predictor_columns: tuple[str, ...],
    model_name: str,
    ridge_alpha: float,
) -> np.ndarray:
    estimator = (
        LinearRegression()
        if model_name == "linear_regression"
        else Ridge(alpha=ridge_alpha)
    )
    pipeline = make_pipeline(StandardScaler(), estimator)
    pipeline.fit(train.loc[:, predictor_columns], train[TARGET_COLUMN])
    return pipeline.predict(test.loc[:, predictor_columns])


def evaluate_baseline_models(
    baseline: pd.DataFrame,
    weather_augmented: pd.DataFrame | None = None,
    config: ModelingConfig = ModelingConfig(),
) -> ModelingArtifacts:
    """Evaluate persistence, linear, and ridge baselines without future leakage."""
    baseline_data = _prepare_training_table(
        baseline, BASELINE_PREDICTOR_COLUMNS, "baseline training dataset"
    )
    weather_data = None
    if weather_augmented is not None and not weather_augmented.empty:
        weather_data = _prepare_training_table(
            weather_augmented,
            WEATHER_AUGMENTED_PREDICTOR_COLUMNS,
            "weather-augmented training dataset",
        )
        if not baseline_data[DATE_COLUMN].equals(weather_data[DATE_COLUMN]):
            raise ValueError("Baseline and weather-augmented dates must match exactly")
        if not baseline_data[TARGET_COLUMN].equals(weather_data[TARGET_COLUMN]):
            raise ValueError("Baseline and weather-augmented targets must match exactly")

    windows = build_evaluation_windows(baseline_data[DATE_COLUMN], config)
    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []

    for window in windows:
        baseline_train = baseline_data.iloc[window.train_start : window.train_stop]
        baseline_test = baseline_data.iloc[window.test_start : window.test_stop]
        actual = baseline_test[TARGET_COLUMN].to_numpy(dtype="float64")

        model_predictions: list[tuple[str, str, np.ndarray]] = [
            (
                "naive_previous_day",
                "persistence",
                baseline_test["consumption_lag_1"].to_numpy(dtype="float64"),
            ),
            (
                "naive_previous_week",
                "persistence",
                baseline_test["consumption_lag_7"].to_numpy(dtype="float64"),
            ),
        ]
        for model_name in ("linear_regression", "ridge_regression"):
            model_predictions.append(
                (
                    model_name,
                    "baseline",
                    _regression_predictions(
                        train=baseline_train,
                        test=baseline_test,
                        predictor_columns=BASELINE_PREDICTOR_COLUMNS,
                        model_name=model_name,
                        ridge_alpha=config.ridge_alpha,
                    ),
                )
            )
            if weather_data is not None:
                model_predictions.append(
                    (
                        model_name,
                        "weather_augmented",
                        _regression_predictions(
                            train=weather_data.iloc[
                                window.train_start : window.train_stop
                            ],
                            test=weather_data.iloc[window.test_start : window.test_stop],
                            predictor_columns=WEATHER_AUGMENTED_PREDICTOR_COLUMNS,
                            model_name=model_name,
                            ridge_alpha=config.ridge_alpha,
                        ),
                    )
                )

        for model_name, feature_set, predicted in model_predictions:
            prediction_frames.append(
                _prediction_rows(
                    window=window,
                    model=model_name,
                    feature_set=feature_set,
                    dates=baseline_test[DATE_COLUMN],
                    actual=actual,
                    predicted=predicted,
                )
            )
            metric_rows.append(
                {
                    "window": window.name,
                    "evaluation_scope": window.evaluation_scope,
                    "model": model_name,
                    "feature_set": feature_set,
                    "training_rows": len(baseline_train),
                    "test_rows": len(baseline_test),
                    "train_start": baseline_train[DATE_COLUMN].iloc[0],
                    "train_end": baseline_train[DATE_COLUMN].iloc[-1],
                    "test_start": baseline_test[DATE_COLUMN].iloc[0],
                    "test_end": baseline_test[DATE_COLUMN].iloc[-1],
                    **_metric_values(actual, predicted),
                }
            )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_metrics = pd.DataFrame(metric_rows)
    summary_rows = []
    for (scope, model, feature_set), group in predictions.groupby(
        ["evaluation_scope", "model", "feature_set"], sort=False
    ):
        actual = group["actual_consumption_raw_unit"].to_numpy(dtype="float64")
        predicted = group["predicted_consumption_raw_unit"].to_numpy(dtype="float64")
        summary_rows.append(
            {
                "evaluation_scope": scope,
                "model": model,
                "feature_set": feature_set,
                "windows": group["window"].nunique(),
                "prediction_rows": len(group),
                **_metric_values(actual, predicted),
            }
        )

    return ModelingArtifacts(
        evaluation_windows=_window_table(windows, baseline_data[DATE_COLUMN]),
        predictions=predictions,
        fold_metrics=fold_metrics,
        summary_metrics=pd.DataFrame(summary_rows),
        period_metrics=_period_metric_table(predictions),
        run_manifest=_run_manifest(
            config=config,
            baseline=baseline_data,
            windows=windows,
            weather_available=weather_data is not None,
        ),
    )


def write_modeling_artifacts(
    artifacts: ModelingArtifacts, output_dir: Path
) -> None:
    """Write reproducible evaluation tables; fitted models are not persisted."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "modeling_evaluation_windows.csv": artifacts.evaluation_windows,
        "modeling_predictions.csv": artifacts.predictions,
        "modeling_fold_metrics.csv": artifacts.fold_metrics,
        "modeling_summary_metrics.csv": artifacts.summary_metrics,
        "modeling_period_metrics.csv": artifacts.period_metrics,
        "modeling_run_manifest.csv": artifacts.run_manifest,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False, date_format="%Y-%m-%d")
