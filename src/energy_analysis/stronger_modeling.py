"""Nested chronological evaluation for one stronger regression family."""

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .forecasting import BASELINE_PREDICTOR_COLUMNS, DATE_COLUMN, TARGET_COLUMN
from .model_selection import NonlinearConfig
from .modeling import (
    EvaluationWindow,
    ModelingConfig,
    build_evaluation_windows,
    metric_values,
    prepare_training_table,
)
from .stronger_model_diagnostics import (
    CHALLENGER_MODEL_NAME,
    LINEAR_MODEL_NAME,
    block_bootstrap_interval,
    build_acceptance_table,
    build_context_details,
    build_context_metrics,
    build_model_payload,
    pooled_comparison,
)


SELECTED_MODEL_FILENAME = "selected_model.joblib"
CHALLENGER_MODEL_FILENAME = "locked_challenger.joblib"


@dataclass(frozen=True)
class GradientBoostingConfig:
    """One immutable configuration in the predeclared search space."""

    config_id: str
    loss: str
    n_estimators: int
    learning_rate: float
    max_depth: int
    min_samples_leaf: int
    subsample: float
    alpha: float = 0.9
    max_features: float | None = None
    random_state: int = 42


@dataclass(frozen=True)
class StrongerModelConfig:
    """Predeclared nested-evaluation and deployment thresholds."""

    inner_validation_months: int = 3
    inner_minimum_training_days: int = 365
    tie_tolerance_fraction: float = 0.005
    minimum_mae_improvement_fraction: float = 0.02
    minimum_monthly_wins: int = 7
    maximum_season_regression_fraction: float = 0.10
    maximum_absolute_bias_increase_raw_unit: float = 250_000.0
    maximum_holdout_regression_fraction: float = 0.10
    bootstrap_iterations: int = 2_000
    bootstrap_block_days: int = 7
    random_state: int = 42


@dataclass(frozen=True)
class StrongerModelArtifacts:
    """Complete evidence for challenger evaluation and deployment fallback."""

    search_space: pd.DataFrame
    inner_windows: pd.DataFrame
    inner_metrics: pd.DataFrame
    outer_choices: pd.DataFrame
    development_predictions: pd.DataFrame
    development_fold_metrics: pd.DataFrame
    development_comparison: pd.DataFrame
    acceptance_decision: pd.DataFrame
    bootstrap_interval: pd.DataFrame
    holdout_predictions: pd.DataFrame
    holdout_metrics: pd.DataFrame
    context_metrics: pd.DataFrame
    largest_errors: pd.DataFrame
    residual_diagnostics: pd.DataFrame
    seed_sensitivity: pd.DataFrame
    permutation_importance: pd.DataFrame
    run_manifest: pd.DataFrame
    challenger_payload: dict[str, object]
    selected_payload: dict[str, object]


GRADIENT_BOOSTING_SEARCH_SPACE = (
    GradientBoostingConfig("GBR-01", "squared_error", 150, 0.03, 2, 10, 1.0),
    GradientBoostingConfig("GBR-02", "squared_error", 250, 0.03, 2, 20, 0.8),
    GradientBoostingConfig("GBR-03", "squared_error", 150, 0.05, 2, 20, 1.0),
    GradientBoostingConfig("GBR-04", "squared_error", 250, 0.05, 3, 20, 0.8),
    GradientBoostingConfig("GBR-05", "huber", 150, 0.03, 2, 10, 1.0),
    GradientBoostingConfig("GBR-06", "huber", 250, 0.03, 2, 20, 0.8),
    GradientBoostingConfig("GBR-07", "huber", 150, 0.05, 2, 20, 1.0),
    GradientBoostingConfig("GBR-08", "huber", 250, 0.05, 3, 20, 0.8),
)


def _validate_stronger_config(config: StrongerModelConfig) -> None:
    if config.inner_validation_months < 1:
        raise ValueError("inner_validation_months must be positive")
    if config.inner_minimum_training_days < 2:
        raise ValueError("inner_minimum_training_days must be at least 2")
    if not 0 <= config.tie_tolerance_fraction < 1:
        raise ValueError("tie_tolerance_fraction must be in [0, 1)")
    if config.minimum_monthly_wins < 1:
        raise ValueError("minimum_monthly_wins must be positive")
    if config.bootstrap_iterations < 1 or config.bootstrap_block_days < 1:
        raise ValueError("bootstrap settings must be positive")


def build_inner_monthly_windows(
    dates: pd.Series,
    validation_months: int = 3,
    minimum_training_days: int = 365,
) -> tuple[EvaluationWindow, ...]:
    """Use the latest complete months inside one outer training partition."""
    parsed = pd.to_datetime(pd.Series(dates).reset_index(drop=True), errors="raise")
    if parsed.empty or parsed.duplicated().any() or not parsed.is_monotonic_increasing:
        raise ValueError("Inner-window dates must be nonempty, unique, and increasing")
    expected = pd.date_range(parsed.iloc[0], parsed.iloc[-1], freq="D")
    if not pd.DatetimeIndex(parsed).equals(expected):
        raise ValueError("Inner-window dates must form a complete daily timeline")

    positions = pd.Series(np.arange(len(parsed)), index=parsed)
    eligible: list[tuple[pd.Period, int, int]] = []
    for month, month_positions in positions.groupby(positions.index.to_period("M")):
        start = int(month_positions.iloc[0])
        stop = int(month_positions.iloc[-1]) + 1
        if (
            month_positions.index[0].day == 1
            and month_positions.index[-1] == month.end_time.normalize()
            and start >= minimum_training_days
        ):
            eligible.append((month, start, stop))
    if len(eligible) < validation_months:
        raise ValueError("Not enough complete months for nested tuning")
    return tuple(
        EvaluationWindow(
            name=f"inner_tuning_{month}",
            evaluation_scope="inner_tuning",
            train_start=0,
            train_stop=start,
            test_start=start,
            test_stop=stop,
        )
        for month, start, stop in eligible[-validation_months:]
    )


def _build_challenger(
    config: GradientBoostingConfig,
    random_state: int | None = None,
) -> GradientBoostingRegressor:
    settings = asdict(config)
    settings.pop("config_id")
    if random_state is not None:
        settings["random_state"] = random_state
    return GradientBoostingRegressor(**settings)


def _build_linear() -> object:
    return make_pipeline(StandardScaler(), LinearRegression())


def _build_ridge(alpha: float) -> object:
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _build_hist_gradient(config: NonlinearConfig) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        learning_rate=config.learning_rate,
        max_iter=config.max_iter,
        max_leaf_nodes=config.max_leaf_nodes,
        min_samples_leaf=config.min_samples_leaf,
        l2_regularization=config.l2_regularization,
        early_stopping=False,
        random_state=config.random_state,
    )


def _prediction_frame(
    *,
    window: EvaluationWindow,
    model: str,
    dates: pd.Series,
    actual: np.ndarray,
    predicted: np.ndarray,
    config_id: str = "",
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "window": window.name,
            "evaluation_scope": window.evaluation_scope,
            "model": model,
            "feature_set": "baseline",
            "config_id": config_id,
            "date": dates.to_numpy(),
            "actual_consumption_raw_unit": actual,
            "predicted_consumption_raw_unit": predicted,
            "error_raw_unit": predicted - actual,
            "absolute_error_raw_unit": np.abs(predicted - actual),
        }
    )


def _metric_row(
    *,
    window: EvaluationWindow,
    model: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
    config_id: str = "",
) -> dict[str, object]:
    return {
        "window": window.name,
        "evaluation_scope": window.evaluation_scope,
        "model": model,
        "feature_set": "baseline",
        "config_id": config_id,
        "training_rows": len(train),
        "test_rows": len(test),
        "train_start": train[DATE_COLUMN].iloc[0],
        "train_end": train[DATE_COLUMN].iloc[-1],
        "test_start": test[DATE_COLUMN].iloc[0],
        "test_end": test[DATE_COLUMN].iloc[-1],
        **metric_values(actual, predicted),
    }


def _tune_challenger(
    training_data: pd.DataFrame,
    outer_window_name: str,
    stronger_config: StrongerModelConfig,
    search_space: tuple[GradientBoostingConfig, ...],
) -> tuple[GradientBoostingConfig, pd.DataFrame, pd.DataFrame]:
    windows = build_inner_monthly_windows(
        training_data[DATE_COLUMN],
        stronger_config.inner_validation_months,
        stronger_config.inner_minimum_training_days,
    )
    metric_rows: list[dict[str, object]] = []
    window_rows: list[dict[str, object]] = []
    for window in windows:
        train = training_data.iloc[window.train_start : window.train_stop]
        test = training_data.iloc[window.test_start : window.test_stop]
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
            estimator = _build_challenger(candidate)
            estimator.fit(train.loc[:, BASELINE_PREDICTOR_COLUMNS], train[TARGET_COLUMN])
            predicted = estimator.predict(test.loc[:, BASELINE_PREDICTOR_COLUMNS])
            metric_rows.append(
                {
                    "outer_window": outer_window_name,
                    "inner_window": window.name,
                    "config_id": candidate.config_id,
                    "training_rows": len(train),
                    "test_rows": len(test),
                    **metric_values(actual, predicted),
                }
            )

    metrics = pd.DataFrame(metric_rows)
    pooled = (
        metrics.assign(
            weighted_absolute_error=lambda frame: frame["mae_raw_unit"]
            * frame["test_rows"]
        )
        .groupby("config_id", as_index=False)
        .agg(
            prediction_rows=("test_rows", "sum"),
            absolute_error_sum=("weighted_absolute_error", "sum"),
        )
    )
    pooled["pooled_mae_raw_unit"] = (
        pooled["absolute_error_sum"] / pooled["prediction_rows"]
    )
    best_mae = pooled["pooled_mae_raw_unit"].min()
    tied_ids = set(
        pooled.loc[
            pooled["pooled_mae_raw_unit"]
            <= best_mae * (1 + stronger_config.tie_tolerance_fraction),
            "config_id",
        ]
    )
    tied = [candidate for candidate in search_space if candidate.config_id in tied_ids]
    selected = min(
        tied,
        key=lambda candidate: (
            candidate.max_depth,
            candidate.n_estimators,
            -candidate.subsample,
            candidate.config_id,
        ),
    )
    metrics = metrics.merge(
        pooled.loc[:, ["config_id", "pooled_mae_raw_unit"]],
        on="config_id",
        how="left",
        validate="many_to_one",
    )
    metrics["selected_for_outer_fit"] = metrics["config_id"].eq(
        selected.config_id
    )
    return selected, pd.DataFrame(window_rows), metrics


def evaluate_stronger_model(
    baseline: pd.DataFrame,
    modeling_config: ModelingConfig = ModelingConfig(),
    stronger_config: StrongerModelConfig = StrongerModelConfig(),
    search_space: tuple[GradientBoostingConfig, ...] = GRADIENT_BOOSTING_SEARCH_SPACE,
) -> StrongerModelArtifacts:
    """Tune on nested development months, audit once, and preserve fallback."""
    _validate_stronger_config(stronger_config)
    if search_space != GRADIENT_BOOSTING_SEARCH_SPACE:
        raise ValueError("Stronger-model search space must remain the locked eight configs")
    baseline_data = prepare_training_table(
        baseline, BASELINE_PREDICTOR_COLUMNS, "baseline training dataset"
    )
    windows = build_evaluation_windows(baseline_data[DATE_COLUMN], modeling_config)
    outer_windows = windows[:-1]
    holdout_window = windows[-1]
    development_data = baseline_data.iloc[: holdout_window.train_stop]

    inner_window_frames = []
    inner_metric_frames = []
    outer_choices = []
    prediction_frames = []
    fold_metric_rows = []
    importance_rows = []
    selected_by_outer: dict[str, GradientBoostingConfig] = {}
    hist_config = NonlinearConfig()

    for outer_window in outer_windows:
        train = baseline_data.iloc[outer_window.train_start : outer_window.train_stop]
        test = baseline_data.iloc[outer_window.test_start : outer_window.test_stop]
        selected_config, inner_windows, inner_metrics = _tune_challenger(
            train, outer_window.name, stronger_config, search_space
        )
        selected_by_outer[outer_window.name] = selected_config
        inner_window_frames.append(inner_windows)
        inner_metric_frames.append(inner_metrics)
        outer_choices.append(
            {
                "outer_window": outer_window.name,
                "selected_config_id": selected_config.config_id,
                **{
                    key: value
                    for key, value in asdict(selected_config).items()
                    if key != "config_id"
                },
            }
        )
        actual = test[TARGET_COLUMN].to_numpy(dtype="float64")
        challenger = _build_challenger(selected_config)
        challenger.fit(train.loc[:, BASELINE_PREDICTOR_COLUMNS], train[TARGET_COLUMN])
        candidate_predictions = challenger.predict(
            test.loc[:, BASELINE_PREDICTOR_COLUMNS]
        )

        model_outputs: list[tuple[str, np.ndarray, str]] = [
            (CHALLENGER_MODEL_NAME, candidate_predictions, selected_config.config_id),
            (
                "naive_previous_day",
                test["consumption_lag_1"].to_numpy(dtype="float64"),
                "",
            ),
            (
                "naive_previous_week",
                test["consumption_lag_7"].to_numpy(dtype="float64"),
                "",
            ),
        ]
        for model_name, estimator in (
            (LINEAR_MODEL_NAME, _build_linear()),
            ("ridge_regression", _build_ridge(modeling_config.ridge_alpha)),
            ("hist_gradient_boosting", _build_hist_gradient(hist_config)),
        ):
            estimator.fit(
                train.loc[:, BASELINE_PREDICTOR_COLUMNS], train[TARGET_COLUMN]
            )
            model_outputs.append(
                (
                    model_name,
                    estimator.predict(test.loc[:, BASELINE_PREDICTOR_COLUMNS]),
                    "",
                )
            )
        for model_name, predicted, config_id in model_outputs:
            prediction_frames.append(
                _prediction_frame(
                    window=outer_window,
                    model=model_name,
                    dates=test[DATE_COLUMN],
                    actual=actual,
                    predicted=predicted,
                    config_id=config_id,
                )
            )
            fold_metric_rows.append(
                _metric_row(
                    window=outer_window,
                    model=model_name,
                    train=train,
                    test=test,
                    actual=actual,
                    predicted=predicted,
                    config_id=config_id,
                )
            )

        importance = permutation_importance(
            challenger,
            test.loc[:, BASELINE_PREDICTOR_COLUMNS],
            test[TARGET_COLUMN],
            scoring="neg_mean_absolute_error",
            n_repeats=5,
            random_state=stronger_config.random_state,
        )
        for feature, mean, std in zip(
            BASELINE_PREDICTOR_COLUMNS,
            importance.importances_mean,
            importance.importances_std,
        ):
            importance_rows.append(
                {
                    "outer_window": outer_window.name,
                    "feature": feature,
                    "mae_increase_raw_unit": mean,
                    "importance_std_raw_unit": std,
                }
            )

    development_predictions = pd.concat(prediction_frames, ignore_index=True)
    final_config, final_inner_windows, final_inner_metrics = _tune_challenger(
        development_data, "final_lock", stronger_config, search_space
    )
    inner_window_frames.append(final_inner_windows)
    inner_metric_frames.append(final_inner_metrics)

    holdout = baseline_data.iloc[holdout_window.test_start : holdout_window.test_stop]
    first_check = _build_challenger(final_config)
    second_check = _build_challenger(final_config)
    for estimator in (first_check, second_check):
        estimator.fit(
            development_data.loc[:, BASELINE_PREDICTOR_COLUMNS],
            development_data[TARGET_COLUMN],
        )
    first_predictions = first_check.predict(holdout.loc[:, BASELINE_PREDICTOR_COLUMNS])
    second_predictions = second_check.predict(
        holdout.loc[:, BASELINE_PREDICTOR_COLUMNS]
    )
    deterministic = bool(np.array_equal(first_predictions, second_predictions))

    acceptance = build_acceptance_table(
        development_predictions, stronger_config, deterministic
    )
    development_accepted = bool(acceptance["development_accepted"].iloc[0])

    linear_holdout = _build_linear()
    linear_holdout.fit(
        development_data.loc[:, BASELINE_PREDICTOR_COLUMNS],
        development_data[TARGET_COLUMN],
    )
    holdout_actual = holdout[TARGET_COLUMN].to_numpy(dtype="float64")
    holdout_outputs = (
        (CHALLENGER_MODEL_NAME, first_predictions, final_config.config_id),
        (
            LINEAR_MODEL_NAME,
            linear_holdout.predict(holdout.loc[:, BASELINE_PREDICTOR_COLUMNS]),
            "",
        ),
        (
            "naive_previous_day",
            holdout["consumption_lag_1"].to_numpy(dtype="float64"),
            "",
        ),
    )
    holdout_frames = []
    holdout_metric_rows = []
    for model_name, predicted, config_id in holdout_outputs:
        holdout_frames.append(
            _prediction_frame(
                window=holdout_window,
                model=model_name,
                dates=holdout[DATE_COLUMN],
                actual=holdout_actual,
                predicted=predicted,
                config_id=config_id,
            )
        )
        holdout_metric_rows.append(
            _metric_row(
                window=holdout_window,
                model=model_name,
                train=development_data,
                test=holdout,
                actual=holdout_actual,
                predicted=predicted,
                config_id=config_id,
            )
        )
    holdout_predictions = pd.concat(holdout_frames, ignore_index=True)
    holdout_metrics = pd.DataFrame(holdout_metric_rows)
    challenger_holdout = holdout_metrics.loc[
        holdout_metrics["model"].eq(CHALLENGER_MODEL_NAME)
    ].iloc[0]
    linear_holdout_metrics = holdout_metrics.loc[
        holdout_metrics["model"].eq(LINEAR_MODEL_NAME)
    ].iloc[0]
    holdout_safety_passed = bool(
        challenger_holdout["mae_raw_unit"]
        <= linear_holdout_metrics["mae_raw_unit"]
        * (1 + stronger_config.maximum_holdout_regression_fraction)
        and np.isfinite(first_predictions).all()
        and (first_predictions >= 0).all()
    )
    deployment_approved = development_accepted and holdout_safety_passed
    acceptance["holdout_safety_passed"] = holdout_safety_passed
    acceptance["deployment_approved"] = deployment_approved
    acceptance["selected_operational_model"] = (
        CHALLENGER_MODEL_NAME if deployment_approved else LINEAR_MODEL_NAME
    )

    seed_rows = []
    for seed in (17, 42, 73):
        actual_values = []
        predicted_values = []
        for outer_window in outer_windows:
            train = baseline_data.iloc[
                outer_window.train_start : outer_window.train_stop
            ]
            test = baseline_data.iloc[outer_window.test_start : outer_window.test_stop]
            estimator = _build_challenger(final_config, random_state=seed)
            estimator.fit(
                train.loc[:, BASELINE_PREDICTOR_COLUMNS], train[TARGET_COLUMN]
            )
            actual_values.extend(test[TARGET_COLUMN].to_numpy(dtype="float64"))
            predicted_values.extend(
                estimator.predict(test.loc[:, BASELINE_PREDICTOR_COLUMNS])
            )
        seed_rows.append(
            {
                "random_state": seed,
                **metric_values(
                    np.asarray(actual_values, dtype="float64"),
                    np.asarray(predicted_values, dtype="float64"),
                ),
            }
        )

    challenger_development = development_predictions.loc[
        development_predictions["model"].eq(CHALLENGER_MODEL_NAME)
    ].copy()
    details = build_context_details(challenger_development, baseline_data)
    residuals = details["error_raw_unit"].reset_index(drop=True)
    residual_diagnostics = pd.DataFrame(
        [
            {
                "model": CHALLENGER_MODEL_NAME,
                "residual_correlation_lag_1": residuals.autocorr(lag=1),
                "residual_correlation_lag_7": residuals.autocorr(lag=7),
                "over_prediction_days": int((residuals > 0).sum()),
                "under_prediction_days": int((residuals < 0).sum()),
            }
        ]
    )
    importance = pd.DataFrame(importance_rows)
    importance_summary = (
        importance.groupby("feature", as_index=False)
        .agg(
            mean_mae_increase_raw_unit=("mae_increase_raw_unit", "mean"),
            fold_std_raw_unit=("mae_increase_raw_unit", "std"),
            evaluated_folds=("outer_window", "nunique"),
        )
        .sort_values("mean_mae_increase_raw_unit", ascending=False)
        .reset_index(drop=True)
    )

    challenger_final = _build_challenger(final_config)
    challenger_final.fit(
        baseline_data.loc[:, BASELINE_PREDICTOR_COLUMNS], baseline_data[TARGET_COLUMN]
    )
    selected_final = challenger_final if deployment_approved else _build_linear()
    if not deployment_approved:
        selected_final.fit(
            baseline_data.loc[:, BASELINE_PREDICTOR_COLUMNS],
            baseline_data[TARGET_COLUMN],
        )
    challenger_payload = build_model_payload(
        estimator=challenger_final,
        model_name=CHALLENGER_MODEL_NAME,
        baseline_data=baseline_data,
        selected_config=final_config,
        development_accepted=development_accepted,
        holdout_safety_passed=holdout_safety_passed,
    )
    selected_payload = build_model_payload(
        estimator=selected_final,
        model_name=(CHALLENGER_MODEL_NAME if deployment_approved else LINEAR_MODEL_NAME),
        baseline_data=baseline_data,
        selected_config=(final_config if deployment_approved else None),
        development_accepted=development_accepted,
        holdout_safety_passed=holdout_safety_passed,
    )
    search_table = pd.DataFrame([asdict(candidate) for candidate in search_space])
    comparison = pooled_comparison(development_predictions)
    run_manifest = pd.DataFrame(
        [
            {
                "target": TARGET_COLUMN,
                "prediction_horizon_days": 1,
                "forecast_mode": "rolling_one_day_ahead",
                "data_start": baseline_data[DATE_COLUMN].iloc[0],
                "data_end": baseline_data[DATE_COLUMN].iloc[-1],
                "development_end": development_data[DATE_COLUMN].iloc[-1],
                "reused_holdout_start": holdout[DATE_COLUMN].iloc[0],
                "reused_holdout_end": holdout[DATE_COLUMN].iloc[-1],
                "outer_development_months": len(outer_windows),
                "inner_validation_months": stronger_config.inner_validation_months,
                "search_configurations": len(search_space),
                "locked_config_id": final_config.config_id,
                "development_accepted": development_accepted,
                "holdout_safety_passed": holdout_safety_passed,
                "deployment_approved": deployment_approved,
                "selected_operational_model": selected_payload["model_name"],
                "weather_used": False,
                "holdout_status": "reused_audit_not_fresh_unseen_test",
                "scikit_learn_version": sklearn.__version__,
            }
        ]
    )
    return StrongerModelArtifacts(
        search_space=search_table,
        inner_windows=pd.concat(inner_window_frames, ignore_index=True),
        inner_metrics=pd.concat(inner_metric_frames, ignore_index=True),
        outer_choices=pd.DataFrame(outer_choices),
        development_predictions=development_predictions,
        development_fold_metrics=pd.DataFrame(fold_metric_rows),
        development_comparison=comparison,
        acceptance_decision=acceptance,
        bootstrap_interval=block_bootstrap_interval(
            development_predictions, stronger_config
        ),
        holdout_predictions=holdout_predictions,
        holdout_metrics=holdout_metrics,
        context_metrics=build_context_metrics(details),
        largest_errors=details.nlargest(15, "absolute_error_raw_unit").reset_index(
            drop=True
        ),
        residual_diagnostics=residual_diagnostics,
        seed_sensitivity=pd.DataFrame(seed_rows),
        permutation_importance=importance_summary,
        run_manifest=run_manifest,
        challenger_payload=challenger_payload,
        selected_payload=selected_payload,
    )


def write_stronger_model_artifacts(
    artifacts: StrongerModelArtifacts,
    output_dir: Path,
) -> None:
    """Write tracked aggregate evidence plus challenger and selected artifacts."""
    output_dir = Path(output_dir)
    model_dir = output_dir / "model"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "search_space.csv": artifacts.search_space,
        "inner_windows.csv": artifacts.inner_windows,
        "inner_metrics.csv": artifacts.inner_metrics,
        "outer_choices.csv": artifacts.outer_choices,
        "development_predictions.csv": artifacts.development_predictions,
        "development_fold_metrics.csv": artifacts.development_fold_metrics,
        "development_comparison.csv": artifacts.development_comparison,
        "acceptance_decision.csv": artifacts.acceptance_decision,
        "bootstrap_interval.csv": artifacts.bootstrap_interval,
        "reused_holdout_predictions.csv": artifacts.holdout_predictions,
        "reused_holdout_metrics.csv": artifacts.holdout_metrics,
        "context_metrics.csv": artifacts.context_metrics,
        "largest_errors.csv": artifacts.largest_errors,
        "residual_diagnostics.csv": artifacts.residual_diagnostics,
        "seed_sensitivity.csv": artifacts.seed_sensitivity,
        "permutation_importance.csv": artifacts.permutation_importance,
        "run_manifest.csv": artifacts.run_manifest,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False, date_format="%Y-%m-%d")
    joblib.dump(artifacts.challenger_payload, model_dir / CHALLENGER_MODEL_FILENAME)
    joblib.dump(artifacts.selected_payload, model_dir / SELECTED_MODEL_FILENAME)
