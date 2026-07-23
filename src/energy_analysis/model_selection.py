"""Development-only model comparison, selection, and final model fitting."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .forecasting import (
    BASELINE_PREDICTOR_COLUMNS,
    DATE_COLUMN,
    TARGET_COLUMN,
    WEATHER_AUGMENTED_PREDICTOR_COLUMNS,
)
from .modeling import (
    EvaluationWindow,
    ModelingConfig,
    build_evaluation_windows,
    metric_values,
    prepare_training_table,
)


MODEL_ARTIFACT_VERSION = 1
SELECTED_MODEL_FILENAME = "selected_model.joblib"


@dataclass(frozen=True)
class NonlinearConfig:
    """Predeclared histogram gradient boosting settings."""

    learning_rate: float = 0.05
    max_iter: int = 200
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0
    random_state: int = 42


@dataclass(frozen=True)
class CandidateSpec:
    """One evaluated model and feature contract."""

    model: str
    feature_set: str
    candidate_role: str
    selection_eligible: bool
    selection_note: str


@dataclass(frozen=True)
class ModelSelectionArtifacts:
    """Outputs from development comparison through final model fitting."""

    development_predictions: pd.DataFrame
    development_fold_metrics: pd.DataFrame
    development_summary_metrics: pd.DataFrame
    selection_table: pd.DataFrame
    holdout_predictions: pd.DataFrame
    holdout_metrics: pd.DataFrame
    error_details: pd.DataFrame
    error_group_metrics: pd.DataFrame
    largest_errors: pd.DataFrame
    feature_effects: pd.DataFrame
    run_manifest: pd.DataFrame
    model_payload: dict[str, object]


BASE_CANDIDATES = (
    CandidateSpec(
        "naive_previous_day",
        "persistence",
        "benchmark",
        False,
        "Comparison benchmark; it does not learn model parameters.",
    ),
    CandidateSpec(
        "naive_previous_week",
        "persistence",
        "benchmark",
        False,
        "Comparison benchmark; it does not learn model parameters.",
    ),
    CandidateSpec(
        "linear_regression",
        "baseline",
        "operational_candidate",
        True,
        "Weather-free and available under the current next-day contract.",
    ),
    CandidateSpec(
        "ridge_regression",
        "baseline",
        "operational_candidate",
        True,
        "Weather-free and available under the current next-day contract.",
    ),
    CandidateSpec(
        "hist_gradient_boosting",
        "baseline",
        "operational_candidate",
        True,
        "Weather-free nonlinear candidate with fixed settings.",
    ),
)
WEATHER_CANDIDATES = (
    CandidateSpec(
        "linear_regression",
        "weather_augmented",
        "research_candidate",
        False,
        "Historical weather timing is not operationally confirmed.",
    ),
    CandidateSpec(
        "ridge_regression",
        "weather_augmented",
        "research_candidate",
        False,
        "Historical weather timing is not operationally confirmed.",
    ),
    CandidateSpec(
        "hist_gradient_boosting",
        "weather_augmented",
        "research_candidate",
        False,
        "Historical weather timing is not operationally confirmed.",
    ),
)


def _build_estimator(
    model_name: str,
    modeling_config: ModelingConfig,
    nonlinear_config: NonlinearConfig,
):
    if model_name == "linear_regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if model_name == "ridge_regression":
        return make_pipeline(
            StandardScaler(),
            Ridge(alpha=modeling_config.ridge_alpha),
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            learning_rate=nonlinear_config.learning_rate,
            max_iter=nonlinear_config.max_iter,
            max_leaf_nodes=nonlinear_config.max_leaf_nodes,
            min_samples_leaf=nonlinear_config.min_samples_leaf,
            l2_regularization=nonlinear_config.l2_regularization,
            early_stopping=False,
            random_state=nonlinear_config.random_state,
        )
    raise ValueError(f"Unsupported trained model: {model_name}")


def _candidate_predictions(
    spec: CandidateSpec,
    train: pd.DataFrame,
    test: pd.DataFrame,
    predictor_columns: tuple[str, ...],
    modeling_config: ModelingConfig,
    nonlinear_config: NonlinearConfig,
) -> np.ndarray:
    if spec.model == "naive_previous_day":
        return test["consumption_lag_1"].to_numpy(dtype="float64")
    if spec.model == "naive_previous_week":
        return test["consumption_lag_7"].to_numpy(dtype="float64")
    estimator = _build_estimator(spec.model, modeling_config, nonlinear_config)
    estimator.fit(train.loc[:, predictor_columns], train[TARGET_COLUMN])
    return estimator.predict(test.loc[:, predictor_columns])


def _prediction_frame(
    *,
    window: EvaluationWindow,
    spec: CandidateSpec,
    dates: pd.Series,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "window": window.name,
            "evaluation_scope": window.evaluation_scope,
            "model": spec.model,
            "feature_set": spec.feature_set,
            "candidate_role": spec.candidate_role,
            "date": dates.to_numpy(),
            "actual_consumption_raw_unit": actual,
            "predicted_consumption_raw_unit": predicted,
            "error_raw_unit": predicted - actual,
            "absolute_error_raw_unit": np.abs(predicted - actual),
        }
    )


def _summary_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, feature_set, role), group in predictions.groupby(
        ["model", "feature_set", "candidate_role"],
        sort=False,
    ):
        actual = group["actual_consumption_raw_unit"].to_numpy(dtype="float64")
        predicted = group["predicted_consumption_raw_unit"].to_numpy(
            dtype="float64"
        )
        rows.append(
            {
                "model": model,
                "feature_set": feature_set,
                "candidate_role": role,
                "windows": group["window"].nunique(),
                "prediction_rows": len(group),
                **metric_values(actual, predicted),
            }
        )
    return pd.DataFrame(rows)


def _selection_table(
    summary: pd.DataFrame,
    candidates: tuple[CandidateSpec, ...],
) -> tuple[pd.DataFrame, CandidateSpec]:
    candidate_metadata = pd.DataFrame(
        [
            {
                "model": spec.model,
                "feature_set": spec.feature_set,
                "selection_eligible": spec.selection_eligible,
                "selection_note": spec.selection_note,
            }
            for spec in candidates
        ]
    )
    selection = summary.merge(
        candidate_metadata,
        on=["model", "feature_set"],
        how="left",
        validate="one_to_one",
    )
    selection["development_mae_rank"] = pd.NA
    eligible = selection["selection_eligible"].astype(bool)
    selection.loc[eligible, "development_mae_rank"] = (
        selection.loc[eligible, "mae_raw_unit"].rank(method="min").astype("Int64")
    )
    selected_index = selection.loc[eligible, "mae_raw_unit"].idxmin()
    selection["selected_for_holdout"] = False
    selection.loc[selected_index, "selected_for_holdout"] = True
    selected_row = selection.loc[selected_index]
    selected_spec = next(
        spec
        for spec in candidates
        if spec.model == selected_row["model"]
        and spec.feature_set == selected_row["feature_set"]
    )
    return selection.sort_values(
        ["selection_eligible", "mae_raw_unit"],
        ascending=[False, True],
    ).reset_index(drop=True), selected_spec


def _error_details(
    selected_predictions: pd.DataFrame,
    baseline: pd.DataFrame,
) -> pd.DataFrame:
    context_columns = [
        DATE_COLUMN,
        "is_public_holiday",
        "is_religious_holiday",
        "is_day_before_public_holiday",
        "is_day_after_public_holiday",
    ]
    context = baseline.loc[:, context_columns].copy()
    context[DATE_COLUMN] = pd.to_datetime(context[DATE_COLUMN])
    details = selected_predictions.copy()
    details["date"] = pd.to_datetime(details["date"])
    details = details.merge(
        context,
        on="date",
        how="left",
        validate="many_to_one",
    )
    dates = pd.to_datetime(details["date"])
    details["calendar_month"] = dates.dt.strftime("%Y-%m")
    details["month_of_year"] = dates.dt.month_name()
    details["season"] = dates.dt.month.map(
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
    details["weekday"] = dates.dt.day_name()
    adjacent = details[
        ["is_day_before_public_holiday", "is_day_after_public_holiday"]
    ].any(axis=1)
    details["holiday_context"] = np.select(
        [details["is_public_holiday"].astype(bool), adjacent],
        ["public_holiday", "adjacent_to_holiday"],
        default="regular_day",
    )
    details["error_direction"] = np.select(
        [details["error_raw_unit"].gt(0), details["error_raw_unit"].lt(0)],
        ["over_prediction", "under_prediction"],
        default="exact",
    )
    details["absolute_percentage_error"] = np.where(
        details["actual_consumption_raw_unit"].ne(0),
        details["absolute_error_raw_unit"]
        / details["actual_consumption_raw_unit"].abs()
        * 100,
        np.nan,
    )
    ranked_actual = details["actual_consumption_raw_unit"].rank(method="first")
    details["actual_consumption_band"] = pd.qcut(
        ranked_actual,
        q=4,
        labels=[
            "lowest_quarter",
            "lower_middle",
            "upper_middle",
            "highest_quarter",
        ],
    ).astype("string")
    return details.sort_values("date").reset_index(drop=True)


def _error_group_metrics(details: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group_type, column in (
        ("calendar_month", "calendar_month"),
        ("month_of_year", "month_of_year"),
        ("season", "season"),
        ("weekday", "weekday"),
        ("holiday_context", "holiday_context"),
        ("actual_consumption_band", "actual_consumption_band"),
    ):
        for group_value, group in details.groupby(
            column,
            observed=True,
            sort=False,
        ):
            actual = group["actual_consumption_raw_unit"].to_numpy(dtype="float64")
            predicted = group["predicted_consumption_raw_unit"].to_numpy(
                dtype="float64"
            )
            rows.append(
                {
                    "group_type": group_type,
                    "group": group_value,
                    "prediction_rows": len(group),
                    **metric_values(actual, predicted),
                }
            )
    return pd.DataFrame(rows)


def _feature_effects(
    estimator,
    predictor_columns: tuple[str, ...],
) -> pd.DataFrame:
    if not hasattr(estimator, "named_steps"):
        return pd.DataFrame(
            columns=["feature", "standardized_coefficient", "absolute_coefficient"]
        )
    trained_model = estimator.steps[-1][1]
    if not hasattr(trained_model, "coef_"):
        return pd.DataFrame(
            columns=["feature", "standardized_coefficient", "absolute_coefficient"]
        )
    coefficients = np.asarray(trained_model.coef_, dtype="float64")
    effects = pd.DataFrame(
        {
            "feature": predictor_columns,
            "standardized_coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients),
        }
    )
    return effects.sort_values("absolute_coefficient", ascending=False).reset_index(
        drop=True
    )


def _validate_weather_alignment(
    baseline: pd.DataFrame,
    weather: pd.DataFrame | None,
) -> pd.DataFrame | None:
    if weather is None or weather.empty:
        return None
    prepared = prepare_training_table(
        weather,
        WEATHER_AUGMENTED_PREDICTOR_COLUMNS,
        "weather-augmented training dataset",
    )
    if not baseline[DATE_COLUMN].equals(prepared[DATE_COLUMN]):
        raise ValueError("Baseline and weather-augmented dates must match exactly")
    if not baseline[TARGET_COLUMN].equals(prepared[TARGET_COLUMN]):
        raise ValueError("Baseline and weather-augmented targets must match exactly")
    return prepared


def evaluate_and_select_model(
    baseline: pd.DataFrame,
    weather_augmented: pd.DataFrame | None = None,
    modeling_config: ModelingConfig = ModelingConfig(),
    nonlinear_config: NonlinearConfig = NonlinearConfig(),
) -> ModelSelectionArtifacts:
    """Select on development folds, audit once on holdout, then fit all rows."""
    baseline_data = prepare_training_table(
        baseline,
        BASELINE_PREDICTOR_COLUMNS,
        "baseline training dataset",
    )
    weather_data = _validate_weather_alignment(baseline_data, weather_augmented)
    candidates = BASE_CANDIDATES + (
        WEATHER_CANDIDATES if weather_data is not None else ()
    )
    windows = build_evaluation_windows(baseline_data[DATE_COLUMN], modeling_config)
    development_windows = windows[:-1]
    final_window = windows[-1]
    prediction_frames = []
    fold_rows = []

    for window in development_windows:
        for spec in candidates:
            frame = (
                weather_data
                if spec.feature_set == "weather_augmented"
                else baseline_data
            )
            predictor_columns = (
                WEATHER_AUGMENTED_PREDICTOR_COLUMNS
                if spec.feature_set == "weather_augmented"
                else BASELINE_PREDICTOR_COLUMNS
            )
            train = frame.iloc[window.train_start : window.train_stop]
            test = frame.iloc[window.test_start : window.test_stop]
            actual = test[TARGET_COLUMN].to_numpy(dtype="float64")
            predicted = _candidate_predictions(
                spec,
                train,
                test,
                predictor_columns,
                modeling_config,
                nonlinear_config,
            )
            prediction_frames.append(
                _prediction_frame(
                    window=window,
                    spec=spec,
                    dates=test[DATE_COLUMN],
                    actual=actual,
                    predicted=predicted,
                )
            )
            fold_rows.append(
                {
                    "window": window.name,
                    "model": spec.model,
                    "feature_set": spec.feature_set,
                    "candidate_role": spec.candidate_role,
                    "training_rows": len(train),
                    "test_rows": len(test),
                    "train_start": train[DATE_COLUMN].iloc[0],
                    "train_end": train[DATE_COLUMN].iloc[-1],
                    "test_start": test[DATE_COLUMN].iloc[0],
                    "test_end": test[DATE_COLUMN].iloc[-1],
                    **metric_values(actual, predicted),
                }
            )

    development_predictions = pd.concat(prediction_frames, ignore_index=True)
    development_summary = _summary_metrics(development_predictions)
    selection_table, selected_spec = _selection_table(
        development_summary,
        candidates,
    )

    development_train = baseline_data.iloc[
        final_window.train_start : final_window.train_stop
    ]
    holdout = baseline_data.iloc[final_window.test_start : final_window.test_stop]
    selected_estimator = _build_estimator(
        selected_spec.model,
        modeling_config,
        nonlinear_config,
    )
    selected_estimator.fit(
        development_train.loc[:, BASELINE_PREDICTOR_COLUMNS],
        development_train[TARGET_COLUMN],
    )
    holdout_actual = holdout[TARGET_COLUMN].to_numpy(dtype="float64")
    selected_holdout_prediction = selected_estimator.predict(
        holdout.loc[:, BASELINE_PREDICTOR_COLUMNS]
    )
    holdout_specs = (
        BASE_CANDIDATES[0],
        selected_spec,
    )
    holdout_values = (
        holdout["consumption_lag_1"].to_numpy(dtype="float64"),
        selected_holdout_prediction,
    )
    holdout_frames = []
    holdout_metric_rows = []
    for spec, predicted in zip(holdout_specs, holdout_values):
        holdout_frames.append(
            _prediction_frame(
                window=final_window,
                spec=spec,
                dates=holdout[DATE_COLUMN],
                actual=holdout_actual,
                predicted=predicted,
            )
        )
        holdout_metric_rows.append(
            {
                "model": spec.model,
                "feature_set": spec.feature_set,
                "candidate_role": spec.candidate_role,
                "training_rows": len(development_train),
                "test_rows": len(holdout),
                "train_start": development_train[DATE_COLUMN].iloc[0],
                "train_end": development_train[DATE_COLUMN].iloc[-1],
                "test_start": holdout[DATE_COLUMN].iloc[0],
                "test_end": holdout[DATE_COLUMN].iloc[-1],
                **metric_values(holdout_actual, predicted),
            }
        )
    holdout_predictions = pd.concat(holdout_frames, ignore_index=True)

    selected_development = development_predictions.loc[
        development_predictions["model"].eq(selected_spec.model)
        & development_predictions["feature_set"].eq(selected_spec.feature_set)
    ].copy()
    error_details = _error_details(selected_development, baseline_data)

    final_estimator = _build_estimator(
        selected_spec.model,
        modeling_config,
        nonlinear_config,
    )
    final_estimator.fit(
        baseline_data.loc[:, BASELINE_PREDICTOR_COLUMNS],
        baseline_data[TARGET_COLUMN],
    )
    feature_origin = baseline_data[DATE_COLUMN].iloc[0] - pd.to_timedelta(
        int(baseline_data["time_index"].iloc[0]),
        unit="D",
    )
    model_payload = {
        "artifact_version": MODEL_ARTIFACT_VERSION,
        "model_name": selected_spec.model,
        "feature_set": selected_spec.feature_set,
        "predictor_columns": list(BASELINE_PREDICTOR_COLUMNS),
        "target_column": TARGET_COLUMN,
        "prediction_horizon_days": 1,
        "forecast_mode": "rolling_one_day_ahead",
        "history_start": feature_origin.date().isoformat(),
        "trained_through": baseline_data[DATE_COLUMN].iloc[-1].date().isoformat(),
        "weather_required": False,
        "scikit_learn_version": sklearn.__version__,
        "estimator": final_estimator,
    }
    selected_development_row = selection_table.loc[
        selection_table["selected_for_holdout"]
    ].iloc[0]
    run_manifest = pd.DataFrame(
        [
            {
                "selection_scope": "twelve_monthly_development_backtests_only",
                "selection_metric": "mae_raw_unit",
                "selected_model": selected_spec.model,
                "selected_feature_set": selected_spec.feature_set,
                "selected_development_mae_raw_unit": selected_development_row[
                    "mae_raw_unit"
                ],
                "holdout_opened_after_selection": True,
                "final_model_training_rows": len(baseline_data),
                "final_model_trained_through": baseline_data[DATE_COLUMN].iloc[-1],
                "prediction_horizon_days": 1,
                "weather_allowed_for_selection": False,
                "hist_gradient_learning_rate": nonlinear_config.learning_rate,
                "hist_gradient_max_iter": nonlinear_config.max_iter,
                "hist_gradient_max_leaf_nodes": nonlinear_config.max_leaf_nodes,
                "hist_gradient_min_samples_leaf": nonlinear_config.min_samples_leaf,
                "hist_gradient_l2_regularization": nonlinear_config.l2_regularization,
                "hist_gradient_early_stopping": False,
                "hist_gradient_random_state": nonlinear_config.random_state,
                "scikit_learn_version": sklearn.__version__,
            }
        ]
    )
    return ModelSelectionArtifacts(
        development_predictions=development_predictions,
        development_fold_metrics=pd.DataFrame(fold_rows),
        development_summary_metrics=development_summary,
        selection_table=selection_table,
        holdout_predictions=holdout_predictions,
        holdout_metrics=pd.DataFrame(holdout_metric_rows),
        error_details=error_details,
        error_group_metrics=_error_group_metrics(error_details),
        largest_errors=error_details.nlargest(15, "absolute_error_raw_unit").reset_index(
            drop=True
        ),
        feature_effects=_feature_effects(final_estimator, BASELINE_PREDICTOR_COLUMNS),
        run_manifest=run_manifest,
        model_payload=model_payload,
    )


def write_model_selection_artifacts(
    artifacts: ModelSelectionArtifacts,
    artifact_dir: Path,
) -> None:
    """Write complete aggregate selection evidence and the fitted model."""
    artifact_dir = Path(artifact_dir)
    model_dir = artifact_dir / "model"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "development_predictions.csv": artifacts.development_predictions,
        "development_fold_metrics.csv": artifacts.development_fold_metrics,
        "development_summary_metrics.csv": artifacts.development_summary_metrics,
        "selection_table.csv": artifacts.selection_table,
        "holdout_predictions.csv": artifacts.holdout_predictions,
        "holdout_metrics.csv": artifacts.holdout_metrics,
        "error_details.csv": artifacts.error_details,
        "error_group_metrics.csv": artifacts.error_group_metrics,
        "largest_errors.csv": artifacts.largest_errors,
        "selected_model_feature_effects.csv": artifacts.feature_effects,
        "run_manifest.csv": artifacts.run_manifest,
    }
    for filename, frame in outputs.items():
        frame.to_csv(artifact_dir / filename, index=False, date_format="%Y-%m-%d")
    joblib.dump(
        artifacts.model_payload,
        model_dir / SELECTED_MODEL_FILENAME,
    )


def load_model_payload(model_path: Path) -> dict[str, object]:
    """Load and validate a trusted model artifact produced by this project."""
    payload = joblib.load(model_path)
    required = {
        "artifact_version",
        "model_name",
        "feature_set",
        "predictor_columns",
        "target_column",
        "prediction_horizon_days",
        "history_start",
        "trained_through",
        "weather_required",
        "estimator",
    }
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("Model artifact does not match the supported contract")
    if payload["artifact_version"] != MODEL_ARTIFACT_VERSION:
        raise ValueError("Model artifact version is not supported")
    if tuple(payload["predictor_columns"]) != BASELINE_PREDICTOR_COLUMNS:
        raise ValueError("Model artifact predictor contract does not match the code")
    if payload["weather_required"]:
        raise ValueError("The operational prediction command does not accept weather")
    return payload
