"""Diagnostics, acceptance rules, and metadata for stronger-model evaluation."""

from dataclasses import asdict
from hashlib import sha256
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import sklearn

from .forecasting import BASELINE_PREDICTOR_COLUMNS, DATE_COLUMN, TARGET_COLUMN
from .model_selection import MODEL_ARTIFACT_VERSION
from .modeling import metric_values

if TYPE_CHECKING:
    from .stronger_modeling import GradientBoostingConfig, StrongerModelConfig


CHALLENGER_MODEL_NAME = "gradient_boosting_nested"
LINEAR_MODEL_NAME = "linear_regression"


def season_from_month(month: pd.Series) -> pd.Series:
    """Map month numbers to the four project seasons."""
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


def build_context_details(
    challenger_predictions: pd.DataFrame,
    baseline_data: pd.DataFrame,
) -> pd.DataFrame:
    """Add calendar, holiday, reporting, and demand context to errors."""
    context_columns = [
        DATE_COLUMN,
        "is_public_holiday",
        "is_day_before_public_holiday",
        "is_day_after_public_holiday",
        "reporting_consumers_lag_1",
    ]
    context = baseline_data.loc[:, context_columns].copy()
    context[DATE_COLUMN] = pd.to_datetime(context[DATE_COLUMN])
    details = challenger_predictions.copy()
    details["date"] = pd.to_datetime(details["date"])
    details = details.merge(context, on="date", how="left", validate="many_to_one")
    dates = details["date"]
    details["calendar_month"] = dates.dt.to_period("M").astype(str)
    details["season"] = season_from_month(dates.dt.month)
    details["weekday"] = dates.dt.day_name()
    adjacent = details[
        ["is_day_before_public_holiday", "is_day_after_public_holiday"]
    ].any(axis=1)
    details["holiday_context"] = np.select(
        [details["is_public_holiday"].astype(bool), adjacent],
        ["public_holiday", "adjacent_to_holiday"],
        default="regular_day",
    )
    reporting_cutoff = baseline_data["reporting_consumers_lag_1"].quantile(0.25)
    details["prior_day_reporting_band"] = np.where(
        details["reporting_consumers_lag_1"] <= reporting_cutoff,
        "lowest_quarter",
        "typical_or_high",
    )
    ranked_actual = details["actual_consumption_raw_unit"].rank(method="first")
    details["actual_consumption_band"] = pd.qcut(
        ranked_actual,
        4,
        labels=[
            "lowest_quarter",
            "lower_middle",
            "upper_middle",
            "highest_quarter",
        ],
    ).astype("string")
    details["error_direction"] = np.where(
        details["error_raw_unit"] >= 0,
        "over_prediction",
        "under_prediction",
    )
    return details


def build_context_metrics(details: pd.DataFrame) -> pd.DataFrame:
    """Summarize challenger errors across presentation contexts."""
    rows = []
    for group_type in (
        "calendar_month",
        "season",
        "weekday",
        "holiday_context",
        "prior_day_reporting_band",
        "actual_consumption_band",
    ):
        for value, group in details.groupby(group_type, observed=True, sort=False):
            rows.append(
                {
                    "group_type": group_type,
                    "group": value,
                    "prediction_rows": len(group),
                    **metric_values(
                        group["actual_consumption_raw_unit"].to_numpy(
                            dtype="float64"
                        ),
                        group["predicted_consumption_raw_unit"].to_numpy(
                            dtype="float64"
                        ),
                    ),
                }
            )
    return pd.DataFrame(rows)


def pooled_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate pooled development metrics for every compared model."""
    rows = []
    for model, group in predictions.groupby("model", sort=False):
        actual = group["actual_consumption_raw_unit"].to_numpy(dtype="float64")
        predicted = group["predicted_consumption_raw_unit"].to_numpy(
            dtype="float64"
        )
        rows.append(
            {
                "model": model,
                "windows": group["window"].nunique(),
                "prediction_rows": len(group),
                **metric_values(actual, predicted),
            }
        )
    return pd.DataFrame(rows).sort_values("mae_raw_unit").reset_index(drop=True)


def build_acceptance_table(
    predictions: pd.DataFrame,
    config: "StrongerModelConfig",
    deterministic: bool,
) -> pd.DataFrame:
    """Apply every predeclared development acceptance rule."""
    comparison = pooled_comparison(predictions)
    challenger = comparison.loc[comparison["model"].eq(CHALLENGER_MODEL_NAME)].iloc[0]
    linear = comparison.loc[comparison["model"].eq(LINEAR_MODEL_NAME)].iloc[0]
    previous_day = comparison.loc[
        comparison["model"].eq("naive_previous_day")
    ].iloc[0]
    improvement = 1 - challenger["mae_raw_unit"] / linear["mae_raw_unit"]

    monthly = predictions.copy()
    monthly["month"] = pd.to_datetime(monthly["date"]).dt.to_period("M").astype(str)
    monthly_rows = []
    for (month, model), group in monthly.groupby(["month", "model"]):
        monthly_rows.append(
            {
                "month": month,
                "model": model,
                "mae": group["absolute_error_raw_unit"].mean(),
            }
        )
    monthly_metrics = pd.DataFrame(monthly_rows).pivot(
        index="month", columns="model", values="mae"
    )
    monthly_wins = int(
        (
            monthly_metrics[CHALLENGER_MODEL_NAME]
            < monthly_metrics[LINEAR_MODEL_NAME]
        ).sum()
    )

    seasonal = predictions.loc[
        predictions["model"].isin([CHALLENGER_MODEL_NAME, LINEAR_MODEL_NAME])
    ].copy()
    seasonal["season"] = season_from_month(
        pd.to_datetime(seasonal["date"]).dt.month
    )
    seasonal_mae = seasonal.groupby(["season", "model"])[
        "absolute_error_raw_unit"
    ].mean().unstack()
    worst_season_regression = float(
        (
            seasonal_mae[CHALLENGER_MODEL_NAME]
            / seasonal_mae[LINEAR_MODEL_NAME]
            - 1
        ).max()
    )
    valid_predictions = predictions.loc[
        predictions["model"].eq(CHALLENGER_MODEL_NAME),
        "predicted_consumption_raw_unit",
    ].to_numpy(dtype="float64")
    finite_nonnegative = bool(
        np.isfinite(valid_predictions).all() and (valid_predictions >= 0).all()
    )
    bias_increase = abs(challenger["mean_error_raw_unit"]) - abs(
        linear["mean_error_raw_unit"]
    )
    rows = [
        (
            "mae_improvement_vs_linear",
            f">= {config.minimum_mae_improvement_fraction:.1%}",
            f"{improvement:.3%}",
            improvement >= config.minimum_mae_improvement_fraction,
        ),
        (
            "mae_better_than_previous_day",
            "challenger MAE < previous-day MAE",
            f"{challenger['mae_raw_unit']:.6f} < {previous_day['mae_raw_unit']:.6f}",
            challenger["mae_raw_unit"] < previous_day["mae_raw_unit"],
        ),
        (
            "monthly_wins_vs_linear",
            f">= {config.minimum_monthly_wins} of 12",
            str(monthly_wins),
            monthly_wins >= config.minimum_monthly_wins,
        ),
        (
            "worst_season_regression",
            f"<= {config.maximum_season_regression_fraction:.1%}",
            f"{worst_season_regression:.3%}",
            worst_season_regression <= config.maximum_season_regression_fraction,
        ),
        (
            "absolute_bias_increase",
            f"<= {config.maximum_absolute_bias_increase_raw_unit:.0f}",
            f"{bias_increase:.6f}",
            bias_increase <= config.maximum_absolute_bias_increase_raw_unit,
        ),
        (
            "finite_nonnegative_predictions",
            "all predictions finite and >= 0",
            str(finite_nonnegative),
            finite_nonnegative,
        ),
        (
            "fixed_seed_determinism",
            "identical repeated predictions",
            str(deterministic),
            deterministic,
        ),
    ]
    decision = pd.DataFrame(rows, columns=["rule", "threshold", "observed", "passed"])
    decision["development_accepted"] = bool(decision["passed"].all())
    return decision


def block_bootstrap_interval(
    predictions: pd.DataFrame,
    config: "StrongerModelConfig",
) -> pd.DataFrame:
    """Estimate uncertainty in paired MAE difference with seven-day blocks."""
    paired = predictions.loc[
        predictions["model"].isin([CHALLENGER_MODEL_NAME, LINEAR_MODEL_NAME])
    ].pivot(
        index="date",
        columns="model",
        values="absolute_error_raw_unit",
    )
    differences = (
        paired[CHALLENGER_MODEL_NAME] - paired[LINEAR_MODEL_NAME]
    ).to_numpy(dtype="float64")
    rng = np.random.default_rng(config.random_state)
    block_starts = np.arange(max(1, len(differences) - config.bootstrap_block_days + 1))
    sampled_means = np.empty(config.bootstrap_iterations, dtype="float64")
    blocks_needed = int(np.ceil(len(differences) / config.bootstrap_block_days))
    for index in range(config.bootstrap_iterations):
        starts = rng.choice(block_starts, size=blocks_needed, replace=True)
        sample = np.concatenate(
            [
                differences[start : start + config.bootstrap_block_days]
                for start in starts
            ]
        )[: len(differences)]
        sampled_means[index] = sample.mean()
    lower, upper = np.quantile(sampled_means, [0.025, 0.975])
    return pd.DataFrame(
        [
            {
                "comparison": "challenger_mae_minus_linear_mae",
                "observed_difference_raw_unit": differences.mean(),
                "ci_lower_raw_unit": lower,
                "ci_upper_raw_unit": upper,
                "confidence_level": 0.95,
                "block_days": config.bootstrap_block_days,
                "iterations": config.bootstrap_iterations,
                "interpretation": (
                    "negative_favors_challenger_positive_favors_linear"
                ),
            }
        ]
    )


def build_model_payload(
    *,
    estimator: object,
    model_name: str,
    baseline_data: pd.DataFrame,
    selected_config: "GradientBoostingConfig | None",
    development_accepted: bool,
    holdout_safety_passed: bool,
) -> dict[str, object]:
    """Build a validated inference payload with auditable model metadata."""
    feature_origin = baseline_data[DATE_COLUMN].iloc[0] - pd.to_timedelta(
        int(baseline_data["time_index"].iloc[0]), unit="D"
    )
    predictor_hash = sha256(
        "\n".join(BASELINE_PREDICTOR_COLUMNS).encode("utf-8")
    ).hexdigest()
    return {
        "artifact_version": MODEL_ARTIFACT_VERSION,
        "model_name": model_name,
        "estimator_class": estimator.__class__.__name__,
        "feature_set": "baseline",
        "predictor_columns": list(BASELINE_PREDICTOR_COLUMNS),
        "predictor_contract_sha256": predictor_hash,
        "target_column": TARGET_COLUMN,
        "prediction_horizon_days": 1,
        "forecast_mode": "rolling_one_day_ahead",
        "history_start": feature_origin.date().isoformat(),
        "training_start": baseline_data[DATE_COLUMN].iloc[0].date().isoformat(),
        "trained_through": baseline_data[DATE_COLUMN].iloc[-1].date().isoformat(),
        "training_rows": len(baseline_data),
        "weather_required": False,
        "selection_process": "nested_development_months_then_reused_holdout_audit",
        "development_accepted": development_accepted,
        "holdout_safety_passed": holdout_safety_passed,
        "challenger_config": (
            asdict(selected_config) if selected_config is not None else None
        ),
        "scikit_learn_version": sklearn.__version__,
        "estimator": estimator,
    }
