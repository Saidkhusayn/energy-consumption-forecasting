"""Operational one-day-ahead prediction with the selected weather-free model."""

from pathlib import Path

import numpy as np
import pandas as pd

from .forecasting import (
    BASELINE_PREDICTOR_COLUMNS,
    DATE_COLUMN,
    build_next_day_baseline_features,
)
from .model_selection import load_model_payload


def predict_next_day(
    model_payload: dict[str, object],
    daily_history: pd.DataFrame,
    holidays: pd.DataFrame,
) -> pd.DataFrame:
    """Predict the day after the latest completed daily record."""
    try:
        dates = pd.to_datetime(daily_history[DATE_COLUMN], errors="raise")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Daily history must contain valid dates") from exc
    if dates.empty:
        raise ValueError("Daily history must not be empty")
    history_start = pd.Timestamp(str(model_payload["history_start"]))
    trained_through = pd.Timestamp(str(model_payload["trained_through"]))
    if dates.min().normalize() != history_start:
        raise ValueError(
            f"Daily history must begin on {history_start.date().isoformat()}"
        )
    if dates.max().normalize() < trained_through:
        raise ValueError(
            "Daily history ends before the model training cutoff; use the complete "
            "approved history"
        )

    features = build_next_day_baseline_features(daily_history, holidays)
    predictor_columns = tuple(model_payload["predictor_columns"])
    if predictor_columns != BASELINE_PREDICTOR_COLUMNS:
        raise ValueError("Loaded model uses an incompatible predictor contract")
    predicted = np.asarray(
        model_payload["estimator"].predict(features.loc[:, predictor_columns]),
        dtype="float64",
    )
    if predicted.shape != (1,) or not np.isfinite(predicted).all():
        raise ValueError("Model must produce one finite next-day prediction")
    history_end = dates.max().normalize()
    return pd.DataFrame(
        [
            {
                "prediction_date": features[DATE_COLUMN].iloc[0],
                "history_available_through": history_end,
                "model_trained_through": trained_through,
                "model_name": model_payload["model_name"],
                "feature_set": model_payload["feature_set"],
                "prediction_horizon_days": model_payload[
                    "prediction_horizon_days"
                ],
                "predicted_consumption_raw_unit": predicted[0],
                "verification_status": "unverified_no_actual_target",
            }
        ]
    )


def load_and_predict_next_day(
    model_path: Path,
    daily_history: pd.DataFrame,
    holidays: pd.DataFrame,
) -> pd.DataFrame:
    """Load a trusted project model and create its next-day prediction."""
    return predict_next_day(
        load_model_payload(model_path),
        daily_history,
        holidays,
    )


def write_prediction(prediction: pd.DataFrame, output_path: Path) -> None:
    """Write one auditable next-day prediction row."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction.to_csv(output_path, index=False, date_format="%Y-%m-%d")
