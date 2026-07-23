import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from energy_analysis.forecasting import BASELINE_PREDICTOR_COLUMNS
from energy_analysis.prediction import predict_next_day


def sample_daily_history(periods: int = 60) -> pd.DataFrame:
    rows = np.arange(periods, dtype="float64")
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=periods, freq="D"),
            "total_consumption_raw_unit": 1_000 + rows * 5,
            "raw_reporting_consumers": 100 + rows,
            "negative_delta_count": 0,
            "duplicate_key_rows": 0,
            "long_gap_gt_7_count": 0,
            "low_reporting_coverage_flag": False,
        }
    )


def complete_holidays_2024() -> pd.DataFrame:
    keys = [
        "new_year",
        "international_womens_day",
        "navruz",
        "eid_al_fitr",
        "memory_and_honor_day",
        "eid_al_adha",
        "independence_day",
        "teachers_and_mentors_day",
        "constitution_day",
    ]
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=len(keys), freq="30D"),
            "holiday_key": keys,
            "holiday_name": [key.replace("_", " ").title() for key in keys],
            "holiday_type": [
                "religious_variable_date" if key.startswith("eid_") else "fixed_date"
                for key in keys
            ],
            "source_url": [f"https://example.test/{key}" for key in keys],
        }
    )


def sample_model_payload(daily: pd.DataFrame) -> dict[str, object]:
    estimator = DummyRegressor(strategy="constant", constant=1_234.0)
    estimator.fit(np.zeros((1, len(BASELINE_PREDICTOR_COLUMNS))), [1_234.0])
    return {
        "artifact_version": 1,
        "model_name": "linear_regression",
        "feature_set": "baseline",
        "predictor_columns": list(BASELINE_PREDICTOR_COLUMNS),
        "target_column": "total_consumption_raw_unit",
        "prediction_horizon_days": 1,
        "forecast_mode": "rolling_one_day_ahead",
        "history_start": daily["date"].min().date().isoformat(),
        "trained_through": daily["date"].max().date().isoformat(),
        "weather_required": False,
        "estimator": estimator,
    }


def test_prediction_uses_next_calendar_day_and_has_no_actual_target() -> None:
    daily = sample_daily_history()

    prediction = predict_next_day(
        sample_model_payload(daily),
        daily,
        complete_holidays_2024(),
    )

    assert prediction.loc[0, "prediction_date"] == (
        daily["date"].max() + pd.Timedelta(days=1)
    )
    assert prediction.loc[0, "predicted_consumption_raw_unit"] == 1_234.0
    assert prediction.loc[0, "verification_status"] == "unverified_no_actual_target"
    assert "actual_consumption_raw_unit" not in prediction.columns


def test_prediction_rejects_history_before_model_training_cutoff() -> None:
    daily = sample_daily_history()
    payload = sample_model_payload(daily)

    with pytest.raises(ValueError, match="ends before the model training cutoff"):
        predict_next_day(payload, daily.iloc[:-1], complete_holidays_2024())
