"""Project paths shared by scripts and notebooks."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REFERENCE_DATA_DIR = DATA_DIR / "reference"
PUBLIC_HOLIDAYS_FILE = (
    REFERENCE_DATA_DIR / "uzbekistan_public_holidays_2022_2025.csv"
)
FIGURES_DIR = PROJECT_ROOT / "notebooks" / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELING_REPORT_DIR = REPORTS_DIR / "generated" / "baseline-modeling"
MODELING_ARTIFACTS_DIR = MODELING_REPORT_DIR / "artifacts"
MODEL_SELECTION_REPORT_DIR = REPORTS_DIR / "generated" / "model-selection"
MODEL_SELECTION_ARTIFACTS_DIR = MODEL_SELECTION_REPORT_DIR / "artifacts"
STRONGER_MODEL_REPORT_DIR = REPORTS_DIR / "generated" / "stronger-modeling"
STRONGER_MODEL_ARTIFACTS_DIR = STRONGER_MODEL_REPORT_DIR / "artifacts"
CLASSICAL_MULTI_HORIZON_REPORT_DIR = (
    REPORTS_DIR / "generated" / "classical-multi-horizon"
)
GROUP_FORECASTING_REPORT_DIR = (
    REPORTS_DIR / "generated" / "group-forecasting"
)
TREND_RESIDUAL_BOOSTING_REPORT_DIR = (
    REPORTS_DIR / "generated" / "trend-residual-boosting"
)
SELECTED_MODEL_FILE = (
    STRONGER_MODEL_ARTIFACTS_DIR / "model" / "selected_model.joblib"
)
NEXT_DAY_PREDICTION_FILE = (
    STRONGER_MODEL_REPORT_DIR / "predictions" / "next_day_prediction.csv"
)
