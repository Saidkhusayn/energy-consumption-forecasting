"""Plain-language tables and figures for controlled model selection."""

import os
import tempfile
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    mpl_config_dir = Path(tempfile.gettempdir()) / "energy_model_selection_matplotlib"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .model_selection import ModelSelectionArtifacts
from .modeling import metric_values


MODEL_LABELS = {
    ("naive_previous_day", "persistence"): "Previous day",
    ("naive_previous_week", "persistence"): "Previous week",
    ("linear_regression", "baseline"): "Linear - operational features",
    ("ridge_regression", "baseline"): "Ridge - operational features",
    ("hist_gradient_boosting", "baseline"): "Gradient boosting - operational features",
    ("linear_regression", "weather_augmented"): "Linear - historical weather",
    ("ridge_regression", "weather_augmented"): "Ridge - historical weather",
    ("hist_gradient_boosting", "weather_augmented"): "Gradient boosting - historical weather",
}
ROLE_COLORS = {
    "benchmark": "#6B7280",
    "operational_candidate": "#2563EB",
    "research_candidate": "#D97706",
}


def _label(model: str, feature_set: str) -> str:
    return MODEL_LABELS.get((model, feature_set), f"{model} - {feature_set}")


def _selected_row(artifacts: ModelSelectionArtifacts) -> pd.Series:
    return artifacts.selection_table.loc[
        artifacts.selection_table["selected_for_holdout"]
    ].iloc[0]


def _friendly_selection_table(artifacts: ModelSelectionArtifacts) -> pd.DataFrame:
    table = artifacts.selection_table.copy()
    table["model_name"] = [
        _label(model, feature_set)
        for model, feature_set in zip(table["model"], table["feature_set"])
    ]
    table["development_mae_million"] = table["mae_raw_unit"] / 1_000_000
    return table.loc[
        :,
        [
            "model_name",
            "candidate_role",
            "selection_eligible",
            "development_mae_rank",
            "selected_for_holdout",
            "development_mae_million",
            "wape_pct",
            "r2",
            "selection_note",
        ],
    ]


def _save_development_comparison(
    artifacts: ModelSelectionArtifacts,
    path: Path,
) -> None:
    chart = artifacts.selection_table.copy()
    chart["label"] = [
        _label(model, feature_set)
        for model, feature_set in zip(chart["model"], chart["feature_set"])
    ]
    chart["mae_million"] = chart["mae_raw_unit"] / 1_000_000
    chart = chart.sort_values("mae_million", ascending=False)
    colors = [ROLE_COLORS[role] for role in chart["candidate_role"]]
    selected = chart["selected_for_holdout"].astype(bool).to_numpy()
    colors = [
        "#15803D" if is_selected else color
        for color, is_selected in zip(colors, selected)
    ]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    bars = ax.barh(chart["label"], chart["mae_million"], color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_title("Development Backtests: Daily Error by Candidate")
    ax.set_xlabel("MAE (million raw units) - lower is better")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(0, chart["mae_million"].max() * 1.15)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _monthly_mae(predictions: pd.DataFrame) -> pd.DataFrame:
    working = predictions.copy()
    working["month"] = pd.to_datetime(working["date"]).dt.strftime("%Y-%m")
    rows = []
    for (month, model, feature_set), group in working.groupby(
        ["month", "model", "feature_set"],
        sort=False,
    ):
        metrics = metric_values(
            group["actual_consumption_raw_unit"].to_numpy(dtype="float64"),
            group["predicted_consumption_raw_unit"].to_numpy(dtype="float64"),
        )
        rows.append(
            {
                "month": month,
                "model": model,
                "feature_set": feature_set,
                "mae_million": metrics["mae_raw_unit"] / 1_000_000,
            }
        )
    return pd.DataFrame(rows)


def _save_monthly_comparison(
    artifacts: ModelSelectionArtifacts,
    path: Path,
) -> None:
    monthly = _monthly_mae(artifacts.development_predictions)
    pairs = [
        ("naive_previous_day", "persistence"),
        ("linear_regression", "baseline"),
        ("hist_gradient_boosting", "baseline"),
    ]
    if monthly["feature_set"].eq("weather_augmented").any():
        pairs.append(("linear_regression", "weather_augmented"))
    colors = ["#6B7280", "#2563EB", "#15803D", "#D97706"]

    fig, ax = plt.subplots(figsize=(12, 5.8))
    for (model, feature_set), color in zip(pairs, colors):
        series = monthly.loc[
            monthly["model"].eq(model)
            & monthly["feature_set"].eq(feature_set)
        ].sort_values("month")
        if series.empty:
            continue
        ax.plot(
            series["month"],
            series["mae_million"],
            marker="o",
            linewidth=2,
            label=_label(model, feature_set),
            color=color,
        )
    ax.set_title("Daily Forecast Error Across Development Months")
    ax.set_xlabel("Evaluation month")
    ax.set_ylabel("MAE (million raw units) - lower is better")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_largest_errors(artifacts: ModelSelectionArtifacts, path: Path) -> None:
    chart = artifacts.largest_errors.head(10).copy().sort_values(
        "absolute_error_raw_unit"
    )
    chart["date_label"] = pd.to_datetime(chart["date"]).dt.strftime("%Y-%m-%d")
    chart["absolute_error_million"] = chart["absolute_error_raw_unit"] / 1_000_000
    colors = np.where(
        chart["error_direction"].eq("under_prediction"),
        "#DC2626",
        "#2563EB",
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        chart["date_label"],
        chart["absolute_error_million"],
        color=colors,
    )
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_title("Largest Development-Backtest Errors")
    ax.set_xlabel("Absolute error (million raw units)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(0, chart["absolute_error_million"].max() * 1.15)
    ax.legend(
        handles=[
            Patch(color="#2563EB", label="Over-prediction"),
            Patch(color="#DC2626", label="Under-prediction"),
        ],
        frameon=False,
        loc="lower right",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_error_by_season(artifacts: ModelSelectionArtifacts, path: Path) -> None:
    chart = artifacts.error_group_metrics.loc[
        artifacts.error_group_metrics["group_type"].eq("season")
    ].copy()
    chart["mae_million"] = chart["mae_raw_unit"] / 1_000_000
    chart["group"] = pd.Categorical(
        chart["group"],
        categories=["winter", "spring", "summer", "autumn"],
        ordered=True,
    )
    chart = chart.sort_values("group")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(chart["group"].astype(str), chart["mae_million"], color="#2563EB")
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_title("Selected Model Error by Season")
    ax.set_xlabel("Season")
    ax.set_ylabel("MAE (million raw units) - lower is better")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_holdout_audit(artifacts: ModelSelectionArtifacts, path: Path) -> None:
    selected = _selected_row(artifacts)
    predictions = artifacts.holdout_predictions.copy()
    predictions["date"] = pd.to_datetime(predictions["date"])
    selected_predictions = predictions.loc[
        predictions["model"].eq(selected["model"])
        & predictions["feature_set"].eq(selected["feature_set"])
    ].sort_values("date")
    selected_predictions["actual_7d"] = selected_predictions[
        "actual_consumption_raw_unit"
    ].rolling(7).mean()
    selected_predictions["predicted_7d"] = selected_predictions[
        "predicted_consumption_raw_unit"
    ].rolling(7).mean()

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(
        selected_predictions["date"],
        selected_predictions["actual_7d"] / 1_000_000,
        color="#111827",
        linewidth=2.4,
        label="Actual consumption",
    )
    ax.plot(
        selected_predictions["date"],
        selected_predictions["predicted_7d"] / 1_000_000,
        color="#2563EB",
        linewidth=2,
        label=_label(str(selected["model"]), str(selected["feature_set"])),
    )
    ax.set_title("One-Time Final Holdout Audit (7-Day Average)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Consumption (million raw units)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _markdown_table(frame: pd.DataFrame) -> str:
    headers = frame.columns.tolist()
    rows = ["| " + " | ".join(headers) + " |"]
    rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for values in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(str(value) for value in values) + " |")
    return "\n".join(rows)


def _executive_summary(artifacts: ModelSelectionArtifacts) -> str:
    selected = _selected_row(artifacts)
    nonlinear = artifacts.selection_table.loc[
        artifacts.selection_table["model"].eq("hist_gradient_boosting")
        & artifacts.selection_table["feature_set"].eq("baseline")
    ].iloc[0]
    benchmark = artifacts.selection_table.loc[
        artifacts.selection_table["model"].eq("naive_previous_day")
    ].iloc[0]
    selected_holdout = artifacts.holdout_metrics.loc[
        artifacts.holdout_metrics["model"].eq(selected["model"])
        & artifacts.holdout_metrics["feature_set"].eq(selected["feature_set"])
    ].iloc[0]
    benchmark_holdout = artifacts.holdout_metrics.loc[
        artifacts.holdout_metrics["model"].eq("naive_previous_day")
    ].iloc[0]
    nonlinear_difference = (
        nonlinear["mae_raw_unit"] / selected["mae_raw_unit"] - 1
    ) * 100
    development_improvement = (
        1 - selected["mae_raw_unit"] / benchmark["mae_raw_unit"]
    ) * 100
    holdout_improvement = (
        1 - selected_holdout["mae_raw_unit"] / benchmark_holdout["mae_raw_unit"]
    ) * 100
    largest = artifacts.largest_errors.iloc[0]
    season_metrics = artifacts.error_group_metrics.loc[
        artifacts.error_group_metrics["group_type"].eq("season")
    ]
    hardest_season = season_metrics.loc[season_metrics["mae_raw_unit"].idxmax()]
    weather_rows = artifacts.selection_table.loc[
        artifacts.selection_table["feature_set"].eq("weather_augmented")
    ]
    weather_text = ""
    if not weather_rows.empty:
        best_weather = weather_rows.loc[weather_rows["mae_raw_unit"].idxmin()]
        weather_text = f"""
- The best historical-weather research result was **{_label(str(best_weather['model']), str(best_weather['feature_set']))}** at **{best_weather['mae_raw_unit'] / 1_000_000:.3f} million MAE**. It was not eligible because its operational data timing is unconfirmed.
"""

    result_table = pd.DataFrame(
        [
            {
                "Evaluation": "Development backtests",
                "Model": _label(
                    str(selected["model"]),
                    str(selected["feature_set"]),
                ),
                "MAE": f"{selected['mae_raw_unit'] / 1_000_000:.3f} million",
                "WAPE": f"{selected['wape_pct']:.2f}%",
            },
            {
                "Evaluation": "Final holdout",
                "Model": _label(
                    str(selected["model"]),
                    str(selected["feature_set"]),
                ),
                "MAE": f"{selected_holdout['mae_raw_unit'] / 1_000_000:.3f} million",
                "WAPE": f"{selected_holdout['wape_pct']:.2f}%",
            },
        ]
    )
    return f"""# Model Selection and Operational Readiness

## Decision

The selected operational model is **{_label(str(selected['model']), str(selected['feature_set']))}**. Selection used pooled MAE from the twelve development-month backtests only. The final holdout was opened after this choice and was not used to choose or tune the model.

{_markdown_table(result_table)}

## Why This Model Was Selected

- It improved development MAE by **{development_improvement:.1f}%** over the previous-day benchmark.
- The fixed nonlinear gradient-boosting candidate had **{nonlinear_difference:.1f}% higher MAE**, so added complexity did not improve this dataset.
- On the one-time final holdout audit, the selected model improved MAE by **{holdout_improvement:.1f}%** over the previous-day benchmark.
{weather_text}
## Error Analysis

- The hardest development season was **{hardest_season['group']}**, with MAE of **{hardest_season['mae_raw_unit'] / 1_000_000:.3f} million raw units**.
- The largest individual development error occurred on **{pd.Timestamp(largest['date']).date()}** and was **{largest['absolute_error_raw_unit'] / 1_000_000:.3f} million raw units**.
- Large errors are diagnostic observations, not automatically data-quality failures. Their dates and context are preserved in `artifacts/largest_errors.csv`.
- Standardized linear coefficients in `artifacts/selected_model_feature_effects.csv` show how the fitted model uses features. They are associations, not proof that a feature causes consumption to change.

## Operational Forecast Contract

1. **Target:** total system consumption for the next calendar day.
2. **Issue time:** after the previous day's consumption and reporting counts are finalized.
3. **Required history:** complete daily records from 2022-01-01 through the issue date.
4. **Known future information:** calendar and reviewed public-holiday flags.
5. **Weather:** excluded from the deployed model until release timing or archived forecasts are documented.
6. **Output:** one prediction in unconfirmed raw meter units.

The final fitted model uses every eligible target row through 2024-12-31. The generated 2025-01-01 prediction cannot be scored until an actual target is available.

## Files

- `artifacts/`: full development predictions, fold metrics, selection evidence, holdout audit, error analysis, feature effects, manifest, and fitted model.
- `tables/`: simplified presentation tables.
- `figures/`: five presentation-ready charts.
- `predictions/next_day_prediction.csv`: unverified next-day forecast created by `energy-predict-next-day`.

Never load an untrusted `.joblib` file. Only use the model artifact generated by this repository.
"""


def write_model_selection_report(
    artifacts: ModelSelectionArtifacts,
    report_dir: Path,
) -> None:
    """Write tracked nontechnical tables, charts, and decision summary."""
    report_dir = Path(report_dir)
    tables_dir = report_dir / "tables"
    figures_dir = report_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _friendly_selection_table(artifacts).to_csv(
        tables_dir / "development_model_comparison.csv",
        index=False,
    )
    artifacts.largest_errors.to_csv(
        tables_dir / "largest_development_errors.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    artifacts.error_group_metrics.to_csv(
        tables_dir / "error_by_context.csv",
        index=False,
    )
    artifacts.holdout_metrics.to_csv(
        tables_dir / "final_holdout_audit.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    artifacts.feature_effects.head(15).to_csv(
        tables_dir / "top_selected_model_effects.csv",
        index=False,
    )

    _save_development_comparison(
        artifacts,
        figures_dir / "01_development_model_comparison.png",
    )
    _save_monthly_comparison(
        artifacts,
        figures_dir / "02_monthly_candidate_performance.png",
    )
    _save_largest_errors(
        artifacts,
        figures_dir / "03_largest_development_errors.png",
    )
    _save_error_by_season(
        artifacts,
        figures_dir / "04_selected_model_error_by_season.png",
    )
    _save_holdout_audit(
        artifacts,
        figures_dir / "05_final_holdout_audit.png",
    )
    (report_dir / "executive-summary.md").write_text(
        _executive_summary(artifacts),
        encoding="utf-8",
    )
