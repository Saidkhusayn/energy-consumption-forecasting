"""Presentation-ready reporting for baseline model evaluation artifacts."""

import os
import tempfile
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    mpl_config_dir = Path(tempfile.gettempdir()) / "energy_model_reporting_matplotlib"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .modeling import ModelingArtifacts


MODEL_LABELS = {
    ("naive_previous_day", "persistence"): "Previous day",
    ("naive_previous_week", "persistence"): "Previous week",
    ("linear_regression", "baseline"): "Linear - baseline",
    ("ridge_regression", "baseline"): "Ridge - baseline",
    ("linear_regression", "weather_augmented"): "Linear - historical weather",
    ("ridge_regression", "weather_augmented"): "Ridge - historical weather",
}
MODEL_COLORS = {
    "Previous day": "#6B7280",
    "Previous week": "#9CA3AF",
    "Linear - baseline": "#2563EB",
    "Ridge - baseline": "#0F766E",
    "Linear - historical weather": "#D97706",
    "Ridge - historical weather": "#B45309",
}


def _model_label(model: str, feature_set: str) -> str:
    return MODEL_LABELS.get((model, feature_set), f"{model} - {feature_set}")


def _friendly_summary(summary_metrics: pd.DataFrame) -> pd.DataFrame:
    result = summary_metrics.copy()
    result["evaluation"] = result["evaluation_scope"].map(
        {
            "seasonal_backtest": "12-month backtest",
            "final_holdout": "Final 20% holdout",
        }
    ).fillna(result["evaluation_scope"])
    result["model_name"] = [
        _model_label(model, feature_set)
        for model, feature_set in zip(result["model"], result["feature_set"])
    ]
    result["mae_million_raw_units"] = result["mae_raw_unit"] / 1_000_000
    result["rmse_million_raw_units"] = result["rmse_raw_unit"] / 1_000_000
    return result.loc[
        :,
        [
            "evaluation",
            "model_name",
            "prediction_rows",
            "mae_million_raw_units",
            "rmse_million_raw_units",
            "wape_pct",
            "r2",
        ],
    ].sort_values(["evaluation", "wape_pct"])


def _best_row(
    summary_metrics: pd.DataFrame,
    *,
    scope: str,
    feature_set: str,
) -> pd.Series:
    candidates = summary_metrics.loc[
        summary_metrics["evaluation_scope"].eq(scope)
        & summary_metrics["feature_set"].eq(feature_set)
    ]
    if candidates.empty:
        raise ValueError(f"No {feature_set} results exist for {scope}")
    return candidates.loc[candidates["mae_raw_unit"].idxmin()]


def _improvement_percent(reference: float, candidate: float) -> float:
    return (reference - candidate) / reference * 100


def _selected_model_pairs(summary_metrics: pd.DataFrame) -> list[tuple[str, str]]:
    pairs = [("naive_previous_day", "persistence")]
    for feature_set in ("baseline", "weather_augmented"):
        candidates = summary_metrics.loc[
            summary_metrics["evaluation_scope"].eq("seasonal_backtest")
            & summary_metrics["feature_set"].eq(feature_set)
        ]
        if not candidates.empty:
            best = candidates.loc[candidates["mae_raw_unit"].idxmin()]
            pairs.append((str(best["model"]), feature_set))
    return pairs


def _save_holdout_wape_chart(summary: pd.DataFrame, path: Path) -> None:
    chart = summary.loc[summary["evaluation_scope"].eq("final_holdout")].copy()
    chart["label"] = [
        _model_label(model, feature_set)
        for model, feature_set in zip(chart["model"], chart["feature_set"])
    ]
    chart = chart.sort_values("wape_pct", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(
        chart["label"],
        chart["wape_pct"],
        color=[MODEL_COLORS.get(label, "#2563EB") for label in chart["label"]],
    )
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set_title("Final Holdout Error by Model")
    ax.set_xlabel("WAPE - lower is better")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(0, chart["wape_pct"].max() * 1.16)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_monthly_mae_chart(
    period_metrics: pd.DataFrame,
    selected_pairs: list[tuple[str, str]],
    path: Path,
) -> None:
    chart = period_metrics.loc[
        period_metrics["evaluation_scope"].eq("seasonal_backtest")
        & period_metrics["period_type"].eq("calendar_month")
    ].copy()

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for model, feature_set in selected_pairs:
        series = chart.loc[
            chart["model"].eq(model) & chart["feature_set"].eq(feature_set)
        ].sort_values("period")
        if series.empty:
            continue
        label = _model_label(model, feature_set)
        ax.plot(
            series["period"],
            series["mae_raw_unit"] / 1_000_000,
            marker="o",
            linewidth=2,
            label=label,
            color=MODEL_COLORS.get(label, "#2563EB"),
        )
    ax.set_title("Daily Forecast Error Across Monthly Backtests")
    ax.set_xlabel("Evaluation month")
    ax.set_ylabel("MAE (million raw units) - lower is better")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_seasonal_mae_chart(
    period_metrics: pd.DataFrame,
    selected_pairs: list[tuple[str, str]],
    path: Path,
) -> None:
    chart = period_metrics.loc[
        period_metrics["evaluation_scope"].eq("seasonal_backtest")
        & period_metrics["period_type"].eq("season")
    ].copy()
    chart["label"] = [
        _model_label(model, feature_set)
        for model, feature_set in zip(chart["model"], chart["feature_set"])
    ]
    selected_labels = [_model_label(*pair) for pair in selected_pairs]
    chart = chart.loc[chart["label"].isin(selected_labels)]
    pivot = (
        chart.assign(mae_million=chart["mae_raw_unit"] / 1_000_000)
        .pivot(index="period", columns="label", values="mae_million")
        .reindex(["winter", "spring", "summer", "autumn"])
        .reindex(columns=selected_labels)
    )

    colors = [MODEL_COLORS.get(label, "#2563EB") for label in pivot.columns]
    ax = pivot.plot(kind="bar", figsize=(10, 5.5), color=colors, width=0.76)
    ax.set_title("Daily Forecast Error by Season")
    ax.set_xlabel("Season")
    ax.set_ylabel("MAE (million raw units) - lower is better")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=180)
    plt.close(ax.figure)


def _save_holdout_prediction_chart(
    predictions: pd.DataFrame,
    selected_pairs: list[tuple[str, str]],
    path: Path,
) -> None:
    holdout = predictions.loc[
        predictions["evaluation_scope"].eq("final_holdout")
    ].copy()
    holdout["date"] = pd.to_datetime(holdout["date"])
    comparison_pairs = selected_pairs[1:]
    if not comparison_pairs:
        comparison_pairs = selected_pairs[:1]

    first_model, first_feature_set = comparison_pairs[0]
    actual = holdout.loc[
        holdout["model"].eq(first_model)
        & holdout["feature_set"].eq(first_feature_set),
        ["date", "actual_consumption_raw_unit"],
    ].sort_values("date")
    actual["actual_7d"] = actual["actual_consumption_raw_unit"].rolling(7).mean()

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(
        actual["date"],
        actual["actual_7d"] / 1_000_000,
        color="#111827",
        linewidth=2.5,
        label="Actual consumption",
    )
    for model, feature_set in comparison_pairs:
        series = holdout.loc[
            holdout["model"].eq(model)
            & holdout["feature_set"].eq(feature_set)
        ].sort_values("date")
        label = _model_label(model, feature_set)
        predicted_7d = series["predicted_consumption_raw_unit"].rolling(7).mean()
        ax.plot(
            series["date"],
            predicted_7d / 1_000_000,
            linewidth=1.8,
            label=label,
            color=MODEL_COLORS.get(label, "#2563EB"),
        )
    ax.set_title("Final Holdout: Actual vs Predicted (7-Day Average)")
    ax.set_xlabel("Date")
    ax.set_ylabel("7-day average (million raw units)")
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


def _executive_summary(artifacts: ModelingArtifacts) -> str:
    summary = artifacts.summary_metrics
    previous_day = _best_row(
        summary, scope="final_holdout", feature_set="persistence"
    )
    baseline = _best_row(summary, scope="final_holdout", feature_set="baseline")
    weather_available = (
        summary["feature_set"].eq("weather_augmented").any()
    )
    baseline_improvement = _improvement_percent(
        float(previous_day["mae_raw_unit"]), float(baseline["mae_raw_unit"])
    )

    rows = [
        {
            "Model": _model_label(str(previous_day["model"]), str(previous_day["feature_set"])),
            "MAE": f"{previous_day['mae_raw_unit'] / 1_000_000:.3f} million",
            "WAPE": f"{previous_day['wape_pct']:.2f}%",
        },
        {
            "Model": _model_label(str(baseline["model"]), str(baseline["feature_set"])),
            "MAE": f"{baseline['mae_raw_unit'] / 1_000_000:.3f} million",
            "WAPE": f"{baseline['wape_pct']:.2f}%",
        },
    ]
    weather_text = ""
    if weather_available:
        weather = _best_row(
            summary, scope="final_holdout", feature_set="weather_augmented"
        )
        weather_improvement = _improvement_percent(
            float(baseline["mae_raw_unit"]), float(weather["mae_raw_unit"])
        )
        rows.append(
            {
                "Model": _model_label(str(weather["model"]), str(weather["feature_set"])),
                "MAE": f"{weather['mae_raw_unit'] / 1_000_000:.3f} million",
                "WAPE": f"{weather['wape_pct']:.2f}%",
            }
        )
        weather_text = f"""
- The lowest historical-weather holdout MAE was **{weather['mae_raw_unit'] / 1_000_000:.3f} million raw units**, {weather_improvement:.1f}% below the best weather-free result.
- This weather result is retrospective research. It is not yet an operational forecast because the source release timing and archived target-date forecasts are not documented.
"""

    manifest = artifacts.run_manifest.iloc[0]
    table = _markdown_table(pd.DataFrame(rows))
    return f"""# Baseline Modeling Results

## What Was Predicted

The models predict **one daily system-consumption value for the next day**. The monthly windows are evaluation periods, not monthly consumption predictions. Each backtest month contains one prediction for every day in that month.

- Data range: {pd.Timestamp(manifest['data_start']).date()} to {pd.Timestamp(manifest['data_end']).date()}
- Final holdout begins: {pd.Timestamp(manifest['final_holdout_start']).date()}
- Target unit: unconfirmed raw meter unit

## Final Holdout Results

{table}

## Main Findings

- The best weather-free holdout result was **{_model_label(str(baseline['model']), str(baseline['feature_set']))}**, with MAE of **{baseline['mae_raw_unit'] / 1_000_000:.3f} million raw units** and WAPE of **{baseline['wape_pct']:.2f}%**.
- Its MAE was {baseline_improvement:.1f}% lower than the previous-day benchmark.
{weather_text}
## How to Read the Charts

1. `figures/01_holdout_wape_comparison.png` compares final error across all models. Lower bars are better.
2. `figures/02_monthly_mae.png` shows whether daily forecast accuracy changes between evaluation months.
3. `figures/03_seasonal_mae.png` groups the same daily errors into seasons.
4. `figures/04_holdout_actual_vs_predicted.png` compares seven-day averages of actual and predicted daily consumption so the overall fit is readable.

## Decision and Limitations

The baseline phase is complete enough to establish a benchmark. The next step is error analysis and a controlled comparison with one stronger nonlinear model, while keeping the same monthly windows and final holdout rules. The final holdout should not be reused repeatedly for tuning.

These results measure one-day-ahead forecasting with newly completed history available each day. They do not measure a forecast made months in advance. Daily operational predictions for 2025 cannot be verified until actual 2025 consumption is available.
"""


def write_modeling_report(
    artifacts: ModelingArtifacts,
    report_dir: Path,
) -> None:
    """Write local presentation tables, charts, and a plain-language summary."""
    report_dir = Path(report_dir)
    figures_dir = report_dir / "figures"
    tables_dir = report_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    friendly_summary = _friendly_summary(artifacts.summary_metrics)
    friendly_summary.to_csv(tables_dir / "model_comparison.csv", index=False)

    period = artifacts.period_metrics.copy()
    period["model_name"] = [
        _model_label(model, feature_set)
        for model, feature_set in zip(period["model"], period["feature_set"])
    ]
    period["mae_million_raw_units"] = period["mae_raw_unit"] / 1_000_000
    period.loc[period["period_type"].eq("calendar_month")].to_csv(
        tables_dir / "monthly_performance.csv", index=False
    )
    period.loc[period["period_type"].eq("season")].to_csv(
        tables_dir / "seasonal_performance.csv", index=False
    )

    selected_pairs = _selected_model_pairs(artifacts.summary_metrics)
    _save_holdout_wape_chart(
        artifacts.summary_metrics,
        figures_dir / "01_holdout_wape_comparison.png",
    )
    _save_monthly_mae_chart(
        artifacts.period_metrics,
        selected_pairs,
        figures_dir / "02_monthly_mae.png",
    )
    _save_seasonal_mae_chart(
        artifacts.period_metrics,
        selected_pairs,
        figures_dir / "03_seasonal_mae.png",
    )
    _save_holdout_prediction_chart(
        artifacts.predictions,
        selected_pairs,
        figures_dir / "04_holdout_actual_vs_predicted.png",
    )
    (report_dir / "executive-summary.md").write_text(
        _executive_summary(artifacts), encoding="utf-8"
    )
