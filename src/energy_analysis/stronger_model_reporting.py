"""Plain-language reports for nested stronger-model evaluation."""

import os
import tempfile
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    mpl_config_dir = Path(tempfile.gettempdir()) / "energy_stronger_model_matplotlib"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .stronger_model_diagnostics import (
    CHALLENGER_MODEL_NAME,
    LINEAR_MODEL_NAME,
)
from .stronger_modeling import StrongerModelArtifacts


MODEL_LABELS = {
    CHALLENGER_MODEL_NAME: "Nested gradient boosting",
    LINEAR_MODEL_NAME: "Linear regression",
    "ridge_regression": "Ridge regression",
    "hist_gradient_boosting": "Fixed histogram boosting",
    "naive_previous_day": "Previous day",
    "naive_previous_week": "Previous week",
}
MODEL_COLORS = {
    CHALLENGER_MODEL_NAME: "#15803D",
    LINEAR_MODEL_NAME: "#2563EB",
    "ridge_regression": "#60A5FA",
    "hist_gradient_boosting": "#D97706",
    "naive_previous_day": "#6B7280",
    "naive_previous_week": "#9CA3AF",
}


def _label(model: str) -> str:
    return MODEL_LABELS.get(model, model.replace("_", " ").title())


def _markdown_table(frame: pd.DataFrame) -> str:
    headers = frame.columns.tolist()
    rows = ["| " + " | ".join(headers) + " |"]
    rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for values in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(str(value) for value in values) + " |")
    return "\n".join(rows)


def _comparison_table(artifacts: StrongerModelArtifacts) -> pd.DataFrame:
    table = artifacts.development_comparison.copy()
    table["Model"] = table["model"].map(_label)
    table["MAE (million)"] = (table["mae_raw_unit"] / 1_000_000).map(
        lambda value: f"{value:.3f}"
    )
    table["WAPE"] = table["wape_pct"].map(lambda value: f"{value:.2f}%")
    table["Mean error (million)"] = (
        table["mean_error_raw_unit"] / 1_000_000
    ).map(lambda value: f"{value:.3f}")
    return table.loc[:, ["Model", "MAE (million)", "WAPE", "Mean error (million)"]]


def _save_development_comparison(
    artifacts: StrongerModelArtifacts,
    path: Path,
) -> None:
    chart = artifacts.development_comparison.sort_values(
        "mae_raw_unit", ascending=False
    ).copy()
    chart["mae_million"] = chart["mae_raw_unit"] / 1_000_000
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(
        chart["model"].map(_label),
        chart["mae_million"],
        color=[MODEL_COLORS.get(model, "#6B7280") for model in chart["model"]],
    )
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_title("Development Backtests: Baselines vs Stronger Challenger")
    ax.set_xlabel("MAE (million raw units) - lower is better")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(0, chart["mae_million"].max() * 1.15)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _monthly_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    working = predictions.loc[
        predictions["model"].isin([CHALLENGER_MODEL_NAME, LINEAR_MODEL_NAME])
    ].copy()
    working["month"] = pd.to_datetime(working["date"]).dt.to_period("M").astype(str)
    return (
        working.groupby(["month", "model"], as_index=False)[
            "absolute_error_raw_unit"
        ]
        .mean()
        .pivot(index="month", columns="model", values="absolute_error_raw_unit")
        .reset_index()
    )


def _save_monthly_difference(
    artifacts: StrongerModelArtifacts,
    path: Path,
) -> None:
    monthly = _monthly_metrics(artifacts.development_predictions)
    monthly["difference_million"] = (
        monthly[CHALLENGER_MODEL_NAME] - monthly[LINEAR_MODEL_NAME]
    ) / 1_000_000
    colors = np.where(monthly["difference_million"] < 0, "#15803D", "#DC2626")
    fig, ax = plt.subplots(figsize=(12, 5.8))
    bars = ax.bar(monthly["month"], monthly["difference_million"], color=colors)
    ax.axhline(0, color="#111827", linewidth=1)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_title("Monthly MAE Difference: Challenger Minus Linear")
    ax.set_xlabel("Development month")
    ax.set_ylabel("MAE difference (million raw units)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(
        handles=[
            Patch(color="#15803D", label="Challenger better"),
            Patch(color="#DC2626", label="Linear better"),
        ],
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_seasonal_comparison(
    artifacts: StrongerModelArtifacts,
    path: Path,
) -> None:
    working = artifacts.development_predictions.loc[
        artifacts.development_predictions["model"].isin(
            [CHALLENGER_MODEL_NAME, LINEAR_MODEL_NAME]
        )
    ].copy()
    month = pd.to_datetime(working["date"]).dt.month
    working["season"] = month.map(
        {
            12: "Winter",
            1: "Winter",
            2: "Winter",
            3: "Spring",
            4: "Spring",
            5: "Spring",
            6: "Summer",
            7: "Summer",
            8: "Summer",
            9: "Autumn",
            10: "Autumn",
            11: "Autumn",
        }
    )
    grouped = (
        working.groupby(["season", "model"])["absolute_error_raw_unit"]
        .mean()
        .unstack()
        .reindex(["Winter", "Spring", "Summer", "Autumn"])
        / 1_000_000
    )
    x = np.arange(len(grouped))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.8))
    linear_bars = ax.bar(
        x - width / 2,
        grouped[LINEAR_MODEL_NAME],
        width,
        label="Linear regression",
        color=MODEL_COLORS[LINEAR_MODEL_NAME],
    )
    challenger_bars = ax.bar(
        x + width / 2,
        grouped[CHALLENGER_MODEL_NAME],
        width,
        label="Nested gradient boosting",
        color=MODEL_COLORS[CHALLENGER_MODEL_NAME],
    )
    ax.bar_label(linear_bars, fmt="%.2f", padding=3)
    ax.bar_label(challenger_bars, fmt="%.2f", padding=3)
    ax.set_xticks(x, grouped.index)
    ax.set_title("Development Error by Season")
    ax.set_xlabel("Season")
    ax.set_ylabel("MAE (million raw units) - lower is better")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_actual_vs_predicted(
    artifacts: StrongerModelArtifacts,
    path: Path,
) -> None:
    challenger = artifacts.development_predictions.loc[
        artifacts.development_predictions["model"].eq(CHALLENGER_MODEL_NAME)
    ].sort_values("date")
    dates = pd.to_datetime(challenger["date"])
    actual = challenger["actual_consumption_raw_unit"].rolling(7).mean() / 1_000_000
    predicted = (
        challenger["predicted_consumption_raw_unit"].rolling(7).mean() / 1_000_000
    )
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.plot(dates, actual, color="#111827", linewidth=2.3, label="Actual")
    ax.plot(
        dates,
        predicted,
        color=MODEL_COLORS[CHALLENGER_MODEL_NAME],
        linewidth=2,
        label="Nested gradient boosting",
    )
    ax.set_title("Challenger Development Predictions (7-Day Average)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Consumption (million raw units)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_largest_errors(
    artifacts: StrongerModelArtifacts,
    path: Path,
) -> None:
    chart = artifacts.largest_errors.head(10).copy().sort_values(
        "absolute_error_raw_unit"
    )
    chart["date_label"] = pd.to_datetime(chart["date"]).dt.strftime("%Y-%m-%d")
    chart["error_million"] = chart["absolute_error_raw_unit"] / 1_000_000
    colors = np.where(
        chart["error_direction"].eq("under_prediction"), "#DC2626", "#2563EB"
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(chart["date_label"], chart["error_million"], color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_title("Largest Challenger Errors in Development Backtests")
    ax.set_xlabel("Absolute error (million raw units)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(0, chart["error_million"].max() * 1.15)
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


def _save_permutation_importance(
    artifacts: StrongerModelArtifacts,
    path: Path,
) -> None:
    chart = artifacts.permutation_importance.head(12).sort_values(
        "mean_mae_increase_raw_unit"
    )
    fig, ax = plt.subplots(figsize=(10, 6.5))
    bars = ax.barh(
        chart["feature"],
        chart["mean_mae_increase_raw_unit"] / 1_000_000,
        color=MODEL_COLORS[CHALLENGER_MODEL_NAME],
    )
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_title("Challenger Permutation Importance Across Outer Folds")
    ax.set_xlabel("Mean MAE increase when shuffled (million raw units)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _executive_summary(artifacts: StrongerModelArtifacts) -> str:
    manifest = artifacts.run_manifest.iloc[0]
    comparison = artifacts.development_comparison.set_index("model")
    challenger = comparison.loc[CHALLENGER_MODEL_NAME]
    linear = comparison.loc[LINEAR_MODEL_NAME]
    improvement = (1 - challenger["mae_raw_unit"] / linear["mae_raw_unit"]) * 100
    comparison_sentence = (
        f"improved pooled development MAE by **{improvement:.2f}%**"
        if improvement >= 0
        else f"worsened pooled development MAE by **{abs(improvement):.2f}%**"
    )
    failed = artifacts.acceptance_decision.loc[
        ~artifacts.acceptance_decision["passed"], "rule"
    ].tolist()
    failed_text = ", ".join(f"`{rule}`" for rule in failed) or "None"
    holdout = artifacts.holdout_metrics.set_index("model")
    challenger_holdout = holdout.loc[CHALLENGER_MODEL_NAME]
    linear_holdout = holdout.loc[LINEAR_MODEL_NAME]
    bootstrap = artifacts.bootstrap_interval.iloc[0]
    bootstrap_conclusion = (
        "The interval crosses zero, so these backtests do not show a clear "
        "advantage for either model."
        if bootstrap["ci_lower_raw_unit"] <= 0 <= bootstrap["ci_upper_raw_unit"]
        else "The interval does not cross zero."
    )
    seed_min = artifacts.seed_sensitivity["mae_raw_unit"].min() / 1_000_000
    seed_max = artifacts.seed_sensitivity["mae_raw_unit"].max() / 1_000_000
    selected_label = _label(str(manifest["selected_operational_model"]))
    locked = artifacts.search_space.loc[
        artifacts.search_space["config_id"].eq(manifest["locked_config_id"])
    ].iloc[0]
    return f"""# Stronger Model Evaluation

## Decision

The stronger challenger was **{_label(CHALLENGER_MODEL_NAME)}**, locked as **{manifest['locked_config_id']}** after nested development-only tuning. The selected operational model is **{selected_label}**.

{_markdown_table(_comparison_table(artifacts))}

The challenger {comparison_sentence} versus linear regression. Every predeclared acceptance rule had to pass. Failed rules: {failed_text}.

## Locked Configuration

- Loss: `{locked['loss']}`
- Trees: `{locked['n_estimators']}`
- Learning rate: `{locked['learning_rate']}`
- Maximum depth: `{locked['max_depth']}`
- Minimum samples per leaf: `{locked['min_samples_leaf']}`
- Subsample: `{locked['subsample']}`

Eight configurations were declared before the tracked run. Each outer development month selected a configuration using only three earlier complete inner months. The outer month was not used for its own tuning.

## Uncertainty and Robustness

The paired seven-day block-bootstrap estimate for challenger MAE minus linear MAE was **{bootstrap['observed_difference_raw_unit'] / 1_000_000:.3f} million**, with a 95% interval from **{bootstrap['ci_lower_raw_unit'] / 1_000_000:.3f}** to **{bootstrap['ci_upper_raw_unit'] / 1_000_000:.3f} million**. Negative values favor the challenger. {bootstrap_conclusion} This interval is supporting evidence, not a tuning rule.

The three fixed-seed sensitivity runs ranged from **{seed_min:.3f}** to **{seed_max:.3f} million MAE**. Seeds were diagnostic only; the best seed was not selected. Residual correlation, contextual errors, largest misses, and permutation importance are preserved under `artifacts/`. Permutation importance shows predictive reliance, not causality, and correlated predictors can share or distort importance.

## Reused Holdout Audit

The June-December 2024 holdout was already opened during baseline work. It is therefore a **reused audit, not a fresh unseen test**. The locked challenger reached **{challenger_holdout['mae_raw_unit'] / 1_000_000:.3f} million MAE** and linear regression reached **{linear_holdout['mae_raw_unit'] / 1_000_000:.3f} million MAE**. No configuration was changed after this audit.

Genuinely unseen final confirmation requires future verified actual consumption.

## Operational Result

`artifacts/model/selected_model.joblib` contains the final selected model fitted on all eligible rows. `artifacts/model/locked_challenger.joblib` preserves the challenger even when it is not promoted. `energy-predict-next-day` uses the selected artifact and still excludes weather.

Never load an untrusted `.joblib` file.
"""


def write_stronger_model_report(
    artifacts: StrongerModelArtifacts,
    report_dir: Path,
) -> None:
    """Write tracked nontechnical tables, figures, and decision summary."""
    report_dir = Path(report_dir)
    tables_dir = report_dir / "tables"
    figures_dir = report_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _comparison_table(artifacts).to_csv(
        tables_dir / "baseline_challenger_comparison.csv", index=False
    )
    artifacts.acceptance_decision.to_csv(
        tables_dir / "acceptance_decision.csv", index=False
    )
    artifacts.outer_choices.to_csv(
        tables_dir / "outer_fold_configurations.csv", index=False
    )
    artifacts.holdout_metrics.to_csv(
        tables_dir / "reused_holdout_audit.csv", index=False
    )
    artifacts.permutation_importance.head(15).to_csv(
        tables_dir / "top_permutation_importance.csv", index=False
    )

    _save_development_comparison(
        artifacts, figures_dir / "01_baseline_challenger_comparison.png"
    )
    _save_monthly_difference(
        artifacts, figures_dir / "02_monthly_mae_difference.png"
    )
    _save_seasonal_comparison(
        artifacts, figures_dir / "03_seasonal_comparison.png"
    )
    _save_actual_vs_predicted(
        artifacts, figures_dir / "04_challenger_actual_vs_predicted.png"
    )
    _save_largest_errors(artifacts, figures_dir / "05_largest_errors.png")
    _save_permutation_importance(
        artifacts, figures_dir / "06_permutation_importance.png"
    )
    (report_dir / "executive-summary.md").write_text(
        _executive_summary(artifacts), encoding="utf-8"
    )
