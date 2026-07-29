from datetime import date
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

import energy_analysis.group_forecasting_reporting as reporting
from energy_analysis.group_forecasting import (
    DEVELOPMENT_SCOPE,
    GROUP_OUTPUT_FILENAMES,
    MODEL_LABELS,
    MODEL_ORDER,
    REUSED_AUDIT_SCOPE,
    SERIES_LABELS,
    SERIES_ORDER,
)
from energy_analysis.group_forecasting_reporting import (
    FIGURE_FILENAMES,
    build_group_forecasting_experiment_markdown,
    prepare_reused_group_forecast_data,
    prepare_reused_system_comparison_data,
    prepare_selected_series_wape_data,
    write_group_forecasting_experiment_report,
    write_group_forecasting_figures,
)
from energy_analysis.provenance import CLEAN_WORKING_TREE_STATE


VALID_COMMIT = "b" * 40
SELECTED_MODELS = {
    "system": "linear_regression",
    "low_use": "previous_day_persistence",
    "medium_use": "ridge_regression",
    "high_use": "linear_regression",
}
SERIES_BASES = {
    "system": 100_000_000.0,
    "low_use": 20_000_000.0,
    "medium_use": 50_000_000.0,
    "high_use": 30_000_000.0,
}
SERIES_ERRORS = {
    "system": 1_000_000.0,
    "low_use": 200_000.0,
    "medium_use": -300_000.0,
    "high_use": 100_000.0,
}
CANDIDATE_MAES = {
    "system": {
        "previous_day_persistence": 1_500_000.0,
        "linear_regression": 1_000_000.0,
        "ridge_regression": 1_100_000.0,
    },
    "low_use": {
        "previous_day_persistence": 200_000.0,
        "linear_regression": 300_000.0,
        "ridge_regression": 400_000.0,
    },
    "medium_use": {
        "previous_day_persistence": 800_000.0,
        "linear_regression": 500_000.0,
        "ridge_regression": 300_000.0,
    },
    "high_use": {
        "previous_day_persistence": 300_000.0,
        "linear_regression": 100_000.0,
        "ridge_regression": 100_400.0,
    },
}
SELECTION_REASONS = {
    "system": "Linear Regression had the lowest pooled development MAE.",
    "low_use": (
        "Previous-Day Persistence had the lowest pooled development MAE, "
        "so the fixed baseline was retained."
    ),
    "medium_use": (
        "Ridge Regression improved pooled development MAE by more than the "
        "0.5% simplicity tolerance."
    ),
    "high_use": (
        "Linear and Ridge development MAE differed by no more than 0.5%; "
        "Linear Regression was preferred for simplicity."
    ),
}


def _independent_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float | int]:
    error = predicted - actual
    absolute_error = np.abs(error)
    nonzero = actual != 0
    denominator = float(np.abs(actual).sum())
    centered = actual - actual.mean()
    total_variation = float(np.square(centered).sum())
    return {
        "prediction_rows": len(actual),
        "mae_raw_unit": float(absolute_error.mean()),
        "rmse_raw_unit": float(np.sqrt(np.square(error).mean())),
        "mape_percent": float(
            np.mean(absolute_error[nonzero] / np.abs(actual[nonzero])) * 100
        ),
        "wape_percent": float(absolute_error.sum() / denominator * 100),
        "mean_error_raw_unit": float(error.mean()),
        "r2": float(1 - np.square(error).sum() / total_variation),
        "mape_rows_used": int(nonzero.sum()),
        "mape_zero_actual_rows_excluded": int((~nonzero).sum()),
        "negative_prediction_rows": int((predicted < 0).sum()),
    }


def synthetic_artifacts() -> SimpleNamespace:
    selected_prediction_rows = []
    comparison_rows = []
    for scope, window, start, periods in (
        (DEVELOPMENT_SCOPE, "2024-01", "2024-01-01", 5),
        (REUSED_AUDIT_SCOPE, REUSED_AUDIT_SCOPE, "2024-07-01", 6),
    ):
        dates = pd.date_range(start, periods=periods, freq="D")
        position = np.arange(periods, dtype="float64")
        actual_by_series = {
            "low_use": SERIES_BASES["low_use"] + position * 100_000,
            "medium_use": SERIES_BASES["medium_use"] + position * 200_000,
            "high_use": SERIES_BASES["high_use"] + position * 300_000,
        }
        actual_by_series["system"] = sum(actual_by_series.values())
        predicted_by_series = {
            series_name: actual_by_series[series_name]
            + SERIES_ERRORS[series_name]
            for series_name in SERIES_ORDER
        }
        for series_name in SERIES_ORDER:
            actual = actual_by_series[series_name]
            predicted = predicted_by_series[series_name]
            for target_date, actual_value, predicted_value in zip(
                dates,
                actual,
                predicted,
                strict=True,
            ):
                error = predicted_value - actual_value
                selected_prediction_rows.append(
                    {
                        "window": window,
                        "evaluation_scope": scope,
                        "series": series_name,
                        "series_label": SERIES_LABELS[series_name],
                        "selected_model": SELECTED_MODELS[series_name],
                        "date": target_date,
                        "actual_consumption_raw_unit": actual_value,
                        "predicted_consumption_raw_unit": predicted_value,
                        "error_raw_unit": error,
                        "absolute_error_raw_unit": abs(error),
                    }
                )

        group_sum = sum(
            predicted_by_series[series_name]
            for series_name in SERIES_ORDER[1:]
        )
        for offset, target_date in enumerate(dates):
            actual_system = actual_by_series["system"][offset]
            direct_prediction = predicted_by_series["system"][offset]
            group_sum_prediction = group_sum[offset]
            comparison_rows.append(
                {
                    "evaluation_scope": scope,
                    "window": window,
                    "date": target_date,
                    "actual_system_consumption_raw_unit": actual_system,
                    "direct_system_prediction_raw_unit": direct_prediction,
                    "group_sum_prediction_raw_unit": group_sum_prediction,
                    "direct_system_error_raw_unit": (
                        direct_prediction - actual_system
                    ),
                    "group_sum_error_raw_unit": (
                        group_sum_prediction - actual_system
                    ),
                }
            )

    selected_predictions = pd.DataFrame(selected_prediction_rows)
    selected_metric_rows = []
    for (scope, series_name), series_rows in selected_predictions.groupby(
        ["evaluation_scope", "series"],
        sort=False,
    ):
        metrics = _independent_metrics(
            series_rows["actual_consumption_raw_unit"].to_numpy(
                dtype="float64"
            ),
            series_rows["predicted_consumption_raw_unit"].to_numpy(
                dtype="float64"
            ),
        )
        selected_metric_rows.append(
            {
                "evaluation_scope": scope,
                "series": series_name,
                "series_label": SERIES_LABELS[series_name],
                "selected_model": SELECTED_MODELS[series_name],
                **metrics,
            }
        )

    selection_rows = []
    for series_name in SERIES_ORDER:
        selected_model = SELECTED_MODELS[series_name]
        candidate_maes = pd.Series(CANDIDATE_MAES[series_name])
        ranks = candidate_maes.rank(method="min").astype(int)
        for model_name in MODEL_ORDER:
            mae = float(candidate_maes[model_name])
            selection_rows.append(
                {
                    "series": series_name,
                    "series_label": SERIES_LABELS[series_name],
                    "model": model_name,
                    "candidate_role": (
                        "fixed_baseline"
                        if model_name == "previous_day_persistence"
                        else "trained_candidate"
                    ),
                    "development_mae_raw_unit": mae,
                    "development_wape_percent": mae / 1_000_000,
                    "development_r2": 1 - mae / 10_000_000,
                    "development_mae_rank": int(ranks[model_name]),
                    "selected_for_series": model_name == selected_model,
                    "selection_reason": (
                        SELECTION_REASONS[series_name]
                        if model_name == selected_model
                        else ""
                    ),
                }
            )

    comparison_metric_rows = []
    comparison_predictions = pd.DataFrame(comparison_rows)
    for scope, scoped in comparison_predictions.groupby(
        "evaluation_scope",
        sort=False,
    ):
        actual = scoped[
            "actual_system_consumption_raw_unit"
        ].to_numpy(dtype="float64")
        for method, prediction_column in (
            ("direct_system", "direct_system_prediction_raw_unit"),
            ("sum_of_selected_groups", "group_sum_prediction_raw_unit"),
        ):
            predicted = scoped[prediction_column].to_numpy(dtype="float64")
            metrics = _independent_metrics(actual, predicted)
            comparison_metric_rows.append(
                {
                    "evaluation_scope": scope,
                    "forecast_method": method,
                    **metrics,
                    "mape_rows_used": len(actual),
                    "mape_zero_actual_rows_excluded": 0,
                    "negative_prediction_rows": int((predicted < 0).sum()),
                }
            )

    evaluation_windows = pd.DataFrame(
        [
            {
                "window": "2024-01",
                "evaluation_scope": DEVELOPMENT_SCOPE,
                "train_start": pd.Timestamp("2022-01-31"),
                "train_end": pd.Timestamp("2023-12-31"),
                "test_start": pd.Timestamp("2024-01-01"),
                "test_end": pd.Timestamp("2024-01-05"),
                "training_rows": 700,
                "test_rows": 5,
            },
            {
                "window": REUSED_AUDIT_SCOPE,
                "evaluation_scope": REUSED_AUDIT_SCOPE,
                "train_start": pd.Timestamp("2022-01-31"),
                "train_end": pd.Timestamp("2024-06-30"),
                "test_start": pd.Timestamp("2024-07-01"),
                "test_end": pd.Timestamp("2024-07-06"),
                "training_rows": 852,
                "test_rows": 6,
            },
        ]
    )
    run_manifest = pd.DataFrame(
        [
            {
                "experiment_name": "retrospective_fixed_segment_forecasting",
                "experiment_status": (
                    "retrospective fixed-segment forecasting experiment"
                ),
                "prediction_horizon_days": 1,
                "forecast_mode": "rolling_one_day_ahead",
                "series": ",".join(SERIES_ORDER),
                "models": ",".join(MODEL_ORDER),
            }
        ]
    )
    return SimpleNamespace(
        selected_predictions=selected_predictions,
        selected_series_metrics=pd.DataFrame(selected_metric_rows),
        selection_table=pd.DataFrame(selection_rows),
        system_comparison_predictions=comparison_predictions,
        system_comparison_metrics=pd.DataFrame(comparison_metric_rows),
        evaluation_windows=evaluation_windows,
        run_manifest=run_manifest,
        config=SimpleNamespace(
            reused_audit_fraction=0.20,
            seasonal_backtests=12,
            minimum_training_days=365,
        ),
    )


def test_reused_group_figure_source_contains_three_aligned_segments() -> None:
    prepared = prepare_reused_group_forecast_data(synthetic_artifacts())

    assert prepared["series"].drop_duplicates().tolist() == list(
        SERIES_ORDER[1:]
    )
    assert len(prepared) == 3 * 6
    date_sets = [
        prepared.loc[prepared["series"].eq(series_name), "date"].tolist()
        for series_name in SERIES_ORDER[1:]
    ]
    assert date_sets[0] == date_sets[1] == date_sets[2]
    assert prepared["evaluation_scope"].eq(REUSED_AUDIT_SCOPE).all()


def test_reused_group_figure_source_rejects_missing_segment() -> None:
    artifacts = synthetic_artifacts()
    artifacts.selected_predictions = artifacts.selected_predictions.loc[
        ~(
            artifacts.selected_predictions["evaluation_scope"].eq(
                REUSED_AUDIT_SCOPE
            )
            & artifacts.selected_predictions["series"].eq("high_use")
        )
    ]

    with pytest.raises(ValueError, match="all three fixed segments"):
        prepare_reused_group_forecast_data(artifacts)


def test_system_comparison_figure_source_is_reused_audit_only() -> None:
    prepared = prepare_reused_system_comparison_data(synthetic_artifacts())

    assert len(prepared) == 6
    assert prepared["evaluation_scope"].eq(REUSED_AUDIT_SCOPE).all()
    assert prepared["date"].is_monotonic_increasing
    assert np.isfinite(
        prepared[
            [
                "actual_system_consumption_raw_unit",
                "direct_system_prediction_raw_unit",
                "group_sum_prediction_raw_unit",
            ]
        ].to_numpy(dtype="float64")
    ).all()


def test_selected_wape_source_contains_all_series_in_both_scopes() -> None:
    prepared = prepare_selected_series_wape_data(synthetic_artifacts())

    assert len(prepared) == 2 * len(SERIES_ORDER)
    assert prepared["evaluation_scope"].tolist() == [
        *([DEVELOPMENT_SCOPE] * len(SERIES_ORDER)),
        *([REUSED_AUDIT_SCOPE] * len(SERIES_ORDER)),
    ]
    for scope in (DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE):
        assert prepared.loc[
            prepared["evaluation_scope"].eq(scope), "series"
        ].tolist() == list(SERIES_ORDER)


def test_selected_wape_source_rejects_incomplete_scope() -> None:
    artifacts = synthetic_artifacts()
    artifacts.selected_series_metrics = (
        artifacts.selected_series_metrics.iloc[:-1].copy()
    )

    with pytest.raises(ValueError, match="all four series"):
        prepare_selected_series_wape_data(artifacts)


def test_synthetic_report_artifacts_are_internally_coherent() -> None:
    artifacts = synthetic_artifacts()
    selected = artifacts.selected_predictions
    pivot = selected.pivot(
        index=["evaluation_scope", "window", "date"],
        columns="series",
        values=[
            "actual_consumption_raw_unit",
            "predicted_consumption_raw_unit",
        ],
    )
    group_series = ["low_use", "medium_use", "high_use"]
    np.testing.assert_allclose(
        pivot["actual_consumption_raw_unit"][group_series].sum(axis=1),
        pivot["actual_consumption_raw_unit"]["system"],
    )

    comparison = artifacts.system_comparison_predictions.set_index(
        ["evaluation_scope", "window", "date"]
    )
    np.testing.assert_allclose(
        comparison["direct_system_prediction_raw_unit"],
        pivot["predicted_consumption_raw_unit"]["system"].loc[
            comparison.index
        ],
    )
    np.testing.assert_allclose(
        comparison["group_sum_prediction_raw_unit"],
        pivot["predicted_consumption_raw_unit"][group_series]
        .sum(axis=1)
        .loc[comparison.index],
    )

    selected_rows = artifacts.selection_table.loc[
        artifacts.selection_table["selected_for_series"]
    ].set_index("series")
    assert selected_rows["model"].to_dict() == SELECTED_MODELS
    assert selected_rows["development_mae_rank"].eq(1).all()
    assert selected_rows["selection_reason"].to_dict() == SELECTION_REASONS


def test_writer_creates_exactly_three_nonempty_root_figures(
    tmp_path: Path,
) -> None:
    expected_filenames = (
        "group_reused_audit_forecast_vs_actual.png",
        "system_direct_vs_group_sum_reused_audit.png",
        "selected_series_wape_comparison.png",
    )
    open_before = set(plt.get_fignums())

    outputs = write_group_forecasting_figures(
        synthetic_artifacts(),
        tmp_path,
    )

    assert FIGURE_FILENAMES == expected_filenames
    assert tuple(outputs) == expected_filenames
    assert {path.name for path in tmp_path.glob("*.png")} == set(
        expected_filenames
    )
    assert not any(path.is_dir() for path in tmp_path.iterdir())
    assert all(path.stat().st_size > 1_000 for path in outputs.values())
    assert set(plt.get_fignums()) == open_before


def test_figures_have_required_panels_lines_and_bars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = synthetic_artifacts()
    group_source = prepare_reused_group_forecast_data(artifacts)
    system_source = prepare_reused_system_comparison_data(artifacts)
    wape_source = prepare_selected_series_wape_data(artifacts)
    captured = []
    original_subplots = reporting.plt.subplots

    def capture_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        captured.append(figure)
        return figure, axes

    monkeypatch.setattr(reporting.plt, "subplots", capture_subplots)
    open_before = set(plt.get_fignums())

    write_group_forecasting_figures(artifacts, tmp_path)

    assert len(captured) == 3
    group_figure, system_figure, wape_figure = captured
    assert len(group_figure.axes) == 3
    assert group_figure._suptitle.get_text() == (
        "Reused Historical Audit: Retrospective Fixed-Segment Forecasts"
    )
    common_group_dates = None
    for axis, series_name in zip(
        group_figure.axes,
        SERIES_ORDER[1:],
        strict=True,
    ):
        source = group_source.loc[group_source["series"].eq(series_name)]
        assert axis.get_title() == SERIES_LABELS[series_name]
        assert axis.get_ylabel() == "Million raw units"
        assert len(axis.lines) == 2
        actual_line, predicted_line = axis.lines
        assert [line.get_label() for line in axis.lines] == [
            "Actual",
            MODEL_LABELS[SELECTED_MODELS[series_name]],
        ]
        actual_dates = pd.DatetimeIndex(
            pd.to_datetime(actual_line.get_xdata())
        )
        predicted_dates = pd.DatetimeIndex(
            pd.to_datetime(predicted_line.get_xdata())
        )
        expected_dates = pd.DatetimeIndex(source["date"])
        pd.testing.assert_index_equal(
            actual_dates,
            expected_dates,
            check_names=False,
        )
        pd.testing.assert_index_equal(
            predicted_dates,
            expected_dates,
            check_names=False,
        )
        np.testing.assert_allclose(
            actual_line.get_ydata(),
            source["actual_consumption_raw_unit"] / 1_000_000,
        )
        np.testing.assert_allclose(
            predicted_line.get_ydata(),
            source["predicted_consumption_raw_unit"] / 1_000_000,
        )
        if common_group_dates is None:
            common_group_dates = expected_dates
        else:
            pd.testing.assert_index_equal(
                expected_dates,
                common_group_dates,
                check_names=False,
            )
    assert group_figure.axes[-1].get_xlabel() == "Date"

    assert len(system_figure.axes) == 1
    system_axis = system_figure.axes[0]
    assert len(system_axis.lines) == 3
    assert "One-Day-Ahead" in system_axis.get_title()
    assert "Reused Historical Audit" in system_axis.get_title()
    assert system_axis.get_xlabel() == "Date"
    assert system_axis.get_ylabel() == (
        "Daily consumption (million raw units)"
    )
    assert [line.get_label() for line in system_axis.lines] == [
        "Actual system",
        "Direct system forecast",
        "Sum of selected group forecasts",
    ]
    for line, column in zip(
        system_axis.lines,
        (
            "actual_system_consumption_raw_unit",
            "direct_system_prediction_raw_unit",
            "group_sum_prediction_raw_unit",
        ),
        strict=True,
    ):
        pd.testing.assert_index_equal(
            pd.DatetimeIndex(pd.to_datetime(line.get_xdata())),
            pd.DatetimeIndex(system_source["date"]),
            check_names=False,
        )
        np.testing.assert_allclose(
            line.get_ydata(),
            system_source[column] / 1_000_000,
        )

    assert len(wape_figure.axes) == 1
    wape_axis = wape_figure.axes[0]
    assert len(wape_axis.patches) == 2 * len(SERIES_ORDER)
    assert wape_axis.get_title() == "Selected Series WAPE by Evaluation Scope"
    assert wape_axis.get_ylabel() == "WAPE (%)"
    assert [label.get_text() for label in wape_axis.get_xticklabels()] == [
        SERIES_LABELS[series_name] for series_name in SERIES_ORDER
    ]
    assert wape_axis.get_legend_handles_labels()[1] == [
        "Development",
        "Reused historical audit",
    ]
    expected_wape = [
        *wape_source.loc[
            wape_source["evaluation_scope"].eq(DEVELOPMENT_SCOPE),
            "wape_percent",
        ],
        *wape_source.loc[
            wape_source["evaluation_scope"].eq(REUSED_AUDIT_SCOPE),
            "wape_percent",
        ],
    ]
    np.testing.assert_allclose(
        [patch.get_height() for patch in wape_axis.patches],
        expected_wape,
    )
    assert [text.get_text() for text in wape_axis.texts] == [
        f"{value:.2f}%" for value in expected_wape
    ]
    assert set(plt.get_fignums()) == open_before


def test_undefined_wape_is_labelled_missing_without_blocking_figures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = synthetic_artifacts()
    artifacts.selected_series_metrics = (
        artifacts.selected_series_metrics.copy()
    )
    artifacts.selected_series_metrics["wape_percent"] = np.nan
    captured = []
    original_subplots = reporting.plt.subplots

    def capture_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        captured.append(figure)
        return figure, axes

    monkeypatch.setattr(reporting.plt, "subplots", capture_subplots)
    open_before = set(plt.get_fignums())

    prepared = prepare_selected_series_wape_data(artifacts)
    outputs = write_group_forecasting_figures(artifacts, tmp_path)
    markdown = build_group_forecasting_experiment_markdown(
        artifacts,
        git_commit=VALID_COMMIT,
        source_working_tree_state=CLEAN_WORKING_TREE_STATE,
        system_input_filename="daily_system_consumption.csv",
        segment_input_filename="daily_consumption_by_segment.csv",
        evaluation_date="2026-07-28",
    )

    assert prepared["wape_percent"].isna().all()
    assert all(path.stat().st_size > 1_000 for path in outputs.values())
    assert [patch.get_height() for patch in captured[2].axes[0].patches] == [
        0.0
    ] * (2 * len(SERIES_ORDER))
    assert [text.get_text() for text in captured[2].axes[0].texts] == [
        "NA"
    ] * (2 * len(SERIES_ORDER))
    assert "| NA |" in markdown
    assert set(plt.get_fignums()) == open_before


def test_markdown_records_provenance_results_outputs_and_limitations() -> None:
    markdown = build_group_forecasting_experiment_markdown(
        synthetic_artifacts(),
        git_commit=VALID_COMMIT,
        source_working_tree_state=CLEAN_WORKING_TREE_STATE,
        system_input_filename="daily_system_consumption.csv",
        segment_input_filename="daily_consumption_by_segment.csv",
        evaluation_date=date(2026, 7, 28),
    )

    assert f"Source commit: `{VALID_COMMIT}`" in markdown
    assert "Source working tree: `clean`" in markdown
    assert "daily_system_consumption.csv" in markdown
    assert "daily_consumption_by_segment.csv" in markdown
    assert "retrospective full-period" in markdown
    assert "not point-in-time-safe operational assignments" in markdown
    assert "Dates are never shuffled" in markdown
    assert "Previous-Day Persistence" in markdown
    assert "Linear Regression" in markdown
    assert "Ridge Regression" in markdown
    assert "fixed baseline is\nretained" in markdown
    assert "`consumption_rolling_std_30`" in markdown
    assert "Raw MAE differs partly because the series have different scales" in markdown
    assert "WAPE and MAPE\nare scale-normalized" in markdown
    assert "not directly commensurate" in markdown
    assert "| development |" in markdown
    assert "| reused_historical_audit |" in markdown
    assert "Direct system forecast" in markdown
    assert "Sum of selected group forecasts" in markdown
    assert "group_forecasting_predictions.csv" in markdown
    assert all(filename in markdown for filename in GROUP_OUTPUT_FILENAMES)
    assert all(filename in markdown for filename in FIGURE_FILENAMES)
    assert "physical meter unit remains unconfirmed" in markdown
    assert "Source ingestion and release timestamps are unavailable" in markdown
    assert "Historical point-in-time membership snapshots are unavailable" in markdown
    assert "Raw-unit MAE is scale-dependent" in markdown
    assert "selected series may use different model families" in markdown
    assert "not a fresh unseen test" in markdown
    assert "No verified 2025 actual target data exists" in markdown
    assert "no consumer" in markdown.lower()


def test_markdown_interprets_relative_system_mae_from_artifacts() -> None:
    artifacts = synthetic_artifacts()
    synthetic_maes = {
        (DEVELOPMENT_SCOPE, "direct_system"): 1_000_000.0,
        (DEVELOPMENT_SCOPE, "sum_of_selected_groups"): 998_800.0,
        (REUSED_AUDIT_SCOPE, "direct_system"): 2_000_000.0,
        (REUSED_AUDIT_SCOPE, "sum_of_selected_groups"): 1_996_000.0,
    }
    for (scope, method), mae in synthetic_maes.items():
        row = artifacts.system_comparison_metrics[
            "evaluation_scope"
        ].eq(scope) & artifacts.system_comparison_metrics[
            "forecast_method"
        ].eq(method)
        artifacts.system_comparison_metrics.loc[row, "mae_raw_unit"] = mae

    expected_differences = {}
    for scope in (DEVELOPMENT_SCOPE, REUSED_AUDIT_SCOPE):
        direct_mae = synthetic_maes[(scope, "direct_system")]
        group_sum_mae = synthetic_maes[
            (scope, "sum_of_selected_groups")
        ]
        assert group_sum_mae < direct_mae
        expected_differences[scope] = (
            (direct_mae - group_sum_mae) / direct_mae * 100
        )

    markdown = build_group_forecasting_experiment_markdown(
        artifacts,
        git_commit=VALID_COMMIT,
        source_working_tree_state=CLEAN_WORKING_TREE_STATE,
        system_input_filename="daily_system_consumption.csv",
        segment_input_filename="daily_consumption_by_segment.csv",
        evaluation_date=date(2026, 7, 28),
    )
    comparison_section = markdown.split(
        "## Direct-System vs Group-Sum Results",
        maxsplit=1,
    )[1].split("## Metric Definitions", maxsplit=1)[0]

    assert (
        f"{expected_differences[DEVELOPMENT_SCOPE]:.2f}% lower"
        in comparison_section
    )
    assert (
        f"{expected_differences[REUSED_AUDIT_SCOPE]:.2f}% lower"
        in comparison_section
    )
    assert "no material aggregate accuracy improvement" in comparison_section
    assert "retrospective groups add diagnostic value only" in comparison_section
    assert (
        "does not justify replacing the direct system forecast"
        in comparison_section
    )
    assert "not operational point-in-time safe" in comparison_section
    assert "deployment" not in comparison_section.lower()


def test_markdown_system_mae_direction_is_artifact_driven() -> None:
    artifacts = synthetic_artifacts()
    metrics = artifacts.system_comparison_metrics
    direct_row = metrics["evaluation_scope"].eq(
        DEVELOPMENT_SCOPE
    ) & metrics["forecast_method"].eq("direct_system")
    group_sum_row = metrics["evaluation_scope"].eq(
        DEVELOPMENT_SCOPE
    ) & metrics["forecast_method"].eq("sum_of_selected_groups")
    metrics.loc[direct_row, "mae_raw_unit"] = 1_000_000.0
    metrics.loc[group_sum_row, "mae_raw_unit"] = 1_001_200.0

    expected_difference = (
        (1_001_200.0 - 1_000_000.0) / 1_000_000.0 * 100
    )
    markdown = build_group_forecasting_experiment_markdown(
        artifacts,
        git_commit=VALID_COMMIT,
        source_working_tree_state=CLEAN_WORKING_TREE_STATE,
        system_input_filename="daily_system_consumption.csv",
        segment_input_filename="daily_consumption_by_segment.csv",
        evaluation_date=date(2026, 7, 28),
    )
    comparison_section = markdown.split(
        "## Direct-System vs Group-Sum Results",
        maxsplit=1,
    )[1].split("## Metric Definitions", maxsplit=1)[0]

    assert (
        f"{expected_difference:.2f}% higher" in comparison_section
    )


def test_report_writer_uses_same_artifacts_and_basename_metadata(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "docs" / "group-experiment.md"

    written = write_group_forecasting_experiment_report(
        synthetic_artifacts(),
        report_path,
        git_commit=VALID_COMMIT,
        source_working_tree_state=CLEAN_WORKING_TREE_STATE,
        system_input_filename="daily_system_consumption.csv",
        segment_input_filename="daily_consumption_by_segment.csv",
        evaluation_date="2026-07-28",
    )

    assert written == report_path
    markdown = report_path.read_text(encoding="utf-8")
    assert "Retrospective Fixed-Segment Forecasting Evaluation" in markdown
    assert "Selected-Series Results" in markdown
    assert "Direct-System vs Group-Sum Results" in markdown


def test_dirty_provenance_prevents_report_directory_creation(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "not-created" / "group-experiment.md"

    with pytest.raises(RuntimeError, match="clean working tree"):
        write_group_forecasting_experiment_report(
            synthetic_artifacts(),
            report_path,
            git_commit=VALID_COMMIT,
            source_working_tree_state="dirty",
            system_input_filename="daily_system_consumption.csv",
            segment_input_filename="daily_consumption_by_segment.csv",
            evaluation_date="2026-07-28",
        )

    assert not report_path.parent.exists()


def test_malformed_commit_prevents_report_directory_creation(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "not-created" / "group-experiment.md"

    with pytest.raises(RuntimeError, match="valid full Git commit"):
        write_group_forecasting_experiment_report(
            synthetic_artifacts(),
            report_path,
            git_commit="short",
            source_working_tree_state=CLEAN_WORKING_TREE_STATE,
            system_input_filename="daily_system_consumption.csv",
            segment_input_filename="daily_consumption_by_segment.csv",
            evaluation_date="2026-07-28",
        )

    assert not report_path.parent.exists()
