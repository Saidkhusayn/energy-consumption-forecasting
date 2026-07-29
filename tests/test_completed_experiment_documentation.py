from __future__ import annotations

from pathlib import Path
import re

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_MARKERS = (
    (
        "docs/experiments/classical-multi-horizon-evaluation.md",
        ("## Horizon Results", "| development |"),
    ),
    (
        "docs/experiments/group-forecasting-evaluation.md",
        ("## Direct-System vs Group-Sum Results", "| development |"),
    ),
    (
        "docs/experiments/trend-residual-boosting-evaluation.md",
        ("## Summary Metrics", "residual_challenger_not_supported"),
    ),
)

PHASE_B_CORRECTED_AUDIT_PHRASES = (
    "3.724 million raw units",
    "3.631 million raw units",
    "2.4812% better",
    "reused historical audit",
    "not a fresh unseen test",
    "does not override the failed development acceptance rules",
    "residual_challenger_not_supported",
    "no deployment artifact changed",
)

PHASE_B_FINAL_STATUS_PHRASES = (
    "controlled regeneration completed successfully",
    "independently verified",
    "1,096 holiday-feature rows",
    "zero mismatches",
    "input and holiday-reference sha-256 fingerprints",
    "run manifest",
    "development evidence remained unchanged",
    "3.312 million raw units",
    "3.469 million raw units",
    "4.7317% worse",
    "3 of 12 development months",
    *PHASE_B_CORRECTED_AUDIT_PHRASES,
    "weather-free linear regression remains the supported one-day model",
    "comparative retrospective research",
    "physical meter unit remains unconfirmed",
    "no verified 2025 actuals",
    "no production deployment occurred",
    "no causal or consumer-level operational claim",
)

CLASSICAL_INTERPRETATION_PHRASES = (
    "d+1 is the strongest horizon",
    "d+3 to d+7 forecasts are progressively less reliable than d+1",
    "short-range research estimates",
    "uncertainty and error increase with horizon",
    "does not claim strict monotonic degradation for every model or every audit origin",
    "fixed-origin d+14 to d+60 forecasts are weak",
    "no model dominates every horizon",
    "negative long-horizon r-squared results remain visible",
    "fixed-origin paths must not be confused with rolling one-day operation",
)

PRIMARY_STATUS_SECTIONS = (
    (
        "README.md",
        "## Classical Multi-Horizon Evaluation",
        "docs/experiments/classical-multi-horizon-evaluation.md",
        (
            "d+1 is the strongest horizon",
            "d+3 to d+7 forecasts are progressively less reliable than d+1",
            "no model dominates every horizon",
            "negative long-horizon r-squared results remain visible",
        ),
    ),
    (
        "docs/forecasting-readiness.md",
        "## Direct Multi-Horizon Classical Workflow",
        "experiments/classical-multi-horizon-evaluation.md",
        (
            "d+1 is the strongest horizon",
            "d+3 to d+7 forecasts are progressively less reliable than d+1",
            "no model dominates every horizon",
            "negative long-horizon r-squared results remain visible",
        ),
    ),
    (
        "README.md",
        "## Retrospective Fixed-Segment Forecasting",
        "docs/experiments/group-forecasting-evaluation.md",
        (
            "diagnostic value",
            "did not materially improve aggregate accuracy",
            "point-in-time",
        ),
    ),
    (
        "docs/forecasting-readiness.md",
        "## Retrospective Fixed-Segment Workflow",
        "experiments/group-forecasting-evaluation.md",
        (
            "diagnostic value",
            "did not materially improve aggregate accuracy",
            "point-in-time",
        ),
    ),
    (
        "docs/group-forecasting.md",
        "## Purpose and Status",
        "experiments/group-forecasting-evaluation.md",
        (
            "diagnostic value",
            "did not materially improve aggregate accuracy",
            "point-in-time",
        ),
    ),
    (
        "docs/data-dictionary.md",
        "## Group Forecasting Outputs",
        "experiments/group-forecasting-evaluation.md",
        (
            "diagnostic value",
            "did not materially improve aggregate accuracy",
            "point-in-time",
        ),
    ),
    (
        "README.md",
        "## Trend and Residual Boosting Research",
        "docs/experiments/trend-residual-boosting-evaluation.md",
        PHASE_B_FINAL_STATUS_PHRASES,
    ),
    (
        "docs/forecasting-readiness.md",
        "## Trend and Residual Boosting Research Workflow",
        "experiments/trend-residual-boosting-evaluation.md",
        PHASE_B_FINAL_STATUS_PHRASES,
    ),
    (
        "docs/data-dictionary.md",
        "## Trend and Residual Boosting Outputs",
        "experiments/trend-residual-boosting-evaluation.md",
        PHASE_B_FINAL_STATUS_PHRASES,
    ),
    (
        "docs/trend-residual-boosting.md",
        "## Purpose and Status",
        "experiments/trend-residual-boosting-evaluation.md",
        PHASE_B_FINAL_STATUS_PHRASES,
    ),
)

PHASE_B_REGENERATION_STATUS_SECTIONS = (
    (
        "README.md",
        "## Trend and Residual Boosting Research",
        PHASE_B_FINAL_STATUS_PHRASES,
    ),
    (
        "docs/forecasting-readiness.md",
        "## Trend and Residual Boosting Research Workflow",
        PHASE_B_FINAL_STATUS_PHRASES,
    ),
    (
        "docs/data-dictionary.md",
        "## Trend and Residual Boosting Outputs",
        PHASE_B_FINAL_STATUS_PHRASES,
    ),
    (
        "docs/trend-residual-boosting.md",
        "## Purpose and Status",
        PHASE_B_FINAL_STATUS_PHRASES,
    ),
    (
        "docs/trend-residual-boosting.md",
        "## Generated Outputs",
        (
            "controlled regeneration completed successfully",
            "independently verified",
            *PHASE_B_CORRECTED_AUDIT_PHRASES,
        ),
    ),
    (
        "docs/trend-residual-boosting.md",
        "## Limitations",
        (
            "controlled regeneration completed successfully",
            *PHASE_B_CORRECTED_AUDIT_PHRASES,
        ),
    ),
)

STATUS_ONLY_SECTIONS = (
    (
        "docs/forecasting-readiness.md",
        "## Interpretation and Current Modeling Status",
    ),
    (
        "docs/trend-residual-boosting.md",
        "## Generated Outputs",
    ),
    (
        "docs/trend-residual-boosting.md",
        "## Limitations",
    ),
)

CLASSICAL_INTERPRETATION_SECTIONS = (
    ("README.md", "## Classical Multi-Horizon Evaluation"),
    (
        "docs/forecasting-readiness.md",
        "## Direct Multi-Horizon Classical Workflow",
    ),
    (
        "docs/experiments/classical-multi-horizon-evaluation.md",
        "## Interpretation",
    ),
)

STALE_STATUS_PATTERNS = (
    re.compile(
        r"\bno official private-data(?: [a-z-]+){0,3} results"
        r"(?:[^.]{0,100})?\bhave been (?:generated|recorded)\b"
    ),
    re.compile(
        r"\bofficial private-data(?: [a-z-]+){0,3} results"
        r"(?:[^.]{0,100})?\bhave not(?: yet)? been (?:generated|recorded)\b"
    ),
    re.compile(r"\bresults (?:remain|are) pending\b"),
    re.compile(r"\bmeasured report remain pending\b"),
    re.compile(r"\btracked pending report\b"),
    re.compile(r"\bfuture official (?:run|command)\b"),
    re.compile(r"\bthe pending experiment report\b"),
)

# These patterns are intentionally scoped to Phase B status sections. Unrelated
# project work may legitimately use words such as "pending" or "future".
PHASE_B_STALE_REGENERATION_PATTERNS = (
    re.compile(
        r"\b(?:awaiting|pending|scheduled for|requires?|required)"
        r"(?: a)? controlled regeneration\b"
    ),
    re.compile(r"\bcontrolled regeneration (?:is|remains) pending\b"),
    re.compile(r"\bnon-final pending regeneration\b"),
    re.compile(r"\btemporarily withheld\b"),
    re.compile(r"\bmust not be presented as final\b"),
)


def _read(relative_path: str) -> str:
    return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")


def _section(document: str, heading: str) -> str:
    marker = f"{heading}\n"
    start = document.index(marker)
    next_heading = document.find("\n## ", start + len(marker))
    end = len(document) if next_heading == -1 else next_heading
    return document[start:end]


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


@pytest.mark.parametrize(("report_path", "markers"), REPORT_MARKERS)
def test_completed_experiment_reports_are_populated(
    report_path: str,
    markers: tuple[str, ...],
) -> None:
    report = _read(report_path)

    for marker in markers:
        assert marker in report


@pytest.mark.parametrize(
    ("document_path", "heading", "report_link", "required_phrases"),
    PRIMARY_STATUS_SECTIONS,
)
def test_completed_experiment_sections_link_results_and_state_conclusions(
    document_path: str,
    heading: str,
    report_link: str,
    required_phrases: tuple[str, ...],
) -> None:
    section = _section(_read(document_path), heading)
    normalized = _normalized(section)

    assert report_link in section
    for phrase in required_phrases:
        assert phrase in normalized


@pytest.mark.parametrize(
    ("document_path", "heading"),
    tuple((path, heading) for path, heading, _, _ in PRIMARY_STATUS_SECTIONS)
    + STATUS_ONLY_SECTIONS,
)
def test_completed_experiment_sections_do_not_revert_to_pending_results(
    document_path: str,
    heading: str,
) -> None:
    normalized = _normalized(_section(_read(document_path), heading))

    for pattern in STALE_STATUS_PATTERNS:
        assert pattern.search(normalized) is None


@pytest.mark.parametrize(
    ("document_path", "heading"),
    CLASSICAL_INTERPRETATION_SECTIONS,
)
def test_classical_sections_state_the_supported_horizon_interpretation(
    document_path: str,
    heading: str,
) -> None:
    normalized = _normalized(_section(_read(document_path), heading))

    for phrase in CLASSICAL_INTERPRETATION_PHRASES:
        assert phrase in normalized


@pytest.mark.parametrize(
    ("document_path", "heading", "required_phrases"),
    PHASE_B_REGENERATION_STATUS_SECTIONS,
)
def test_phase_b_status_sections_record_final_post_regeneration_state(
    document_path: str,
    heading: str,
    required_phrases: tuple[str, ...],
) -> None:
    normalized = _normalized(_section(_read(document_path), heading))

    for pattern in PHASE_B_STALE_REGENERATION_PATTERNS:
        assert pattern.search(normalized) is None
    for phrase in required_phrases:
        assert phrase in normalized


def test_phase_b_final_status_does_not_presuppose_a_deployed_model() -> None:
    section = _normalized(
        _section(_read("docs/trend-residual-boosting.md"), "## Limitations")
    )

    assert "deployed model" not in section
    assert "does not deploy a model" in section
    assert "does not modify any tracked model artifact" in section
