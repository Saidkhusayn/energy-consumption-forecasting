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

PRIMARY_STATUS_SECTIONS = (
    (
        "README.md",
        "## Classical Multi-Horizon Evaluation",
        "docs/experiments/classical-multi-horizon-evaluation.md",
        (
            "no single model dominates every horizon",
            "one-day performance is strongest",
            "negative r²",
        ),
    ),
    (
        "docs/forecasting-readiness.md",
        "## Direct Multi-Horizon Classical Workflow",
        "experiments/classical-multi-horizon-evaluation.md",
        (
            "no single model dominates every horizon",
            "one-day performance is strongest",
            "negative r²",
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
        (
            "3.312 million raw units",
            "3.469 million raw units",
            "4.7317% worse",
            "3 of 12 monthly wins",
            "residual_challenger_not_supported",
            "scheduled for controlled regeneration",
            "development conclusion remains unchanged",
            "no deployment artifact changed",
        ),
    ),
    (
        "docs/forecasting-readiness.md",
        "## Trend and Residual Boosting Research Workflow",
        "experiments/trend-residual-boosting-evaluation.md",
        (
            "3.312 million raw units",
            "3.469 million raw units",
            "4.7317% worse",
            "3 of 12 monthly wins",
            "residual_challenger_not_supported",
            "scheduled for controlled regeneration",
            "development conclusion remains unchanged",
            "no deployment artifact changed",
        ),
    ),
    (
        "docs/data-dictionary.md",
        "## Trend and Residual Boosting Outputs",
        "experiments/trend-residual-boosting-evaluation.md",
        (
            "3.312 million raw units",
            "3.469 million raw units",
            "4.7317% worse",
            "3 of 12 monthly wins",
            "residual_challenger_not_supported",
            "scheduled for controlled regeneration",
            "development conclusion remains unchanged",
            "no deployment artifact changed",
        ),
    ),
    (
        "docs/trend-residual-boosting.md",
        "## Purpose and Status",
        "experiments/trend-residual-boosting-evaluation.md",
        (
            "3.312 million raw units",
            "3.469 million raw units",
            "4.7317% worse",
            "3 of 12 monthly wins",
            "residual_challenger_not_supported",
            "scheduled for controlled regeneration",
            "development conclusion remains unchanged",
            "no deployment artifact changed",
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
