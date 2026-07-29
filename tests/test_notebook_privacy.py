from __future__ import annotations

import json
from pathlib import Path
import re

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "03_consumer_segments.ipynb"
UNSAFE_PROFILE_DISPLAY = re.compile(r"\bprofiles\s*\.\s*head\s*\(")


def _load_notebook() -> dict[str, object]:
    try:
        notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        pytest.fail("Consumer-segment notebook is not valid JSON", pytrace=False)
    if not isinstance(notebook, dict):
        pytest.fail("Consumer-segment notebook must contain a JSON object")
    return notebook


def test_consumer_segment_notebook_has_no_saved_execution_state() -> None:
    notebook = _load_notebook()
    cells = notebook.get("cells")
    if not isinstance(cells, list):
        pytest.fail("Consumer-segment notebook must contain a cell list")

    for index, cell in enumerate(cells):
        if not isinstance(cell, dict):
            pytest.fail(f"Notebook cell {index} must be a JSON object")
        if cell.get("outputs", []):
            pytest.fail(
                f"Notebook cell {index} contains saved output",
                pytrace=False,
            )
        if cell.get("execution_count") is not None:
            pytest.fail(
                f"Notebook cell {index} has a saved execution count",
                pytrace=False,
            )


def test_consumer_segment_notebook_uses_only_a_safe_aggregate_preview() -> None:
    notebook = _load_notebook()
    cells = notebook.get("cells")
    if not isinstance(cells, list):
        pytest.fail("Consumer-segment notebook must contain a cell list")

    aggregate_preview_found = False
    for index, cell in enumerate(cells):
        if not isinstance(cell, dict):
            pytest.fail(f"Notebook cell {index} must be a JSON object")
        source_value = cell.get("source", [])
        source = (
            "".join(source_value)
            if isinstance(source_value, list)
            else str(source_value)
        )
        if UNSAFE_PROFILE_DISPLAY.search(source):
            pytest.fail(
                "Unsafe individual-profile display expression remains",
                pytrace=False,
            )
        if (
            'profiles.groupby("segment"' in source
            and '.rename("consumer_count")' in source
        ):
            aggregate_preview_found = True

    if not aggregate_preview_found:
        pytest.fail(
            "Privacy-safe segment-count preview is missing",
            pytrace=False,
        )
