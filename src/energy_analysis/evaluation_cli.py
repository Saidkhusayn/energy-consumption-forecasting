"""Command-line entry point for the naive-baseline evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re
import subprocess
from typing import Final, Sequence

import pandas as pd

from .evaluation import (
    METRICS_FILENAME,
    PREDICTIONS_FILENAME,
    SPLITS_FILENAME,
    evaluate_naive_baselines,
    write_evaluation_outputs,
    write_experiment_report,
)
from .paths import PROCESSED_DATA_DIR, PROJECT_ROOT


DEFAULT_INPUT_FILE = PROCESSED_DATA_DIR / "baseline_training_dataset.csv"
DEFAULT_OUTPUT_DIR = PROCESSED_DATA_DIR
DEFAULT_EXPERIMENT_REPORT = (
    PROJECT_ROOT / "docs" / "experiments" / "naive-baseline-evaluation.md"
)
CLEAN_WORKING_TREE_STATE: Final = "clean"


@dataclass(frozen=True)
class GitProvenance:
    """Committed source revision and Git-verified working-tree state."""

    commit: str
    working_tree_state: str


def get_current_git_commit(repository_root: Path = PROJECT_ROOT) -> str:
    """Return the full current Git commit or fail without guessing provenance."""

    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Could not determine the current Git commit.") from exc

    commit = completed.stdout.strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", commit):
        raise RuntimeError("Could not determine a valid full Git commit.")
    return commit.lower()


def get_git_provenance(repository_root: Path = PROJECT_ROOT) -> GitProvenance:
    """Require a valid source commit and a Git-proven clean working tree."""

    commit = get_current_git_commit(repository_root)
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Could not determine the Git working-tree state."
        ) from exc

    if status.stdout.strip():
        raise RuntimeError(
            "Reproducible evaluation requires a clean working tree; commit or "
            "remove all changes before running the official evaluation."
        )
    return GitProvenance(
        commit=commit,
        working_tree_state=CLEAN_WORKING_TREE_STATE,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate fixed naive one-day-ahead consumption baselines."
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="Eligible baseline training dataset CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated prediction, metric, and split CSVs.",
    )
    parser.add_argument(
        "--experiment-report",
        type=Path,
        default=DEFAULT_EXPERIMENT_REPORT,
        help="Tracked Markdown experiment report path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    input_data = pd.read_csv(args.input_file)
    artifacts = evaluate_naive_baselines(input_data)
    provenance = get_git_provenance()

    output_paths = write_evaluation_outputs(artifacts, args.output_dir)
    report_path = write_experiment_report(
        artifacts,
        args.experiment_report,
        git_commit=provenance.commit,
        source_working_tree_state=provenance.working_tree_state,
        input_filename=args.input_file,
        evaluation_date=date.today(),
    )

    split = artifacts.chronological_split
    print(
        "Naive baseline evaluation complete: "
        f"{len(artifacts.eligible_data)} eligible rows, "
        f"{len(split.development)} development rows, "
        f"{len(split.holdout)} final-holdout rows."
    )
    print(
        "Generated CSVs: "
        + ", ".join(
            str(output_paths[key]) for key in ("predictions", "metrics", "splits")
        )
    )
    print(f"Experiment report: {report_path}")


__all__ = [
    "DEFAULT_EXPERIMENT_REPORT",
    "DEFAULT_INPUT_FILE",
    "DEFAULT_OUTPUT_DIR",
    "CLEAN_WORKING_TREE_STATE",
    "GitProvenance",
    "METRICS_FILENAME",
    "PREDICTIONS_FILENAME",
    "SPLITS_FILENAME",
    "build_parser",
    "get_current_git_commit",
    "get_git_provenance",
    "main",
]


if __name__ == "__main__":
    main()
