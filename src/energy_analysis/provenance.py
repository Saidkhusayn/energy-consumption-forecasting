"""Shared Git provenance checks for reproducible evaluation commands."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
from typing import Final

from .paths import PROJECT_ROOT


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


__all__ = [
    "CLEAN_WORKING_TREE_STATE",
    "GitProvenance",
    "get_current_git_commit",
    "get_git_provenance",
]
