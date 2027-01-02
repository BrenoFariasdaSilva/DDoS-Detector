"""Inventory committed repository paths and compare physical files for header coverage.

================================================================================
Committed File Header Inventory (header_inventory.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Reads complete file sets at a candidate commit and its unique merge base.

Core capabilities:
    - Preserves exact blob contents and regular file modes across both trees.
    - Identifies changed paths without language filters or similarity thresholds.

Usage:
    - Call inventory with the repository root and two full local commit IDs.

Outputs:
    - Returns both snapshots and changed paths without modifying the repository.

Notes & conventions:
    - Exact-content matches describe tree differences. Authorship requires separate review.

Execution Modes:
    - Local committed comparisons only. No working tree or index fallback.

TODOs:
    - No additional inventory modes are currently scheduled.

Dependencies:
    - Uses Git, the Python standard library and repository history and path checks.
"""

from collections import Counter, defaultdict
import os
from pathlib import Path
import subprocess
from typing import NamedTuple

from Scripts.documentation_history import local_git_environment, merge_base
from Scripts.source_inventory import register_path


class Blob(NamedTuple):
    """Preserve the regular file mode, full Git object ID and unfiltered content at one path."""

    mode: str
    oid: str
    data: bytes


class Snapshot(NamedTuple):
    """Associate one resolved commit with all its regular files, including unknown formats."""

    revision: str
    entries: dict[str, Blob]

    @property
    def files(self) -> dict[str, bytes]:
        """Expose raw immutable byte strings in a fresh mapping for header and provenance readers."""
        return {name: entry.data for name, entry in self.entries.items()}


class Change(NamedTuple):
    """Name the change and both path endpoints, using None for an absent source or destination."""

    kind: str
    before: str | None
    after: str | None


class Inventory(NamedTuple):
    """Pair a merge-base snapshot with the candidate and the complete ordered file changes."""

    base: Snapshot
    candidate: Snapshot
    changes: tuple[Change, ...]


def _git(root: Path, *args: str, data: bytes = b"") -> bytes:
    """Read local Git output without replacement refs or interactive input, rejecting failed commands."""
    result = subprocess.run(
        ["git", "--no-replace-objects", *args],
        cwd=root,
        input=data,
        env=local_git_environment(),
        capture_output=True,
    )
    if result.returncode:
        raise ValueError(f"cannot read committed header inventory with {args[0]}")
    return result.stdout


def _tree(root: Path, revision: str) -> dict[str, tuple[str, str]]:
    """Read NUL-delimited tree paths, rejecting nonregular files and ambiguous portable names."""
    entries = {}
    seen: dict[str, str] = {}
    raw = _git(root, "ls-tree", "--full-tree", "-r", "-z", revision)
    for row in raw.split(b"\0"):
        if not row:
            continue
        metadata, path = row.split(b"\t", 1)
        mode, kind, oid = metadata.decode("ascii").split()
        name = path.decode("utf-8")
        register_path(name, mode, seen)
        if kind != "blob" or any(part in {"", ".", ".."} for part in name.split("/")):
            raise ValueError(f"unsafe Git tree entry {name!r}")
        entries[name] = mode, oid
    return entries


def _blobs(root: Path, objects: set[str]) -> dict[str, bytes]:
    """Read unique blobs in one batch using declared byte lengths, including empty and binary payloads."""
    ordered = sorted(objects)
    data = _git(root, "cat-file", "--batch", data=b"".join(oid.encode() + b"\n" for oid in ordered))
    output = {}
    cursor = 0
    for oid in ordered:
        start = data.index(b"\n", cursor) + 1
        fields = data[cursor:start].split()
        if len(fields) != 3 or fields[:2] != [oid.encode(), b"blob"] or not fields[2].isdigit():
            raise ValueError(f"missing or invalid blob {oid}")
        end = start + int(fields[2])
        if data[end : end + 1] != b"\n":
            raise ValueError(f"truncated Git blob {oid}")
        output[oid] = data[start:end]
        cursor = end + 1
    if cursor != len(data):
        raise ValueError("unexpected trailing Git batch output")
    return output
