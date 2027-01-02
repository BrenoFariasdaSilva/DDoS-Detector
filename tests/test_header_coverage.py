"""Test structural header reconciliation on synthetic committed snapshots.

================================================================================
Header Coverage Scenarios (test_header_coverage.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Exercises independent structural and provenance decisions for tracked files.

Core capabilities:
    - Verifies native formats, protected identities and record freshness.
    - Detects displaced historical credits and separates indirect changes from edits.

Usage:
    - Run pytest on this module to exercise coverage without reading Git history.

Outputs:
    - Asserts path membership and evidence categories without saving fixture files.

Notes & conventions:
    - All historical credits and citations used by these tests are synthetic.

Execution Modes:
    - Isolated Python tests use byte strings and deterministic inventory changes.

TODOs:
    - No pending additions to the in-memory fixture format.

Dependencies:
    - Uses pytest, standard library hashing and repository coverage data types.
"""

from hashlib import sha256
from pathlib import PurePosixPath

import pytest

from Scripts.header_coverage import Result, coverage
from Scripts.header_credits import INDEX
from Scripts.header_inventory import Blob, Inventory, Snapshot, _changes
from Scripts.header_mappings import MANIFEST
from Scripts.header_origins import Origin

assert __doc__
_TEXT = __doc__.split("\n\n", 1)[1].strip()
_ORIGIN = Origin("1" * 40, "Breno Farias", "2027-01-02")


def _text(path: str) -> str:
    """Adapt the fixture's valid title to the requested repository basename."""
    return _TEXT.replace("test_header_coverage.py", PurePosixPath(path).name)


def _web(path: str) -> bytes:
    """Wrap test text in its own native HTML or Markdown comment."""
    return f"<!--\n{_text(path)}\n-->\n".encode()


_ROOTS = {
    INDEX: _web(INDEX) + b"\n# Historical credit evidence\n",
    MANIFEST: _web(MANIFEST) + b"\n# File header mappings\n",
}


def _snapshot(files: dict[str, bytes], mode: str = "100644") -> Snapshot:
    """Produce deterministic equality keys for synthetic files and add both empty manifests."""
    return Snapshot("tip", {p: Blob(mode, sha256(b).hexdigest(), b) for p, b in (_ROOTS | files).items()})


def _report(files: dict[str, bytes], prior: dict[str, bytes] | None = None, imported: str = "") -> dict[str, Result]:
    """Reconcile fixture trees with optional previous bytes and a declared imported source."""
    base, head = _snapshot(prior or {}), _snapshot(files)
    return coverage(
        Inventory(base, head, _changes(base, head)),
        dict.fromkeys(head.entries, _ORIGIN),
        {imported} if imported else set(),
    )
