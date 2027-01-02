"""Trace structural file creation evidence through committed Git history.

================================================================================
Header Attribution Evidence (header_origins.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Compares claimed credits with local creation evidence without rewriting headers.

Core capabilities:
    - Follows unambiguous exact moves and reconciles origins across merge parents.
    - Keeps inherited credits and unresolved histories subject to separate review.

Usage:
    - Pass an inventory snapshot to origins and compare extracted fields with attribution.

Outputs:
    - Returns path evidence and diagnostic codes without publishing author addresses.

Notes & conventions:
    - A Git match alone cannot establish imported authorship or factual accuracy.

Execution Modes:
    - Reads complete local history in one traversal without fetching or checking out files.

TODOs:
    - No automatic author alias resolution is planned.

Dependencies:
    - Requires Git, Python and the repository history and inventory readers.
"""

from collections import deque
from pathlib import Path
import re
from typing import NamedTuple

from Scripts.documentation_history import merge_base
from Scripts.header_inventory import _git, check_root


class Origin(NamedTuple):
    """Identify one creation commit and author-local date, withholding unsafe author names."""

    commit: str
    author: str
    created: str


class _Commit(NamedTuple):
    """Describe a graph node and its complete first-parent change set keyed by literal path."""

    origin: Origin
    parents: list[str]
    changes: dict[str, bytes]


def _history(root: Path, revision: str) -> list[_Commit]:
    """Read oldest ancestors first and parse raw NUL fields without passing Git any filenames."""
    check_root(root, revision)
    merge_base(root, revision, revision)
    data = _git(
        root,
        "log",
        "--root",
        "--encoding=UTF-8",
        "--no-mailmap",
        "--no-show-signature",
        "--no-decorate",
        "--no-notes",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--topo-order",
        "--reverse",
        "--diff-merges=first-parent",
        "--no-abbrev",
        "--raw",
        "-z",
        "--format=%H%x00%P%x00%as%x00%an",
        revision,
        "--",
    )
    fields = deque(data.split(b"\0"))
    commits = []
    while len(fields) >= 5:
        sha, parents, created, author = (fields.popleft().decode(errors="replace") for _ in range(4))
        if not re.fullmatch("[a-f0-9]{40}", sha):
            raise ValueError("invalid commit metadata")
        if "@" in author or "\ufffd" in author or not author.isprintable():
            author = ""
        changes = {}
        while len(fields) >= 2 and fields[0].startswith((b"\n:", b":")):
            _, mode, _, oid, status = fields.popleft().split()
            name = fields.popleft().decode()
            if status not in (b"A", b"M", b"D", b"T"):
                raise ValueError("unexpected Git change")
            changes[name] = oid if mode in (b"100644", b"100755") else b""
        commits.append(_Commit(Origin(sha, author, created), parents.split(), changes))
    if list(fields) != [b""] or not commits or commits[-1].origin.commit != revision:
        raise ValueError("incomplete Git attribution history")
    return commits
