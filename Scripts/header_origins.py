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

from collections import Counter, deque
from pathlib import Path
import re
from typing import NamedTuple

from Scripts.documentation_history import merge_base
from Scripts.header_inventory import Snapshot, _git, check_root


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
    tentative: set[str]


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
        "--find-copies=50%",
        "--find-copies-harder",
        "-l0",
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
        tentative = set()
        while len(fields) >= 2 and fields[0].startswith((b"\n:", b":")):
            _, mode, _, oid, status = fields.popleft().split()
            name = fields.popleft().decode()
            if status.startswith((b"R", b"C")):
                if status.startswith(b"R"):
                    changes[name] = b""
                name = fields.popleft().decode()
                if status != b"R100":
                    tentative.add(name)
            elif status not in (b"A", b"M", b"D", b"T"):
                raise ValueError("unexpected Git change")
            changes[name] = oid if mode in (b"100644", b"100755") else b""
        commits.append(_Commit(Origin(sha, author, created), parents.split(), changes, tentative))
    if list(fields) != [b""] or not commits or commits[-1].origin.commit != revision:
        raise ValueError("incomplete Git attribution history")
    return commits


# Empty IDs retain tombstones so reintroductions cannot claim a fresh creation date.
_State = dict[str, tuple[bytes, Origin | None]]


def _advance(commit: _Commit, parents: list[_State]) -> _State:
    """Rebuild one tree and reconcile inherited credits without trusting diff similarity.

    Only a unique removed source and one new destination qualify as an exact move.
    Similarity can withhold a new credit but cannot establish one or displace an inherited one.
    """
    state = parents[0].copy() if parents else {}
    inherited: dict[str, set[Origin | None]] = {}
    sources: dict[bytes, set[str]] = {}
    for parent in parents:
        for path, (oid, origin) in parent.items():
            inherited.setdefault(path, set()).add(origin)
            if oid:
                sources.setdefault(oid, set()).add(path)
    for path, oid in commit.changes.items():
        state[path] = oid, None
    live = {path for names in sources.values() for path in names}
    added = Counter(oid for path, (oid, _) in state.items() if path not in live)
    removed = {name for name in live if not state.get(name, (b"", None))[0]}
    for path in inherited:
        state.setdefault(path, (b"", None))
    for path, (oid, _) in state.items():
        if not oid:
            continue
        choices = inherited.get(path)
        origin = None
        if choices:
            if len(choices) == 1:
                origin = next(iter(choices))
        elif path in commit.tentative:
            continue
        elif oid in sources:
            names = sources[oid]
            if len(names) == 1 and names <= removed and added[oid] == 1:
                credits = inherited[next(iter(names))]
                if len(credits) == 1:
                    origin = next(iter(credits))
        elif not removed:
            origin = commit.origin
        state[path] = oid, origin
    return state


def origins(root: Path, snapshot: Snapshot) -> dict[str, Origin | None]:
    """Trace every committed inventory path, returning None for ambiguous lineage.

    Reject incomplete history or a final tree mismatch with ValueError. Release each
    ancestor after its last child. A blank author needs independent verification.
    """
    commits = _history(root, snapshot.revision)
    remaining = Counter(parent for item in commits for parent in item.parents)
    states: dict[str, _State] = {}
    for item in commits:
        if any(parent not in states for parent in item.parents):
            raise ValueError("missing Git attribution parent")
        states[item.origin.commit] = _advance(item, [states[parent] for parent in item.parents])
        for parent in item.parents:
            remaining[parent] -= 1
            if not remaining[parent]:
                del states[parent]
    tree = states[snapshot.revision]
    if {p: oid for p, (oid, _) in tree.items() if oid} != {p: b.oid.encode() for p, b in snapshot.entries.items()}:
        raise ValueError("history does not match header inventory")
    return {path: tree[path][1] for path in snapshot.entries}


def attribution(origin: Origin | None, header: str, *, prior: str = "", imported: bool = False) -> str:
    """Compare extracted header text with established credit and Git evidence without disclosing values.

    Pass the previous extracted header for changed or moved files and flag known
    imports. An empty result is a structural match only. Inspect old credits even
    when the earlier header was incomplete or used nonstandard field alignment.
    """

    def fields(text: str) -> tuple[list[str], list[str]]:
        """Collect all credit fields, retaining duplicates and partially populated earlier records."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        return (
            re.findall(r"(?mi)^[ \t]*Author[ \t]*:[ \t]*(.*)$", text),
            re.findall(r"(?mi)^[ \t]*Created[ \t]*:[ \t]*(.*)$", text),
        )

    current = fields(header)
    if any(old and old != new for old, new in zip(fields(prior), current)):
        return "changed credit"
    if imported:
        return "imported"
    if origin is None:
        return "ambiguous"
    if not origin.author or "@" in origin.author or not origin.created:
        return "unavailable"
    if current != ([origin.author], [origin.created]):
        return "credit mismatch"
    return ""
