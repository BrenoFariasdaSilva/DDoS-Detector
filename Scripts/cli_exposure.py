"""Reconcile CLI discovery with source-bound reviews before counting any arguments."""

from collections.abc import Mapping
from hashlib import sha256
import json
from typing import NamedTuple

from Scripts.cli_discovery import Site


class Entry(NamedTuple):
    """Describe an independently inventoried public command and its parser or manual interface."""

    name: str
    mode: str
    reason: str


class Decision(NamedTuple):
    """Assign one exact site to every consuming entry, or justify an internal site with no owners."""

    site: Site
    owners: tuple[str, ...]
    reason: str


def fingerprint(record: Entry | Decision, expected: Mapping[str, str], sources: Mapping[str, bytes]) -> str:
    """Bind review text to its source bytes and all independently supplied entry paths.

    Calculate only after reviewing the named sources and the decision. Never
    refresh stored digests automatically. A match confirms freshness, not
    the accuracy of a human classification.
    """
    if not isinstance(record.reason, str) or not record.reason.strip():
        raise ValueError("missing review reason")
    paths = set()
    owners: tuple[str, ...]
    if isinstance(record, Entry):
        if record.mode not in ("parser", "manual"):
            raise ValueError("unsupported entry mode")
        owners = (record.name,)
        kind = "entry"
    else:
        owners = record.owners
        if type(owners) is not tuple or len(set(owners)) != len(owners):
            raise ValueError("invalid or duplicate owners")
        kind = "decision"
        paths.add(record.site.path)
    links = []
    for name in owners:
        if name not in expected:
            raise ValueError(f"unknown entry {name}")
        paths.add(expected[name])
        links.append((name, expected[name]))
    digests = []
    for path in sorted(paths):
        if path not in sources:
            raise ValueError(f"missing command source {path}")
        digests.append((path, sha256(sources[path]).hexdigest()))
    return sha256(json.dumps([kind, record, links, digests], separators=(",", ":")).encode()).hexdigest()
