"""Reconcile CLI discovery with source-bound reviews before counting any arguments."""

from collections.abc import Iterable, Mapping
from hashlib import sha256
import json
from typing import NamedTuple

from Scripts.cli_discovery import Site, discover


class Entry(NamedTuple):
    """Describe an independently inventoried public command and its parser or manual interface."""

    name: str
    mode: str
    reason: str
    dependencies: tuple[str, ...] = ()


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
    paths: set[str] = set()
    owners: tuple[str, ...]
    if isinstance(record, Entry):
        if record.mode not in ("parser", "manual"):
            raise ValueError("unsupported entry mode")
        if type(record.dependencies) is not tuple or len(set(record.dependencies)) != len(record.dependencies):
            raise ValueError("invalid or duplicate command dependencies")
        paths.update(record.dependencies)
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


class Exposure(NamedTuple):
    """Retain reviewed assignments and every outstanding classification for the rollout."""

    entries: tuple[Entry, ...]
    decisions: tuple[Decision, ...]
    missing_entries: tuple[str, ...]
    missing_sites: tuple[Site, ...]
    unbacked: tuple[str, ...]
    uncovered_sources: tuple[str, ...]

    def require_complete(self) -> None:
        """Block a final count when the public inventory is empty or classifications are incomplete."""
        if not self.entries or self.missing_entries or self.missing_sites or self.unbacked or self.uncovered_sources:
            raise ValueError(
                f"entry coverage incomplete: {len(self.missing_entries)} missing entries, "
                f"{len(self.missing_sites)} missing decisions, {len(self.unbacked)} unsupported entries, "
                f"{len(self.uncovered_sources)} unreviewed sources"
            )


def reconcile(
    sources: Mapping[str, bytes],
    expected: Mapping[str, str],
    reviews: Iterable[tuple[Entry | Decision, str]],
) -> Exposure:
    """Check reviewed classifications against independent entry paths and fresh discovery.

    Supply the tracked command sources, including intermediary imports and
    helpers, and a separately reviewed inventory mapping each public command
    to its launcher. Non-Python launchers require manual records.
    Name intermediary files without discovered
    sites in the consuming entry's dependencies. The caller must independently
    verify the command source inventory and delegation chains. Reject malformed, stale or conflicting evidence.
    Call require_complete before using the results for final coverage.
    """
    if not expected:
        raise ValueError("empty public command inventory")
    for name, path in expected.items():
        if not name.strip() or not path.strip() or path not in sources:
            raise ValueError(f"invalid public entry {name}")
    python = {path: data for path, data in sources.items() if path.endswith(".py")}
    sites = set(discover(python)) if python else set()
    entries = {}
    decisions = {}
    for record, stamp in reviews:
        if fingerprint(record, expected, sources) != stamp:
            raise ValueError("stale command review")
        if isinstance(record, Entry):
            if record.name in entries:
                raise ValueError(f"duplicate entry {record.name}")
            entries[record.name] = record
        else:
            if record.site not in sites or record.site in decisions:
                raise ValueError(f"unknown or duplicate decision {record.site}")
            decisions[record.site] = record
    launches = set()
    parsers = set()
    for site, decision in decisions.items():
        for owner in decision.owners:
            if site.path == expected[owner]:
                launches.add(owner)
            if site.kind in {"parser", "parse", "argument", "command"}:
                parsers.add(owner)
    unbacked = {name for name, entry in entries.items() if entry.mode == "parser" and name not in launches & parsers}
    covered = {site.path for site in decisions}
    for entry in entries.values():
        covered.add(expected[entry.name])
        covered.update(entry.dependencies)
    return Exposure(
        tuple(sorted(entries.values())),
        tuple(sorted(decisions.values())),
        tuple(sorted(set(expected) - entries.keys())),
        tuple(sorted(sites - decisions.keys())),
        tuple(sorted(unbacked)),
        tuple(sorted(set(sources) - covered)),
    )
