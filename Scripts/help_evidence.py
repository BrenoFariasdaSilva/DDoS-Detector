"""Reconcile isolated Make observations with independently discovered public rules."""

from collections.abc import Iterable
from enum import Enum
import json
import re
from typing import NamedTuple

Rule = tuple[str, str]


class Route(NamedTuple):
    """Identify a mandatory form by Makefile, public target and invocation order."""

    path: str
    target: str
    form: str

    def arguments(self) -> tuple[str, ...]:
        """Return literal arguments for a guarded Make probe without invoking a shell."""
        return {
            "index": ("help",),
            "suffix": (self.target, "help"),
            "prefix": ("help", self.target),
            "selector": ("help", "TARGET=" + self.target),
            "argument": (self.target, "ARGS=--help"),
            "short": (self.target, "ARGS=-h"),
        }[self.form]


class Outcome(Enum):
    """Distinguish safe routing from exact verified content and unsuccessful probes."""

    VERIFIED = "verified"
    ROUTED = "routed"
    FAILED = "failed"
    UNTESTED = "untested"


class Observation(NamedTuple):
    """Bind a safe probe result to one revision, platform and required invocation.

    Use VERIFIED only after checking exact reviewed output and side-effect
    guards. Use ROUTED for safe legacy responses awaiting detailed review.
    Report unsupported environments as UNTESTED with a public reason.
    """

    revision: str
    platform: str
    route: Route
    outcome: Outcome
    reason: str = ""


def routes(rules: set[Rule]) -> tuple[Route, ...]:
    """Require one global menu per entry point and five detailed forms per rule."""
    if not rules or any(not path.strip() or not target.strip() for path, target in rules):
        raise ValueError("missing public rule identity")
    expected = {Route(path, "", "index") for path, _ in rules}
    for path, target in rules:
        for form in ("suffix", "prefix", "selector", "argument", "short"):
            expected.add(Route(path, target, form))
    return tuple(sorted(expected))


class Matrix(NamedTuple):
    """Retain every required observation, including explicit gaps for absent results."""

    rows: tuple[Observation, ...]

    def require_complete(self) -> None:
        """Block final acceptance unless every route has verified content."""
        if not self.rows or any(row.outcome is not Outcome.VERIFIED for row in self.rows):
            raise ValueError("incomplete public help evidence")

    def report(self) -> str:
        """Return stable JSON with raw platform totals and per-invocation diagnostics."""
        totals = {}
        for platform in sorted({row.platform for row in self.rows}):
            rows = [row for row in self.rows if row.platform == platform]
            pages = {(row.route.path, row.route.target) for row in rows if row.route.target}
            incomplete = {
                (row.route.path, row.route.target)
                for row in rows
                if row.route.target and row.outcome is not Outcome.VERIFIED
            }
            menus = [row for row in rows if not row.route.target]
            totals[platform] = {
                "pages": [len(pages - incomplete), len(pages)],
                "indexes": [sum(row.outcome is Outcome.VERIFIED for row in menus), len(menus)],
                "safe_routes": [sum(row.outcome in (Outcome.ROUTED, Outcome.VERIFIED) for row in rows), len(rows)],
                "verified": [sum(row.outcome is Outcome.VERIFIED for row in rows), len(rows)],
                "untested": sum(row.outcome is Outcome.UNTESTED for row in rows),
                "failed": sum(row.outcome is Outcome.FAILED for row in rows),
            }
        details = [
            dict(row._asdict(), route=row.route._asdict(), arguments=row.route.arguments(), outcome=row.outcome.value)
            for row in self.rows
        ]
        return json.dumps({"platforms": totals, "observations": details}, sort_keys=True) + "\n"


def reconcile_routes(
    rules: set[Rule], platforms: set[str], revision: str, observations: Iterable[Observation]
) -> Matrix:
    """Compare fresh probes with independently supplied rules, host requirements and Git SHA.

    Never infer required platforms from successful jobs. Reject stale,
    duplicate and unexpected results. Fill missing observations explicitly
    so a partial matrix can be reported without claiming complete coverage.
    """
    if not platforms or any(not name.strip() for name in platforms):
        raise ValueError("missing required platforms")
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("invalid revision")
    expected = {(platform, route) for route in routes(rules) for platform in platforms}
    seen = {}
    for row in observations:
        key = row.platform, row.route
        if row.revision != revision or key not in expected or key in seen:
            raise ValueError("stale, unexpected or duplicate observation")
        if not isinstance(row.outcome, Outcome) or not isinstance(row.route, Route):
            raise ValueError("invalid observation")
        if row.outcome is not Outcome.VERIFIED and not row.reason.strip():
            raise ValueError("missing diagnostic")
        seen[key] = row
    for platform, route in expected - seen.keys():
        seen[platform, route] = Observation(revision, platform, route, Outcome.UNTESTED, "missing observation")
    return Matrix(tuple(seen[key] for key in sorted(expected)))
