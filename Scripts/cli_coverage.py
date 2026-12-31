"""Reconcile public CLI documentation evidence for rollout and final verification."""

from collections.abc import Iterable, Mapping
from typing import NamedTuple

from Scripts.cli_action_coverage import Coverage, verify_actions
from Scripts.cli_exposure import Decision, Entry, reconcile
from Scripts.cli_manual import Manual, Names, Observed, verify_manual
from Scripts.cli_registration import registration_groups
from Scripts.help_pages import Arguments


class ParserReview(NamedTuple):
    """Bind a fresh isolated parser to its published section and prior review digest."""

    arguments: Arguments
    section: str
    approved: str


class ManualReview(NamedTuple):
    """Pair fresh manual observations with published advice and an independent approval."""

    observed: Observed
    manual: Manual
    approved: str


class Report(NamedTuple):
    """Retain per-entry counts, unmeasured inputs and justified exclusions separately."""

    entries: tuple[Coverage, ...]
    problems: tuple[str, ...]
    exclusions: tuple[str, ...]

    def lines(self) -> tuple[str, ...]:
        """Return ordered diagnostics without writing to a particular output stream."""
        return (
            *(row.report() for row in self.entries),
            *(f"blocked {message}" for message in self.problems),
            *(f"excluded {reason}" for reason in self.exclusions),
        )

    def require_complete(self) -> None:
        """Reject unknown denominators, unverified semantics and vacuous success."""
        if not self.entries or self.problems or any(row.problem for row in self.entries):
            raise ValueError("incomplete argument documentation")


def _is_manual(entry: Entry) -> bool:
    """Sort manual entries after parser destinations so forwarding can be verified."""
    return entry.mode == "manual"


def assess(
    sources: Mapping[str, bytes],
    launchers: Mapping[str, str],
    reviews: Iterable[tuple[Entry | Decision, str]],
    evidence: Mapping[str, ParserReview | ManualReview],
) -> Report:
    """Reconcile independent inventories, verifying terminal parsers before manual transports.

    Callers must supply all command sources, public launchers, fresh offline
    observations and separately reviewed pins. Reject stale classifications
    or unknown submissions with ValueError. Return partial results for
    rollout. Always call require_complete before claiming full coverage.
    """
    exposure = reconcile(sources, launchers, reviews)
    if evidence.keys() - launchers.keys():
        raise ValueError("unknown command evidence")
    problems = [f"{name} missing classification" for name in exposure.missing_entries]
    problems.extend(f"unreviewed source {path}" for path in exposure.uncovered_sources)
    problems.extend(f"unclassified {s.path}:{s.line}:{s.column}" for s in exposure.missing_sites)
    exclusions = tuple(
        f"{d.site.path}:{d.site.line}:{d.site.column} {d.reason}" for d in exposure.decisions if not d.owners
    )
    problems.extend(f"{name} unsupported parser entry" for name in exposure.unbacked)
    if problems:
        return Report((), tuple(problems), exclusions)
    entries: dict[str, Coverage] = {}
    destinations: dict[str, Names] = {}
    for entry in sorted(exposure.entries, key=_is_manual):
        name = entry.name
        record = evidence.get(name)
        assigned = tuple(d for d in exposure.decisions if name in d.owners)
        try:
            if entry.mode == "parser" and isinstance(record, ParserReview):
                groups = registration_groups(record.arguments.parser, launchers[name], assigned, sources)
                result = verify_actions(name, *record)
                if not result.problem:
                    destinations[name] = groups
            elif entry.mode == "manual" and isinstance(record, ManualReview):
                if any(d.site.kind in ("argument", "command") for d in assigned):
                    raise ValueError("parser registration needs parser evidence")
                result = verify_manual(entry, launchers, sources, *record, destinations)
            else:
                raise ValueError(f"missing or incompatible {entry.mode} evidence")
        except ValueError as error:
            problems.append(f"{name} unknown totals: {error}")
        else:
            entries[name] = result
    return Report(tuple(entries[name] for name in sorted(entries)), tuple(problems), exclusions)
