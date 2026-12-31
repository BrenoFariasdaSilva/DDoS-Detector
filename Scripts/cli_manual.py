"""Check source-bound manual CLI evidence without running a launcher or its delegates."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json

from Scripts.cli_action_coverage import Coverage, review_digest
from Scripts.cli_exposure import Entry, fingerprint
from Scripts.help_arguments import Note

Names = tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class Observed:
    """Describe isolated reader results separately from the documentation.

    Group accepted spellings per local action in registration order. Give
    the destination entry and the groups it owns for pass-through inputs.
    Record ordered public probe outcomes including quoting and invalid
    input. Use synthetic values only. Never execute the actual operation.
    """

    local: Names
    probes: tuple[str, ...]
    delegate: str = ""
    forwarded: Names = ()


@dataclass(frozen=True)
class Manual:
    """Supply reviewed notes keyed by each complete local spelling group.

    Include a description in each note. Explain quoting and ordering even
    when all arguments are delegated. Give an explicit reason for a command
    with neither local nor delegated arguments.
    """

    notes: tuple[Note, ...]
    quoting: str
    no_arguments: str = ""


def _names(groups: Names) -> set[str]:
    """Reject missing names and multiple owners for the same spelling."""
    names: set[str] = set()
    for group in groups:
        if not group:
            raise ValueError("empty spelling group")
        for name in group:
            if not name.strip() or name in names:
                raise ValueError("empty or duplicate spelling")
            names.add(name)
    return names


def manual_digest(
    entry: Entry,
    launchers: Mapping[str, str],
    sources: Mapping[str, bytes],
    observed: Observed,
    manual: Manual,
) -> str:
    """Pin the reviewed exposure fingerprint, isolated observations and published advice.

    Only compute a new approval after comparing the documentation with
    source and independent positive and negative probes. Do not calculate
    the approval in the verification path.
    """
    source_stamp = fingerprint(entry, launchers, sources)
    destination = launchers.get(observed.delegate) if observed.delegate else None
    data = json.dumps([source_stamp, destination, asdict(observed), asdict(manual)], sort_keys=True)
    return review_digest(entry.name, data, "manual-v1")


def verify_manual(
    entry: Entry,
    launchers: Mapping[str, str],
    sources: Mapping[str, bytes],
    observed: Observed,
    manual: Manual,
    approved: str,
    destinations: Mapping[str, Names],
) -> Coverage:
    """Return local counts only or raise ValueError for inconsistent evidence.

    Use a reconciled public manual entry. Supply fresh observations and
    independently verified terminal destination groups. Include every
    forwarding dependency in the entry and check destination documentation
    separately. Unsupported partial forwarding requires separate review.
    Never include internal-only workers in the public launcher inventory.
    """
    if entry.mode != "manual" or not observed.probes or not all(item.strip() for item in observed.probes):
        raise ValueError("missing manual observations")
    names = _names(observed.local)
    # The verified destination owns scope. Different subcommands may reuse flags.
    forwarded = {name for group in observed.forwarded for name in _names((group,))}
    if observed.delegate:
        target = observed.delegate
        if target == entry.name or target not in launchers or launchers[target] not in entry.dependencies:
            raise ValueError("unbound forwarding destination")
        if not forwarded or observed.forwarded != destinations.get(target):
            raise ValueError("unsupported forwarded arguments")
    elif forwarded:
        raise ValueError("missing forwarding destination")
    if names & forwarded:
        raise ValueError("duplicate forwarded argument")
    if bool(names or forwarded) == bool(manual.no_arguments.strip()):
        raise ValueError("inconsistent no-argument decision")
    if tuple(note.key for note in manual.notes) != observed.local:
        raise ValueError("missing or unsupported local arguments")
    if not manual.quoting.strip():
        raise ValueError("missing quoting rules")
    for note in manual.notes:
        if not all(text.strip() for key, text in vars(note).items() if key != "key"):
            raise ValueError("incomplete manual argument detail")
    if manual_digest(entry, launchers, sources, observed, manual) != approved:
        raise ValueError("missing or stale manual review")
    return Coverage(entry.name, len(observed.local), len(names))
