"""Compare verified documentation snapshots without reading Git or changing coverage policy."""

from collections import Counter, defaultdict
import re
from typing import NamedTuple

from Scripts.contract_evidence import Identity
from Scripts.documentation_totals import Detail, Summary


class Regression(NamedTuple):
    """Locate a removal in the baseline or a new problem in the candidate."""

    revision: str
    identity: Identity
    line: int
    column: int
    code: str
    message: str


def _programs(rows: tuple[Detail, ...]) -> dict[tuple[str, str], tuple[str, int]]:
    """Rank projected programs in source order within each host and interpreter context.

    Ignore physical line, column and nested byte offsets for matching only.
    Keep lexical anchors such as workflow jobs, fence numbers and browser
    methods. Never discard the stored coordinates used for diagnostics.
    """
    families: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        key = row.identity
        suffix = key.program.removeprefix(key.path)
        if not key.path or not key.program.startswith(key.path) or (suffix and not suffix.startswith(":")):
            raise ValueError(f"invalid program for {key}")
        suffix = re.sub(r":\d+:\d+", ":position", suffix)
        families[key.path, re.sub(r"@\d+", "@offset", suffix)].add(key.program)

    def position(program: str) -> tuple[tuple[int, ...], str]:
        """Order numeric positions arithmetically with exact spelling as a tie breaker."""
        return tuple(map(int, re.findall(r"\d+", program))), program

    return {
        (path, program): (family, rank)
        for (path, family), programs in families.items()
        for rank, program in enumerate(sorted(programs, key=position))
    }


def _index(summary: Summary) -> dict[tuple[Identity, int], Detail]:
    """Reject empty, repeated or inconsistent occurrences before comparing coverage."""
    summary.verify_counts()
    programs = _programs(summary.details)
    result = {}
    for row in summary.details:
        key = row.identity
        family, rank = programs[key.path, key.program]
        match = (key._replace(program=family), rank)
        if match in result or key.ordinal < 1 or row.line < 1 or row.column < 0:
            raise ValueError(f"{summary.revision}: duplicate or invalid occurrence {key}")
        result[match] = row
    return result


def _family(identity: Identity) -> Identity:
    """Ignore reader-assigned ordinals only when checking for ambiguous insertions.

    Browser calls, fences, workflow steps and container commands carry their
    own counters. Preserve method names, job names and instruction kinds.
    """
    program = re.sub(r":\d+(?=[:@.]|$)", ":ordinal", identity.program)
    return identity._replace(program=program, ordinal=0)


def _findings(row: Detail) -> Counter[tuple[str, str]]:
    """Compare duplicate wording by contract, independent of a shrinking group size."""
    issues = Counter((code, row.prose_digest if code == "duplicate" else message) for code, message in row.findings)
    if row.review and row.review.decision in {"blocked", "inaccurate"}:
        issues["review", row.review.decision] += 1
    return issues


def regressions(base: Summary, candidate: Summary) -> tuple[Regression, ...]:
    """Report losses and new gaps in deterministic lexical order for two verified summaries.

    Match host, program, lexical name, kind and ordinal. Report every removal,
    including renames, even when another declaration replaces it. Permit old
    gaps and improvements unless a repeated family gains an occurrence.
    In that case ranks alone cannot prove which gap is old. Require coverage
    across that family. A missing contract and its structural explanation
    produce one diagnostic. Raise ValueError on inconsistent counts or keys.
    """
    before, after = _index(base), _index(candidate)
    expanded = {_family(identity) for identity, _ in after.keys() - before.keys()}
    changes = []
    for key in sorted(before.keys() | after.keys()):
        if key not in after:
            old = before[key]
            changes.append(
                Regression(base.revision, old.identity, old.line, old.column, "removed", "occurrence no longer present")
            )
            continue
        row = after[key]
        previous = before.get(key)
        problems = _findings(row)
        if previous is not None:
            if _family(key[0]) in expanded:
                if row.mode == previous.mode == "missing" and not problems:
                    problems["ambiguous", "uncovered occurrence in an expanded family"] += 1
            else:
                problems -= _findings(previous)
            if previous.direct != row.direct:
                problems["eligibility", "direct documentation requirement changed"] += 1
        if row.mode == "missing" and (previous is None or previous.mode != "missing"):
            if not any(code in {"missing", "blank"} for code, _ in problems):
                problems["missing", "provide an adjacent or mapped contract"] += 1
        for code, message in sorted(problems.elements()):
            if code == "duplicate":
                message = "repeated contract wording"
            changes.append(Regression(candidate.revision, row.identity, row.line, row.column, code, message))
    return tuple(changes)
