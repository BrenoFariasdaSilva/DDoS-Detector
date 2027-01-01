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


class Promotion(NamedTuple):
    """Bind one missing Python lambda to its surviving caller and newly documented implementation.

    Independently inspect the original expression, trace the new call through
    both candidate hosts and verify equivalent inputs, outputs and failures.
    Compare the native docstring with the behavior. Only after that review,
    record the three Detail fingerprints below with the review reference.
    They include complete host digests. Never infer approval from similarity
    or refresh changed fingerprints automatically.
    """

    removed: str
    caller: str
    added: str


PROMOTIONS: tuple[Promotion, ...] = (
    # #1071 reviewed #1070 at e4d11579 against f0879d70. The --caching_enabled
    # expression in pca.parse_cli_args moved to utils.pca_cli.cache_enabled.
    Promotion(
        "57b4f208ee4f2a8a953ec253bfc0c908e4b29f9a18d50905aa95889ba049ed67",
        "d00c99f715a4a59b63de1bffbb6e6106c1beac73195a0678508ee03ca5668d57",
        "5e9af05fc16a343cfccd05e23a771d60a931018cd92503519a5da53b969494be",
    ),
    # #1083 at 8873bc72 moves the --caching_enabled expression from
    # rfe.parse_cli_args at 0527f994 to utils.rfe_cli.cache_enabled.
    Promotion(
        "f73b8d343bd2efe03daffa8ade1aae8376297ad98e1cf99cc7a9c04ee3abc54d",
        "045548774dee9cff6d0283c1d6a800d21b987ff989b137d208b552e381e4eec8",
        "a6e82efa96d0758b651faead69b57d2b36e777ce6fccbd25548a9be0987b470b",
    ),
)


def _promoted(base: Summary, candidate: Summary) -> set[Identity]:
    """Recognize only exact one-to-one transfers without modifying measured coverage.

    Stale, ambiguous and reused approvals leave the original removal visible.
    Count lexical names across kinds and ordinals to reject shadowed definitions.
    The trusted summaries were verified by the regression index before this call.
    """
    if not PROMOTIONS or candidate.totals.total < base.totals.total:
        return set()
    prior = base.languages.get("Python")
    current = candidate.languages.get("Python")
    if not prior or not current or current.total < prior.total or current.direct < prior.direct:
        return set()

    def index(rows: tuple[Detail, ...]) -> dict[tuple[str, str], list[Detail]]:
        """Group ordinary Python names within the source host, excluding projected programs."""
        names: dict[tuple[str, str], list[Detail]] = defaultdict(list)
        for row in rows:
            key = row.identity
            if key.language == "Python" and key.path == key.program and key.path.endswith(".py"):
                names[key.path, key.name].append(row)
        return names

    uses = Counter(pin for record in PROMOTIONS for pin in record)
    sites: dict[str, list[Detail]] = defaultdict(list)
    for report in (base, candidate):
        for row in report.details:
            if row.fingerprint in uses:
                sites[row.fingerprint].append(row)
    if not sites:
        return set()
    before, after = index(base.details), index(candidate.details)
    accepted = set()
    for record in PROMOTIONS:
        if any(uses[pin] != 1 or len(sites[pin]) != 1 or not re.fullmatch("[0-9a-f]{64}", pin) for pin in record):
            continue
        old, caller, new = (sites[pin][0] for pin in record)
        origin, owner, target = old.identity, caller.identity, new.identity
        source = origin.path, origin.name
        parent = owner.path, owner.name
        destination = target.path, target.name
        if (
            origin.kind == "Lambda"
            and origin.name == owner.name + ".<lambda>"
            and origin.path == owner.path
            and old.mode == "missing"
            and not old.direct
            and not old.raw
            and not _findings(old)
            and before.get(source) == [old]
            and source not in after
            and owner.kind == target.kind == "FunctionDef"
            and len(before.get(parent, [])) == 1
            and before[parent][0].identity == owner
            and after.get(parent) == [caller]
            and destination not in before
            and after.get(destination) == [new]
            and target.name.isidentifier()
            and all(row.identity.ordinal == 1 for row in (old, caller, new))
            and all(row.direct and row.raw and row.mode == "native" and not _findings(row) for row in (caller, new))
        ):
            accepted.add(origin)
    return accepted


def regressions(base: Summary, candidate: Summary) -> tuple[Regression, ...]:
    """Report losses and new gaps in deterministic lexical order for two verified summaries.

    Match host, program, lexical name, kind and ordinal. Report removals and
    renames unless an exact reviewed lambda promotion applies. Permit old
    gaps and improvements unless a repeated family gains an occurrence.
    In that case ranks alone cannot prove which gap is old. Require coverage
    across that family. A missing contract and its structural explanation
    produce one diagnostic. Raise ValueError on inconsistent counts or keys.
    """
    before, after = _index(base), _index(candidate)
    promoted = _promoted(base, candidate)
    expanded = {_family(identity) for identity, _ in after.keys() - before.keys()}
    changes = []
    for key in sorted(before.keys() | after.keys()):
        if key not in after:
            old = before[key]
            if old.identity in promoted:
                continue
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
