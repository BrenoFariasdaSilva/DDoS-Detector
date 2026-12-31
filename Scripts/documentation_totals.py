"""Reconcile documentation coverage by occurrence, keeping manual decisions separate."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from hashlib import sha256
import json
import re
from typing import Literal, NamedTuple

from Scripts.contract_evidence import Identity, contract_evidence
from Scripts.documentation_mappings import Resolution, verify_mappings
from Scripts.language_inventory import LanguageInventory
from Scripts.source_inventory import NON_SOURCE, classify

_REFERENCE = r"https://github\.com/BrenoFariasdaSilva/DDoS-Detector/(?:issues|pull)/[1-9]\d*(?:#[\w-]+)?"


class Review(NamedTuple):
    """Record an independent decision against a specific snapshot and its evidence."""

    identity: Identity
    revision: str
    fingerprint: str
    decision: Literal["accepted", "inaccurate", "corrected", "blocked"]
    reference: str


class Detail(NamedTuple):
    """Attach diagnostics and optional review to one physical and lexical occurrence."""

    identity: Identity
    line: int
    column: int
    direct: bool
    raw: bool
    mode: str
    findings: tuple[tuple[str, str], ...]
    fingerprint: str
    prose_digest: str
    review: Review | None


def _detail(result: Resolution, review: Review | None, previous: Detail | None) -> Detail:
    """Require pinned review evidence and a changed contract for a verified correction."""
    row = result.row
    key = row.identity
    payload = [key, row.source_digest, row.line, row.column, result.mode, result.prose]
    digest = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    prose_digest = sha256(" ".join((result.prose or "").split()).encode()).hexdigest()
    findings = tuple(
        (code, message) for code, message in row.findings if code not in {"missing", "blank"} or result.mode != "mapped"
    )
    if review is not None:
        if (
            review.revision != row.revision
            or not re.fullmatch("[0-9a-f]{40}", review.revision)
            or review.fingerprint != digest
            or review.decision not in {"accepted", "inaccurate", "corrected", "blocked"}
            or not re.fullmatch(_REFERENCE, review.reference)
        ):
            raise ValueError(f"invalid review evidence for {key}")
        if result.mode == "missing" and review.decision != "blocked":
            raise ValueError(f"review requires documentation for {key}")
        if review.decision == "corrected" and (previous is None or previous.prose_digest == prose_digest or findings):
            raise ValueError(f"unverified correction for {key}")
    raw = bool(row.text and row.text.strip())
    return Detail(
        key, row.line, row.column, row.direct_required, raw, result.mode, findings, digest, prose_digest, review
    )


class Counts(NamedTuple):
    """Partition occurrences by channel, with overlapping raw, structural and review counts.

    Raw counts any nonblank reader text, even unmarked Make comments.
    Direct and indirect are denominators. Native includes direct docstrings
    and any runtime strings already present in projected Python or stubs.
    """

    total: int
    direct: int
    direct_present: int
    indirect: int
    native: int
    adjacent: int
    mapped: int
    missing: int
    raw: int
    flagged: int
    accepted: int
    inaccurate: int
    corrected: int
    blocked: int
    unreviewed: int


def _counts(rows: Sequence[Detail]) -> Counts:
    """Count sites once per dimension and check that coverage and review each balance."""
    modes = Counter(row.mode for row in rows)
    reviews = Counter(row.review.decision if row.review else "unreviewed" for row in rows)
    direct = sum(row.direct for row in rows)
    totals = Counts(
        len(rows),
        direct,
        sum(row.direct and row.mode == "native" for row in rows),
        len(rows) - direct,
        modes["native"],
        modes["adjacent"],
        modes["mapped"],
        modes["missing"],
        sum(row.raw for row in rows),
        sum(bool(row.findings) and row.mode != "missing" for row in rows),
        reviews["accepted"],
        reviews["inaccurate"],
        reviews["corrected"],
        reviews["blocked"],
        reviews["unreviewed"],
    )
    if (
        not rows
        or totals.native + totals.adjacent + totals.mapped + totals.missing != len(rows)
        or totals.accepted + totals.inaccurate + totals.corrected + totals.blocked + totals.unreviewed != len(rows)
        or totals.direct_present > totals.native
        or totals.native + totals.adjacent > totals.raw
    ):
        raise ValueError("inconsistent documentation counts")
    return totals


class Summary(NamedTuple):
    """Keep tracked file exclusions separate from site counts and generated output aliases."""

    revision: str
    totals: Counts
    languages: dict[str, Counts]
    details: tuple[Detail, ...]
    excluded: int
    exclusions: dict[str, str]
    generated: dict[str, str]

    def verify_counts(self) -> None:
        """Raise ValueError if stored totals disagree with the full or per-language detail rows."""
        if not self.revision or _counts(self.details) != self.totals:
            raise ValueError(f"{self.revision}: inconsistent documentation summary")
        groups: dict[str, list[Detail]] = defaultdict(list)
        for row in self.details:
            groups[row.identity.language].append(row)
        if {name: _counts(rows) for name, rows in groups.items()} != self.languages:
            raise ValueError(f"{self.revision}: inconsistent language totals")


def _exclusions(report: LanguageInventory) -> dict[str, str]:
    """Recheck ownership and require complete Python module and source evidence."""
    excluded = {}
    modules = set()
    sources = set()
    for path, kind in sorted(report.categories.items()):
        if classify(path) != kind:
            raise ValueError(f"{path}: inconsistent source classification")
        if kind in NON_SOURCE or kind == "media":
            excluded[path] = kind
        else:
            sources.add(path)
            if kind in {"Python", "Python stub"}:
                modules.add(path)
    if not report.revision or not sources or not report.source_digests or sources != report.source_digests.keys():
        raise ValueError("incomplete source inventory")
    for path, digest in report.source_digests.items():
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"{path}: invalid source digest")
    if Counter(site.path for site in report.python if site.kind == "Module") != Counter(modules):
        raise ValueError("inconsistent Python module inventory")
    return excluded


def summarize(
    report: LanguageInventory,
    mappings: str = "",
    reviews: Sequence[Review] = (),
    previous: LanguageInventory | None = None,
    previous_mappings: str = "",
) -> Summary:
    """Reconcile one inventory, optionally comparing corrections with a prior pinned inventory.

    Pass reviews only after independent verification of the referenced records.
    Supply the exact mapping text from each revision alongside its inventory.
    No network access or inference about scientific accuracy occurs here.
    """
    exclusions = _exclusions(report)
    entries = contract_evidence(report)
    indirect = {item.row.identity: item for item in verify_mappings(entries, mappings, allow_missing=True)}
    decisions = {review.identity: review for review in reviews}
    if len(decisions) != len(reviews):
        raise ValueError("duplicate review")
    prior: dict[Identity, Detail] = {}
    if previous is None and previous_mappings:
        raise ValueError("invalid prior mappings without inventory")
    if previous is not None:
        if (
            not isinstance(previous, LanguageInventory)
            or previous.revision == report.revision
            or not re.fullmatch("[0-9a-f]{40}", previous.revision)
        ):
            raise ValueError("invalid prior inventory")
        baseline = summarize(previous, previous_mappings)
        prior = {detail.identity: detail for detail in baseline.details}
    details = []
    groups: dict[str, list[Detail]] = defaultdict(list)
    for row in entries:
        key = row.identity
        if key.path in exclusions or not row.source_digest:
            raise ValueError(f"ineligible occurrence {key}")
        if row.direct_required:
            present = bool(row.text and row.text.strip())
            result = Resolution(row, "native" if present else "missing", row.text)
        else:
            result = indirect.pop(key)
        detail = _detail(result, decisions.pop(key, None), prior.get(key))
        details.append(detail)
        groups[key.language].append(detail)
    if decisions or indirect:
        raise ValueError(f"unbound decisions for {sorted(decisions.keys() | indirect.keys())}")
    languages = {language: _counts(group) for language, group in sorted(groups.items())}
    totals = _counts(details)
    if tuple(sum(values) for values in zip(*languages.values(), strict=True)) != totals:
        raise ValueError("language totals do not reconcile")
    return Summary(
        report.revision,
        totals,
        languages,
        tuple(details),
        len(exclusions),
        exclusions,
        dict(sorted(report.generated.items())),
    )
