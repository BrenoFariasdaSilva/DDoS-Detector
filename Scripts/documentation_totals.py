"""Reconcile documentation coverage by occurrence, keeping manual decisions separate."""

from hashlib import sha256
import json
import re
from typing import Literal, NamedTuple

from Scripts.contract_evidence import Identity
from Scripts.documentation_mappings import Resolution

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
