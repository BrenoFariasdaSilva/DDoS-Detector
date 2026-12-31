"""Bind documentation to individual source occurrences without reading or executing host code.

Use one JSON array per line, as returned by mapping_line. The fields are path,
language, program, qualified name, kind, ordinal, physical line, byte column,
reviewed reason, prose and fingerprint. Supply a reason for indirect evidence,
including why adding a runtime string would be unsafe for generated programs.
The fingerprint binds the row to the complete host bytes in the same inventory.
Any host edit requires renewed review. Never refresh fingerprints automatically.
"""

from collections.abc import Iterable
from hashlib import sha256
import json
import re
from typing import Literal, NamedTuple

from Scripts.contract_evidence import Evidence, Identity


def _check_prose(text: str, key: Identity) -> str:
    """Reject blank summaries, placeholders and restated names before semantic review."""
    normalized = " ".join(text.casefold().split()).rstrip(".")
    name = key.name.rsplit(".", 1)[-1].strip("_").casefold()
    if (
        not any(char.isalpha() for char in normalized)
        or normalized in {name, name.replace("_", " "), name + "()"}
        or re.match(r"^(?:todo|tbd|fixme|placeholder|not implemented|insert docstring)\b", normalized)
    ):
        raise ValueError(f"invalid contract text for {key}")
    return normalized


def _encode(fields: list[object]) -> str:
    """Serialize a single portable line with stable punctuation and escaped Unicode."""
    return json.dumps(fields, ensure_ascii=True, separators=(",", ":"))


def _digest(row: Evidence) -> str:
    """Require a complete host snapshot for every indirect occurrence."""
    if not row.source_digest or not re.fullmatch("[0-9a-f]{64}", row.source_digest):
        raise ValueError(f"missing source fingerprint for {row.identity}")
    return row.source_digest


def mapping_line(row: Evidence, reason: str, prose: str) -> str:
    """Encode one reviewed decision for an occurrence eligible for indirect documentation."""
    if row.direct_required:
        raise ValueError(f"direct documentation required for {row.identity}")
    _check_prose(reason, row.identity)
    _check_prose(prose, row.identity)
    fields: list[object] = [*row.identity, row.line, row.column, reason, prose]
    digest = sha256(_encode([_digest(row), *fields]).encode()).hexdigest()
    return _encode([*fields, digest])


def _parse(line: str, number: int, records: dict[Identity, Evidence]) -> tuple[Identity, str]:
    """Match canonical fields to a current site before accepting its fingerprint."""
    try:
        fields = json.loads(line)
        if not isinstance(fields, list) or len(fields) != 11:
            raise ValueError("expected eleven fields")
        if any(type(value) is not (int if 5 <= index <= 7 else str) for index, value in enumerate(fields)):
            raise ValueError("invalid field type")
        key = Identity(*fields[:6])
        if key not in records:
            raise ValueError(f"unbound mapping for {key}")
        expected = mapping_line(records[key], fields[8], fields[9])
        if _encode(fields) != expected:
            raise ValueError(f"stale mapping for {key}")
        return key, fields[9]
    except ValueError as error:
        raise ValueError(f"mapping line {number}: {error}") from error


class Resolution(NamedTuple):
    """Keep evidence and its disposition together, including unmapped rollout gaps."""

    row: Evidence
    mode: Literal["native", "adjacent", "mapped", "missing"]
    prose: str | None


def _existing(row: Evidence) -> Resolution:
    """Use native Python text, reader-bound JSDoc or an explicit Make contract block."""
    text = row.text
    if text is not None:
        if row.identity.language == "Python":
            return Resolution(row, "native", text)
        if row.identity.language == "JavaScript" and text.startswith("/**") and text.endswith("*/"):
            body = re.sub(r"(?m)^[ \t]*\* ?", "", text[3:-2]).strip()
            if body.startswith("@"):
                raise ValueError(f"invalid contract summary for {row.identity}")
            return Resolution(row, "adjacent", body)
        if row.identity.language == "Make":
            if len(re.findall(r"(?m)^[ \t]*Contract:", text)) > 1:
                raise ValueError(f"competing Make contracts for {row.identity}")
            if not text.startswith("Contract:"):
                return Resolution(row, "missing", None)
            return Resolution(row, "adjacent", text.removeprefix("Contract:").strip())
    return Resolution(row, "missing", None)


def verify_mappings(entries: Iterable[Evidence], text: str, *, allow_missing: bool = False) -> tuple[Resolution, ...]:
    """Resolve every indirect site once, failing on malformed evidence even during rollout.

    Use allow_missing only to enumerate gaps for reporting. Direct requirements
    remain with the Python checker. No mapping can override an existing contract.
    A verified fingerprint proves reviewed bytes, never semantic correctness.
    """
    records: dict[Identity, Evidence] = {}
    revision = None
    for row in entries:
        if revision is None:
            revision = row.revision
        if revision != row.revision or row.identity in records:
            raise ValueError(f"mixed revisions or duplicate occurrence {row.identity}")
        records[row.identity] = row
    if not records:
        raise ValueError("empty evidence inventory")
    mapped: dict[Identity, str] = {}
    for number, line in enumerate(text.splitlines(), 1):
        key, prose = _parse(line, number, records)
        if key in mapped:
            raise ValueError(f"duplicate mapping for {key}")
        mapped[key] = prose
    result = []
    used: dict[str, Identity] = {}
    for key, row in sorted(records.items()):
        if row.direct_required:
            continue
        _digest(row)
        resolved = _existing(row)
        if key in mapped:
            if resolved.mode != "missing":
                raise ValueError(f"mapping conflicts with existing evidence for {key}")
            resolved = Resolution(row, "mapped", mapped[key])
        if resolved.prose is None:
            if not allow_missing:
                raise ValueError(f"missing documentation for {key}")
        else:
            normalized = _check_prose(resolved.prose, key)
            if normalized in used:
                raise ValueError(f"duplicate contract text for {key} and {used[normalized]}")
            used[normalized] = key
        result.append(resolved)
    return tuple(result)
