"""Bind documentation to individual source occurrences without reading or executing host code.

Use one JSON array per line, as returned by mapping_line. The fields are path,
language, program, qualified name, kind, ordinal, physical line, byte column,
reviewed reason, prose and fingerprint. Supply a reason for indirect evidence,
including why adding a runtime string would be unsafe for generated programs.
The fingerprint binds the row to the complete host bytes in the same inventory.
Any host edit requires renewed review. Never refresh fingerprints automatically.
"""

from hashlib import sha256
import json
import re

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


def mapping_line(row: Evidence, reason: str, prose: str) -> str:
    """Encode one reviewed decision for an occurrence eligible for indirect documentation."""
    if row.direct_required:
        raise ValueError(f"direct documentation required for {row.identity}")
    if not row.source_digest or not re.fullmatch("[0-9a-f]{64}", row.source_digest):
        raise ValueError(f"missing source fingerprint for {row.identity}")
    _check_prose(reason, row.identity)
    _check_prose(prose, row.identity)
    fields: list[object] = [*row.identity, row.line, row.column, reason, prose]
    digest = sha256(_encode([row.source_digest, *fields]).encode()).hexdigest()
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
