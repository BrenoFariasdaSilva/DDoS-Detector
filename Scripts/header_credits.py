"""Match offline historical credit records to unresolved file header claims.

================================================================================
Historical Credit Reader (header_credits.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Checks the identity and scope of evidence supplied for unresolved file credits.

Core capabilities:
    - Reads ordered Markdown list fields from a required index and optional partitions.
    - Checks exact paths, source bytes, header content and outstanding attribution reasons.

Usage:
    - Supply committed files and independently extracted claims to read_credits.

Outputs:
    - Returns mechanical matches without changing files or contacting public sources.

Notes & conventions:
    - Independent reviewers must verify historical facts and cited sources separately.

Execution Modes:
    - Library calls operate on caller-supplied snapshots only.

TODOs:
    - No alternate evidence providers are currently supported.

Dependencies:
    - Uses Python and repository header, web comment and attribution checks.
"""

from collections.abc import Iterator, Mapping
from hashlib import sha256
from pathlib import PurePosixPath
import re
from typing import NamedTuple
import unicodedata

from Scripts.file_header import validate_header
from Scripts.header_origins import Origin, attribution
from Scripts.python_headers import Header
from Scripts.web_headers import inspect_header

INDEX = "docs/header-credits/index.md"
_PARTITION = re.compile(r"docs/header-credits/[a-z0-9]+(?:-[a-z0-9]+)*\.md")
_REFERENCE = re.compile(r"https://github\.com/[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*/[a-zA-Z0-9_.-]+/commit/[0-9a-f]{40}")
_LABELS = ("Partition", "Path", "Source SHA-256", "Header SHA-256", "Reason", "Author", "Created", "URL", "Rationale")


class Claim(NamedTuple):
    """Carry the authoritative extracted header, Git origin, earlier credit text and import status."""

    header: Header
    origin: Origin | None
    prior: str
    imported: bool


class Record(NamedTuple):
    """Locate one mechanically matched claim for independent historical review."""

    partition: str
    line: int
    path: str
    source_digest: str
    header_digest: str
    reason: str
    author: str
    created: str
    evidence: str
    rationale: str


def _records(partition: str, data: bytes) -> Iterator[Record]:
    """Parse a complete native Markdown partition, reporting locations without quoting private input."""
    if not _PARTITION.fullmatch(partition):
        raise ValueError("invalid credit partition path")
    header = inspect_header(data, partition)
    text = data.decode(errors="replace").replace("\r\n", "\n").removesuffix("\n")
    prefix, *blocks = text.split("\n\n- Partition: ")
    if header.issues or prefix != f"<!--\n{header.text}\n-->\n\n# Historical credit evidence":
        raise ValueError(f"{partition}: invalid credit partition")
    # Inspect a separate copy. Reject encoded octets and character references
    # before downstream URL or HTML decoding can reveal an address.
    normalized = unicodedata.normalize("NFKC", text)
    if re.search(r"[@\r\ufffd]|%[0-9a-fA-F]{2}|&(?:#|amp|AMP|[a-zA-Z][a-zA-Z0-9]*;)", normalized):
        raise ValueError(f"{partition}: unsafe credit text")
    line = prefix.count("\n") + 3
    for block in blocks:
        rows = ("- Partition: " + block).split("\n")
        values = []
        for row, label in zip(rows, _LABELS):
            value = row.removeprefix(f"- {label}: ")
            if value == row or not value or value != value.strip() or not value.isprintable():
                raise ValueError(f"{partition}:{line}: invalid {label} field")
            values.append(value)
        if len(rows) != len(_LABELS) or values[0] != partition:
            raise ValueError(f"{partition}:{line}: incomplete or relocated credit")
        yield Record(partition, line, *values[1:])
        line += len(rows) + 1


def _check(record: Record, source: bytes, claim: Claim) -> None:
    """Recompute the outstanding reason and require a precise source citation and unchanged credit."""
    where = f"{record.partition}:{record.line}"
    path = record.path
    file = PurePosixPath(path)
    if file.is_absolute() or re.match("[a-zA-Z]:", path) or ".." in file.parts or "\\" in path or str(file) != path:
        raise ValueError(f"{where}: invalid target")
    text = claim.header.text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if claim.header.issues or validate_header(text, file.name):
        raise ValueError(f"{where}: missing or malformed header")
    if sha256(source).hexdigest() != record.source_digest or sha256(text.encode()).hexdigest() != record.header_digest:
        raise ValueError(f"{where}: stale credit")
    reason = attribution(claim.origin, text, prior=claim.prior, imported=claim.imported)
    if reason not in {"ambiguous", "unavailable", "imported", "credit mismatch"} or reason != record.reason:
        raise ValueError(f"{where}: ineligible attribution")
    if text.split("\n")[3:5] != [f"Author      : {record.author}", f"Created     : {record.created}"]:
        raise ValueError(f"{where}: inconsistent original credit")
    if not _REFERENCE.fullmatch(record.evidence) or record.evidence.split("/")[4] in {".", ".."}:
        raise ValueError(f"{where}: expected a GitHub commit permalink")
    if record.evidence.endswith("/" + "0" * 40) or len(set(re.findall(r"[^\W\d_]+", record.rationale.casefold()))) < 5:
        raise ValueError(f"{where}: incomplete public evidence")


def read_credits(files: Mapping[str, bytes], claims: Mapping[str, Claim]) -> dict[str, Record]:
    """Match every credit record to the same snapshot, raising ValueError on stale or invalid evidence.

    Supply one independently extracted claim per target with previous credit text
    from the comparison base, including prior paths for moves. Use empty prior
    text only when no previous credit exists. Missing records remain unresolved.
    A returned record needs independent source review before factual acceptance.
    """
    if INDEX not in files:
        raise ValueError("missing credit index")
    result: dict[str, Record] = {}
    for partition in sorted(path for path in files if path.startswith("docs/header-credits/")):
        for record in _records(partition, files[partition]):
            path = record.path
            if path in result or path not in files or path not in claims:
                raise ValueError(f"{partition}:{record.line}: duplicate or missing credit target")
            _check(record, files[path], claims[path])
            result[path] = record
    return result
