"""Reconcile committed files with inline headers, protected mappings and attribution evidence.

================================================================================
Repository Header Coverage (header_coverage.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Classifies every candidate file exactly once against the comparison base.

Core capabilities:
    - Dispatches native header readers and verifies protected declarations.
    - Separates structural matches, unresolved attribution and public evidence.

Usage:
    - Call coverage with an inventory, candidate origins and known imported paths.

Outputs:
    - Returns sorted per-path results or rejects inconsistent snapshot evidence.

Notes & conventions:
    - Independent review must verify historical accuracy and all factual claims.

Execution Modes:
    - In-memory reconciliation reads neither working files nor external services.

TODOs:
    - Reporting and enforcement belong to downstream callers.

Dependencies:
    - Requires the repository inventory, extraction, mapping and credit readers.
"""

from pathlib import PurePosixPath
import re
from typing import NamedTuple

from Scripts import hash_headers, header_mappings, python_headers, web_headers
from Scripts.python_headers import Diagnostic, Header


class Result(NamedTuple):
    """Separate physical changes, indirect record changes and candidate evidence for one path.

    Offset is a zero-based byte position in the native file. Mapped records
    instead identify the partition containing the externally stored header.
    """

    structure: str
    provenance: str
    changed: bool
    indirect: bool
    offset: int | None
    partition: str | None

    @property
    def covered(self) -> bool:
        """Count mechanical matches only, without claiming approval of their accuracy."""
        return self.structure in {"inline", "mapped"} and self.provenance in {"git", "evidence"}


def _bibliography(data: bytes) -> Header:
    """Adapt leading percent comments without admitting hash lines or moving original byte offsets."""
    try:
        text = data.decode()
    except UnicodeDecodeError as error:
        return Header("", (), (Diagnostic(error.start, "invalid bibliography encoding"),))
    if bad := re.search(rb"\0|\r(?!\n)", data):
        return Header("", (), (Diagnostic(bad.start(), "invalid bibliography byte"),))
    lines = text.replace("\r\n", "\n").split("\n")
    for i, line in enumerate(lines):
        if line.startswith("%"):
            lines[i] = "#" + line[1:]
        elif line.strip(" \t"):
            lines[i] = "end"
            break
    return python_headers.inspect_comments(lines, python_headers.line_offsets(data), "main.bib")


def _read(path: str, data: bytes, record: header_mappings.Record | None) -> tuple[str, Header]:
    """Read supported native sources, keeping protected binaries opaque and rejecting competing locations."""
    protected = header_mappings.reason_for(path)
    name = PurePosixPath(path).name
    header = Header("", (), ())
    if name.endswith((".py", ".pyi")):
        header = python_headers.inspect_header(data, name)
    elif hash_headers.supports(path):
        header = hash_headers.inspect_header(data, path)
    elif web_headers.supports(path):
        header = web_headers.inspect_header(data, path)
    elif path == "main.bib":
        header = _bibliography(data)
    elif not protected:
        return "unsupported", header
    if protected:
        if header.text or any(not issue.message.startswith("missing ") for issue in header.issues):
            return "conflict", header
        if record:
            return "mapped", Header(record.text, (), ())
        return "unmapped", header
    if not header.issues:
        return "inline", header
    missing = not header.text and header.issues[0].message.startswith("missing ")
    return "missing" if missing else "malformed", header


def _prior(path: str, data: bytes, record: header_mappings.Record | None) -> str | None:
    """Recover earlier claims including partial frames, distinguishing absent credits from unreadable ones."""
    status, header = _read(path, data, record)
    if status in {"inline", "mapped"}:
        return header.text
    if status == "malformed" and header.text and re.search(r"(?im)^(Author|Created)\s*:", header.text):
        return header.text
    if status in {"missing", "unmapped"}:
        legacy = rb"(?im)^[ \t#%/*'\"<!-]*(Author|Created)[ \t]*:"
        if status == "unmapped" or not re.search(legacy, data):
            return ""
    return None
