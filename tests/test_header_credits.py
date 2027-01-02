"""Exercise credit evidence matching with synthetic history and in-memory partitions.

================================================================================
Historical Credit Fixtures (test_header_credits.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Tests the structural boundary between historical evidence and factual review.

Core capabilities:
    - Covers imports, aliases, ambiguous origins and unavailable author information.
    - Rejects changed claims, stale records, private details and malformed citations.

Usage:
    - Run pytest on this module to exercise the evidence reader.

Outputs:
    - Returns test results without persisting fictitious approvals or opening links.

Notes & conventions:
    - All source references and attribution examples are synthetic test inputs.

Execution Modes:
    - Local tests read only the tracked empty partition template and fixture data.

TODOs:
    - No integration approvals are part of these fixture checks.

Dependencies:
    - Requires pytest, the standard library and repository credit and header readers.
"""

from hashlib import sha256
from pathlib import Path

import pytest

from Scripts.header_credits import INDEX, Claim, read_credits
from Scripts.header_origins import Origin
from Scripts.python_headers import Diagnostic, Header
from Scripts.web_headers import inspect_header

_TARGET = "old folder/record.md"
_PART = "docs/header-credits/early.md"
_SOURCE = "https://github.com/example/repo/commit/" + "a1" * 20
_GIT = Origin("1" * 40, "Original", "2027-01-02")
_RATIONALE = "The first revision names the author and dates the original publication."


def _prefix() -> str:
    """Isolate the real partition preamble independently of future records or checkout line endings."""
    data = (Path(__file__).resolve().parents[1] / INDEX).read_text(encoding="utf-8")
    return data.partition("\n\n- Partition: ")[0].removesuffix("\n")


def _sample(reason: str = "ambiguous") -> tuple[dict[str, bytes], Claim]:
    """Build one cited file and an independent claim with a matching unresolved history."""
    index = _prefix()
    author = "Original Author"
    text = inspect_header(index.encode(), INDEX).text.replace("(index.md)", "(record.md)")
    lines = text.split("\n")
    lines[3:5] = [f"Author      : {author}", f"Created     : {_GIT.created}"]
    text = "\n".join(lines)
    data = f"<!--\n{text}\n-->\n".encode()
    block = (
        f"- Partition: {_PART}\n- Path: {_TARGET}\n"
        f"- Source SHA-256: {sha256(data).hexdigest()}\n- Header SHA-256: {sha256(text.encode()).hexdigest()}\n"
        f"- Reason: {reason}\n- Author: {author}\n- Created: {_GIT.created}\n"
        f"- URL: {_SOURCE}\n- Rationale: {_RATIONALE}"
    )
    partition = index.replace("(index.md)", "(early.md)") + "\n\n" + block + "\n"
    origin = {"ambiguous": None, "unavailable": _GIT._replace(author="")}.get(reason, _GIT)
    return {INDEX: index.encode(), _PART: partition.encode(), _TARGET: data}, Claim(
        inspect_header(data, _TARGET), origin, text, reason == "imported"
    )


@pytest.mark.parametrize("reason", ["imported", "ambiguous", "unavailable", "credit mismatch"])
def test_credit_scope(reason: str) -> None:
    """Match one outstanding category to the exact cited record across CRLF and LF inputs."""
    files, claim = _sample(reason)
    assert read_credits({INDEX: files[INDEX]}, {}) == {}
    files[_PART] = files[_PART].replace(b"\n", b"\r\n")
    matches = read_credits(files, {_TARGET: claim})
    assert set(matches) == {_TARGET}
    record = matches[_TARGET]
    assert record.reason == reason and record.evidence == _SOURCE
    assert files[_PART].splitlines()[record.line - 1] == f"- Partition: {_PART}".encode()
