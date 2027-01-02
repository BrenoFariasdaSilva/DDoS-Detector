"""Test structural header reconciliation on synthetic committed snapshots.

================================================================================
Header Coverage Scenarios (test_header_coverage.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Exercises independent structural and provenance decisions for tracked files.

Core capabilities:
    - Verifies native formats, protected identities and record freshness.
    - Detects displaced historical credits and separates indirect changes from edits.

Usage:
    - Run pytest on this module to exercise coverage without reading Git history.

Outputs:
    - Asserts path membership and evidence categories without saving fixture files.

Notes & conventions:
    - All historical credits and citations used by these tests are synthetic.

Execution Modes:
    - Isolated Python tests use byte strings and deterministic inventory changes.

TODOs:
    - No pending additions to the in-memory fixture format.

Dependencies:
    - Uses pytest, standard library hashing and repository coverage data types.
"""

from hashlib import sha256
from pathlib import PurePosixPath

import pytest

from Scripts.header_coverage import Result, coverage
from Scripts.header_credits import INDEX
from Scripts.header_inventory import Blob, Inventory, Snapshot, _changes
from Scripts.header_mappings import MANIFEST
from Scripts.header_origins import Origin

assert __doc__
_TEXT = __doc__.split("\n\n", 1)[1].strip()
_ORIGIN = Origin("1" * 40, "Breno Farias", "2027-01-02")


def _text(path: str) -> str:
    """Adapt the fixture's valid title to the requested repository basename."""
    return _TEXT.replace("test_header_coverage.py", PurePosixPath(path).name)


def _web(path: str) -> bytes:
    """Wrap test text in its own native HTML or Markdown comment."""
    return f"<!--\n{_text(path)}\n-->\n".encode()


_ROOTS = {
    INDEX: _web(INDEX) + b"\n# Historical credit evidence\n",
    MANIFEST: _web(MANIFEST) + b"\n# File header mappings\n",
}


def _snapshot(files: dict[str, bytes], mode: str = "100644") -> Snapshot:
    """Produce deterministic equality keys for synthetic files and add both empty manifests."""
    return Snapshot("tip", {p: Blob(mode, sha256(b).hexdigest(), b) for p, b in (_ROOTS | files).items()})


def _report(files: dict[str, bytes], prior: dict[str, bytes] | None = None, imported: str = "") -> dict[str, Result]:
    """Reconcile fixture trees with optional previous bytes and a declared imported source."""
    base, head = _snapshot(prior or {}), _snapshot(files)
    return coverage(
        Inventory(base, head, _changes(base, head)),
        dict.fromkeys(head.entries, _ORIGIN),
        {imported} if imported else set(),
    )


def _comments(path: str, marker: str) -> bytes:
    """Supply physical CRLF comments for original offset and prefix checks."""
    return "".join(marker + " " + row + "\r\n" for row in _text(path).split("\n")).encode()


def test_inventory_partition() -> None:
    """Reconcile every format, preserving literal offsets and one sorted result for every candidate."""
    preamble = "% résumé\r\n\r\n".encode()
    valid = {
        "tool.py": f'"""Summary.\n\n{_text("tool.py")}\n"""'.encode(),
        "Makefile": _comments("Makefile", "#"),
        "index.html": _web("index.html"),
        "main.bib": preamble + _comments("main.bib", "%") + b"@article{item}",
    }
    result = _report(valid)
    assert list(result) == sorted(_ROOTS | valid)
    assert all(row.covered and row.structure == "inline" for row in result.values())
    assert {p for p, row in result.items() if row.changed} == valid.keys()
    assert result["main.bib"].offset == len(preamble) + 2
    invalid = {p: data.replace(b"Core capabilities:", b"Sections:") for p, data in valid.items()}
    rejected = _report(invalid)
    assert all(rejected[p].structure == "malformed" for p in invalid)
    for prefix in (b"@book{test}\n", b"# pretend comment\n"):
        assert _report({"main.bib": prefix + valid["main.bib"]})["main.bib"].structure == "missing"
    assert _report({"unknown.xyz": b""})["unknown.xyz"].structure == "unsupported"


def _mapped(path: str, data: bytes, reason: str = "source-identity") -> dict[str, bytes]:
    """Bind a protected declaration to the exact supplied bytes in the root partition."""
    record = f"\n~~~text\nPath: {path}\nReason: {reason}\nSHA-256: {sha256(data).hexdigest()}\n{_text(path)}\n~~~\n"
    return {path: data, MANIFEST: _ROOTS[MANIFEST] + record.encode()}


@pytest.mark.parametrize("suffix", ["checkpoint", "statistics", "sampling", "groups", "neighbors", "retry", "inputs"])
def test_descriptor_boundaries(suffix: str) -> None:
    """Require exact mappings on protected modules without allowing inline replacements."""
    path = f"utils/descriptor_{suffix}.py"
    raw = b'"""Original source."""'
    files = _mapped(path, raw)
    row = _report(files, {path: raw})[path]
    assert row.covered and row.structure == "mapped" and row.indirect and not row.changed
    assert _report({path: raw})[path].structure == "unmapped"
    inline = f'"""\n{_text(path)}\n"""'.encode()
    assert _report({path: inline})[path].structure == "conflict"
    assert _report(_mapped(path, inline))[path].structure == "conflict"
    with pytest.raises(ValueError, match="stale"):
        _report(files | {path: raw + b"\n"})
    with pytest.raises(ValueError, match="missing target"):
        _report({MANIFEST: files[MANIFEST]}, files)


@pytest.mark.parametrize("path", ["other.py", "main.bib"])
def test_safe_inline_only(path: str) -> None:
    """Deny transfer of the reviewed identity policy to unrelated inline formats."""
    with pytest.raises(ValueError, match="unsupported mapping"):
        _report(_mapped(path, b""))


def test_prior_claims() -> None:
    """Retain displaced credits on mapped, edited, malformed and moved headers."""
    path = "note.md"
    data = _web(path)
    files = {path: data}
    older = data.replace(b"Breno Farias", b"Earlier")
    assert _report(files, {path: b"ordinary text"})[path].covered
    legacy = older.replace(b"Core capabilities:", b"Earlier sections:")
    assert _report(files, {path: legacy})[path].provenance == "changed credit"
    assert _report(files, {path: b"<!-- Author: Earlier -->"})[path].provenance == "unresolved prior"
    assert _report(files, {path: older})[path].provenance == "changed credit"
    assert _report(files, {"folder/note.md": older})[path].provenance == "unresolved prior"
    assert _report(files, {"folder/note.md": data})[path].covered
    assert _report(files, {path: data + data})[path].provenance == "unresolved prior"
    protected = "utils/descriptor_groups.py"
    current = _mapped(protected, b"")
    old = current | {MANIFEST: current[MANIFEST].replace(b"Breno Farias", b"Previous")}
    assert _report(current, old)[protected].provenance == "changed credit"


def _cited(path: str, files: dict[str, bytes]) -> dict[str, bytes]:
    """Attach a matching imported evidence record to a synthetic target."""
    block = (
        f"\n- Partition: {INDEX}\n- Path: {path}\n- Source SHA-256: {sha256(files[path]).hexdigest()}\n"
        f"- Header SHA-256: {sha256(_text(path).encode()).hexdigest()}\n- Reason: imported\n"
        f"- Author: {_ORIGIN.author}\n- Created: {_ORIGIN.created}\n"
        f"- URL: https://github.com/example/repo/commit/{_ORIGIN.commit}\n"
        "- Rationale: The published revision records this original credit.\n"
    )
    return files | {INDEX: _ROOTS[INDEX] + block.encode()}


def test_credit_match() -> None:
    """Require a current credit record for imported files and expose its removal on an unchanged target."""
    path = "history.md"
    files = {path: _web(path)}
    cited = _cited(path, files)
    assert _report(cited, files, path)[path].provenance == "evidence"
    removed = _report(files, cited, path)[path]
    assert removed.indirect and not removed.covered and not removed.changed
    with pytest.raises(ValueError, match="ineligible"):
        _report(cited, {path: files[path].replace(b"2027", b"2025")}, path)


def test_modes_and_origins() -> None:
    """Reject lost changes and missing origins, preserving mode-only edits and ambiguous copies."""
    path = "file.md"
    data = _web(path)
    copy = "other/file.md"
    base = _snapshot({path: data})
    head = _snapshot({path: data, copy: data}, "100755")
    inventory = Inventory(base, head, _changes(base, head))
    origins = dict.fromkeys(head.entries, _ORIGIN) | {copy: None}
    result = coverage(inventory, origins, set())
    assert result[path].changed and result[path].covered
    assert result[copy].provenance == "ambiguous" and not result[copy].covered
    with pytest.raises(ValueError, match="changes"):
        coverage(inventory._replace(changes=()), origins, set())
    with pytest.raises(ValueError, match="origins"):
        coverage(inventory, {}, set())


@pytest.mark.parametrize("path", ["utils/descriptor_groups.py", "config.yaml.example"])
def test_legacy_protected_credit(path: str) -> None:
    """Prevent fresh or displaced partial native credits from being waived by a mapping or citation."""
    raw = b'"""Original module.\n\nAuthor: Earlier\nCreated: 2001-02-03\n"""'
    if path.endswith(".example"):
        raw = b"\xef\xbb\xbf# Created: 2001-02-03\n"
    reason = "paired-output" if path.endswith(".example") else "source-identity"
    files = _mapped(path, raw, reason)
    assert not _report(_mapped(path, b"", reason), {path: raw})[path].covered
    assert _report(files, {path: raw})[path].structure == "conflict"
    assert not _report(files)[path].covered
    with pytest.raises(ValueError, match="missing credit target"):
        _report(_cited(path, files), imported=path)
