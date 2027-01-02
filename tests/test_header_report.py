"""Verify offline report enforcement in private, disposable local repositories.

================================================================================
Header Report Tests (test_header_report.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Exercises the public checker on committed trees without scientific inputs.

Core capabilities:
    - Checks rollout and strict totals, indirect regressions and origin gaps.
    - Distinguishes history errors from stale evidence without exposing private text.

Usage:
    - Run pytest on this file with local Git available.

Outputs:
    - Captures JSON reports and confines synthetic objects to temporary repositories.

Notes & conventions:
    - Git hooks, signing and inherited configuration are disabled in the fixtures.

Execution Modes:
    - Local integration tests require no remote services.

TODOs:
    - Hosted workflow tests are separate from these API fixtures.

Dependencies:
    - Uses Git, pytest, Python and the committed header report.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import pytest

from Scripts.header_credits import INDEX
from Scripts.header_mappings import MANIFEST
from Scripts.header_report import check

assert __doc__
_HEADER = __doc__.split("\n\n", 1)[1].strip()
_ASSET = "docs/plot.png"


def _header(path: str) -> str:
    """Name a synthetic report target in the actual ten-field test header."""
    return _HEADER.replace("test_header_report.py", path.rsplit("/", 1)[-1])


def _markdown(path: str) -> bytes:
    """Provide a self-contained native Markdown comment for a fixture path."""
    return f"<!--\n{_header(path)}\n-->\n".encode()


def _git(root: Path, *args: str, data: bytes = b"") -> str:
    """Return checked output of Git plumbing scoped to the temporary report repository."""
    return subprocess.run(["git", *args], cwd=root, input=data, check=True, capture_output=True).stdout.decode().strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Initialize independent report history with known synthetic author dates and no external transport."""
    root = tmp_path / "checks with spaces"
    root.mkdir()
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "")
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2027-01-02T00:00:00Z")
    _git(root, "init", "--template=", "--initial-branch=fixture")
    _git(root, "config", "core.hooksPath", os.devnull)
    _git(root, "config", "commit.gpgSign", "false")
    _git(root, "config", "user.name", "Breno Farias")
    _git(root, "config", "user.email", "fixture@example.invalid")
    return root


_ROOTS = {
    INDEX: _markdown(INDEX) + b"\n# Historical credit evidence\n",
    MANIFEST: _markdown(MANIFEST) + b"\n# File header mappings\n",
}


def _commit(root: Path, files: dict[str, bytes], base: str = "") -> str:
    """Create synthetic commits with literal pathnames without writing a working tree."""
    _git(root, "read-tree", "--empty")
    entries = bytearray()
    for path, content in (_ROOTS | files).items():
        blob = _git(root, "hash-object", "-w", "--stdin", data=content)
        entries.extend(f"100644 {blob}\t{path}\0".encode())
    _git(root, "update-index", "-z", "--index-info", data=bytes(entries))
    parent = ["-p", base] if base else []
    return _git(root, "commit-tree", _git(root, "write-tree"), *parent, "-m", "test(report): model snapshot")


def _result(capsys: pytest.CaptureFixture[str], status: int, expected: int) -> dict[str, Any]:
    """Require exactly one safe JSON line and a matching exit status for each invocation."""
    output = capsys.readouterr()
    assert not output.err and len(output.out.splitlines()) == 1 and "private" not in output.out
    result = json.loads(output.out)
    assert result["exit_code"] == status == expected
    return result


def test_rollout(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Expose unchanged gaps in both modes and prove deterministic output without new files or writes."""
    legacy = {"legacy.md": b"private body"}
    base = _commit(repo, legacy)
    tip = _commit(repo, legacy | {"new.md": _markdown("new.md") + b"new document body\n" * 200}, base)
    before = {p: p.stat().st_mtime_ns for p in repo.rglob("*")}
    assert check.__doc__ and "strict=True" in check.__doc__ and "print(check.__doc__)" in check.__doc__
    first = _result(capsys, check(repo, base, tip), 0)
    assert first == _result(capsys, check(repo, base, tip), 0)
    assert first["changed"]["covered_inline"] == first["affected"]["total"] == 1
    assert first["full"]["covered"] == 3 and first["full"]["total"] == 4
    strict = _result(capsys, check(repo, base, tip, strict=True), 1)
    assert strict["gaps"] == first["gaps"] and first["gaps"][0]["path"] == "legacy.md"
    assert before == {p: p.stat().st_mtime_ns for p in repo.rglob("*")}


def test_changed_paths(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Block added, edited and renamed files with missing headers and redact sensitive filenames."""
    base = _commit(repo, {"old.md": b"move", "edit.md": b"old"})
    tip = _commit(repo, {"new.md": b"move", "edit.md": b"new", "private@example.invalid\n.md": b"x"}, base)
    report = _result(capsys, check(repo, base, tip), 1)
    assert report["changed"]["structure"] == {"missing": 2, "unsupported": 1}
    assert report["deletions"] == 0
    assert any(item["path"].startswith("sha256:") for item in report["gaps"])


def test_mapping_regression(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Enforce mapping removals on unchanged targets and separate stale evidence from history errors."""
    asset = b"opaque"
    record = f"\n~~~text\nPath: {_ASSET}\nReason: media\nSHA-256: {sha256(asset).hexdigest()}\n{_header(_ASSET)}\n~~~\n"
    files = {_ASSET: asset, MANIFEST: _ROOTS[MANIFEST] + record.encode()}
    base = _commit(repo, files)
    assert _result(capsys, check(repo, base, base, strict=True), 0)["full"]["covered_mapped"] == 1
    removed = _commit(repo, {_ASSET: asset}, base)
    report = _result(capsys, check(repo, base, removed), 1)
    assert report["affected"]["total"] == 2 and report["indirect"]["structure"] == {"unmapped": 1}
    stale = _commit(repo, {MANIFEST: files[MANIFEST]}, base)
    assert _result(capsys, check(repo, base, stale), 3)["error"] == "evidence"
    assert _result(capsys, check(repo, "0" * 40, stale), 2)["error"] == "history"


def test_imports(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Prevent local Git credit for the Wine archive member even with a matching mapped author."""
    wine = "examples/wine/wine.data"
    data = b"fixture"
    record = f"\n~~~text\nPath: {wine}\nReason: fixture\nSHA-256: {sha256(data).hexdigest()}\n{_header(wine)}\n~~~\n"
    base = _commit(repo, {})
    tip = _commit(repo, {wine: data, MANIFEST: _ROOTS[MANIFEST] + record.encode()}, base)
    report = _result(capsys, check(repo, base, tip, imported={INDEX}), 1)
    assert report["full"]["provenance"]["imported"] == report["full"]["unresolved"] == 2
    assert report["changed"]["mapped"] == 1 and report["changed"]["covered_mapped"] == 0


def test_credit_continuity(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Keep a declared import unresolved if only its previous evidence record disappears."""
    path = "upstream.md"
    data = _markdown(path)
    block = (
        f"\n- Partition: {INDEX}\n- Path: {path}\n- Source SHA-256: {sha256(data).hexdigest()}\n"
        f"- Header SHA-256: {sha256(_header(path).encode()).hexdigest()}\n- Reason: imported\n"
        "- Author: Breno Farias\n- Created: 2027-01-02\n"
        f"- URL: https://github.com/example/repo/commit/{'1' * 40}\n"
        "- Rationale: The release attributes the original work and date.\n"
    )
    base = _commit(repo, {path: data, INDEX: _ROOTS[INDEX] + block.encode()})
    tip = _commit(repo, {path: data}, base)
    assert _result(capsys, check(repo, base, base, strict=True), 0)["full"]["provenance"]["evidence"] == 1
    result = _result(capsys, check(repo, base, tip), 1)
    assert result["indirect"]["provenance"] == {"imported": 1}
    assert result["changed"]["covered"] == 1 and result["affected"]["total"] == 2


def test_invalid_arguments(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Distinguish malformed policy settings from unusable history inputs without leaking arguments."""
    tip = _commit(repo, {})
    invalid: Any = 1
    assert _result(capsys, check(repo, invalid, tip), 2)["error"] == "history"
    assert _result(capsys, check(repo, tip, invalid), 2)["error"] == "history"
    assert _result(capsys, check(repo, tip, tip, strict=invalid), 3)["error"] == "evidence"
    assert _result(capsys, check(repo, tip, tip, imported={"private"}), 3)["error"] == "evidence"
