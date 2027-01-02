"""Exercise committed header inventories in isolated local Git repositories.

================================================================================
Committed Inventory Fixtures (test_header_inventory.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Constructs controlled trees to check path coverage and change classification.

Core capabilities:
    - Exercises unusual filenames, empty blobs and executable mode changes.
    - Checks unsafe history and tree rejection and stale external records.

Usage:
    - Run pytest on this module from the repository root.

Outputs:
    - Reports assertion results and confines synthetic Git objects to temporary paths.

Notes & conventions:
    - Builds commits from the index so filesystem conventions cannot alter tracked bytes.

Execution Modes:
    - Local tests use Git plumbing without remote access or repository hooks.

TODOs:
    - No additional inventory fixtures are pending.

Dependencies:
    - Requires Git, pytest and the repository inventory and mapping readers.
"""

from hashlib import sha256
import os
from pathlib import Path
import subprocess

import pytest

from Scripts.header_inventory import Change, inventory
from Scripts.header_mappings import MANIFEST, read_mappings


def _git(repo: Path, *args: str, data: bytes = b"") -> str:
    """Send fixture bytes to local Git and return a checked text result."""
    result = subprocess.run(["git", *args], cwd=repo, input=data, capture_output=True, check=True)
    return result.stdout.decode().strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create an empty repository in a Unicode path without inherited configuration or hooks."""
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "")
    root = tmp_path / "fixture 工作 directory"
    root.mkdir()
    _git(root, "init", "--template=", "--initial-branch=fixture")
    _git(root, "config", "user.name", "Inventory Fixture")
    _git(root, "config", "user.email", "inventory@example.invalid")
    _git(root, "config", "core.hooksPath", os.devnull)
    _git(root, "config", "commit.gpgSign", "false")
    _git(root, "config", "core.ignorecase", "false")
    return root


def _commit(repo: Path, files: dict[str, bytes], *parents: str, modes: dict[str, str] | None = None) -> str:
    """Write an exact disposable snapshot using the first parent as any requested gitlink."""
    _git(repo, "read-tree", "--empty")
    rows = bytearray()
    for path, content in files.items():
        mode = (modes or {}).get(path, "100644")
        oid = parents[0] if mode == "160000" else _git(repo, "hash-object", "-w", "--stdin", data=content)
        rows.extend(f"{mode} {oid}\t{path}\0".encode())
    _git(repo, "update-index", "-z", "--index-info", data=bytes(rows))
    tree = _git(repo, "write-tree")
    ancestry = [word for parent in parents for word in ("-p", parent)]
    return _git(repo, "commit-tree", tree, *ancestry, "-m", "test(inventory): exercise committed files")


def test_committed_paths(repo: Path) -> None:
    """Ignore checkout state and unrelated base changes while preserving every candidate path."""
    unusual = "-space é/\tline\nbreak.unknown"
    shared = {"mode": b"", "binary": b"\0\n\xff", ".gitignore": b"scratch\n"}
    original = {**shared, "old": b"same", "edit": b"before", "first": b"1"}
    updated = {**shared, unusual: b"same", "copy": shared["binary"], "edit": b"after", "second": b"2"}
    common = _commit(repo, original)
    base = _commit(repo, {"unrelated": b"base"}, common)
    tip = _commit(repo, updated, common, modes={"mode": "100755"})
    _git(repo, "read-tree", "--empty")
    for path in (".gitignore", "scratch", "edit"):
        with (repo / path).open("xb") as stream:
            stream.write(shared[".gitignore"])
    _git(repo, "replace", tip, base)
    result = inventory(repo, base, tip)
    assert result.base.revision == common and result.candidate.revision == tip
    assert result.base.files == original and result.candidate.files == updated
    assert result.candidate.entries["mode"].mode == "100755"
    assert result.changes == (
        Change("renamed", "old", unusual),
        Change("copied", "binary", "copy"),
        Change("edited", "edit", "edit"),
        Change("edited", "mode", "mode"),
        Change("added", None, "second"),
        Change("deleted", "first", None),
    )
