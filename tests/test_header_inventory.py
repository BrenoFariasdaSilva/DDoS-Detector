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


def test_edited_move(repo: Path) -> None:
    """Retain both sides of a move with modified bytes even when most lines match."""
    lines = b"unchanged line\n" * 100
    base = _commit(repo, {"source": lines})
    tip = _commit(repo, {"destination": lines + b"extra line\n"}, base)
    assert inventory(repo, base, tip).changes == (
        Change("added", None, "destination"),
        Change("deleted", "source", None),
    )


def test_ambiguous_origins(repo: Path) -> None:
    """Leave repeated blobs unpaired when either the old or new location cannot be inferred."""
    base = _commit(repo, {"a": b"", "b": b"", "c": b"same"})
    tip = _commit(repo, {"x": b"", "y": b"same", "z": b"same"}, base)
    assert inventory(repo, base, tip).changes == tuple(
        [Change("added", None, name) for name in "xyz"] + [Change("deleted", name, None) for name in "abc"]
    )


@pytest.mark.parametrize("mode", ["120000", "160000"])
def test_unsafe_entries(repo: Path, mode: str) -> None:
    """Reject symlinks and submodules even when removed by the candidate."""
    root = _commit(repo, {})
    unsafe = _commit(repo, {"unsafe": b"outside"}, root, modes={"unsafe": mode})
    with pytest.raises(ValueError, match=mode):
        inventory(repo, root, unsafe)
    with pytest.raises(ValueError, match=mode):
        inventory(repo, unsafe, _commit(repo, {}, unsafe))


def test_collision(repo: Path) -> None:
    """Reject a case collision represented only in the committed tree."""
    commit = _commit(repo, {"A": b"one", "a": b"two"})
    with pytest.raises(ValueError, match="ambiguous"):
        inventory(repo, commit, commit)


def test_local_history(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on partial references, absent objects, unrelated roots and criss-cross merges."""
    root = _commit(repo, {})
    assert inventory(repo, root, root).candidate.files == {}
    nested = repo / "subdir"
    nested.mkdir()
    with pytest.raises(ValueError, match="repository root"):
        inventory(nested, root, root)
    left = _commit(repo, {"a": b"1"}, root)
    right = _commit(repo, {"b": b"2"}, root)
    for invalid in ("--help", "HEAD", root[:8], "0" * 40, _commit(repo, {"other": b""})):
        with pytest.raises(ValueError):
            inventory(repo, root, invalid)
    with pytest.raises(ValueError, match="unique"):
        inventory(repo, _commit(repo, {}, left, right), _commit(repo, {}, right, left))
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    with pytest.raises(ValueError, match="redirection"):
        inventory(repo, root, left)


def test_deleted_mapping(repo: Path) -> None:
    """Expose a previously valid external record when its target disappears from Git."""
    assert __doc__
    header = __doc__.split("\n\n", 1)[1].strip()
    title = "test_header_inventory.py"
    content = b"fixture terms"
    manifest = (
        f"<!--\n{header.replace(title, 'manifest.md')}\n-->\n\n# File header mappings\n\n"
        f"~~~text\nPath: LICENSE\nReason: legal\nSHA-256: {sha256(content).hexdigest()}\n"
        f"{header.replace(title, 'LICENSE')}\n~~~\n"
    ).encode()
    base = _commit(repo, {MANIFEST: manifest, "LICENSE": content})
    result = inventory(repo, base, _commit(repo, {MANIFEST: manifest}, base))
    assert set(read_mappings(result.base.files)) == {"LICENSE"}
    assert result.changes == (Change("deleted", "LICENSE", None),)
    with pytest.raises(ValueError, match="missing target"):
        read_mappings(result.candidate.files)
