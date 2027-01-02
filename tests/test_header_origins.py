"""Check creation evidence against deliberately ambiguous local histories.

================================================================================
File Origin Fixtures (test_header_origins.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Builds synthetic commits to exercise history traversal and attribution policy.

Core capabilities:
    - Separates exact moves from copies, reintroductions and conflicting merge credits.
    - Checks preservation of prior credits and suppression of private author data.

Usage:
    - Run pytest on this file to exercise the local evidence adapter.

Outputs:
    - Produces assertions and temporary Git objects isolated to each fixture.

Notes & conventions:
    - Uses explicit author offsets and independently controlled committer metadata.

Execution Modes:
    - All tests run offline without installing hooks or signing commits.

TODOs:
    - No additional attribution scenarios are currently scheduled.

Dependencies:
    - Uses Git, pytest and repository readers for snapshots and creation history.
"""

import os
from pathlib import Path
import subprocess

import pytest

from Scripts.header_inventory import inventory
from Scripts.header_origins import Origin, attribution, origins


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate the attribution graph from caller identities, worktrees and system defaults."""
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "History Fixture")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "history@example.invalid")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "author@example.invalid")
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2023-04-01T00:15:00+12:00")
    _git(tmp_path, "init", "--template=", "--initial-branch=fixture")
    _git(tmp_path, "config", "core.hooksPath", os.devnull)
    _git(tmp_path, "config", "commit.gpgSign", "false")
    return tmp_path


def _git(repo: Path, *args: str, data: bytes = b"", author: str = "First") -> str:
    """Supply a controlled author and optional standard input for disposable history commands."""
    env = {**os.environ, "GIT_AUTHOR_NAME": author}
    result = subprocess.run(["git", *args], cwd=repo, env=env, input=data, capture_output=True, check=True)
    return result.stdout.decode().strip()


def _commit(repo: Path, files: dict[str, bytes], *parents: str, author: str = "First") -> str:
    """Commit a flat literal tree with explicit parent order independently of filesystem naming rules."""
    tree = bytearray()
    for name, content in files.items():
        oid = _git(repo, "hash-object", "-w", "--stdin", data=content)
        tree.extend(f"100644 blob {oid}\t{name}\0".encode())
    oid = _git(repo, "mktree", "-z", data=bytes(tree))
    ancestry = [word for parent in parents for word in ("-p", parent)]
    return _git(repo, "commit-tree", oid, *ancestry, "-m", "test(headers): model attribution", author=author)


def _trace(repo: Path, revision: str) -> dict[str, Origin | None]:
    """Request origin evidence for all paths at a fixture tip with a checked local inventory."""
    return origins(repo, inventory(repo, revision, revision).candidate)


def test_literal_move_and_copy(repo: Path) -> None:
    """Follow a unique rename across edits and preserve the original author-local calendar date."""
    name = ":(glob)*\n\tδ"
    root = _commit(repo, {name: b"one"})
    moved = _commit(repo, {"--all": b"one"}, root, author="Mover")
    copied = _commit(repo, {"--all": b"two", "copy": b"one"}, moved, author="Editor")
    assert _trace(repo, copied) == {"--all": Origin(root, "First", "2023-04-01"), "copy": None}
    deleted = _commit(repo, {}, copied)
    restored = _commit(repo, {"--all": b"new"}, deleted)
    assert _trace(repo, restored) == {"--all": None}
    assert _trace(repo, _commit(repo, {"other": b"edited"}, root)) == {"other": None}


def test_merge_origins(repo: Path) -> None:
    """Keep unopposed second-parent work and shared ancestors while withholding conflicting claims."""
    root = _commit(repo, {"common": b"base"})
    left = _commit(repo, {"common": b"left", "clash": b"x"}, root, author="Left")
    files = {"common": b"right", "clash": b"x", "new": b"new"}
    right = _commit(repo, files, root, author="Right")
    for parents in ((left, right), (right, left)):
        assert _trace(repo, _commit(repo, files, *parents)) == {
            "common": Origin(root, "First", "2023-04-01"),
            "clash": None,
            "new": Origin(right, "Right", "2023-04-01"),
        }


def test_evidence_boundaries(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Suppress address-shaped author names and reject forged snapshots and shallow comparisons."""
    root = _commit(repo, {"credit": b"1"}, author="Name author@example.invalid")
    snapshot = inventory(repo, root, root).candidate
    evidence = origins(repo, snapshot)
    assert "@" not in repr(evidence)
    assert attribution(evidence["credit"], "") == "unavailable"
    with pytest.raises(ValueError, match="inventory"):
        origins(repo, snapshot._replace(entries={}))
    for key in ("GIT_SHALLOW_FILE", "GIT_DIR", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY"):
        with monkeypatch.context() as env:
            env.setenv(key, "elsewhere")
            with pytest.raises(ValueError, match="redirection"):
                origins(repo, snapshot)
    with (repo / ".git" / "shallow").open("x") as stream:
        stream.write(root + "\n")
    with pytest.raises(ValueError, match="complete"):
        origins(repo, snapshot)


def test_attribution_policy() -> None:
    """Require original credits and exact author dates even when the editor matches Git."""
    origin = Origin("1" * 40, "First", "2023-04-01")
    text = "Author      : First\nCreated     : 2023-04-01"
    assert attribution(origin, text, prior=text.replace("\n", "\r\n")) == ""
    assert attribution(origin, text + "\nAuthor: First") == "credit mismatch"
    assert attribution(origin, text, imported=True) == "imported"
    assert attribution(None, text) == "ambiguous"
    assert attribution(origin, text.replace("01", "02")) == "credit mismatch"
    assert attribution(origin, text, prior="Author: Someone Else") == "changed credit"
    assert attribution(origin, text, prior="Created: 1999-12-31") == "changed credit"


def test_edited_copy(repo: Path) -> None:
    """Withhold similar new copies without overriding a merge parent's independent creation evidence."""
    content = b"original line\n" * 100
    root = _commit(repo, {})
    left = _commit(repo, {"source": content}, root)
    copy = {"candidate": content + b"edited\n"}
    right = _commit(repo, copy, root)
    files = {"source": content + b"continued\n", **copy}
    assert _trace(repo, _commit(repo, {"source": content, **copy}, left))["candidate"] is None
    assert _trace(repo, _commit(repo, files, left))["candidate"] is None
    assert _trace(repo, _commit(repo, files, left, right))["candidate"] == Origin(right, "First", "2023-04-01")


@pytest.mark.parametrize("reused", ["aba", "zzz"])
def test_competing_destinations(repo: Path, reused: str) -> None:
    """Count a reintroduced path among competing move destinations in either lexical order."""
    first = _commit(repo, {"old": b"source", reused: b"original"})
    deleted = _commit(repo, {"old": b"source"}, first)
    tip = _commit(repo, {"aba": b"source", "zzz": b"source"}, deleted)
    assert _trace(repo, tip) == {"aba": None, "zzz": None}
