"""Exercise comparison ancestry on disposable local Git objects without fetching refs."""

import os
from pathlib import Path
import subprocess

import pytest

from Scripts.documentation_history import merge_base


def test_local_ancestry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify divergent tips, explicit revisions and fail-closed history handling."""
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)

    def git(*args: str) -> str:
        """Run Git only in the temporary fixture with local test authorship."""
        return subprocess.run(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
            input="",
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q", "--initial-branch=fixture", "--template=")
    tree = git("mktree")

    def commit(subject: str, *parents: str) -> str:
        """Build a uniquely named empty tree node with explicit parent order."""
        args = [item for parent in parents for item in ("-p", parent)]
        return git("commit-tree", tree, *args, "-m", f"test(history): {subject}")

    root = commit("model shared parent")
    left = commit("model target branch", root)
    right = commit("model submitted revision", root)
    git("update-ref", "HEAD", right)
    assert merge_base(tmp_path, left) == root
    assert merge_base(tmp_path, left, left) == left
    assert merge_base(tmp_path, right.upper(), left) == root
    for invalid in ("HEAD", "--help", "0" * 40, tree, commit("model disjoint history")):
        with pytest.raises(ValueError):
            merge_base(tmp_path, invalid)
    with pytest.raises(ValueError, match="unique"):
        merge_base(tmp_path, commit("merge left", left, right), commit("merge right", right, left))
    git("replace", right, left)
    assert merge_base(tmp_path, left) == root
    graft = tmp_path / ".git/info/grafts"
    graft.parent.mkdir(exist_ok=True)
    graft.write_text(right + " " + left + "\n")
    with pytest.raises(ValueError, match="grafted"):
        merge_base(tmp_path, left)
    graft.unlink()
    (tmp_path / ".git/shallow").write_text(root + "\n")
    with pytest.raises(ValueError, match="complete"):
        merge_base(tmp_path, left)
