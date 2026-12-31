"""Resolve the unique local comparison point without checking out or fetching either history."""

import os
from pathlib import Path
import re
import subprocess


def local_git_environment() -> dict[str, str]:
    """Copy the environment for local reads and deny every Git transport.

    Disable lazy fetching where supported and deny protocols even on Git
    versions that ignore the lazy fetch setting. Leave the caller unchanged.
    """
    return {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}


def merge_base(root: Path, base: str, revision: str | None = None) -> str:
    """Find the common commit of two full SHA-1 commit IDs in the repository at root.

    Use HEAD for a checkout comparison. Reject grafted, shallow, unrelated or
    ambiguous histories. Ignore object replacements and disable lazy fetch.
    Raise ValueError on invalid evidence and propagate OS errors for unavailable Git.
    """

    def git(*args: str) -> str:
        """Read one local Git result without consulting interactive input."""
        result = subprocess.run(
            ["git", "--no-replace-objects", *args],
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env=local_git_environment(),
        )
        if result.returncode:
            raise ValueError(f"cannot verify local Git history with {args[0]}")
        return result.stdout.decode().removesuffix("\n")

    if git("rev-parse", "--is-shallow-repository") != "false":
        raise ValueError("comparison requires complete Git history")
    if "GIT_GRAFT_FILE" in os.environ or (root / git("rev-parse", "--git-path", "info/grafts")).exists():
        raise ValueError("cannot verify grafted Git history")
    candidate = git("rev-parse", "--verify", "HEAD") if revision is None else revision
    for commit in (base, candidate):
        if not re.fullmatch("[a-fA-F0-9]{40}", commit) or git("cat-file", "-t", commit) != "commit":
            raise ValueError("expected a full local Git commit SHA")
    common = git("merge-base", "--all", base, candidate)
    if not re.fullmatch("[0-9a-f]{40}", common):
        raise ValueError("comparison requires a unique merge base")
    return common


def main_tip(root: Path) -> str:
    """Resolve the local origin/main tracking branch without fetching it.

    Raise ValueError if the branch is unavailable. The comparison still
    verifies ancestry and object type through merge_base.
    """
    result = subprocess.run(
        ["git", "--no-replace-objects", "show-ref", "--verify", "--hash", "refs/remotes/origin/main"],
        cwd=root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=local_git_environment(),
    )
    if result.returncode or not re.fullmatch(rb"[0-9a-f]{40}\n?", result.stdout):
        raise ValueError("missing origin/main, provide --base with a local commit SHA")
    return result.stdout.decode("ascii").strip()
