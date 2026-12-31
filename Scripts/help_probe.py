"""Collect parallel help evidence only from reviewed Makefiles in disposable fixtures."""

import os
from pathlib import Path
import shutil
import subprocess


def prepare(parent: Path, source: bytes) -> Path:
    """Create a fresh project with no operational files and a shell tripwire."""
    root = parent / "project with spaces"
    root.mkdir()
    (root / "Makefile").write_bytes(source)
    sentinel = root / "sentinel"
    sentinel.write_text('#!/bin/sh\necho attempted >> marker\nexit 97\n', encoding="utf-8")
    sentinel.chmod(0o700)
    return root


def state(root: Path) -> dict[str, tuple[int, int, int, int]]:
    """Snapshot fixture entries and directory metadata without following symlinks."""
    result = {}
    for path in (root, *root.rglob("*")):
        stat = path.lstat()
        result[str(path.relative_to(root))] = (stat.st_ino, stat.st_mode, stat.st_size, stat.st_mtime_ns)
    return result


def guarded(root: Path, *args: str, executable: str = "make") -> subprocess.CompletedProcess[str]:
    """Run trusted fixture requests with a bounded wait and explicit mutation checks.

    Use only on POSIX with a trusted GNU Make and an isolated fixture
    prepared above. The sentinel detects accidental operational expansion.
    It cannot sandbox arbitrary Make syntax.
    """
    make = shutil.which(executable)
    if not make or os.name != "posix":
        raise OSError("POSIX Make probe unavailable")
    before = state(root)
    result = subprocess.run(
        [str(Path(make).absolute()), "-j4", "SHELL=./sentinel", "MAKE=./sentinel", *args],
        cwd=root,
        env={"HOME": str(root), "PATH": str(root)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=10,
        check=False,
    )
    if state(root) != before:
        raise AssertionError("unexpected shell invocation or fixture mutation")
    return result
