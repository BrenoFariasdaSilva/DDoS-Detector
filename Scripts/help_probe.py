"""Collect parallel help evidence only from reviewed Makefiles in disposable fixtures."""

from collections.abc import Mapping
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import NamedTuple

from Scripts.help_evidence import Observation, Outcome, Route, routes
from Scripts.make_rules import public_rules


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


# Review all Make expansions and recipes before renewing this pin.
_REVIEWED = "f383bd77869b81947cd8f89b167abbc400699b61b706d2e8375fe2060a0b94b0"


class Expected(NamedTuple):
    """Supply independent exact stdout and whether semantic review is complete."""

    text: str
    reviewed: bool


def _negative_controls(root: Path) -> None:
    """Require explicit rejection of unknown selectors and multiple operational goals."""
    for arguments, diagnostic in (
        (("help", "TARGET=unknown"), "Unknown help target"),
        (("clean", "help", "main"), "Request help for one target"),
        (("clean", "ARGS=--help --force"), "Do not combine argument help"),
    ):
        result = guarded(root, *arguments)
        if result.returncode != 2 or diagnostic not in result.stderr or result.stdout:
            raise ValueError("failed invalid or mixed help control")


def observe(
    source: bytes,
    expected: Mapping[Route, Expected],
    revision: str,
    platform: str,
) -> tuple[Observation, ...]:
    """Probe only reviewed root routes in an empty POSIX fixture with a trusted GNU Make.

    Supply the actual host identity, revision and independently assembled
    expectations. Reconcile with the full rule inventory separately. Other
    entry points, including the reviewer template, remain untested. Never
    execute caller-selected goals or refresh the source pin automatically.
    Any timeout, mutation or failed safety control invalidates the run.
    """
    data = source.replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _REVIEWED:
        raise ValueError("review Makefile safety before probing")
    required = routes({("Makefile", name) for name in public_rules(data.decode(), "Makefile")})
    if set(expected) - set(required):
        raise ValueError("unexpected root route")
    if os.name != "posix" or not shutil.which("make"):
        return tuple(
            Observation(revision, platform, route, Outcome.UNTESTED, "POSIX Make unavailable") for route in required
        )
    results = []
    with TemporaryDirectory() as directory:
        root = prepare(Path(directory).resolve(), data)
        try:
            _negative_controls(root)
            for route in required:
                page = expected.get(route)
                if not page or not page.text.strip():
                    outcome, reason = Outcome.UNTESTED, "missing expected output"
                else:
                    result = guarded(root, *route.arguments())
                    if result.returncode != 0 or result.stderr or result.stdout != page.text:
                        outcome, reason = Outcome.FAILED, "unexpected status, diagnostics or help content"
                    elif page.reviewed is True:
                        outcome, reason = Outcome.VERIFIED, ""
                    else:
                        outcome, reason = Outcome.ROUTED, "pending content review"
                results.append(Observation(revision, platform, route, outcome, reason))
        except (AssertionError, OSError, subprocess.TimeoutExpired, ValueError) as error:
            raise ValueError(f"unsafe or incomplete Make probe ({type(error).__name__})") from error
    return tuple(results)
