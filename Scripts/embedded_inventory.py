"""Reconcile reviewed script inputs across Python host modules."""

from collections.abc import Mapping
from hashlib import sha256
from typing import NamedTuple

from Scripts.browser_inventory import BrowserProgram, browser_programs
from Scripts.fragment_inventory import FragmentKey, Hole, Review, fragment_at, reviewed_declarations
from Scripts.python_declarations import Declaration


class Location(NamedTuple):
    """Identify a mapped expression or method by its physical host byte position."""

    path: str
    line: int
    column: int


class Inventory(NamedTuple):
    """Separate checked declarations from unresolved host positions requiring review."""

    python: tuple[Declaration, ...]
    browsers: tuple[BrowserProgram, ...]
    unresolved: tuple[Location, ...]

    def require_complete(self) -> None:
        """Block coverage claims while any potential source lacks a disposition."""
        if self.unresolved:
            raise ValueError(f"unresolved embedded inputs: {self.unresolved}")


def _catalogue(text: str) -> dict[Location, tuple[str, str]]:
    """Read path, line, byte column, reader mode and exact SHA-256 from tab-separated rows."""
    entries: dict[Location, tuple[str, str]] = {}
    for number, row in enumerate(text.splitlines(), 1):
        if not row or row.startswith("#"):
            continue
        try:
            path, line, column, mode, digest = row.split("\t")
            location = Location(path, int(line), int(column))
        except ValueError as error:
            raise ValueError(f"invalid mapping row {number}") from error
        if location in entries:
            raise ValueError(f"duplicate mapping for {location}")
        entries[location] = mode, digest
    return entries


def embedded_inventory(sources: Mapping[str, bytes], revision: str, catalogue: str) -> Inventory:
    """Check mapped program bytes against one revision without importing host modules.

    Python digests cover the entire host expression including interpolation syntax.
    Browser digests cover the decoded JavaScript input at the selected method.
    """
    entries = _catalogue(catalogue)
    python: list[Declaration] = []
    browsers: list[BrowserProgram] = []
    pending: set[Location] = set()
    for path in sorted(sources):
        host = sources[path].decode()
        if path.startswith(("Dashboards/", "Scripts/")):
            for program in browser_programs(path, host):
                location = Location(path, program.line, program.column)
                digest = sha256(program.literal.source.encode()).hexdigest()
                if entries.pop(location, None) != ("browser", digest):
                    raise ValueError(f"missing or stale browser mapping for {location}")
                browsers.append(program)
        for key in sorted(k for k in entries if k.path == path):
            mode, expected = entries.pop(key)
            fragment = fragment_at(path, host, key.line, key.column)
            inputs = tuple(part for part in fragment.parts if isinstance(part, Hole))
            review = Review(FragmentKey(*key, expected), inputs, mode)
            python.extend(reviewed_declarations(path, host, revision, review))
    if entries:
        raise ValueError(f"missing host for {sorted(entries)}")
    return Inventory(tuple(python), tuple(browsers), tuple(sorted(pending)))
