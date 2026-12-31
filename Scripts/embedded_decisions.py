"""Verify independent ownership decisions for individual embedded input candidates.

Each tab-separated row records path, line, UTF-8 byte column, disposition,
origin, reason and SHA-256. Use data with a dash for an inert operand, or
source with one or more pipe-separated path:line:column references to parsed
definitions. List each origin once in the order established during review.
Review the complete host, any linked source and the specific data flow before
recording a fingerprint. A digest detects drift but cannot establish ownership.
"""

from collections.abc import Mapping
from hashlib import sha256
import json
from typing import NamedTuple


class Location(NamedTuple):
    """Identify a physical Python input by file, one-based line and zero-based byte column."""

    path: str
    line: int
    column: int


class Decision(NamedTuple):
    """Record one exact operand and the reasoning behind its classification."""

    operand: Location
    origin: Location | None
    reason: str
    additional: tuple[Location, ...] = ()

    def origins(self) -> tuple[Location, ...]:
        """Return the ordered, individually verified sources of a compound input."""
        if self.origin is None:
            if self.additional:
                raise ValueError("missing primary origin")
            return ()
        return (self.origin, *self.additional)


def fingerprint(decision: Decision, sources: Mapping[str, bytes]) -> str:
    """Bind the complete decision to both host contexts without reading external paths."""
    digests = []
    for location in (decision.operand, *decision.origins()):
        if location.path not in sources:
            raise ValueError(f"missing decision input {location}")
        digests.append(sha256(sources[location.path]).hexdigest())
    # Preserve the original three-field encoding for single-source decisions.
    fields = decision if decision.additional else decision[:3]
    payload = json.dumps([fields, digests], ensure_ascii=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def _location(path: str, line: str, column: str) -> Location:
    """Reject ranges, noncanonical coordinates and patterns before consulting an inventory."""
    location = Location(path, int(line), int(column))
    if line != str(location.line) or column != str(location.column) or location.line < 1 or location.column < 0:
        raise ValueError("invalid decision coordinates")
    if not path or path != path.strip() or any(char in path for char in "*?[]|"):
        raise ValueError("invalid decision path")
    return location


def decisions(text: str, sources: Mapping[str, bytes]) -> dict[Location, Decision]:
    """Read individually reviewed rows, rejecting duplicates and any change to the evidence."""
    result = {}
    for number, row in enumerate(text.splitlines(), 1):
        if not row or row.startswith("#"):
            continue
        try:
            path, line, column, mode, target, reason, digest = row.split("\t")
            key = _location(path, line, column)
            origins: list[Location] = []
            if mode == "source":
                for reference in target.split("|"):
                    name, row_number, offset = reference.rsplit(":", 2)
                    location = _location(name, row_number, offset)
                    if location == key or location in origins:
                        raise ValueError("self reference or duplicate origin")
                    origins.append(location)
            elif mode != "data" or target != "-":
                raise ValueError("unsupported decision")
            if not reason.strip() or reason != reason.strip():
                raise ValueError("missing or padded reason")
        except ValueError as error:
            raise ValueError(f"invalid decision row {number}: {error}") from error
        if key in result:
            raise ValueError(f"duplicate decision for {key}")
        decision = Decision(key, origins[0] if origins else None, reason, tuple(origins[1:]))
        if fingerprint(decision, sources) != digest:
            raise ValueError(f"stale decision for {key}")
        result[key] = decision
    return result
