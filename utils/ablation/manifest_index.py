"""Read optional local provenance without importing classifiers or opening their artifacts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import stat

from utils import provenance, provenance_store as store
from utils.provenance_options import Settings

from .readers import Limits

_DESCRIPTOR_SUPPORT = (
    os.name == "posix"
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
    and os.open in os.supports_dir_fd
    and os.scandir in os.supports_fd
)
_NUMBERS = frozenset(
    "size count seed ratio fold_count budget recovered refit held_out_test_used complete_history rows".split()
)
_DIGESTS = frozenset(
    "sha256 experiment allocation_sha256 selection_sha256 parameters_sha256 source_sha256 train_rows_sha256 "
    "test_rows_sha256 sample_rows_sha256 folds_sha256 clean_rows_sha256 validation_source_sha256 encoded_sha256 "
    "settings_sha256 generator_sha256 quality_report_sha256".split()
)


@dataclass(frozen=True)
class Index:
    """Keep every matching attempt. An output digest need not identify a unique run."""

    _outputs: dict[str, tuple[dict, ...]] = field(default_factory=dict, repr=False)
    errors: tuple[str, ...] = ()

    def lookup(self, digest: str) -> tuple[dict, ...]:
        """Borrow this tuple read-only. One attempt may describe thousands of outputs."""
        return self._outputs.get(digest, ())


class _Limit(ValueError):
    """A partial scan cannot establish the uniqueness of any output."""


def _inventory(root: Path, limits: Limits) -> dict[Path, tuple[int, ...]]:
    """Pin each directory, bound even empty directories and never descend through a link."""
    if not _DESCRIPTOR_SUPPORT:
        raise ValueError("Descriptor-relative reads unavailable")
    files: dict[Path, tuple[int, ...]] = {}
    entries_left = 3 * limits.members
    bytes_left = limits.archive_bytes

    def visit(directory: int, parent: Path, depth: int):
        nonlocal entries_left, bytes_left
        with os.scandir(directory) as entries:
            for entry in entries:
                entries_left -= 1
                if entries_left < 0:
                    raise _Limit
                name = entry.name
                if depth < 2:
                    length = (64, 32)[depth]
                    if not re.fullmatch(r"[0-9a-f]{%d}" % length, name):
                        raise ValueError("Unexpected directory")
                    child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=directory)
                    try:
                        visit(child, parent / name, depth + 1)
                    finally:
                        os.close(child)
                    continue
                info = entry.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("Unsafe record")
                if re.fullmatch(r"\.pending-[0-9a-f]{32}", name):
                    continue
                if name not in ("started.json", "final.json") or info.st_nlink != 1:
                    raise ValueError("Unexpected record")
                bytes_left -= info.st_size
                if (
                    len(files) >= limits.members
                    or info.st_size > min(limits.member_bytes, store._MAX_BYTES)
                    or bytes_left < 0
                ):
                    raise _Limit
                files[parent / name] = store._identity(info)

    opened = False
    try:
        with store._directory(root) as fd:
            opened = True
            visit(fd, root, 0)
    except FileNotFoundError:
        if opened:
            raise ValueError("Provenance changed during traversal") from None
        # An absent optional local store is normal for historical results.
    return files


def paths(settings: Settings, limits: Limits) -> list[Path]:
    """Discover both halves of each attempt for incremental invalidation and stat checks."""
    if not settings.enabled:
        return []
    try:
        result = sorted(_inventory(settings.directory, limits))
        if result or settings.policy != "strict":
            return result
    except (OSError, ValueError):
        if settings.policy != "strict":
            return []
    raise ValueError("Missing, unsafe or oversized provenance inventory") from None


def _cells(value) -> int:
    if isinstance(value, dict):
        return 1 + sum(_cells(v) for v in value.values())
    if isinstance(value, list):
        return 1 + sum(_cells(v) for v in value)
    return 1


def _event(item: dict) -> dict:
    """Project only schema-one observation fields, never arbitrary strings from extensions."""
    result = {"role": item["role"]}
    for name, value in item.items():
        if name in ("train", "test", "selected") and isinstance(value, dict):
            store._membership(value)
            result[name] = {key: value[key] for key in ("sha256", "count") if key in value}
        elif name == "state" and value == "cached":
            result[name] = value
        elif name in _NUMBERS and type(value) in (int, float, bool, type(None)):
            result[name] = value
        elif name in _DIGESTS and (value is None or store._digest(value)):
            result[name] = value
    return result


def _project(start: dict, final: dict, strict: bool) -> dict | None:
    """Use the store's schema checks and the producer's numeric settings allowlist."""
    if start and final and start["producer"] != final["producer"]:
        raise ValueError("Conflicting attempt producers")
    linked = "start_sha256" in final
    if linked and (not start or final["start_sha256"] != store.stable_digest(start)):
        raise ValueError("Invalid linked start")
    complete = store._complete(final, start) and final.get("state") in ("completed", "cached")
    if strict and not complete:
        raise ValueError("Incomplete attempt")
    if final.get("producer") != "stacking":
        return None
    effective = start.get("effective", {}) if linked else {}
    if not isinstance(effective, dict):
        raise ValueError("Invalid effective settings")
    settings = provenance._settings(effective)
    events = [_event(item) for item in final.get("evidence", ())]
    complete = complete and settings == effective and events == final["evidence"]
    if strict and not complete:
        raise ValueError("Unsupported stacking evidence")
    fields = (
        "schema_version",
        "logical_id",
        "attempt_id",
        "producer",
        "state",
        "cache_hits",
        "omitted",
        "start_sha256",
    )
    return {**{key: final.get(key) for key in fields}, "effective": settings, "evidence": events, "_complete": complete}


def load(settings: Settings, limits: Limits) -> Index:
    """Reject unsafe scans. A malformed attempt never becomes evidence in compatibility mode."""
    if not settings.enabled:
        return Index()
    strict = settings.policy == "strict"
    errors: set[str] = set()
    outputs: dict[str, list[dict]] = defaultdict(list)
    remaining_rows = limits.rows
    remaining_cells = limits.cells
    try:
        inventory = _inventory(settings.directory, limits)
        if not inventory and strict:
            raise ValueError("Missing records")
        for directory in sorted({path.parent for path in inventory}):
            try:
                start, final = (
                    store.read(path) if path in inventory else {}
                    for path in (directory / "started.json", directory / "final.json")
                )
                remaining_cells -= _cells(start) + _cells(final)
                remaining_rows -= len(final.get("evidence", ()))
                if remaining_rows < 0 or remaining_cells < 0:
                    raise _Limit
                record = _project(start, final, strict)
            except _Limit:
                raise
            except (OSError, ValueError, TypeError, OverflowError, RecursionError):
                if strict:
                    raise ValueError("Unverified provenance attempt") from None
                errors.add("Invalid or unreadable provenance attempt")
                continue
            if record is not None:
                for digest in {
                    item["sha256"] for item in record["evidence"] if item["role"] == "output" and item.get("sha256")
                }:
                    outputs[digest].append(record)
        if inventory != _inventory(settings.directory, limits):
            raise ValueError("Provenance changed during indexing")
    except (OSError, ValueError):
        if strict:
            raise ValueError("Missing, incomplete or invalid provenance") from None
        return Index(errors=("Unavailable, unsafe, changing or oversized provenance inventory",))
    return Index({digest: tuple(matches) for digest, matches in outputs.items()}, tuple(sorted(errors)))
