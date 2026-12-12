"""Read bounded artifact snapshots without modifying producer files."""

import csv
import io
import json
import os
import stat
from dataclasses import dataclass
from collections.abc import Iterator
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import Any

MAX_BYTES = 32 * 1024 * 1024
MAX_ROWS = 50_000


class ArtifactError(ValueError):
    """An artifact cannot safely be presented."""


@dataclass(frozen=True)
class Table:
    """Parsed table with explicit truncation information."""

    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    truncated: bool


def safe_path(root: Path, relative: str) -> Path:
    """Reject absolute paths, traversal and symbolic-link components."""
    root = root.resolve(strict=True)
    candidate = Path(relative)

    if candidate.is_absolute() or ".." in candidate.parts:
        raise ArtifactError("Invalid relative artifact path")

    current = root

    for part in candidate.parts:
        current = current / part
        if current.is_symlink():
            raise ArtifactError("Symbolic links are not supported")

    resolved = current.resolve(strict=True)

    if not resolved.is_relative_to(root):
        raise ArtifactError("Artifact is outside the configured root")

    return resolved


def read_bytes(
    root: Path,
    relative: str,
    max_bytes: int = MAX_BYTES,
) -> bytes:
    """Read a size-limited regular file and detect in-place changes."""
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")

    path = safe_path(root, relative)

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)

    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())

        if not stat.S_ISREG(before.st_mode):
            raise ArtifactError("Artifact is not a regular file")

        if before.st_size > max_bytes:
            raise ArtifactError("Artifact exceeds the configured byte limit")

        content = stream.read(max_bytes + 1)
        after = os.fstat(stream.fileno())

    if len(content) > max_bytes:
        raise ArtifactError("Artifact exceeds the configured byte limit")

    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise ArtifactError("Artifact changed during reading; refresh")

    return content


def validated_header(reader, *, allow_feature_index=False):
    """Validate a CSV header consistently for preview and full projection."""
    header = next(reader, None)

    if not header:
        raise ArtifactError("CSV contains no header")

    # stacking.py exports top-feature counts with an unnamed
    # Pandas index. Interpret it as the feature-name column only
    # when the artifact has been explicitly identified.
    if allow_feature_index and header[0] == "":
        if len(header) == 1:
            if next(reader, None) is not None:
                raise ArtifactError("Invalid empty feature report")

            return ("feature_name",)

        if "total" not in header[1:]:
            raise ArtifactError("Invalid indexed feature report schema")

        header[0] = "feature_name"

    if any(not item.strip() for item in header):
        raise ArtifactError("CSV contains empty column names")

    if len(set(header)) != len(header):
        raise ArtifactError("CSV contains duplicate column names")

    return tuple(header)


def parse_table(
    content: bytes,
    max_rows: int = MAX_ROWS,
    *,
    allow_feature_index: bool = False,
) -> Table:
    """Parse one CSV snapshot without inventing malformed records."""
    if max_rows < 1:
        raise ValueError("max_rows must be positive")

    stream = io.StringIO(content.decode("utf-8-sig"), newline="")
    reader = csv.reader(stream, strict=True)
    header = validated_header(reader, allow_feature_index=allow_feature_index)
    return bounded_table(header, complete_csv_rows(reader, header), max_rows)


def complete_csv_rows(reader, header):
    """Stream generic artifact rows with validation."""
    for row in reader:
        if not row:
            continue
        if len(row) != len(header):
            raise ArtifactError("CSV contains an inconsistent row width")
        yield row


def bounded_table(header, reader, max_rows, *, validate_complete=False):
    """Read a complete snapshot while retaining only the requested preview."""
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    rows: list[tuple[str, ...]] = []
    truncated = False
    for row in reader:
        if len(rows) < max_rows:
            rows.append(tuple(row))
        else:
            truncated = True
            if not validate_complete:
                break
    return Table(header, tuple(rows), truncated)


def is_stacking_cache(relative: str) -> bool:
    """Identify direct canonical result cache artifacts."""
    path = PurePosixPath(relative)
    return (
        path.parent.name.casefold() == "cache_results"
        and path.name.endswith((".csv", ".csv.bak"))
        and path.name != "Run_Metrics.csv"
    )


def iter_artifact_csv(content: bytes, relative: str) -> tuple[tuple[str, ...], Iterator[list[str]]]:
    """Open a bounded preview or analysis stream using the artifact's CSV schema."""
    stream = io.StringIO(content.decode("utf-8-sig"), newline="")
    if is_stacking_cache(relative):
        from utils.stacking.cache_schema import CACHE_COLUMNS, read_csv_rows

        reader = read_csv_rows(stream, relative)
        first = next(reader, None)
        if first is None:
            raise ArtifactError("Cache file contains no result rows")
        return CACHE_COLUMNS, chain((first,), reader)
    generic = csv.reader(stream, strict=True)
    header = validated_header(generic, allow_feature_index=is_top_features_report(relative))
    return header, complete_csv_rows(generic, header)


def is_top_features_report(relative: str) -> bool:
    """Recognize the run-specific feature-count CSV emitted by stacking."""
    path = PurePosixPath(relative)
    directories = {part.casefold() for part in path.parts[:-1]}
    prefix, marker, run = path.name.casefold().rpartition("_top_features_run_")

    named_report = path.name.casefold().endswith("_top_features.csv")
    run_report = bool(prefix and marker and run.endswith(".csv") and run[:-4].isdigit())
    return "stacking" in directories and (named_report or run_report)


def parse_artifact_table(content: bytes, relative: str, *, max_rows: int = MAX_ROWS) -> Table:
    """Parse a persisted CSV using its explicitly supported schema."""
    header, reader = iter_artifact_csv(content, relative)
    return bounded_table(header, reader, max_rows, validate_complete=is_stacking_cache(relative))


def read_table(root: Path, relative: str) -> Table:
    """Load one bounded, schema-aware CSV result."""
    return parse_artifact_table(
        read_bytes(root, relative),
        relative,
    )


def read_json(root: Path, relative: str) -> Any:
    """Decode JSON metadata without executing serialized objects."""
    return json.loads(read_bytes(root, relative).decode("utf-8-sig"))


def json_records(value: Any) -> list[dict]:
    """Convert common list-of-records and column-array histories."""
    if isinstance(value, list) and all(isinstance(item, dict) for item in value):
        return value[:MAX_ROWS]

    if isinstance(value, dict):
        arrays = {key: item for key, item in value.items() if isinstance(item, list)}

        lengths = {len(item) for item in arrays.values()}

        if arrays and len(lengths) == 1:
            count = min(next(iter(lengths)), MAX_ROWS)

            return [{key: item[index] for key, item in arrays.items()} for index in range(count)]

    return []
