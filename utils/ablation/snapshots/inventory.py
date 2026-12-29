"""Validate immutable generations and resolve exact publication dependencies."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from hashlib import file_digest
from pathlib import Path
from typing import Any

from utils.ablation.reporting import SCHEMA
from utils.stacking.statistics_identity import token

from .layout import candidates, identity, locator, resolve, validate

Record = dict[str, Any]
Checks = dict[Path, tuple[int, int, int, int, int, str]]


def _check_export(path: Path, digest: str, checks: Checks | None) -> None:
    """Reuse a verified digest only within one locked scan of unchanged files."""
    info = path.stat()
    stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, digest)
    if checks is not None and checks.get(path) == stamp:
        return
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {path.name}")
    if checks is not None:
        checks[path] = stamp


def regular(path: Path) -> None:
    """Reject redirected, shared or nonregular files before opening them."""
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Unsafe file {path.name}")


def directory(path: Path) -> None:
    """Reject redirects at any level, including a redirected report root."""
    if ".." in path.parts or any(p.is_symlink() for p in (*path.absolute().parents, path)):
        raise ValueError(f"Unsafe directory {path}")
    if not path.is_dir():
        raise ValueError(f"Missing directory {path}")


def _object(path: Path, limit: int) -> Record:
    regular(path)
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"Oversized {path.name}")
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError(f"Unknown schema in {path.name}")
    return value


def _identity(pointer: Record) -> tuple[str, str]:
    version, digest = pointer.get("snapshot"), pointer.get("digest")
    if (
        pointer.get("schema") != SCHEMA
        or not isinstance(version, str)
        or not re.fullmatch("[0-9a-f]{32}", version)
        or not isinstance(digest, str)
        or not re.fullmatch("[0-9a-f]{64}", digest)
    ):
        raise ValueError("Malformed publication reference")
    return version, digest


def _exports(manifest: Record) -> None:
    """Derive the expected file set from the v1 export contract."""
    settings = manifest.get("settings")
    flags = settings.get("reporting") if isinstance(settings, dict) else None
    formats = ("csv", "json", "markdown", "latex")
    if not isinstance(flags, dict) or any(type(flags.get("export_" + fmt)) is not bool for fmt in formats):
        raise ValueError("Invalid report settings")
    expected: set[str] = set()
    for key, spec in manifest["tables"].items():
        if (
            not re.fullmatch("[A-Za-z0-9_]+", key)
            or not isinstance(spec, dict)
            or not isinstance(spec.get("columns"), list)
            or not all(isinstance(col, str) for col in spec["columns"])
            or type(spec.get("rows")) is not int
            or spec["rows"] < 0
        ):
            raise ValueError("Invalid table metadata")
        expected.update(f"{key}.{fmt}" for fmt in ("csv", "json") if flags["export_" + fmt])
    for fmt, ext in (("markdown", "md"), ("latex", "tex")):
        if flags["export_" + fmt]:
            expected.add("Summary." + ext)
    figures = manifest.get("figures", [])
    if not isinstance(figures, list):
        raise ValueError("Invalid figure inventory")
    for figure in figures:
        if not isinstance(figure, dict) or not isinstance(figure.get("files"), list):
            raise ValueError("Invalid figure entry")
        for name in figure["files"]:
            if not isinstance(name, str) or not name.endswith((".png", ".svg")):
                raise ValueError("Invalid figure file")
            expected.add(name)
    if expected != set(manifest["files"]):
        raise ValueError("Inconsistent export inventory")


@dataclass
class Generation:
    """Distinguish a locally consistent manifest from an authenticated reference."""

    root: Path
    version: str
    current: bool
    digest: str = ""
    dataset: str = ""
    references: list[tuple[str, str, str]] = field(default_factory=list)
    referenced: bool = False
    errors: list[str] = field(default_factory=list)
    size_bytes: int = 0
    allocated_bytes: int | None = 0
    file_count: int = 0
    folder: Path = field(init=False)

    def __post_init__(self) -> None:
        self.folder = self.root / "snapshots" / self.version
        # Preserve the three-field public reference format in storage reports.
        self._locations: dict[str, str | None] = {}

    @property
    def location(self) -> str | None:
        """Identify a timestamped generation or the unique legacy generation."""
        return self.folder.name if self.folder.name != self.version else None

    def inspect(self, folder: Path, checks: Checks | None = None) -> None:
        """Verify flat v1 exports without opening any path supplied by a manifest."""
        directory(folder)
        if not re.fullmatch("[0-9a-f]{32}", self.version):
            raise ValueError("Unrecognized generation")
        entries = sorted(folder.iterdir())
        for path in entries:
            regular(path)
            info = path.stat()
            self.size_bytes += info.st_size
            if self.allocated_bytes is not None:
                self.allocated_bytes = (
                    self.allocated_bytes + info.st_blocks * 512 if hasattr(info, "st_blocks") else None
                )
            self.file_count += 1
        manifest = _object(folder / "manifest.json", 32 * 1024**2)
        validate(self.folder, manifest)
        self.digest = token(manifest)
        files, datasets = manifest.get("files"), manifest.get("datasets")
        if (
            manifest.get("snapshot") != self.version
            or not isinstance(files, dict)
            or "manifest.json" in files
            or set(files) != {p.name for p in entries} - {"manifest.json"}
            or not isinstance(datasets, list)
            or not datasets
            or not isinstance(manifest.get("tables"), dict)
            or "Datasets" not in manifest["tables"]
        ):
            raise ValueError("Incomplete manifest or unexpected files")
        _exports(manifest)
        standalone = manifest["settings"]["reporting"].get("individual_reports") is False
        for item in datasets:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("dataset"), str)
                or not item["dataset"]
                or type(item.get("observations")) is not int
                or item["observations"] < 0
                or not isinstance(item.get("source_digest"), str)
                or not re.fullmatch("[0-9a-f]{64}", item["source_digest"])
            ):
                raise ValueError("Missing dataset identity")
            if standalone:
                if "publication" in item:
                    raise ValueError("Unexpected standalone dependency")
            elif len(datasets) == 1 and "publication" not in item:
                self.dataset = item["dataset"]
            else:
                pointer = item.get("publication")
                if not isinstance(pointer, dict):
                    raise ValueError("Missing publication reference")
                self._locations[item["dataset"]] = locator(pointer)
                self.references.append((item["dataset"], *_identity(pointer)))
        if standalone:
            refresh = manifest.get("refresh")
            summaries = refresh.get("summaries") if isinstance(refresh, dict) else None
            if not isinstance(summaries, list) or len(summaries) != len(datasets):
                raise ValueError("Missing standalone publication metadata")
            for entry, site in zip(summaries, datasets, strict=True):
                if (
                    not isinstance(entry, dict)
                    or entry.get("dataset") != site["dataset"]
                    or entry.get("observations") != site["observations"]
                    or not isinstance(entry.get("availability"), dict)
                    or not isinstance(entry.get("studies"), dict)
                ):
                    raise ValueError("Inconsistent standalone publication metadata")
        if len({item["dataset"] for item in datasets}) != len(datasets):
            raise ValueError("Duplicate dataset")
        for path in entries:
            if path.name != "manifest.json":
                _check_export(path, files[path.name], checks)


def inventory(roots: list[Path], *, checks: Checks | None = None) -> list[Generation]:
    """Resolve v1 combined-to-individual edges only within the selected roots."""
    rows: list[Generation] = []
    for root in roots:
        directory(root)
        pointer = _object(root / "current.json", 4096)
        _, digest = _identity(pointer)
        current = resolve(root, pointer)
        found = False
        for folder in sorted(candidates(root)):
            row = Generation(root, folder.name, folder == current)
            row.folder = folder
            rows.append(row)
            found |= row.current
            try:
                row.version = identity(folder)
                if row.location is not None and folder.parent != root:
                    raise ValueError("Timestamped publication outside its root")
                row.inspect(folder, checks)
                if row.current and digest != row.digest:
                    raise ValueError("Current manifest digest mismatch")
            except (ValueError, OSError, RecursionError) as exc:
                row.errors.append(str(exc))
        if not found:
            raise ValueError(f"Missing current snapshot in {root}")
    counts = Counter((row.version, row.location) for row in rows)
    by_location = {(row.version, row.location): row for row in rows}
    for row in rows:
        if counts[row.version, row.location] > 1:
            row.errors.append("Ambiguous snapshot identifier")
    for row in rows:
        for dataset, version, digest in row.references:
            target = by_location.get((version, row._locations[dataset]))
            if not target or target.errors or target.dataset != dataset or target.digest != digest:
                row.errors.append(f"Unresolved dependency {version}")
            else:
                target.referenced = True
    return rows
