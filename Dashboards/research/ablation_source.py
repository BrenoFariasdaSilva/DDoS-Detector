"""Read published ablation snapshots without scanning model or report contents as experiments."""

import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

import pandas as pd

from Dashboards.catalog import MAX_FILES
from Dashboards.readers import MAX_BYTES, MAX_ROWS, read_bytes, safe_path
from utils.ablation.snapshots.layout import resolve, validate

SCHEMA = "ablation-v1"
REPORT_ERRORS = (
    ValueError,
    OSError,
    KeyError,
    TypeError,
    OverflowError,
    RecursionError,
    csv.Error,
    sqlite3.Error,
    IndexError,
    AttributeError,
)
NAME = re.compile(r"[A-Za-z0-9_-]+\.(csv|json|tex|md|svg|png)")
Row = dict[str, Any]


def discover_reports(root: Path, scope: str) -> dict[str, str]:
    """List current reports relative to the primary results root, pruning old generations."""
    result = {}
    for count, (directory, children, files) in enumerate(os.walk(root, followlinks=False), 1):
        if count > MAX_FILES:
            raise ValueError("Report discovery limit reached. Select a narrower results root.")
        current = Path(directory)
        relative = current.relative_to(root)
        children[:] = sorted(
            name
            for name in children
            if not name.startswith(".")
            and name not in {"venv", "__pycache__", "Models", "Array_Cache", "Samples"}
            and not (current / name).is_symlink()
        )
        if current.name == "ablation" or current.parent.name == "datasets" and current.parent.parent.name == "ablation":
            children[:] = [name for name in children if name == "datasets" and current.name == "ablation"]
            if "current.json" in files or (current / "snapshots").exists():
                site = relative.parent.as_posix()
                if scope == "All datasets" or scope == site or site.startswith(scope + "/"):
                    result[relative.as_posix()] = relative.as_posix()
    return result


def _json(data: bytes) -> Any:
    try:
        return json.loads(data)
    except (RecursionError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid or incomplete JSON report") from error


@dataclass(frozen=True)
class Snapshot:
    """Bind all reads to the verified version, even if the current pointer changes."""

    root: Path
    folder: str
    manifest: Row
    generation: str = ""

    @property
    def directory(self) -> str:
        """Keep the verified generation fixed, including manually constructed legacy snapshots."""
        if self.generation:
            return self.generation
        return _directory(self.root, self.folder, {"snapshot": self.version})

    @property
    def version(self) -> str:
        """Identify the immutable generation."""
        return self.manifest["snapshot"]

    def content(self, name: str) -> bytes:
        """Check the digest and path before presenting an artifact."""
        if not NAME.fullmatch(name) or name not in self.manifest["files"]:
            raise ValueError("Unavailable report file")
        data = read_bytes(self.root, f"{self.directory}/{name}")
        if sha256(data).hexdigest() != self.manifest["files"][name]:
            raise ValueError("Report checksum mismatch. Refresh after publication completes.")
        return data

    def exceeds_budget(self, name: str) -> bool:
        """Check the declared rows and preferred export size before selecting a table."""
        if self.manifest["tables"][name]["rows"] > MAX_ROWS:
            return True
        suffix = ".json" if name + ".json" in self.manifest["files"] else ".csv"
        try:
            path = safe_path(self.root, f"{self.directory}/{name}{suffix}")
            return path.stat().st_size > MAX_BYTES
        except (OSError, ValueError):
            # Unavailable files are diagnosed by the verified reader only when selected.
            return False

    def table(self, name: str) -> list[Row]:
        """Verify table shape and count. Never truncate an analysis silently."""
        spec = self.manifest["tables"][name]
        if spec["rows"] > MAX_ROWS:
            raise ValueError("Table exceeds the dashboard row budget. Select a narrower analysis.")
        if name + ".json" in self.manifest["files"]:
            rows = _json(self.content(name + ".json"))
        else:
            raw = self.content(name + ".csv").decode("utf-8")
            rows = []
            for item in csv.DictReader(io.StringIO(raw)):
                if len(rows) >= MAX_ROWS:
                    raise ValueError("Report exceeds row limit")
                if item.get("deltas"):
                    item["deltas"] = json.loads(item["deltas"])
                rows.append(item)
        if (
            not isinstance(rows, list)
            or len(rows) != spec["rows"]
            or any(not isinstance(r, dict) or set(r) - set(spec["columns"]) for r in rows)
        ):
            raise ValueError("Inconsistent report table")
        return rows

    def diagnostics(self) -> list[str]:
        """Report unavailable auxiliary tables independently from the selected study."""
        notices = []
        try:
            if message := self.freshness():
                notices.append(message)
        except REPORT_ERRORS:
            notices.append("Source Files unavailable. Source freshness could not be checked.")
        if any("Run_Coverage." + ext in self.manifest["files"] for ext in ("json", "csv")):
            try:
                runs = self.table("Run_Coverage")
                partial = sum(row.get("status") == "partial" for row in runs)
                if partial:
                    notices.append(
                        f"Partial evidence in {partial} of {len(runs)} runs. Check Run Coverage for denominators."
                    )
            except REPORT_ERRORS:
                notices.append("Run Coverage unavailable. Completion counts could not be checked.")
        return notices

    def freshness(self) -> str:
        """Check local paths against publication time without trusting external locations."""
        parent = Path(self.folder).parent
        if (
            self.folder.split("/")[-1] != "ablation"
            or len(self.manifest["datasets"]) != 1
            or "Source_Files" not in self.manifest["tables"]
        ):
            return "Source freshness is unverified for this combined or relocated report."
        if not any(name in self.manifest["files"] for name in ("Source_Files.json", "Source_Files.csv")):
            return "No source table was exported. Freshness is unverified."
        data = self.table("Source_Files")
        if not data:
            return "No source provenance is available."
        stamp = safe_path(self.root, f"{self.directory}/manifest.json").stat().st_mtime_ns
        for item in data[:1000]:
            if item.get("errors") not in (None, [], "[]", ""):
                return "Partial evidence. Some source files could not be read."
            source = Path(item["source"])
            if source.is_absolute() or ".." in source.parts:
                return "Source freshness is unverified for this report."
            try:
                if safe_path(self.root, (parent / source).as_posix()).stat().st_mtime_ns > stamp:
                    return "Potentially stale report. A recorded source has changed."
            except (OSError, ValueError):
                return "Potentially stale report. A recorded source is unavailable."
        if len(data) > 1000:
            return "Partial freshness check. Only the first 1,000 source timestamps were inspected."
        return ""


def _directory(root: Path, folder: str, pointer: Row) -> str:
    publication = safe_path(root, folder)
    generation = resolve(publication, pointer)
    return (Path(folder) / generation.relative_to(publication)).as_posix()


def load_report(root: Path, folder: str) -> Snapshot:
    """Validate the published pointer, manifest identity and declared data bounds."""
    pointer = _json(read_bytes(root, f"{folder}/current.json", 4096))
    if (
        not isinstance(pointer, dict)
        or pointer.get("schema") != SCHEMA
        or not re.fullmatch("[a-f0-9]{32}", str(pointer.get("snapshot")))
    ):
        raise ValueError("Invalid ablation pointer")
    version = pointer["snapshot"]
    directory = _directory(root, folder, pointer)
    manifest = _json(read_bytes(root, f"{directory}/manifest.json", 4 * 1024**2))
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA or manifest.get("snapshot") != version:
        raise ValueError("Invalid ablation manifest")
    if sha256(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()).hexdigest() != pointer.get("digest"):
        raise ValueError("Manifest checksum mismatch")
    validate(Path(directory), manifest)
    tables = manifest.get("tables")
    files = manifest.get("files")
    datasets = manifest.get("datasets")
    if not isinstance(tables, dict) or not isinstance(files, dict) or not isinstance(datasets, list) or not datasets:
        raise ValueError("Report inventory is incomplete")
    for site in datasets:
        if (
            not isinstance(site, dict)
            or not isinstance(site.get("dataset"), str)
            or type(site.get("observations")) is not int
            or site["observations"] < 0
            or not re.fullmatch("[a-f0-9]{64}", str(site.get("source_digest")))
        ):
            raise ValueError("Invalid dataset metadata")
    for key, spec in tables.items():
        if (
            not re.fullmatch("[A-Za-z0-9_]+", key)
            or not isinstance(spec, dict)
            or not isinstance(spec.get("columns"), list)
            or not all(isinstance(field, str) for field in spec["columns"])
            or type(spec.get("rows")) is not int
            or spec["rows"] < 0
        ):
            raise ValueError("Invalid table metadata")
    if not all(NAME.fullmatch(name) and re.fullmatch("[a-f0-9]{64}", str(value)) for name, value in files.items()):
        raise ValueError("Invalid report inventory")
    return Snapshot(root, folder, manifest, directory)


def evidence_frame(rows: list[Row], numbers: list[int] | None = None) -> pd.DataFrame:
    """Serialize nested evidence without changing its numeric fields."""
    result: list[Row] = []
    budget = 0
    for index, row in zip(numbers if numbers is not None else range(1, len(rows) + 1), rows, strict=True):
        base = {
            key: (
                json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else None if value == "" else value
            )
            for key, value in row.items()
        }
        base["Source row"] = index
        deltas = row.get("deltas")
        if isinstance(deltas, dict) and deltas:
            budget += len(deltas) * len(json.dumps(base).encode())
            if len(result) + len(deltas) > MAX_ROWS or budget > MAX_BYTES:
                raise ValueError("Expanded evidence exceeds dashboard limits")
            for metric, value in deltas.items():
                result.append({**base, "metric": metric, "Delta": value})
        else:
            result.append(base)
    frame = pd.DataFrame(result)
    for field in frame.select_dtypes(include="object"):
        if pd.api.types.infer_dtype(frame[field], skipna=True).startswith("mixed"):
            frame[field] = frame[field].astype("string")
    return frame
