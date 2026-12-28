"""Persist directory listings outside the results tree and refresh changed entries."""

from typing import Any

import hashlib
import json
import stat
from pathlib import Path

from Dashboards.catalog import MAX_FILES, Artifact, Inventory, classify
from Dashboards.artifact_schema import screened_kind
from utils.dashboard_metadata import publish_metadata

VERSION = 1
MAX_INDEX_BYTES = 32 * 1024**2


def _load(path):
    """Treat an unreadable, oversized or incompatible index as a cache miss."""
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_INDEX_BYTES + 1)
        if len(data) > MAX_INDEX_BYTES:
            return {}
        value = json.loads(data)
        if value.get("version") == VERSION and isinstance(value.get("directories"), dict):
            return value["directories"]
    except (OSError, ValueError, AttributeError):
        pass
    return {}


def _valid_names(names):
    return isinstance(names, list) and all(
        isinstance(name, str) and name not in {"", ".", ".."} and "/" not in name and "\\" not in name for name in names
    )


def discover_incremental(root, cache_dir=None, max_files=MAX_FILES):
    """Reuse unchanged directory listings, but re-stat files and directories each refresh."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir() or max_files < 1:
        raise ValueError("Invalid results root or scan limit")
    cache_dir = Path(cache_dir or Path.home() / ".cache" / "ddos-detector" / "dashboard-index").resolve()
    if cache_dir.is_relative_to(root):
        raise ValueError("Dashboard index must be outside the results tree")
    index_file = cache_dir / (hashlib.sha256(str(root).encode()).hexdigest() + ".json")
    old = _load(index_file)
    updated: dict[Any, Any] = {}
    errors: list[Any]
    found, errors = [], []
    pending = [root]
    examined = 0
    truncated = False
    while pending:
        if len(updated) >= max_files:
            truncated = True
            break
        directory = pending.pop()
        relative = directory.relative_to(root).as_posix()
        try:
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode):
                continue
            fingerprint = [info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns]
            previous = old.get(relative, {})
            if (
                isinstance(previous, dict)
                and previous.get("fingerprint") == fingerprint
                and _valid_names(previous.get("files"))
                and _valid_names(previous.get("dirs"))
            ):
                files, dirs = previous["files"], previous["dirs"]
            else:
                files, dirs = [], []
                for entry in directory.iterdir():
                    metadata = entry.lstat()
                    if stat.S_ISDIR(metadata.st_mode):
                        if not entry.name.startswith(".") and entry.name not in {
                            "__pycache__",
                            "venv",
                        }:
                            dirs.append(entry.name)
                    else:
                        files.append(entry.name)
                files.sort()
                dirs.sort()
            updated[relative] = {
                "fingerprint": fingerprint,
                "files": files,
                "dirs": dirs,
            }
            for name in files:
                if examined >= max_files:
                    truncated = True
                    break
                examined += 1
                child = directory / name
                try:
                    metadata = child.lstat()
                    if not stat.S_ISREG(metadata.st_mode):
                        continue
                    path = child.relative_to(root).as_posix()
                    classification = classify(path)
                    if classification:
                        producer, dataset, kind = classification
                        classification = (
                            producer,
                            dataset,
                            screened_kind(child, producer, kind),
                        )
                        found.append(
                            Artifact(
                                path,
                                *classification,
                                metadata.st_size,
                                metadata.st_mtime_ns,
                            )
                        )
                except OSError as error:
                    if len(errors) < 100:
                        errors.append(str(error))
            if truncated:
                break
            pending.extend(directory / name for name in reversed(dirs) if name != "ablation")
        except OSError as error:
            if len(errors) < 100:
                errors.append(str(error))
    if not truncated and not errors:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            publish_metadata(index_file, {"version": VERSION, "directories": updated})
        except OSError:
            pass  # Discovery does not depend on cache writability.
    return Inventory(tuple(found), examined, truncated, tuple(errors))
