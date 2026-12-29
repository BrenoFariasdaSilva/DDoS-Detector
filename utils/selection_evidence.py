"""Bind a fitted selector to the ordered training population used for selection."""

from __future__ import annotations

import hashlib
import json
from operator import index
from pathlib import Path
import re

from utils.atomic_file import atomic_write
from utils.selection_publication import publication, recover_publication
from utils.provenance_store import file_digest, stable_digest

__all__ = [
    "SelectionConflict",
    "build",
    "matches",
    "membership",
    "publication",
    "publish",
    "read",
    "receipt",
    "recover_publication",
    "schema",
    "training_directory",
]


class SelectionConflict(ValueError):
    """Known selection conflicts must never trigger a permissive fallback."""


def training_directory(directory, source) -> Path:
    """Keep corrected output separate from both historical results and sibling inputs."""
    return Path(directory) / "Training-v1" / stable_digest(Path(source).name)[:24]


def membership(train, test) -> dict:
    """Validate disjoint unique positions and retain only counts and ordered digests."""
    import numpy as np

    size = len(train) + len(test)
    seen = bytearray(size)
    sparse: set[int] = set()
    result = {}
    for role, positions in (("train", train), ("test", test)):
        if not len(positions):
            raise SelectionConflict(f"Empty {role} population")
        digest = hashlib.sha256()
        for start in range(0, len(positions), 65536):
            block = np.asarray(positions[start : start + 65536])
            if block.ndim != 1 or block.dtype.kind not in "iu":
                raise SelectionConflict("Expected integer source row positions")
            for raw in block:
                position = index(raw)
                if position < 0 or position >= 2**63:
                    raise SelectionConflict("Invalid selection row position")
                if position < size:
                    if seen[position]:
                        raise SelectionConflict("Repeated or overlapping selection rows")
                    seen[position] = 1
                elif position in sparse:
                    raise SelectionConflict("Repeated or overlapping selection rows")
                else:
                    sparse.add(position)
            digest.update(block.astype("<i8", copy=False).tobytes())
        result[role] = {"count": len(positions), "sha256": digest.hexdigest()}
    return result


def schema(target, predictors) -> dict:
    """Bind ordered numeric columns without publishing names or source paths."""
    names = list(map(str, predictors))
    if target is None or not str(target).strip() or not names or len(names) != len(set(names)) or str(target) in names:
        raise SelectionConflict("Selection requires distinct predictors excluding the target")
    return dict(target=stable_digest(str(target)), predictors=stable_digest(names))


def build(method: str, source, target, predictors, train, test, seed, *, source_digest=None) -> dict:
    """Create the scientific identity independently of optional attempt recording."""
    if method not in ("ga", "pca", "rfe", "extra_trees"):
        raise SelectionConflict("Unknown selector")
    sources = list(source) if isinstance(source, (list, tuple)) else [source]
    if not sources or len(set(Path(f).resolve() for f in sources)) != len(sources):
        raise SelectionConflict("Missing or duplicate selector input")
    hashes = [file_digest(Path(f)) for f in sources] if source_digest is None else [source_digest]
    if (
        len(hashes) != len(sources)
        or len(set(hashes)) != len(hashes)
        or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
    ):
        raise SelectionConflict("Invalid selection source identity")
    return dict(
        protocol="training-v1",
        method=method,
        sources=hashes,
        seed=index(seed),
        **schema(target, predictors),
        **membership(train, test),
    )


def receipt(path) -> Path:
    """Use a dedicated companion to avoid modifying historical CSV headers."""
    artifact = Path(path)
    return artifact.with_name(artifact.name + ".selection.json")


def publish(path, record: dict) -> None:
    """Bind the finalized artifact bytes to a selection identity."""
    data = dict(selection=record, artifact_sha256=file_digest(Path(path)))
    payload = json.dumps(dict(data, sha256=stable_digest(data)), sort_keys=True, allow_nan=False)
    atomic_write(receipt(path), lambda temp: Path(temp).write_text(payload, encoding="utf8"))


def read(path) -> dict:
    """Read only bounded metadata and require matching output bytes."""
    sidecar = receipt(path)
    try:
        if sidecar.is_symlink() or not sidecar.is_file() or sidecar.stat().st_size > 1048576:
            raise SelectionConflict("Missing or unsafe selection evidence")
        data = json.loads(sidecar.read_text(encoding="utf8"))
        checksum = data.pop("sha256")
        record = data["selection"]
        if not isinstance(record, dict) or record.get("protocol") != "training-v1":
            raise SelectionConflict("Unsupported selector protocol")
        if checksum != stable_digest(data) or data["artifact_sha256"] != file_digest(Path(path)):
            raise SelectionConflict("Selection artifact or evidence changed")
        for key in ("train", "test"):
            partition = record[key]
            if type(partition["count"]) is not int or partition["count"] < 1:
                raise SelectionConflict("Invalid selector population size")
        hashes = [record["train"]["sha256"], record["test"]["sha256"], record["target"], record["predictors"]]
        sources = record["sources"]
        if (
            type(record["seed"]) is not int
            or not isinstance(sources, list)
            or not sources
            or len(set(sources)) != len(sources)
            or hashes[0] == hashes[1]
            or not all(re.fullmatch("[0-9a-f]{64}", value) for value in hashes + sources)
        ):
            raise SelectionConflict("Invalid selector population identity")
        return record
    except SelectionConflict:
        raise
    except (KeyError, TypeError, AttributeError, ValueError, OSError, RecursionError) as error:
        raise SelectionConflict("Invalid selection evidence") from error


def matches(path, record: dict) -> bool:
    """Compare all scientific inputs before reusing a corrected producer output."""
    recover_publication(path, record)
    if not Path(path).exists() and not receipt(path).exists():
        return False
    return read(path) == record
