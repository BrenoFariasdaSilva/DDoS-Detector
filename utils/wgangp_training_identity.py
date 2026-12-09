"""Content provenance for the source and the encoded generator training population."""

import hashlib
import json
from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from utils.artifact_integrity import sha256_stream


def source_revision(path: Path) -> tuple[int, int, int, int, int]:
    """Identify the file revision for the duration of a dataset read."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def stable_source_digest(source: Path, revision: tuple[int, int, int, int, int]) -> str:
    """Hash an observed source revision and reject concurrent changes."""
    if source_revision(source) != revision:
        raise RuntimeError(f"Source changed while it was being read: {source}")
    digest = _read_source_revision(source, revision)
    if source_revision(source) != revision:
        raise RuntimeError(f"Source changed while it was being hashed: {source}")
    return digest


@lru_cache(maxsize=32)
def _read_source_revision(source: Path, revision: tuple[int, int, int, int, int]) -> str:
    with source.open("rb") as stream:
        before = os.fstat(stream.fileno())
        digest = sha256_stream(stream)
        after = os.fstat(stream.fileno())
    for stat in (before, after):
        if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != revision:
            raise RuntimeError(f"Source changed while it was being hashed: {source}")
    return digest


def describe_training_population(
    source: Path,
    revision: tuple[int, int, int, int, int],
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Hash training rows and their class/feature order without a second matrix copy."""
    source_hash = stable_source_digest(source, revision)
    digest = hashlib.sha256()
    for names in (feature_names, class_names):
        digest.update(json.dumps(list(names), ensure_ascii=False).encode("utf-8") + b"\n")
    for values in (features, labels):
        digest.update(json.dumps([values.shape, values.dtype.str]).encode("utf-8") + b"\n")
        if values.flags.c_contiguous:
            digest.update(memoryview(values).cast("B"))
        else:
            for start in range(0, len(values), 8192):
                digest.update(np.ascontiguousarray(values[start : start + 8192]))
    return {"version": 1, "rows": len(labels), "source_sha256": source_hash, "encoded_sha256": digest.hexdigest()}
