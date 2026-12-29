"""Content provenance for the source and the encoded generator training population."""

import csv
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


PROTOCOL = "isolated-training-csv-v1"
_BASE = {"version", "rows", "source_sha256", "encoded_sha256"}


def training_coordinates(index, source_rows: int) -> dict:
    """Bind ordered positions in the caller-supplied training CSV before indexing is discarded."""
    digest = hashlib.sha256()
    for start in range(0, len(index), 8192):
        digest.update(np.asarray(index[start : start + 8192], dtype="<i8").tobytes())
    return {"protocol": PROTOCOL, "source_rows": source_rows, "train_rows_sha256": digest.hexdigest()}


def encoded_counts(labels, class_names):
    """Decode the actual integer allocation without materializing a second string-label vector."""
    if len(labels) == 0 or np.min(labels) < 0 or np.max(labels) >= len(class_names):
        raise ValueError("Conditioning label outside the training vocabulary")
    counts = np.bincount(labels)
    return {str(class_names[i]): int(count) for i, count in enumerate(counts) if count}


def check_resume(saved, current, critic=None):
    """Retain exact old v1 matches without treating unknown membership as verified."""
    if saved is None or current is None:
        if critic is not None and critic != saved:
            raise ValueError("Generator and critic training populations differ")
        return
    if isinstance(saved, dict) and set(saved) == _BASE:
        current = {key: current.get(key) for key in _BASE}
    if saved != current:
        raise ValueError("Saved checkpoint training input differs from the current encoded population")
    if (critic is not None or "protocol" in saved) and critic != saved:
        raise ValueError("Generator and critic training populations differ")


def check_generation_checkpoint(checkpoint):
    """Check new mandatory conditioning evidence against the trusted checkpoint's fitted objects."""
    training = checkpoint.get("training_input_population")
    if not training or "protocol" not in training:
        return
    distribution = checkpoint.get("class_distribution") or {}
    names = getattr(checkpoint.get("label_encoder"), "classes_", [])
    if (
        training["protocol"] != PROTOCOL
        or training.get("target") != checkpoint.get("source_label_col")
        or training.get("predictors") != checkpoint.get("feature_cols")
        or len(names) == 0
        or set(distribution) != set(range(len(names)))
        or training.get("class_counts") != {str(names[i]): int(count) for i, count in distribution.items()}
        or training.get("rows") != sum(distribution.values())
        or training.get("source_rows", 0) < training["rows"]
        or len(training.get("train_rows_sha256", "")) != 64
    ):
        raise ValueError("Checkpoint training membership, schema or class allocation is inconsistent")


def require_training_source(source, training, policy=None):
    """Refuse stale generator reference data and unrelated adaptive selection training files."""
    path = Path(source)
    if not path.is_file():
        raise ValueError("Generator training source must be an isolated training CSV file")
    digest = stable_source_digest(path, source_revision(path))
    if training is not None and training.get("source_sha256") != digest:
        raise ValueError("Generator checkpoint training source content differs from the current input")
    if policy is not None and stable_source_digest(policy.training, source_revision(policy.training)) != digest:
        raise ValueError("Candidate selection real_training must match the generator training CSV")
    return digest


def validation_source(policy, recovery):
    """Require the same training and validation sources used for the adaptive choice."""
    recorded = ((recovery or {}).get("validation_selection") or {}).get("policy_identity")
    if recorded != policy.identity():
        raise ValueError("Adaptive candidate validation sources changed or selection evidence is missing")
    return recorded["validation_sha256"]


def check_source_header(source):
    """Validate raw names before pandas adds suffixes to duplicate CSV fields."""
    path = Path(source)
    if path.suffix.lower() in {".gz", ".zip", ".bz2", ".xz", ".zst", ".tar"}:
        # Let the CSV loader infer its normal compression, treating the header as data.
        import pandas as pd

        columns = (
            pd.read_csv(path, header=None, nrows=1, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            .iloc[0]
            .tolist()
        )
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            columns = next((row for row in csv.reader(stream) if len(row) > 1 or (row and row[0].strip())), [])
    names = [column.strip() for column in columns]
    if not names or len(names) != len(set(names)):
        raise ValueError("Generator source requires unique column names before CSV parsing")
