"""Decode bounded evidence snapshots without importing experiment implementations."""

import csv
import hashlib
import io
import json
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from utils.stacking.statistics_cache import parse_logical_run_filename

from .discovery import STAGES, artifact_root


@dataclass(frozen=True)
class Limits:
    """Bound decoded input per member and total work per archive."""

    member_bytes: int = 32 * 1024**2
    archive_bytes: int = 512 * 1024**2
    members: int = 50_000
    rows: int = 100_000
    cells: int = 2_000_000

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in vars(self).values()):
            raise ValueError("All limits must be positive integers")


@dataclass(frozen=True)
class Artifact:
    """Hold one source with logical record numbers, content identity and read diagnostics."""

    dataset: str
    source: str
    kind: str
    digest: str = ""
    records: Sequence[tuple[int, dict[str, Any]]] = ()
    errors: tuple[str, ...] = ()
    run_evidence: dict | None = None

    @property
    def priority(self) -> int:
        """Prefer measured cache rows over exports and auxiliary evidence."""
        return {"cache": 1, "evaluation": 2, "consolidated": 3}.get(self.kind, 4)


def _kind(path: Path, fields: set[str]) -> str:
    """Identify sources before interpreting metrics, keeping derived reports separate."""
    folders = {name.casefold() for name in path.parts[:-1]}
    name = path.name.casefold()
    if "statistics" in folders or name == "run_metrics.csv" or "augmentation_comparison" in name:
        return "derived"
    if name.endswith((".population_meta.json", "-features.json", "-params.json")) or name == "identity.json":
        return "metadata"
    if "true_label" in fields:
        return "normalized_matrix" if "normalized" in name else "matrix"
    if "classification_report" in name:
        return "classification_report"
    if "artifact_identity" in fields or "confusion_matrix_order" in fields:
        return "metadata"
    if "plan_kind" in fields and "records" in fields:
        return "plan"
    if "event_kind" in fields or "dashboard_events" in folders:
        return "event"
    if {"index", "metrics", "params"} <= fields:
        return "trial"
    if "best_params" in fields:
        return "optimization"
    if name == "generation_history.json" and "population_size" in fields:
        return "selection_history"
    if "steps" in fields and fields.intersection({"loss_G", "loss_D", "wasserstein"}):
        return "generator_history"
    if "generated_num_samples" in fields or name.endswith(".timing.json"):
        return "generation"
    if "dataset_description" in folders or "data_separability" in folders:
        return "context"
    if "explainability" in folders or fields.intersection({"importance", "mean_abs_shap"}):
        return "importance"
    if "top_features" in name or "feature_summary" in name or "best_f1_final" in fields:
        return "feature_summary"
    if {"model_name", "feature_set", "execution_mode"} <= fields:
        if parse_logical_run_filename(path.name) and ("cache_results" in folders or name.startswith("cache-")):
            return "cache"
        return "consolidated"
    if fields.intersection({"model", "model_name", "classifier"}) and any(
        field.startswith(("test_", "cv_")) or field in {"accuracy", "weighted_f1_score", "macro_f1_score"}
        for field in fields
    ):
        return "evaluation"
    return "unsupported"


def _table(text: str | Iterable[str], limits: Limits, errors: list[str]) -> Iterator[tuple[int, dict[str, Any]]]:
    reader = csv.reader(io.StringIO(text, newline="") if isinstance(text, str) else text, strict=True)
    header = next(reader, [])
    if header and not header[0]:
        header[0] = "index"
    if not header or not all(header) or len(set(header)) != len(header):
        raise ValueError("Empty or ambiguous CSV header")
    index = 1
    while True:
        index += 1
        try:
            values = next(reader)
        except StopIteration:
            return
        except csv.Error as error:
            errors.append(f"Record {index} ends the readable CSV prefix ({error})")
            return
        if index - 1 > limits.rows or (index - 1) * len(header) > limits.cells:
            raise ValueError("Table exceeds configured limits")
        if len(values) != len(header):
            errors.append(f"Record {index} has an incomplete or surplus field count")
            continue
        yield index, dict(zip(header, values, strict=True))


def _object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    record = dict(items)
    if len(record) != len(items):
        raise ValueError("Duplicate JSON keys")
    return record


def _number(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite JSON number")
    return result


def _documents(
    text: str | Iterable[str], lines: bool, limits: Limits, features: bool, errors: list[str]
) -> Iterator[tuple[int, dict[str, Any]]]:
    index = 0
    cells = 0
    documents = (io.StringIO(text) if lines else (text,)) if isinstance(text, str) else text
    for document in documents:
        try:
            parsed = json.loads(document, object_pairs_hook=_object, parse_float=_number, parse_constant=_number)
        except (ValueError, RecursionError) as error:
            if not lines:
                raise
            errors.append(f"Record {index + 1} ends the readable JSONL prefix ({error})")
            return
        if features and isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
            parsed = {"features_list": parsed}
        for record in parsed if isinstance(parsed, list) else [parsed]:
            index += 1
            if not isinstance(record, dict) or index > limits.rows:
                raise ValueError("Expected bounded JSON object records")
            cells += len(record)
            if cells > limits.cells:
                raise ValueError("Too many JSON fields")
            yield index, record


def decode(dataset: str, source: Path, data: bytes, limits: Limits) -> Artifact:
    """Validate a snapshot and isolate malformed or unrecognized evidence."""
    from .resources.monitor import stage

    with stage("hashing", dataset):
        digest = hashlib.sha256(data).hexdigest()
    with stage("parsing", dataset):
        return _parse(dataset, source, data, limits, digest)


def _parse(dataset: str, source: Path, data: bytes, limits: Limits, digest: str) -> Artifact:
    errors: list[str] = []
    try:
        if len(data) > limits.member_bytes:
            raise ValueError("Member exceeds byte limit")
        text = data.decode("utf-8-sig")
        if "\x00" in text:
            raise ValueError("Binary input")
        path = source.with_suffix("") if source.suffix == ".bak" else source
        suffix = path.suffix.lower()
        if suffix == ".csv":
            records = tuple(_table(text, limits, errors))
        elif suffix in {".json", ".jsonl"}:
            records = tuple(_documents(text, suffix == ".jsonl", limits, path.name.endswith("-features.json"), errors))
        else:
            raise ValueError("Unsupported member type")
        if not records:
            if not errors and suffix == ".csv":
                return Artifact(dataset, str(source), "empty", digest)
            raise ValueError("No complete records")
        kind = _kind(path, set(records[0][1]))
        if suffix != ".csv":
            for number, record in records:
                if _kind(path, set(record)) != kind:
                    raise ValueError(f"Mixed evidence roles at record {number}")
        if kind == "unsupported":
            errors.append("Unrecognized schema")
            records = ()
        if source.suffix == ".bak":
            kind = "backup_" + kind
        return Artifact(dataset, str(source), kind, digest, records, tuple(errors))
    except (csv.Error, ValueError, RecursionError) as error:
        return Artifact(dataset, str(source), "invalid", digest, errors=(*errors, str(error)))


def read_directory(
    root: Path, paths: Iterable[Path], limits: Limits = Limits(), stages: frozenset[str] = STAGES
) -> Iterator[Artifact]:
    """Read relative candidates from a trusted inventory, checking containment and size."""
    from .storage import CURRENT
    from .streaming import decode_stream

    root = root.resolve(strict=True)
    for relative in paths:
        path = root / relative
        try:
            if relative.is_absolute() or ".." in relative.parts or path.resolve(strict=True) != path:
                raise ValueError("Unsafe input path")
            if artifact_root(relative, stages) is None:
                raise ValueError("Unsupported result path")
            if not path.is_file() or path.stat().st_size > limits.member_bytes:
                raise ValueError("Not a bounded regular file")
            with path.open("rb") as stream:
                store = CURRENT.get()
                if store is None:
                    result = decode(str(root), relative, stream.read(limits.member_bytes + 1), limits)
                else:
                    result = decode_stream(store, str(root), relative, stream, limits)
            yield result
        except (ValueError, OSError, RuntimeError) as error:
            yield Artifact(str(root), str(relative), "invalid", errors=(str(error),))
