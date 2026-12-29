"""Bounded, allowlisted CSV intake for the results-only demonstration."""

from hashlib import sha256
import io
import json
from pathlib import Path
import re
import stat
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from utils import provenance_store as store
from utils.ablation.readers import Limits, decode, _object
from utils.stacking.cache_schema import read_csv_rows
from utils.stacking.statistics_analysis import ORIGINAL, AUGMENTED

LIMITS = Limits(member_bytes=4 * 1024**2, archive_bytes=8 * 1024**2, members=32, rows=2000, cells=100000)
RESULT = re.compile(r"Stacking/(?:Cache_Results/)?[A-Za-z0-9_ -]{1,120}_Results(?:_Run_[1-9][0-9]{0,5})?\.csv")
COUNTS = {"records", "observations", "duplicates", "effects", "missing_weighted_f1"}


def read(path: Path) -> bytes:
    """Use pinned, link-free descriptors and the shared eight MiB read ceiling."""
    path = path.absolute()
    with store._directory(path.parent) as parent:
        return b"".join(store._stream(parent, path.name, bounded=True))


def manifest(raw: bytes) -> dict:
    """Require expected counts and a content digest for every selected CSV."""
    value = json.loads(raw.decode(), object_pairs_hook=_object)
    if (
        not isinstance(value, dict)
        or set(value) != {"schema", "dataset", "files", "expected"}
        or value["schema"] != "demo-results-v1"
    ):
        raise ValueError("Expected a demo-results-v1 manifest")
    # Producer dataset identities are opaque values, never staging paths.
    dataset = value["dataset"]
    if not isinstance(dataset, str) or not dataset.strip() or len(dataset) > 1024 or not dataset.isprintable():
        raise ValueError("Invalid dataset identity")
    files = value["files"]
    if not isinstance(files, dict) or not 1 <= len(files) <= LIMITS.members:
        raise ValueError("Invalid result inventory")
    for name, digest in files.items():
        if not RESULT.fullmatch(name) or not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Expected a relative Stacking result path and lowercase SHA-256")
    if len({name.casefold() for name in files}) != len(files):
        raise ValueError("Ambiguous result names")
    expected = value["expected"]
    if (
        not isinstance(expected, dict)
        or set(expected) != COUNTS
        or any(type(n) is not int or n < 0 for n in expected.values())
    ):
        raise ValueError("Invalid expected counts")
    if not 1 <= expected["observations"] <= expected["records"] <= LIMITS.rows:
        raise ValueError("Invalid observation budget")
    return value


def members(files: dict, root: Path, archive: Path | None):
    """Select only named result files. Never pass a ZIP path to a filesystem API."""
    if archive is None:
        for name in files:
            yield name, read(root / name)
        return
    with ZipFile(io.BytesIO(read(archive))) as source:
        entries = source.infolist()
        if len(entries) != len(files) or {e.orig_filename for e in entries} != files.keys():
            raise ValueError("ZIP must contain exactly the declared files")
        for entry in entries:
            if (
                entry.filename != entry.orig_filename
                or entry.flag_bits & 1
                or entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                or entry.file_size > LIMITS.member_bytes
            ):
                raise ValueError("Unsupported or unsafe ZIP member")
        if sum(e.file_size for e in entries) > LIMITS.archive_bytes:
            raise ValueError("ZIP exceeds decoded size limit")
        for entry in entries:
            with source.open(entry) as stream:
                data = stream.read(LIMITS.member_bytes + 1)
            if len(data) != entry.file_size:
                raise ValueError("Unexpected member length")
            yield entry.filename, data


def extract(spec: dict, root: Path, archive: Path | None, target: Path) -> None:
    """Copy only verified, bounded result rows into a new private staging tree."""
    records = total = 0
    for name, data in members(spec["files"], root, archive):
        total += len(data)
        if (
            total > LIMITS.archive_bytes
            or len(data) > LIMITS.member_bytes
            or sha256(data).hexdigest() != spec["files"][name]
        ):
            raise ValueError("Input size or checksum mismatch")
        artifact = decode(spec["dataset"], Path(name), data, LIMITS)
        if artifact.errors or artifact.kind not in ("cache", "consolidated"):
            raise ValueError("Invalid result CSV")
        records += len(artifact.records)
        if records > spec["expected"]["records"]:
            raise ValueError("Too many source records")
        if "cache_schema_version" in artifact.records[0][1]:
            list(read_csv_rows(io.StringIO(data.decode("utf-8-sig")), name))
        for _, row in artifact.records:
            if (
                row.get("dataset") != spec["dataset"]
                or row.get("execution_mode") not in {"combined_files", "separate_files"}
                or row.get("experiment_mode") not in {ORIGINAL, AUGMENTED}
                or row.get("hyperparameter_mode")
                not in {"default", "optimized", "Default Hyperparameters", "Optimized Hyperparameters"}
                or not all(
                    row.get(k, "").strip()
                    for k in ("model_name", "feature_set", "experiment_run", "accuracy", "data_source")
                )
            ):
                raise ValueError("Missing or inconsistent result identity")
            ratio = float(row.get("augmentation_ratio", ""))
            if not (0 <= float(row["accuracy"]) <= 1 and 0 <= ratio < float("inf")) or (ratio > 0) != (
                row["experiment_mode"] == AUGMENTED
            ):
                raise ValueError("Invalid result measurement or augmentation mode")
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as output:
            output.write(data)
    if records != spec["expected"]["records"]:
        raise ValueError("Source record count mismatch")
