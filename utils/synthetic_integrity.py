"""Check published WGAN populations independently of optional run manifests."""

from collections import Counter
from contextlib import closing
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from utils.flow_domain import flow_feature_invalid_mask
from utils.wgangp_training_identity import source_revision, stable_source_digest


def _quality(path: Path, expected: str | None) -> dict:
    if not path.is_symlink() and not path.exists() and expected is None:
        return {}
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or unsafe synthetic quality report")
    raw = path.read_bytes()
    if expected is not None and sha256(raw).hexdigest() != expected:
        raise ValueError("Synthetic quality report does not match its population")
    report = json.loads(raw)
    return report


def _allocation(population: dict, report: dict) -> dict:
    expected = population.get("class_counts", {})
    if not isinstance(expected, dict) or any(type(n) is not int or n <= 0 for n in expected.values()):
        raise ValueError("Invalid synthetic class counts")
    reported: dict[str, int] = {}
    classes = report.get("classes", [])
    if not isinstance(classes, list):
        raise ValueError("Invalid synthetic quality classes")
    for item in classes:
        if not isinstance(item, dict):
            raise ValueError("Invalid synthetic class report")
        if item.get("accepted", True) is not True or item.get("quality_flags") or item.get("violations"):
            raise ValueError("Rejected synthetic class quality")
        if "generated_rows" in item:
            if "class" not in item:
                raise ValueError("Missing synthetic quality class")
            name = str(item["class"])
            count = item["generated_rows"]
            if type(count) is not int or count <= 0 or name in reported:
                raise ValueError("Invalid synthetic class allocation")
            reported[name] = count
    if reported and expected and reported != expected:
        raise ValueError("Synthetic quality and population class counts disagree")
    return expected or reported


@lru_cache(maxsize=16)
def _scan(source: Path, revision: tuple[int, ...], label: str, predictors: tuple[str, ...]) -> Counter:
    """Use an on-disk exact key index across chunks, including the class in each key."""
    with source.open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream), [])
    names = [name.strip() for name in columns]
    if label not in columns or "" in names or len(set(names)) != len(names):
        raise ValueError("Missing or ambiguous synthetic column names")
    features = [name for name in columns if name not in (label, "hardware")]
    if not features or (predictors and tuple(features) != predictors):
        raise ValueError("Synthetic predictor schema drift")
    counts: Counter = Counter()
    with TemporaryDirectory() as root, closing(sqlite3.connect(Path(root) / "rows.db")) as db:
        db.execute("CREATE TABLE rows (label TEXT, x BLOB, PRIMARY KEY(label, x)) WITHOUT ROWID")
        with pd.read_csv(source, dtype={label: str}, float_precision="round_trip", chunksize=8192) as reader:
            for part in reader:
                if not isinstance(part.index, pd.RangeIndex):
                    raise ValueError("Malformed synthetic CSV row widths")
                _insert(db, part, label, features, counts)
    if not counts or source_revision(source) != revision:
        raise ValueError("Empty or changing synthetic population")
    return counts


def validate_metadata(manifest: dict, report: dict) -> dict:
    """Check receipt contradictions even for a results-only cache lookup."""
    population = manifest.get("population", {})
    if not isinstance(population, dict):
        raise ValueError("Invalid synthetic population")
    if not isinstance(report, dict) or report.get("accepted", True) is not True:
        raise ValueError("Invalid or rejected synthetic quality report")
    invalid = report.get("invalid_feature_values", 0)
    if type(invalid) is not int or invalid != 0 or report.get("rejected_classes"):
        raise ValueError("Synthetic quality report records invalid features or rejected classes")
    if "schema_version" in report and report.get("accepted") is not True:
        raise ValueError("Missing synthetic quality decision")
    expected = _allocation(population, report)
    label = manifest.get("generation_output_label_col")
    predictors = population.get("predictors", [])
    if not isinstance(predictors, list) or not all(isinstance(name, str) for name in predictors):
        raise ValueError("Invalid synthetic predictor list")
    if "predictors" in population and (not predictors or not expected or "rows" not in population):
        raise ValueError("Incomplete synthetic schema or class allocation")
    if predictors and (not population.get("quality_report_sha256") or report.get("accepted") is not True):
        raise ValueError("Missing synthetic quality evidence")
    if predictors and not label:
        raise ValueError("Missing synthetic target name")
    rows = population.get("rows")
    if rows is not None and (type(rows) is not int or rows <= 0 or (expected and sum(expected.values()) != rows)):
        raise ValueError("Synthetic row and class counts disagree")
    unique = manifest.get("generation_uniqueness")
    if unique is not None:
        if not isinstance(unique, dict) or unique.get("verified") is not True:
            raise ValueError("Synthetic uniqueness check failed")
        for key in ("requested_rows", "accepted_unique_rows"):
            if key in unique and (type(unique[key]) is not int or (rows is not None and unique[key] != rows)):
                raise ValueError("Synthetic uniqueness row count differs from the CSV")
        if "classes" in unique and expected and unique["classes"] != expected:
            raise ValueError("Synthetic uniqueness quotas differ from the CSV")
    return expected


def validate_population(source: Path, manifest: dict) -> None:
    """Reject observed contradictions while leaving absent historical evidence unknown."""
    population = manifest.get("population", {})
    if not isinstance(population, dict):
        raise ValueError("Invalid synthetic population")
    revision = source_revision(source)
    if "sha256" in population and stable_source_digest(source, revision) != population["sha256"]:
        raise ValueError("Synthetic CSV does not match its population")
    quality = source.with_suffix(".quality.json")
    before = source_revision(quality) if quality.is_file() else None
    report = _quality(quality, population.get("quality_report_sha256"))
    expected = validate_metadata(manifest, report)
    label = manifest.get("generation_output_label_col")
    predictors = population.get("predictors", [])
    if label is None or source.suffix.lower() in {".arff", ".parquet", ".txt"}:
        # Legacy imports use the configured Stacking loader. Do not guess a delimiter or target.
        return
    if not isinstance(label, str) or not label:
        raise ValueError("Invalid synthetic target name")
    counts = _scan(source, revision, label, tuple(predictors))
    rows = population.get("rows", counts.total())
    if type(rows) is not int or rows != counts.total() or (expected and counts != expected):
        raise ValueError("Synthetic row or class counts disagree with the CSV")
    after = source_revision(quality) if quality.is_file() else None
    if source_revision(source) != revision or before != after:
        raise ValueError("Synthetic population or quality changed during validation")


def _insert(db, part, label, features, counts):
    if part[label].isna().any():
        raise ValueError("Malformed synthetic rows or missing labels")
    values = part[features].to_numpy(dtype=np.float64, copy=True)
    for i, name in enumerate(features):
        if flow_feature_invalid_mask(name, values[:, i]).any():
            raise ValueError(f"Invalid synthetic feature values in {name}")
    values[values == 0] = 0  # Canonicalize signed zero without rounding measurements.
    counts.update(part[label])
    try:
        db.executemany(
            "INSERT INTO rows VALUES (?, ?)",
            ((str(key), row.tobytes()) for key, row in zip(part[label], values, strict=True)),
        )
    except sqlite3.IntegrityError as exc:
        raise ValueError("Duplicate generated feature and label row") from exc


def validate_frame(frame: pd.DataFrame, source: str | Path, config: dict) -> None:
    """Check the actual synthetic inputs before preprocessing can discard invalid rows."""
    from utils.stacking.target_resolution import resolve_target, validate_header

    if Path(source).suffix.lower() == ".csv":
        validate_header(str(source), ",")
    label = resolve_target(frame, config).column
    features = [key for key in frame.select_dtypes(include=np.number) if key not in (label, "hardware")]
    if not features:
        raise ValueError("Synthetic input requires numeric predictors")
    legacy = config.get("provenance", {}).get("policy") != "strict" and not any(
        Path(source).with_suffix(ext).exists() for ext in (".quality.json", ".provenance.json")
    )
    counts: Counter = Counter()
    missing = 0
    with TemporaryDirectory() as root, closing(sqlite3.connect(Path(root) / "rows.db")) as db:
        db.execute("CREATE TABLE rows (label TEXT, x BLOB, PRIMARY KEY(label, x)) WITHOUT ROWID")
        for start in range(0, len(frame), 8192):
            part = frame.iloc[start : start + 8192]
            if legacy:
                complete = part.dropna(subset=features)
                missing += len(part) - len(complete)
                part = complete
            _insert(db, part, label, features, counts)
    if missing:
        print(f"[WARNING] Legacy synthetic input has {missing} incomplete rows excluded during cleaning")
    if not counts:
        raise ValueError("No complete synthetic candidates")
