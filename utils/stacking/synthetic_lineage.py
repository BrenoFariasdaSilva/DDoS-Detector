"""Validate external training populations against the real classification split."""

from collections import Counter
from collections.abc import Hashable
import csv
from hashlib import sha256
import re
from pathlib import Path

import numpy as np
import pandas as pd

from utils.flow_domain import flow_feature_invalid_mask
from utils.feature_names import sanitize_feature_names
from utils.stacking.artifact_inputs import describe_source_bytes, describe_synthetic_source
from utils.stacking.selection_validation import split

_CHUNK = 8192


def _unknown(config, reason):
    if config.get("provenance", {}).get("policy") == "strict":
        raise ValueError(reason)
    print(f"[WARNING] {reason}")


def check_ensemble(augmented, config):
    """A fixed generator may have seen original rows later reserved for inner prediction."""
    if augmented:
        _unknown(
            config,
            "StackingClassifier uses fixed augmentation before inner folds. "
            "Fold isolation is unknown. Disable stacking or augmentation for isolated evaluation.",
        )


def _keys(rows):
    """Fingerprint full predictor tuples without rounding or mutating source mappings."""
    values = np.array(rows, dtype="<f8", copy=True, order="C")
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Invalid synthetic overlap matrix")
    values[values == 0] = 0
    return np.fromiter((sha256(row).digest() for row in values), dtype="V32", count=len(values))


def _chunks(matrix):
    for start in range(0, len(matrix), _CHUNK):
        yield matrix[start : start + _CHUNK]


class Overlap:
    """Index only the holdout. Resolve natural duplicates lazily on a hit."""

    def __init__(self, test):
        self.keys = np.unique(np.concatenate([_keys(part) for part in test]))
        self.hits = np.zeros(len(self.keys), dtype=bool)

    def _positions(self, part):
        keys = _keys(part)
        indices = np.searchsorted(self.keys, keys)
        matches = self.keys.take(indices, mode="clip") == keys
        return indices[matches]

    def observe(self, part):
        """Audit a fixed candidate slice. Never filter, select or retry by overlap."""
        self.hits[self._positions(part)] = True

    def finish(self, train, config, role, *, generator=False):
        """Qualify coincident values already shared by original train and holdout."""
        if not self.hits.any():
            return
        natural = np.zeros_like(self.hits)
        for part in train:
            natural[self._positions(part)] = True
        shared = np.count_nonzero(natural & self.hits)
        if shared:
            print(f"[AUGMENTATION] {role} matches {shared} distinct holdout vectors also present in training")
        novel = np.count_nonzero(self.hits & ~natural)
        if novel:
            reason = f"{role} matches {novel} distinct holdout-only predictor vectors"
            if generator:
                raise ValueError(f"{reason}. Generator source independence cannot be established")
            if self.hits.all():
                raise ValueError(f"{reason} and covers the complete holdout")
            _unknown(config, f"{reason}. Row origin is unknown")


def worker_audit(resources):
    """Use full coordinator matrices even when workers fit only a subset or PCA."""
    source = resources.get("X_test_source")
    return Overlap(_chunks(resources["X_test"] if source is None else source))


def finish_worker(audit, resources, config):
    """Compare worker hits with the complete original training input."""
    source = resources.get("X_train_source")
    audit.finish(
        _chunks(resources["X_train"] if source is None else source), config, "Selected synthetic training data"
    )


def check_selected(train, test, selected, config):
    """Use full scaled inputs before any feature projection in sequential execution."""
    audit = Overlap(_chunks(test))
    for part in _chunks(selected):
        audit.observe(part)
    audit.finish(_chunks(train), config, "Selected synthetic training data")


def _project(frame, positions, features):
    for part in _chunks(positions):
        yield frame.iloc[part].loc[:, features].to_numpy()


def _conditioned(part, target):
    """Mirror the generator's filtering before predictor selection and scaling."""
    valid = np.ones(len(part), dtype=bool)
    for name in part.select_dtypes(include=np.number):
        if name == target or re.fullmatch(r"Unnamed:\s*\d+(?:\.\d+)*|row_id|row_index|index", name, re.I):
            continue
        valid &= ~flow_feature_invalid_mask(name, part[name])
    return part.loc[valid]


def _same_counts(counts, expected):
    if counts == expected:
        return True
    # Accept only the numeric conversion that pandas would apply to the whole label column.
    inferred = pd.to_numeric(pd.Series(list(counts)), errors="coerce")
    if inferred.isna().any():
        return False
    numeric: Counter = Counter()
    for label, count in zip(inferred.astype(str), counts.values(), strict=True):
        numeric[label] += count
    return numeric == expected


def _check_generator(source, training, features, audit):
    rows = 0
    membership = sha256()
    counts: Counter = Counter()
    target = training.get("target") if "protocol" in training else None
    # Preserve textual labels across chunk boundaries, including integer-looking tokens.
    # For numeric targets pandas originally inferred one dtype across the full file.
    with source.open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream), [])
    dtype: dict[Hashable, type[str]] = {name: str for name in columns if name.strip() == target}
    with pd.read_csv(source, chunksize=_CHUNK, low_memory=False, dtype=dtype) as reader:
        for part in reader:
            rows += len(part)
            part.columns = part.columns.str.strip()
            if target is not None:
                if (
                    target not in part
                    or target in training["predictors"]
                    or not set(training["predictors"]).issubset(part)
                ):
                    raise ValueError("Generator training schema contradicts its manifest")
                conditioned = _conditioned(part, target)
                membership.update(conditioned.index.to_numpy(dtype="<i8").tobytes())
                counts.update(conditioned[target].astype(str))
            part.columns = sanitize_feature_names(part.columns)
            if not part.columns.is_unique or not set(features).issubset(part.columns):
                raise ValueError("Generator training schema differs from classification inputs")
            values = part[features].to_numpy(dtype=float)
            audit.observe(values[np.isfinite(values).all(axis=1)])
    if target is not None and (
        rows != training.get("source_rows")
        or membership.hexdigest() != training.get("train_rows_sha256")
        or not _same_counts(counts, training.get("class_counts"))
        or counts.total() != training.get("rows")
    ):
        raise ValueError("Generator training membership or class counts differ from its manifest")


def _unique_digest(*values):
    observed = [v for v in values if v is not None]
    if not observed:
        return None
    if any(not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v) for v in observed) or len(set(observed)) != 1:
        raise ValueError("Invalid or conflicting generator source digest")
    return observed[0]


def _check_references(manifest, training, originals, config):
    population = manifest.get("population", {})
    recovery = manifest.get("generation_quality_recovery") or {}
    if not isinstance(recovery, dict):
        raise ValueError("Invalid generator recovery evidence")
    validation = recovery.get("validation_selection") or {}
    if not isinstance(validation, dict) or not isinstance(validation.get("policy_identity", {}), dict):
        raise ValueError("Invalid adaptive validation evidence")
    policy = validation.get("policy_identity", {})
    adaptive = _unique_digest(manifest.get("validation_source_sha256"), policy.get("validation_sha256"))
    digest = _unique_digest(
        training.get("source_sha256"), population.get("generation_source_sha256"), policy.get("training_sha256")
    )
    if digest or adaptive:
        for path in originals:
            observed = describe_source_bytes(path)[2]
            if observed == digest:
                raise ValueError("Generator trained on a complete classification source including holdout rows")
            if observed == adaptive:
                raise ValueError("Adaptive generator validation includes the classification holdout")
    if adaptive or validation:
        if adaptive and adaptive == digest:
            raise ValueError("Generator training and adaptive validation data coincide")
        _unknown(config, "Adaptive generator validation row isolation is unknown")
    return digest


def allow_legacy_source(manifest, enabled):
    """Warn and permit a known source match only for pre-population manifests.

    :param manifest: Validated synthetic sidecar whose source resolves to an original CSV.
    :param enabled: Explicit exploratory consent under compatibility provenance.
    :return: Whether to waive only the source-path rejection.
    """
    if not enabled or "training_input_population" in manifest or "population" in manifest:
        return False
    print("[WARNING] Generator training source includes the classification holdout. Exploratory use only.")
    return True


def _verify_input(manifest, originals, scan, config):
    training = manifest.get("training_input_population", {})
    if not isinstance(training, dict):
        raise ValueError("Malformed generator training population")
    identity = manifest.get("identity", {})
    location = identity.get("source_path")
    digest = _check_references(manifest, training, originals, config)
    population = manifest.get("population", {})
    generator = _unique_digest(population.get("generator_sha256"))
    kind = population.get("generator_identity_kind")
    if kind is not None and kind not in ("checkpoint_bytes", "model_state"):
        raise ValueError("Invalid synthetic generator identity kind")
    if not generator or not kind or not (manifest.get("generation_uniqueness") or {}).get("verified"):
        _unknown(config, "Generator identity or uniqueness is unknown")
    if "protocol" in training:
        predictors = training.get("predictors")
        if (
            training.get("protocol") != "isolated-training-csv-v1"
            or not isinstance(training.get("target"), str)
            or not isinstance(predictors, list)
            or not all(isinstance(name, str) for name in predictors)
            or not predictors
            or len(set(predictors)) != len(predictors)
            or predictors != manifest.get("population", {}).get("predictors")
            or training.get("target") != manifest.get("generation_output_label_col")
            or not _unique_digest(training.get("source_sha256"))
            or not _unique_digest(training.get("encoded_sha256"))
        ):
            raise ValueError("Invalid generator training schema or evidence")
    if not location:
        _unknown(config, "Generator training source is unknown")
        return
    if not isinstance(location, str):
        raise ValueError("Invalid generator training source")
    requested = Path(location)
    source = requested.resolve()
    if source in originals:
        enabled = config.get("stacking", {}).get("_allow_generator_holdout") is True
        if allow_legacy_source(manifest, enabled and config.get("provenance", {}).get("policy") != "strict"):
            return
        raise ValueError("Generator training source includes the classification holdout")
    # A sidecar must never act as authority to open arbitrary files on the host.
    if (
        not requested.is_absolute()
        or requested.is_symlink()
        or source.suffix.lower() != ".csv"
        or not any(source.is_relative_to(path.parent) for path in originals)
        or not source.is_file()
    ):
        _unknown(config, "Generator training source unavailable within dataset directory. Isolation is unknown")
        return
    before = describe_source_bytes(source)
    if digest is not None and before[2] != digest:
        raise ValueError("Generator training source digest changed")
    if any(describe_source_bytes(path)[2] == before[2] for path in originals):
        raise ValueError("Generator training source is a copy of a complete classification source")
    scan(source, training)
    if describe_source_bytes(source) != before:
        raise RuntimeError("Generator training source changed during validation")
    if (
        not digest
        or training.get("protocol") != "isolated-training-csv-v1"
        or manifest.get("training_population_has_legacy_history") is not False
    ):
        _unknown(config, "Generator training history is incomplete. Isolation is unknown")


def check_sources(paths, originals, load_original, features, config):
    """Check each pending source against this run's actual destination only."""
    from utils import provenance

    # Build a single lazy index even for a combined dataset with multiple generators.
    names = list(features)
    destination = tuple(Path(p).resolve() for p in originals)
    audit: Overlap | None = None
    train = None

    def scan(source, training):
        nonlocal audit, train
        if audit is None:
            frame = load_original()
            indices, holdout = split(frame, config)
            audit = Overlap(_project(frame, holdout, names))
            train = _project(frame, indices, names)
        _check_generator(source, training, names, audit)

    manifests = []
    snapshots = []
    for path in paths:
        manifest: dict = {}
        snapshots.append(describe_synthetic_source(path, manifest_out=manifest, transient=True))
        _verify_input(manifest, destination, scan, config)
        manifests.append(manifest)
        if manifest:
            provenance.record_generation(manifest)
    if audit is not None:
        audit.finish(train, config, "Generator training source", generator=True)
    from utils.stacking.synthetic_cache import validated

    validated(config, destination, manifests, snapshots)
    return snapshots


def assert_sources(paths, snapshots):
    """Refuse a source replacement during candidate materialization."""
    if [describe_synthetic_source(path, transient=True) for path in paths] != snapshots:
        raise RuntimeError("Synthetic population changed after training input validation")
