"""Read existing tabular populations and explicitly trusted Stacking feature artifacts."""

from collections.abc import Sequence
import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from utils.artifact_integrity import sha256_stream
from utils.synthetic_feature_quality import FittedFeatureSpace
from utils.wgangp_training_identity import source_revision, stable_source_digest


def _normalized_header(path: Path) -> dict[str, str]:
    with path.open('r', encoding='utf-8-sig', newline='') as source:
        raw_names = next(csv.reader(source), [])
    names = [value.strip() for value in raw_names]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError(f'CSV columns must be nonempty and unique after whitespace normalization: {path}')
    return dict(zip(names, raw_names))


def infer_training_features(path: Path, label: str) -> tuple[str, ...]:
    """Choose numeric predictors from the real training schema for standalone utility runs."""
    _normalized_header(path)
    frame = pd.read_csv(path, nrows=8192)
    frame.columns = pd.Index([str(column).strip() for column in frame.columns])
    if label not in frame:
        raise ValueError(f'Real training CSV is missing label column {label}')
    return tuple(
        str(column)
        for column in frame.drop(columns=label).select_dtypes(include=np.number).columns
        if not str(column).startswith(('__stacking_lstm_', 'Unnamed:'))
    )


def read_validation_csv(
    path: Path,
    feature_names: Sequence[str],
    label: str,
    *,
    rows_per_class: int,
    seed: int,
    chunk_rows: int = 8192,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Keep an order-stable random reservoir per class with bounded intermediate feature storage."""
    if rows_per_class < 1 or chunk_rows < 1:
        raise ValueError('CSV validation budgets must be positive')
    names = [*feature_names, label]
    if (
        len(names) < 2
        or len(set(names)) != len(names)
        or any(name.startswith('__stacking_lstm_') for name in feature_names)
    ):
        raise ValueError('Provide unique predictive feature names distinct from the label and sequence metadata')
    initial = source_revision(path)
    header = _normalized_header(path)
    if missing := set(names).difference(header):
        raise ValueError(f'CSV {path} is missing columns: {sorted(missing)}')
    digest = stable_source_digest(path, initial)
    rng = np.random.default_rng(seed)
    reservoirs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    counts: dict[str, int] = {}
    offset = 0
    with pd.read_csv(
        path, usecols=[header[name] for name in names], dtype={header[label]: 'string'}, chunksize=chunk_rows
    ) as reader:
        for chunk in reader:
            chunk.columns = pd.Index([str(column).strip() for column in chunk.columns])
            if chunk[label].isna().any():
                raise ValueError(f'Missing class labels in {path}')
            numeric = chunk[list(feature_names)].to_numpy(dtype=np.float64)
            if not np.isfinite(numeric).all():
                raise ValueError(f'Utility CSV populations must contain finite prepared features: {path}')
            priorities = rng.random(len(chunk))
            groups = chunk.groupby(label, sort=False).indices
            for class_name, positions in groups.items():
                key = str(class_name)
                indices = np.asarray(positions, dtype=np.int64)
                selected_priority = priorities[indices]
                selected_rows = indices + offset
                selected_features = numeric[indices]
                counts[key] = counts.get(key, 0) + len(indices)
                if key in reservoirs:
                    old_priority, old_rows, old_features = reservoirs[key]
                    selected_priority = np.concatenate((old_priority, selected_priority))
                    selected_rows = np.concatenate((old_rows, selected_rows))
                    selected_features = np.concatenate((old_features, selected_features))
                if len(selected_rows) > rows_per_class:
                    selected = np.argpartition(selected_priority, rows_per_class - 1)[:rows_per_class]
                    selected_priority, selected_rows, selected_features = (
                        selected_priority[selected],
                        selected_rows[selected],
                        selected_features[selected],
                    )
                reservoirs[key] = selected_priority, selected_rows, selected_features
            offset += len(chunk)
    if not reservoirs:
        raise ValueError(f'CSV population is empty: {path}')
    if initial != source_revision(path):
        raise ValueError(f'CSV changed during utility evaluation: {path}')
    row_ids = np.concatenate([rows for _, rows, _ in reservoirs.values()])
    order = np.argsort(row_ids)
    matrix = np.concatenate([values for _, _, values in reservoirs.values()])[order]
    labels = np.concatenate([np.repeat(key, len(entry[1])) for key, entry in reservoirs.items()])[order]
    return (
        matrix,
        labels,
        {
            'csv_sha256': digest,
            'source_rows_per_class': counts,
            'selected_rows_per_class': {key: len(entry[1]) for key, entry in reservoirs.items()},
        },
    )


def load_stacking_feature_space(path: Path) -> tuple[FittedFeatureSpace, dict[str, str]]:
    """Read a caller-trusted Stacking joblib bundle with its expected integrity sidecar."""
    metadata_path = path.with_name(f'{path.stem}_meta.json')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    with path.open('rb') as stream:
        digest = sha256_stream(stream)
        if metadata.get('model_artifact') != path.name or metadata.get('model_sha256') != digest:
            raise ValueError('Trusted Stacking artifact does not match its integrity metadata')
        stream.seek(0)
        bundle = joblib.load(stream)
    if not isinstance(bundle, dict) or not bundle.get('artifact_identity'):
        raise ValueError('Expected a fitted Stacking classifier bundle containing feature identities')
    if bundle['artifact_identity'] != metadata.get('artifact_identity'):
        raise ValueError('Stacking feature artifact identity differs from its sidecar')
    for key in ('input_feature_names', 'model_feature_names'):
        if bundle.get(key) != metadata.get(key):
            raise ValueError(f'Stacking feature artifact differs from its sidecar in {key}')
    return FittedFeatureSpace.from_stacking_bundle(bundle), {
        'artifact_identity': bundle['artifact_identity'],
        'sha256': digest,
        'feature_set': str(metadata.get('feature_set', '')),
    }


def validation_overlap(
    training: Path, features: Sequence[str], training_sha256: str, validation: np.ndarray
) -> dict[str, int]:
    """Check every selected validation vector against all training rows, regardless of row order."""
    revision = source_revision(training)
    if stable_source_digest(training, revision) != training_sha256:
        raise ValueError("Training population changed before the validation overlap audit")

    def keys(matrix):
        values = np.array(matrix, dtype="<f8", copy=True)
        values[values == 0] = 0
        return {row.tobytes() for row in values}

    distinct = keys(validation)
    unseen = distinct.copy()
    header = _normalized_header(training)
    columns = [header[name] for name in features]
    with pd.read_csv(training, usecols=columns, chunksize=8192) as reader:
        for part in reader:
            unseen.difference_update(keys(part[columns].to_numpy()))
    if source_revision(training) != revision:
        raise ValueError("Training population changed during the validation overlap audit")
    if not unseen:
        raise ValueError("All selected validation predictors occur in training. Supply independent validation data")
    # Partial equality may arise naturally, particularly in discrete traffic.
    return {"distinct_validation_vectors": len(distinct), "shared_with_training": len(distinct) - len(unseen)}
