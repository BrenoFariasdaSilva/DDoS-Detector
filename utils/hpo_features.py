"""Strict feature representation and split contracts for hyperparameter search."""

import ast
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from utils import dataset_preprocessing
from utils.artifact_integrity import sha256_stream
from utils.feature_payloads import decode_feature_payload
from utils.feature_names import sanitize_feature_names

PROTOCOL = 'hpo-fold-train-v1'
LABELS = {
    'full': 'Full Features',
    'ga': 'Genetic Algorithm',
    'rfe': 'RFE Features',
    'pca': 'PCA Components',
    'extra_trees': 'Extra Trees Features',
    'explicit': 'Explicit Features',
}
ARTIFACTS = {
    'ga': 'Genetic_Algorithm/Genetic_Algorithm_Results.csv',
    'rfe': 'RFE/RFE_Run_Results.csv',
    'pca': 'PCA/PCA_Results.csv',
    'extra_trees': 'Extra_Trees/Extra_Trees_Results.csv',
}
EXCLUDED = {
    'label',
    'class',
    'target',
    'y',
    'category',
    'attacktype',
    'attacklabel',
    'attack',
    'binarylabel',
    'flowid',
    'id',
    'timestamp',
    'sourceip',
    'destinationip',
    'srcip',
    'dstip',
    'simillarhttp',
    'inbound',
    'unnamed0',
    'index',
    'roworder',
    'sourcefile',
    'stackinglstmsourcefile',
    'stackinglstmroworder',
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path):
    with open(path, 'rb') as stream:
        return sha256_stream(stream, digest=hashlib.sha256())


def indices_digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def sanitize(name):
    return sanitize_feature_names([str(name).strip()])[0]


def column_key(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


def normalize_strategies(value):
    tokens = value.split(',') if isinstance(value, str) else value
    if not isinstance(tokens, (list, tuple)) or not tokens:
        raise ValueError('feature_sets must contain at least one strategy')
    result = []
    for token in tokens:
        if not isinstance(token, str):
            raise ValueError('Feature strategy must be a string')
        token = token.strip().lower().replace('-', '_')
        token = {'extratrees': 'extra_trees', 'explicit_features': 'explicit'}.get(token, token)
        if token not in LABELS:
            raise ValueError(f'Unknown feature strategy {token!r}; choose {list(LABELS)}')
        if token not in result:
            result.append(token)
    return result


def normalize_explicit(value):
    if isinstance(value, str):
        value = json.loads(value)  # JSON supports commas and spaces in names.
    if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError('explicit_features must be an ordered JSON/YAML list of column names')
    names = [sanitize(v) for v in value]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate explicit features after sanitization')
    return names


class FoldPlan:
    """Recreate deterministic folds without retaining ten copies of train indices."""

    def __init__(self, labels):
        self.labels = labels

    def __iter__(self):
        return iter(StratifiedKFold(10, shuffle=True, random_state=42).split(self.labels, self.labels))

    def __len__(self):
        return 10


@dataclass
class Dataset:
    path: Path
    X: pd.DataFrame
    y: np.ndarray
    train: np.ndarray
    test: np.ndarray
    sample: np.ndarray
    folds: FoldPlan
    identity: dict
    sequence_metadata: pd.DataFrame | None = None
    sequence_metadata_mode: str | None = None


def prepare_dataset(path, fraction=None, low_memory=False, *, include_sequence_metadata=False):
    path = Path(path)
    content = file_digest(path)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        header = next(csv.reader(stream))
    names = [sanitize(v) for v in header]
    if len(names) < 2 or len(set(names)) != len(names) or any(not v for v in names):
        raise ValueError(f'{path}: invalid or colliding sanitized CSV headers')
    df = pd.read_csv(path, low_memory=low_memory)
    if file_digest(path) != content:
        raise ValueError(f'{path}: dataset changed while loading')
    df.columns = names
    target = names[-1]  # Established HPO input contract.
    if column_key(target) not in {
        'label',
        'class',
        'target',
        'y',
        'category',
        'attacktype',
        'attacklabel',
        'attack',
        'binarylabel',
    }:
        raise ValueError(f'{path}: last column {target!r} is not a recognized target; verify CSV schema')
    sequence_metadata = sequence_mode = None
    if include_sequence_metadata:
        from classifiers.lstm_hpo import metadata_from_frame

        # Reject malformed provenance before cleaning can hide it.
        sequence_metadata, sequence_mode = metadata_from_frame(df, str(path))
    df = dataset_preprocessing.drop_nonfinite_rows(df, infinity=np.inf, nan=np.nan)
    if sequence_metadata is not None:
        sequence_metadata = sequence_metadata.iloc[df.index].reset_index(drop=True)
    labels = df[target].to_numpy()
    if df[target].nunique() < 2:
        raise ValueError(f'{path}: at least two classes are required')
    raw = df.iloc[:, :-1].select_dtypes(include=np.number)
    raw = raw.loc[:, [c for c in raw if column_key(c) not in EXCLUDED and not column_key(c).startswith('unnamed')]]
    train, test = train_test_split(np.arange(len(labels)), test_size=0.2, random_state=42, stratify=labels)
    le = LabelEncoder().fit(labels[train])
    y = np.asarray(le.transform(labels))
    # Keep the predictor schema fixed across folds, determined from outer train only.
    # Variance selection is not claimed fold-independent; it is explicitly versioned.
    X = raw.loc[:, raw.iloc[train].var(ddof=0) > 0]
    if X.empty:
        raise ValueError(f'{path}: no valid nonconstant predictive features')
    sample = train
    if fraction is not None and fraction != 1:
        if not 0 < fraction < 1:
            raise ValueError('sample_fraction must be in (0, 1]')
        _, sample = train_test_split(train, test_size=fraction, random_state=42, stratify=y[train])
    if np.bincount(y[sample], minlength=len(le.classes_)).min() < 10:
        raise ValueError(f'{path}: every sampled class must contain at least 10 rows for 10-fold CV')
    folds = FoldPlan(y[sample])
    row_ids = df.index.to_numpy()
    parts = path.parts
    logical = '/'.join(parts[parts.index('Datasets') + 1 :]) if 'Datasets' in parts else '/'.join(parts[-2:])
    identity = {
        'scope': 'separate_files',
        'logical_source': logical,
        'source_sha256': content,
        'target': target,
        'classes': le.classes_.tolist(),
        'predictors': list(X.columns),
        'clean_rows_sha256': indices_digest(row_ids),
        'train_rows_sha256': indices_digest(row_ids[train]),
        'test_rows_sha256': indices_digest(row_ids[test]),
        'sample_rows_sha256': indices_digest(row_ids[sample]),
        'sample_fraction': fraction,
        'folds_sha256': digest(
            [[indices_digest(row_ids[sample[a]]), indices_digest(row_ids[sample[b]])] for a, b in folds]
        ),
        'protocol': PROTOCOL,
        'seed': 42,
        'test_size': 0.2,
        'fold_count': 10,
    }
    return Dataset(path, X, y, train, test, sample, folds, identity, sequence_metadata, sequence_mode)


@dataclass(frozen=True)
class Representation:
    strategy: str
    inputs: tuple
    outputs: tuple
    components: int | None = None
    provenance: dict | None = None

    def identity(self):
        return {
            'strategy': self.strategy,
            'inputs': list(self.inputs),
            'outputs': list(self.outputs),
            'components': self.components,
            'provenance': self.provenance,
        }


def checked_features(values, predictors):
    if not isinstance(values, (list, tuple)) or not values or any(not isinstance(v, str) for v in values):
        raise ValueError('Expected a nonempty ordered feature list')
    names = tuple(sanitize(v) for v in values)
    if len(set(names)) != len(names) or not set(names).issubset(predictors):
        raise ValueError(f'Duplicate or unavailable/nonpredictive features: {names}; available: {list(predictors)}')
    return names


def decode_features(value):
    return decode_feature_payload(value, json_loads=json.loads, literal_loads=ast.literal_eval)


def select_ga(frame, proof):
    rows = frame[frame.run_index.astype(str).str.strip().str.lower() == 'best']
    if len(rows) != 1:
        raise ValueError('GA requires exactly one explicit best row')
    return decode_features(rows.iloc[0].best_features)


def select_rfe(frame, proof):
    return decode_features(frame.iloc[0].top_features)


def select_extra_trees(frame, proof):
    if frame.feature_name.duplicated().any():
        raise ValueError('Duplicate Extra Trees feature names')
    flags = frame.selected.astype(str).str.strip().str.lower()
    if not flags.isin(['true', 'false', '1', '0']).all():
        raise ValueError('Invalid Extra Trees selected flags')
    ranked = frame.assign(rank=pd.to_numeric(frame.importance_rank, errors='raise'))
    if ranked['rank'].duplicated().any() or not np.isfinite(ranked['rank']).all() or (ranked['rank'] < 1).any():
        raise ValueError('Invalid or duplicate Extra Trees ranks')
    importance = pd.to_numeric(frame.extra_trees_importance, errors='raise')
    if not np.isfinite(importance).all() or (importance < 0).any():
        raise ValueError('Invalid Extra Trees importance')
    selected = ranked[flags.isin(['true', '1'])].sort_values('rank').feature_name.tolist()
    if (
        'actual_selected_feature_count' in frame
        and not (pd.to_numeric(frame.actual_selected_feature_count, errors='raise') == len(selected)).all()
    ):
        raise ValueError('Extra Trees selected count mismatch')
    return selected


def select_pca(frame, proof):
    # Never rank by test metrics; use audited component specification instead.
    n = proof.get('n_components')
    if type(n) is not int or n < 1 or n not in pd.to_numeric(frame.n_components, errors='raise').tolist():
        raise ValueError('PCA provenance requires a valid, preselected n_components')
    return n


READERS = {'ga': select_ga, 'rfe': select_rfe, 'extra_trees': select_extra_trees, 'pca': select_pca}


def resolve_representation(dataset, strategy, explicit=(), artifact_paths=None):
    predictors = tuple(dataset.X.columns)
    if strategy == 'full':
        return Representation(strategy, predictors, predictors)
    if strategy == 'explicit':
        names = checked_features(explicit, predictors)
        return Representation(strategy, names, names)
    path = Path((artifact_paths or {}).get(strategy, dataset.path.parent / 'Feature_Analysis' / ARTIFACTS[strategy]))
    sidecar = path.with_suffix(path.suffix + '.hpo-provenance.json')
    try:
        content = file_digest(path)
        proof = json.loads(sidecar.read_text())
        expected = {
            'version': 1,
            'strategy': strategy,
            'artifact_sha256': content,
            'dataset_sha256': dataset.identity['source_sha256'],
            'scope': 'separate_files',
            'logical_source': dataset.identity['logical_source'],
            'train_rows_sha256': dataset.identity['train_rows_sha256'],
            'predictors': list(predictors),
            'classes': dataset.identity['classes'],
            'protocol': PROTOCOL,
            'held_out_test_used': False,
        }
        if any(proof.get(k) != v for k, v in expected.items()):
            raise ValueError('Provenance does not match dataset, outer train, schema or artifact content')
        if not isinstance(proof.get('method_parameters'), dict) or not proof.get('selection_description'):
            raise ValueError('Missing audited method parameters/selection description')
        frame = pd.read_csv(path)
        if frame.empty or file_digest(path) != content:
            raise ValueError('Empty or changing artifact')
        values = READERS[strategy](frame, proof)
        if strategy == 'pca':
            if values > min(len(predictors), min(len(a) for a, _ in dataset.folds)):
                raise ValueError('PCA components exceed smallest CV training population or predictor count')
            return Representation(strategy, predictors, tuple(f'PC{i+1}' for i in range(values)), values, proof)
        names = checked_features(values, predictors)
        if proof.get('selected_features') != list(names):
            raise ValueError('Selected ordered features disagree with audited provenance')
        return Representation(strategy, names, names, provenance=proof)
    except (OSError, ValueError, KeyError, AttributeError, TypeError, SyntaxError) as exc:
        raise ValueError(f'{strategy}: cannot validate {path}; requires audited {sidecar.name}: {exc}') from exc
