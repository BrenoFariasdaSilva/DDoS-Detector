"""Sequence-aware HPO adapter; row partitions precede preprocessing and windows."""

from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.model_selection import train_test_split

from utils.hpo_features import column_key, file_digest
from utils.lstm_sequences import indexed_sequences

SEQUENCE_PROTOCOL = 'hpo-lstm-partition-windows-v1'
_SOURCE = 'stackinglstmsourcefile'
_ORDER = 'stackinglstmroworder'


def sequence_identity():
    """Version the sequence adapter and windowing implementation independently."""
    from utils.hpo_search import lstm_scientific_digest

    root = Path(__file__).resolve().parents[1]
    return {
        'protocol': SEQUENCE_PROTOCOL,
        'adapter_sha256': lstm_scientific_digest(__file__),
        'factory_sha256': file_digest(root / 'classifiers' / 'lstm.py'),
        'windows_sha256': lstm_scientific_digest(root / 'utils' / 'lstm_sequences.py'),
        'dataset_sha256': file_digest(root / 'utils' / 'hpo_features.py'),
        'internal_validation': 'stratified_rows_before_windows',
    }


def metadata_from_frame(frame, source_file):
    """Read reserved provenance or use the original physical CSV row order."""
    keys = [column_key(str(c)) for c in frame.columns]
    if keys.count(_SOURCE) > 1 or keys.count(_ORDER) > 1:
        raise ValueError("LSTM provenance columns are ambiguous")
    columns = dict(zip(keys, frame.columns))
    has_source = _SOURCE in columns
    has_order = _ORDER in columns
    if has_source != has_order:
        raise ValueError('LSTM requires both reserved source and row-order columns')
    if has_source:
        source = frame[columns[_SOURCE]]
        order = frame[columns[_ORDER]]
        mode = 'reserved_columns'
    else:
        source = pd.Series(str(source_file), index=frame.index)
        order = pd.Series(frame.index, index=frame.index)
        mode = 'csv_row_order'
    if source.isna().any() or source.astype(str).str.strip().eq('').any():
        raise ValueError('LSTM source identifiers must be present')
    order = pd.to_numeric(order, errors='raise')
    if order.isna().any() or not np.isfinite(order).all() or not (order % 1 == 0).all() or (order < 0).any():
        raise ValueError('LSTM row order must contain finite nonnegative integers')
    metadata = pd.DataFrame({'source_file': source.astype(str).to_numpy(), 'row_order': order.to_numpy()})
    if metadata.duplicated().any():
        raise ValueError('LSTM source/row-order pairs must be unique')
    return metadata, mode


def split_training_rows(y, estimator):
    """Isolate early-stopping rows before any sequence windows are constructed."""
    return train_test_split(
        np.arange(len(y)),
        test_size=float(estimator.validation_fraction),
        random_state=int(estimator.random_state),
        stratify=y,
    )


def check_window_memory(rows, width, estimator):
    """Admit row preprocessing, grouped indexing and bounded batch gather."""
    from classifiers._knn_prediction import _resources

    available = psutil.virtual_memory().available
    resources = _resources()
    if resources is not None:
        available = min(available, resources[1])
    # Preserve the existing conservative grouping, split and preprocessing
    # budgets. The only dense overlap is a requested float64/float32 batch.
    # This check does not guarantee native or device workspace availability.
    length = int(estimator.sequence_length)
    batch = min(rows, max(int(estimator.batch_size), int(estimator.prediction_batch_size)))
    estimated = rows * (512 + 4 * width * 8) + batch * length * (16 + 12 * width)
    estimated += min(rows * length, max(length, 1 << 20)) * 32
    if estimated > max(0, available // 2 - 256 * 1024**2):
        raise MemoryError(
            f'LSTM window estimate {estimated / 1024**3:.2f} GiB exceeds safe available RAM; '
            'use a smaller source or more RAM (final refit still uses outer train)'
        )


def fit_sequence_pipeline(pipeline, X, y, metadata, classes):
    """Fit preprocessing on optimizer rows only, then train on verified windows."""
    from classifiers.lstm import prepare_lstm_sequence_evaluation_inputs

    estimator = pipeline[-1]
    estimator.validate_parameters()
    check_window_memory(len(X), X.shape[1], estimator)
    y = np.asarray(y)
    train, early = split_training_rows(y, estimator)
    # Pipeline slices share the original transformer objects; fit mutates those
    # objects so that the published pipeline retains its fitted preprocessing.
    preprocessing = pipeline[:-1]
    X_train = preprocessing.fit_transform(X.iloc[train] if hasattr(X, 'iloc') else X[train])
    X_early = preprocessing.transform(X.iloc[early] if hasattr(X, 'iloc') else X[early])
    with indexed_sequences():
        train_X, train_y, early_X, early_y, evidence = prepare_lstm_sequence_evaluation_inputs(
            estimator,
            X_train,
            y[train],
            X_early,
            y[early],
            metadata.iloc[train],
            metadata.iloc[early],
        )
    if not np.array_equal(np.unique(train_y), np.asarray(classes)):
        raise ValueError('LSTM optimizer windows do not cover all dataset classes')
    if not np.array_equal(np.unique(early_y), np.asarray(classes)):
        raise ValueError('LSTM early-stopping windows do not cover all dataset classes')
    estimator.fit(train_X, train_y, validation_data=(early_X, early_y))
    return evidence


def scoring_windows(pipeline, X, y, metadata, classes):
    """Construct scoring windows independently of optimizer and early-stop rows."""
    from classifiers.lstm import window_partition

    check_window_memory(len(X), X.shape[1], pipeline[-1])
    features, labels, _ = window_partition(pipeline[-1], pipeline[:-1].transform(X), y, metadata)
    if not np.array_equal(np.unique(labels), np.asarray(classes)):
        raise ValueError('LSTM scoring windows do not cover all dataset classes')
    return features, labels


def predict_sequence_raw(bundle, frame, *, labels=None):
    """Predict one label per source-local window (not one per raw CSV row)."""
    from classifiers.lstm import window_partition
    from utils.hpo_features import sanitize

    frame = frame.copy()
    frame.columns = [sanitize(c) for c in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError('Colliding inference column names')
    metadata, mode = metadata_from_frame(frame, 'inference')
    if mode != bundle['sequence_metadata_mode']:
        raise ValueError('LSTM inference requires the training provenance mode')
    pipeline = bundle['pipeline']
    estimator = pipeline[-1]
    if labels is None:
        if estimator.mixed_label_window_policy != 'keep':
            raise ValueError('LSTM drop/reject window policies require aligned raw labels')
        labels = np.zeros(len(frame), dtype=np.int8)
    raw = frame.loc[:, bundle['input_features']]
    check_window_memory(len(raw), raw.shape[1], estimator)
    with indexed_sequences():
        features, _, _ = window_partition(
            estimator,
            pipeline[:-1].transform(raw),
            labels,
            metadata,
        )
    encoded = estimator.predict(features)
    return np.asarray(bundle['classes'])[np.asarray(encoded, dtype=int)]
