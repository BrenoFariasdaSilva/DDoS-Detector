"""Regression tests for the sequence-aware HPO path."""

from typing import Any

import json
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from classifiers import catalog
from classifiers.hpo_catalog import OPTIONAL_NAMES, grid_override, optional_models, validate_configuration
from classifiers.lstm_hpo import (
    SEQUENCE_PROTOCOL,
    check_window_memory,
    fit_sequence_pipeline,
    metadata_from_frame,
    scoring_windows,
    split_training_rows,
)
from utils.hpo_features import file_digest, prepare_dataset, resolve_representation
from utils.hpo_search import pipeline_for, predict_raw, run_search
from utils.hpo_stacking import select_scoped_rows


def config():
    return {
        'models': {
            'lstm': {
                'sequence_length': 3,
                'minimum_group_length': 3,
                'hidden_size': 4,
                'classifier_hidden_dims': [4],
                'epochs': 1,
                'batch_size': 64,
                'device': 'cpu',
                'validation_fraction': 0.2,
            }
        },
        'hyperparameters_optimization': {'enabled_models': ['LSTM']},
        'stacking': {'combined_files_evaluation': False},
    }


def fixture(tmp_path, explicit=False):
    rng = np.random.default_rng(42)
    y = np.tile(np.arange(3), 240)
    frame = pd.DataFrame(rng.normal(size=(len(y), 3)) + y[:, None], columns=['A', 'B', 'C'])
    if explicit:
        frame['__stacking_lstm_source_file'] = np.repeat(['a', 'b'], len(y) // 2)
        frame['__stacking_lstm_row_order'] = np.tile(np.arange(len(y) // 2), 2)
    frame['Label'] = y
    path = tmp_path / 'flows.csv'
    frame.to_csv(path, index=False)
    return path, frame


def test_classifier_parity_and_fixed_parameters():
    pytest.importorskip('torch')
    assert set(catalog.STACKING_NAMES) | set(catalog.OPTIONAL_STACKING_NAMES) == set(catalog.MODULES)
    assert set(OPTIONAL_NAMES) | set(tuple(catalog.MODULES)[:9]) == set(catalog.MODULES)
    validate_configuration(config())
    model, grid = optional_models(['LSTM'], config(), 1)['LSTM']
    assert type(model) is type(catalog.module_for('LSTM').from_stacking_config(config()))
    assert grid == {'learning_rate': [0.0001, 0.001]}
    for parameter in (
        'trusted_sequence_input',
        'group_fields',
        'random_state',
        'sequence_length',
        'validation_fraction',
    ):
        settings = {'hyperparameters_optimization': {'search_grids': {'LSTM': {parameter: [1]}}}}
        with pytest.raises(ValueError, match='unsupported'):
            grid_override('LSTM', model, grid, settings)


def test_metadata_and_existing_identity(tmp_path):
    path, frame = fixture(tmp_path, True)
    original = prepare_dataset(path)
    sequence = prepare_dataset(path, include_sequence_metadata=True)
    assert original.identity == sequence.identity
    assert list(sequence.X) == ['A', 'B', 'C']
    assert sequence.sequence_metadata_mode == 'reserved_columns'
    for invalid in (
        frame.drop(columns='__stacking_lstm_row_order'),
        frame.assign(__stacking_lstm_row_order=0),
        frame.assign(__stacking_lstm_row_order=np.nan),
    ):
        with pytest.raises(ValueError):
            metadata_from_frame(invalid, 'file')


def test_partition_local_preprocessing(tmp_path):
    pytest.importorskip('torch')
    path, _ = fixture(tmp_path, True)
    ds = prepare_dataset(path, include_sequence_metadata=True)
    model = catalog.module_for('LSTM').from_stacking_config(config())
    X, y = ds.X.iloc[ds.sample].to_numpy(), ds.y[ds.sample]
    meta = ds.sequence_metadata.iloc[ds.sample]
    train, score = next(iter(ds.folds))
    optimizer, early = split_training_rows(y[train], model)
    partitions = [ds.sample[train[optimizer]], ds.sample[train[early]], ds.sample[score], ds.test]
    assert sum(map(len, partitions)) == len(np.unique(np.concatenate(partitions)))
    pipeline = pipeline_for(resolve_representation(ds, 'full'), model)
    from classifiers import lstm

    seen = []
    actual = lstm.build_lstm_sequence_windows

    def capture(features, labels, metadata, *args, **kwargs):
        seen.append(set(zip(metadata.source_file, metadata.row_order)))
        return actual(features, labels, metadata, *args, **kwargs)

    with patch.object(lstm, 'build_lstm_sequence_windows', side_effect=capture):
        fit_sequence_pipeline(pipeline, X[train], y[train], meta.iloc[train], np.arange(3))
        windows, expected = scoring_windows(pipeline, X[score], y[score], meta.iloc[score], np.arange(3))
    assert len(seen) == 3
    assert all(not seen[i] & seen[j] for i in range(3) for j in range(i))
    assert not set(
        zip(ds.sequence_metadata.iloc[ds.test].source_file, ds.sequence_metadata.iloc[ds.test].row_order)
    ) & {item for group in seen for item in group}
    np.testing.assert_allclose(pipeline['scaler'].mean_, X[train[optimizer]].mean(axis=0))
    assert windows.shape[1:] == (3, 3)
    assert len(model.predict(windows)) == len(expected)
    assert model.training_config_['validation_protocol'] == 'explicit_partition_windows'


@pytest.mark.parametrize('explicit', [False, True])
def test_lstm_search_export_recovery_transfer(tmp_path, explicit):
    pytest.importorskip('torch')
    path, frame = fixture(tmp_path, explicit)
    ds = prepare_dataset(path, include_sequence_metadata=True)
    model, _ = optional_models(['LSTM'], config(), 1)['LSTM']
    rep = resolve_representation(ds, 'full')
    calls = []

    def metric(estimator, y, pred, X):
        assert X.ndim == 3
        assert estimator.predict_proba(X).shape == (len(y), 3)
        calls.append(len(y))
        return {'f1_score': f1_score(y, pred, average='weighted')}

    args = (
        ds,
        rep,
        'LSTM',
        model,
        [{'learning_rate': 0.001}, {'learning_rate': 0.001}],
        metric,
        tmp_path / 'cache',
        tmp_path / 'models',
        tmp_path / 'results.csv',
        'fixture',
    )
    log: list[Any] = []
    row = run_search(*args, n_jobs=2, parallel_trials=True, progress=log.append)
    assert len(calls) == 20
    assert row['cv_protocol'] == SEQUENCE_PROTOCOL
    assert any('trial workers=1' in line for line in log)
    identity = json.loads(row['experiment_identity'])
    assert identity['sequence']['metadata_mode'] == ds.sequence_metadata_mode
    bundle_path = tmp_path / 'models' / row['experiment_id'] / 'pipeline.joblib'
    bundle = joblib.load(bundle_path)
    assert bundle['pipeline'][-1].trusted_sequence_input
    assert len(predict_raw(bundle, frame)) == len(frame) - (4 if explicit else 2)
    before = file_digest(bundle_path)
    again = run_search(*args, skip_existing=True, progress=log.append)
    assert again['experiment_id'] == row['experiment_id']
    assert len(calls) == 20 and file_digest(bundle_path) == before
    selected, params, _, ids = select_scoped_rows(
        path,
        frame,
        ['A', 'B', 'C'],
        {'Full Features': ['A', 'B', 'C']},
        [row],
        config(),
        {'LSTM': model},
    )
    assert ids['Full Features']['LSTM'] == row['experiment_id']
    assert selected['Full Features']['LSTM'].learning_rate == 0.001
    assert params['Full Features']['LSTM']['trusted_sequence_input'] is False
    with pytest.raises(ValueError, match='sequence metadata'):
        run_search(prepare_dataset(path), *args[1:], progress=log.append)
    if explicit:
        with pytest.raises(ValueError, match='provenance mode'):
            predict_raw(bundle, frame.drop(columns=['__stacking_lstm_source_file', '__stacking_lstm_row_order']))


def test_legacy_fit_still_uses_internal_validation():
    pytest.importorskip('torch')
    model = catalog.module_for('LSTM').from_stacking_config(config())
    model.set_params(trusted_sequence_input=True)
    X = np.random.default_rng(7).normal(size=(60, 3, 3)).astype(np.float32)
    model.fit(X, np.tile(np.arange(3), 20))
    assert 'validation_protocol' not in model.training_config_
    assert model.predict(X).shape == (60,)


def test_memory_guard_fails_without_subsampling():
    pytest.importorskip('torch')
    model = catalog.module_for('LSTM').from_stacking_config(config())
    with (
        patch('classifiers.lstm_hpo.psutil.virtual_memory') as memory,
        patch(
            'classifiers._knn_prediction._resources',
            return_value=None,
        ),
    ):
        memory.return_value.available = 512 * 1024**2
        with pytest.raises(MemoryError, match='safe available RAM'):
            check_window_memory(10000, 100, model)


def test_sequence_pca_fit_uses_optimizer_rows(tmp_path):
    pytest.importorskip('torch')
    from utils.hpo_features import Representation

    path, _ = fixture(tmp_path)
    ds = prepare_dataset(path, include_sequence_metadata=True)
    model = catalog.module_for('LSTM').from_stacking_config(config())
    rep = Representation('pca', ('A', 'B', 'C'), ('PC1', 'PC2'), components=2)
    pipeline = pipeline_for(rep, model)
    X, y = ds.X.iloc[ds.train].to_numpy(), ds.y[ds.train]
    optimizer, _ = split_training_rows(y, model)
    fit_sequence_pipeline(pipeline, X, y, ds.sequence_metadata.iloc[ds.train], np.arange(3))
    assert pipeline['pca'].n_components_ == 2
    assert model.n_features_in_ == 2
    np.testing.assert_allclose(pipeline['scaler'].mean_, X[optimizer].mean(axis=0))
