"""Characterization tests for the extracted stacking and shared pipeline primitives."""

from typing import cast

from typing import Any

import argparse
import datetime
from fractions import Fraction
from functools import partial
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.io import arff as scipy_arff
from sklearn.metrics import confusion_matrix

from utils import dataset_preprocessing, dataset_readers, label_detection, notification_context
from utils.stacking import augmentation_selection, cli_config, defaults, evaluation_metrics
from utils.stacking import feature_sets, notifications, result_serialization, runtime_planning, worker_status


def _record(events, value, result):
    events.append(value)
    return result()


@pytest.mark.parametrize(
    'columns,missing,expected',
    [
        (['a', 'Category', 'Label'], None, 'Category'),
        (['some_label', 'TARGET'], None, 'TARGET'),
        (['some_label', 'a'], None, 'some_label'),
        ([' label ', 'a'], None, ' label '),
        (['nothing'], '', ''),
        (['nothing'], None, None),
    ],
)
def test_label_matching(columns, missing, expected):
    assert label_detection.detect_label(columns, missing=missing) == expected


def test_label_matching_keeps_configured_candidates_and_iterator_semantics():
    assert label_detection.detect_label(['category', 'status'], ['status']) == 'status'
    assert label_detection.detect_label(iter(['some_label'])) is None
    with pytest.raises(AttributeError):
        label_detection.detect_label(cast(Any, [7]))


def test_arff_decoder_real_file_and_liac_policy(tmp_path):
    file = tmp_path / 'data.arff'
    file.write_text('@RELATION x\n@ATTRIBUTE value NUMERIC\n@ATTRIBUTE label {a,b}\n@DATA\n1,a\n2,b\n')
    expected = pd.DataFrame({'value': [1.0, 2.0], 'label': ['a', 'b']})
    pd.testing.assert_frame_equal(dataset_readers.read_scipy_arff(file, scipy_arff.loadarff, pd.DataFrame), expected)

    def loader(stream):
        assert stream.encoding == 'utf-8'
        return {'data': [[1.0, 'a'], [2.0, 'b']], 'attributes': [('value', 'NUMERIC'), ('label', ['a', 'b'])]}

    pd.testing.assert_frame_equal(dataset_readers.read_liac_arff(file, loader, pd.DataFrame, pd.Index), expected)


def test_tabular_validation_preserves_mutation_and_rejection(capsys):
    df = pd.DataFrame([[1, 2]], columns=[' A ', 'B '])
    assert dataset_readers.validate_tabular_columns(df, 'bad', normalize=str.lower) is df
    assert list(df.columns) == ['a', 'b']
    one = pd.DataFrame({' x ': [1]})
    assert dataset_readers.validate_tabular_columns(one, 'bad') is None
    assert list(one.columns) == ['x']
    assert capsys.readouterr().out == 'bad\n'


@pytest.mark.parametrize('enabled', [True, False])
def test_preprocess_columns_and_zero_variance(enabled):
    source = pd.DataFrame({' A ': [1, 2, 3], 'Constant ': [4, 4, 4], 'Label': ['x', 'x', 'x']})
    dataset_preprocessing.sanitize_columns(source, lambda cols: [col.lower() for col in cols])
    result = dataset_preprocessing.drop_zero_variance_numeric(source, enabled)
    assert list(result.columns) == (['a', 'label'] if enabled else ['a', 'constant', 'label'])
    assert list(source.columns) == ['a', 'constant', 'label']
    if not enabled:
        assert result is source


def test_telegram_metadata_and_exception_reporting(capsys):
    events: list[Any] = []
    module = SimpleNamespace(get_local_ip=lambda: _record(events, 'ip', lambda: '127.0.0.1'))
    notification_context.publish_device_context(
        module,
        '/path/run.py',
        system_name=lambda: _record(events, 'os', lambda: 'TestOS'),
        basename=os.path.basename,
    )
    assert events == ['ip', 'os']
    assert module.TELEGRAM_DEVICE_INFO == '127.0.0.1 - TestOS'
    assert module.RUNNING_CODE == 'run.py'
    try:
        raise ValueError('failure')
    except ValueError as exc:
        notification_context.report_exception(exc, lambda *args: events.append(args))
        assert events[-1] == (ValueError, exc, exc.__traceback__)
    assert capsys.readouterr().out == 'failure\n'


def test_defaults_are_independent_and_performance_defaults_preserved():
    first = defaults.get_default_stacking_config(HPO_DEFAULT_POLICY='policy')
    second = defaults.get_default_stacking_config(HPO_DEFAULT_POLICY='policy')
    assert first == second
    first['feature_sets_config']['explicit_features'].append('x')
    assert second['feature_sets_config']['explicit_features'] == []
    assert second['gradient_boosting_performance']['training_workers'] == 'auto'
    assert second['gradient_boosting_performance']['prediction_block_rows'] == 'auto'
    models = defaults.get_default_models_config()
    assert models['lstm']['random_state'] == 42
    assert models['resnet18']['architecture_variant'] == 'resnet18_1d'


def test_cli_defaults_and_override_order():
    parser = argparse.ArgumentParser()
    cli_config.register_pipeline_options(parser, int, int)
    args = parser.parse_args(
        [
            '--combined-files',
            '--disable-augmentation',
            '--features',
            'A, B',
            '--experiment-runs',
            '3',
            '--enable-memory-watcher',
        ]
    )
    config: dict[Any, Any] = {'execution': {}, 'stacking': {}, 'evaluation': {}, 'automl': {}, 'explainability': {}}
    cli_config.apply_execution_overrides(config, args)
    cli_config.apply_resource_and_cache_overrides(config, args, int, int, int, lambda v, _: v, lambda v, _: v)
    cli_config.apply_feature_and_memory_overrides(config, args)
    assert config['execution']['execution_mode'] == 'combined_files'
    assert config['stacking']['methods']['augmentation'] is False
    assert config['stacking']['experiment_runs'] == 3
    assert config['stacking']['feature_sets_config']['explicit_features'] == ['A', 'B']
    assert config['memory_watcher']['enabled'] is True
    assert parser.parse_args([]).enable_augmentation is None
    with pytest.raises(SystemExit):
        parser.parse_args(['--stacking-only', '--automl-only'])


@pytest.mark.parametrize('value', [False, 0, -1, float('inf'), float('nan'), '1'])
def test_progress_interval_validation(value):
    with pytest.raises(ValueError, match='positive finite'):
        cli_config.validate_training_progress_interval_minutes(value, 'interval', math=math)


@pytest.mark.parametrize('value', [1, 2.5, 0.1])
def test_valid_progress_interval(value):
    assert cli_config.validate_training_progress_interval_minutes(value, 'interval', math=math) == float(value)


def test_feature_subset_order_and_layout():
    matrix = np.arange(20).reshape(5, 4)
    result, names = feature_sets.get_feature_subset(matrix, ['c', 'a', 'missing'], ['a', 'b', 'c', 'd'], np=np)
    np.testing.assert_array_equal(result, matrix[:, [2, 0]])
    assert names == ['c', 'a']
    assert result.flags.c_contiguous
    empty, names = feature_sets.get_feature_subset(matrix, [], ['a', 'b', 'c', 'd'], np=np)
    assert empty.shape == (5, 0) and names == []


def test_synthetic_unknown_classes_and_proportional_quotas():
    labels = augmentation_selection.encode_known_synthetic_labels(['b', 'unknown', 'a'], ['a', 'b'], np=np, pd=pd)
    np.testing.assert_array_equal(labels, [1, -1, 0])
    quotas, ratio = augmentation_selection.allocate_synthetic_class_quotas(
        {0: 10, 1: 20}, {0: 10, 1: 5}, 0.5, Fraction=Fraction, math=math
    )
    assert quotas == {0: 3, 1: 5}
    assert ratio == Fraction(1, 4)


def test_binary_fpr_fnr_and_metric_migration():
    fpr, fnr = evaluation_metrics.compute_fpr_fnr([0, 0, 1, 1], [0, 1, 0, 1], confusion_matrix=confusion_matrix, np=np)
    assert (fpr, fnr) == (0.5, 0.5)
    frame = pd.DataFrame({'precision': [0.3, 0.4], 'weighted_precision': [np.nan, 0.9], 'f1_score': [0.2, 0.8]})
    migrated = evaluation_metrics.normalize_stacking_metric_columns(frame)
    assert migrated['weighted_precision'].tolist() == [0.3, 0.9]
    assert migrated['weighted_f1_score'].tolist() == [0.2, 0.8]
    assert 'precision' in frame and 'precision' not in migrated
    pd.testing.assert_frame_equal(migrated, evaluation_metrics.normalize_stacking_metric_columns(migrated))


def test_metadata_normalization_is_deterministic():
    def normalize(value, depth=0):
        return result_serialization.normalize_metadata_for_json(
            value,
            depth,
            Path=Path,
            datetime=datetime,
            json=json,
            math=math,
            normalize_metadata_for_json=normalize,
            np=np,
            pd=pd,
        )

    value = {'z': np.float64(np.inf), 'b': np.array([1, 2]), 'a': Path('/tmp/file')}
    assert normalize(value) == {'a': '/tmp/file', 'b': [1, 2], 'z': None}
    assert list(normalize(value)) == ['a', 'b', 'z']


@pytest.mark.parametrize('raw,expected', [('0', None), ('5', 5.0), ('nan', None), (None, None), (-2, None)])
def test_runtime_estimates(raw, expected):
    assert runtime_planning.resolve_runtime_elapsed_seconds(raw, math=math) == expected
    assert runtime_planning.summarize_runtime_elapsed_seconds([3, 1, 7, 5]) == 4.0


def test_worker_status_lock_and_accounting():
    fields = ('total', 'cached', 'pending', 'running', 'computed', 'failed', 'skipped', 'completed')
    index = {name: i for i, name in enumerate(fields)}
    read = partial(worker_status.read_feature_process_status, FEATURE_PROCESS_STATUS_INDEX=index)
    task = {'feature_set': 'Full Features', 'global_id': 1}
    state = worker_status.create_feature_process_status(mp.get_context('spawn'), [task], {'Full Features': [task]})
    transition = partial(
        worker_status.transition_feature_process_status,
        FEATURE_PROCESS_STATUS_INDEX=index,
        read_feature_process_status=read,
    )
    assert read(state)['global']['pending'] == 1
    assert transition(state, task, 'started')['global']['running'] == 1
    assert transition(state, task, 'computed')['global']['completed'] == 1
    with pytest.raises(RuntimeError):
        transition(state, task, 'computed')
    assert read(state)['global']['completed'] == 1


def test_notification_header_includes_exact_run_and_mode():
    message = notifications.build_telegram_combination_header(
        'PCA Components',
        'RF',
        0.25,
        True,
        True,
        2,
        parse_persisted_experiment_run_value=lambda v, _: int(v),
    )
    assert message == 'Run 2 - PCA - Optimized Hyperparameters - Training Augmentation Ratio = 0.25 - RF'
