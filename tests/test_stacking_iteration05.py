"""Characterize public adapters and shared artifact policies without heavy imports."""

from typing import Any

import ast
import copy
import fcntl
import gc
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import queue
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
import uuid
import weakref

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from utils.artifact_integrity import sha256_stream
from utils.feature_payloads import decode_feature_payload
from utils.hpo_features import decode_features, file_digest, sanitize
from utils.stacking.disk_arrays import allocate_matrix

ROOT = Path(__file__).resolve().parents[1]


def _record(events, value, result):
    events.append(value)
    return result()


class Cancelled(Exception):
    """Test equivalent of the entry point's cooperative cancellation exception."""


@pytest.fixture
def runtime(monkeypatch):
    """Install actual public adapter declarations in a minimal live module."""
    module = ModuleType('_iteration05_runtime')
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.__dict__.update(
        sys=sys,
        os=os,
        gc=gc,
        np=np,
        Path=Path,
        fcntl=fcntl,
        hashlib=hashlib,
        uuid=uuid,
        json=json,
        ast=ast,
        copy=copy,
        CONFIG={},
        verbose_output=Mock(),
        send_exception_via_telegram=Mock(),
        BackgroundColors=SimpleNamespace(GREEN='', CYAN='', RED='', YELLOW=''),
        Style=SimpleNamespace(RESET_ALL=''),
        RuntimeSkipRequested=Cancelled,
    )
    return module


def adapter(runtime, domain, name):
    """Execute the exact checked-in wrapper, not a duplicate implementation."""
    runtime.__dict__[domain] = importlib.import_module(f'utils.stacking.{domain}')
    tree = ast.parse((ROOT / 'stacking.py').read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])), 'stacking.py', 'exec'),
        runtime.__dict__,
    )
    return getattr(runtime, name)


@pytest.mark.parametrize(
    'raw,expected',
    [
        ('["a", "b"]', ['a', 'b']),
        ("('a', 'b')", ('a', 'b')),
        ('"[1, 2]"', [1, 2]),
        ('  ', []),
        ('  raw feature  ', 'raw feature'),
        ('""', []),
        (['a'], ['a']),
        (None, None),
        (123, 123),
    ],
)
def test_permissive_payloads(raw, expected):
    assert decode_feature_payload(raw, permissive=True) == expected


@pytest.mark.parametrize('raw', ['["a"]', "('a', 'b')", '"[1, 2]"', 'null', '[false]', ['a']])
def test_strict_payloads(raw):
    def baseline(value):
        for _ in range(2):
            if not isinstance(value, str):
                break
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = ast.literal_eval(value)
        return value

    assert decode_features(raw) == baseline(raw)


@pytest.mark.parametrize('raw', ['', 'invalid feature', '__import__("os")'])
def test_strict_payload_errors(raw):
    with pytest.raises((SyntaxError, ValueError)):
        decode_features(raw)


def test_decoder_preserves_unexpected_exception_policy():
    def fail(_):
        raise RuntimeError('injected')

    with pytest.raises(RuntimeError, match='injected'):
        decode_feature_payload('x', json_loads=fail)
    assert decode_feature_payload('x', permissive=True, json_loads=fail, literal_loads=fail) == 'x'


@pytest.mark.parametrize('size', [0, 1, 1048576, 1048593, 2097155])
def test_hash_stream_boundaries(tmp_path, size):
    value = (b'abcdefgh' * (size // 8 + 1))[:size]
    path = tmp_path / 'artifact.bin'
    path.write_bytes(value)
    expected = hashlib.sha256(value).hexdigest()
    stream = io.BytesIO(value)
    assert sha256_stream(stream) == expected
    assert not stream.closed
    assert file_digest(path) == expected
    expected_prefixed = hashlib.sha256(b'prefix' + value).hexdigest()
    assert sha256_stream(io.BytesIO(value), digest=hashlib.sha256(b'prefix')) == expected_prefixed


def test_hash_error_propagates():
    with pytest.raises(OSError, match='read error'):
        sha256_stream(SimpleNamespace(read=Mock(side_effect=OSError('read error'))))


@pytest.mark.parametrize('raw,expected', [('  a[b]  ', 'a_b'), ('a__b', 'a_b'), ('_a_', 'a'), (7, '7')])
def test_hpo_feature_name_policy(raw, expected):
    assert sanitize(raw) == expected


def test_automl_preserves_trial_parameter_order(runtime):
    suggest = adapter(runtime, 'automl_pipeline', 'suggest_hyperparameters_for_model')
    calls: list[tuple[Any, ...]] = []
    trial = SimpleNamespace(
        suggest_int=lambda *a: _record(calls, a, lambda: 3),
        suggest_float=lambda *a, **kw: _record(calls, (a, kw), lambda: 0.2),
        suggest_categorical=lambda *a: _record(calls, a, lambda: a[1][0]),
    )
    spaces = {
        'model': {
            'a': ('int', 1, 5),
            'b': ('float_log', 0.01, 1),
            'c': ('categorical', ['x', 'y']),
            'd': ('int_or_none', 1, 5),
            'ignored': ('unsupported',),
        }
    }
    assert suggest(trial, 'model', spaces) == {'a': 3, 'b': 0.2, 'c': 'x', 'd': None}
    assert calls == [('a', 1, 5), (('b', 0.01, 1), {'log': True}), ('c', ['x', 'y']), ('d_none', [True, False])]
    assert suggest(trial, 'absent', spaces) == {}


def test_automl_error_forwarded(runtime):
    suggest = adapter(runtime, 'automl_pipeline', 'suggest_hyperparameters_for_model')
    error = ValueError('trial failed')
    with pytest.raises(ValueError) as caught:
        suggest(SimpleNamespace(suggest_int=Mock(side_effect=error)), 'm', {'m': {'n': ('int', 1, 2)}})
    assert caught.value is error
    assert runtime.send_exception_via_telegram.call_args.args[:2] == (ValueError, error)


def test_retention_session_lock_is_shared_and_nonblocking(runtime, tmp_path):
    runtime.__file__ = str(tmp_path / 'stacking.py')
    acquire = adapter(runtime, 'model_retention', 'acquire_model_retention_session_lock')
    with acquire(False):
        with pytest.raises(BlockingIOError):
            acquire(True)
        with acquire(False):
            pass
    with acquire(True):
        with pytest.raises(BlockingIOError):
            acquire(False)
    assert (tmp_path / 'Logs' / '.stacking-model-retention.lock').is_file()


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32])
def test_memmap_spill_exact_and_close(runtime, tmp_path, dtype):
    runtime.allocate_matrix = allocate_matrix
    close = adapter(runtime, 'memory_lifecycle', 'close_feature_source_memmap')
    spill = adapter(runtime, 'memory_lifecycle', 'spill_array_to_memmap')
    source = np.arange(30, dtype=dtype).reshape(5, 6)[:, ::2]
    mapped, path = spill(source, str(tmp_path), 'feature')
    try:
        assert mapped.dtype == source.dtype and mapped.flags.c_contiguous
        np.testing.assert_array_equal(mapped, source)
        assert Path(path).stat().st_size == source.nbytes
    finally:
        close(mapped, 'feature')
    assert mapped._mmap.closed
    Path(path).unlink()


def test_watcher_reuses_live_process_and_preserves_global(runtime):
    start = adapter(runtime, 'memory_lifecycle', 'start_memory_watcher')
    runtime.memory_watcher_enabled = Mock(return_value=True)
    runtime.MEMORY_WATCHER_PROCESS = object()
    runtime.create_memory_watcher_run_directory = Mock(side_effect=AssertionError('unexpected launch'))
    assert start() is runtime.MEMORY_WATCHER_PROCESS
    runtime.memory_watcher_enabled.return_value = False
    assert start() is None
    runtime.create_memory_watcher_run_directory.assert_not_called()


def test_new_best_strict_and_isolated(runtime):
    register = adapter(runtime, 'notification_coordinator', 'register_known_best_result')
    runtime.NEW_BEST_RESULTS_BY_DATASET = {}
    runtime.resolve_result_dataset_identity = lambda row: row['dataset']
    runtime.resolve_result_metric_float = lambda row, key: row.get(key)
    row: dict[str, Any] = {'dataset': 'A', 'weighted_f1_score': 0.5, 'meta': []}
    register(row)
    row['meta'].append('mutated')
    assert runtime.NEW_BEST_RESULTS_BY_DATASET['A']['meta'] == []
    register({'dataset': 'A', 'weighted_f1_score': 0.5, 'meta': ['equal']})
    assert runtime.NEW_BEST_RESULTS_BY_DATASET['A']['meta'] == []
    register({'dataset': 'A', 'weighted_f1_score': 0.6, 'meta': ['better']})
    assert runtime.NEW_BEST_RESULTS_BY_DATASET['A']['meta'] == ['better']


@pytest.mark.parametrize('skip_first', [True, False])
def test_transaction_skip_does_not_acquire_lock(runtime, skip_first):
    process = adapter(runtime, 'experiment_transaction', 'process_feature_process_task')
    runtime.feature_process_runtime_skip_requested = Mock(side_effect=[True] if skip_first else [False, True])
    runtime.transition_feature_process_status = Mock()
    runtime.finish_eta_pending_run_experiment = Mock()
    runtime.build_feature_process_task_status_fields = lambda _: {}
    runtime.acquire_feature_process_combination_lock = Mock(side_effect=AssertionError('should not lock'))
    status_queue: queue.Queue[Any] = queue.Queue()
    process({'global_id': 7}, {'feature_set': 'F'}, {}, {}, status_queue, {})
    states = [call.args[2] for call in runtime.transition_feature_process_status.call_args_list]
    assert states == (['skipped'] if skip_first else ['started', 'skipped_running'])
    assert status_queue.queue[-1]['event'] == 'skipped'
    runtime.acquire_feature_process_combination_lock.assert_not_called()
    runtime.finish_eta_pending_run_experiment.assert_called_once()


def test_transaction_cache_failure_releases_lock_and_clears_state(runtime):
    process = adapter(runtime, 'experiment_transaction', 'process_feature_process_task')
    runtime.feature_process_runtime_skip_requested = lambda *_: False
    runtime.transition_feature_process_status = Mock()
    runtime.build_feature_process_task_status_fields = lambda _: {}
    lock = Mock()
    runtime.acquire_feature_process_combination_lock = Mock(return_value=lock)
    runtime.log_feature_process_combination = Mock()
    error = OSError('cache failed')
    runtime.reload_feature_process_task_cache = Mock(side_effect=error)
    runtime.ACTIVE_METRIC_COMPARISON_BASELINES = {'old': 'state'}
    with pytest.raises(OSError) as caught:
        process(
            {'global_id': 1, 'hyperparameters_enabled': False, 'classifier_name': 'RF'},
            {'feature_set': 'F'},
            {False: {'RF': object()}},
            {},
            queue.Queue(),
            {},
        )
    assert caught.value is error
    lock.close.assert_called_once()
    assert runtime.ACTIVE_METRIC_COMPARISON_BASELINES is None
    assert [c.args[2] for c in runtime.transition_feature_process_status.call_args_list] == ['started', 'failed']


def configure_evaluation(runtime):
    runtime.GradientBoostingClassifier = GradientBoostingClassifier
    runtime.RandomForestClassifier = RandomForestClassifier
    runtime.TELEGRAM_BOT = None
    runtime.TRAINING_RAM_SAMPLE_INTERVAL_SECONDS = 1
    runtime.ACTIVE_METRIC_COMPARISON_BASELINES = None
    runtime.log_training_phase = Mock()
    runtime.start_training_ram_monitor = Mock(return_value='monitor')
    runtime.stop_training_ram_monitor = Mock(return_value={'thread_alive': False})
    runtime.store_training_ram_stats = Mock()
    runtime.fit_classifier_with_progress = lambda model, X, y, *args, **kw: model.fit(X, y)
    runtime.get_classifier_params_digest = lambda _: {'digest': 'fixture'}
    runtime.get_classifier_n_jobs = lambda _: None
    runtime.classifier_feature_count = lambda X, fallback: X.shape[1]
    runtime.write_memory_phase_event = Mock()
    runtime.predict_knn = Mock(side_effect=lambda model, X, config: model.predict(X))
    runtime.compute_classification_metrics = Mock(return_value=(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, []))
    runtime.calculate_execution_time = lambda _: '0s'
    runtime.format_metric_comparison_suffix = lambda *_: ''
    runtime.send_telegram_message = Mock()
    runtime.time = SimpleNamespace(time=lambda: 100.0, perf_counter=lambda: 10.0)


@pytest.mark.parametrize('fit,precomputed', [(True, False), (False, False), (False, True)])
def test_classifier_dispatch_and_metrics(runtime, fit, precomputed):
    evaluate = adapter(runtime, 'individual_evaluation', 'evaluate_individual_classifier')
    configure_evaluation(runtime)
    X = np.arange(12).reshape(6, 2)
    y = np.zeros(6, dtype=int)
    model = DummyClassifier(strategy='most_frequent')
    if not fit:
        model.fit(X, y)
    stats: dict[Any, Any] = {}
    result = evaluate(
        model,
        'Dummy',
        X,
        y,
        X,
        y,
        fit_model=fit,
        training_ram_stats=stats,
        precomputed_predictions=y if precomputed else None,
        precomputed_prediction_seconds=2.0,
    )
    assert result[:6] == (1.0, 1.0, 1.0, 1.0, 0.0, 0.0)
    np.testing.assert_array_equal(result[7], y)
    assert result[8:] == (1.0, [])
    assert stats['inference_time_s'] == (2.0 if precomputed else 0.0)
    assert runtime.predict_knn.call_count == (0 if precomputed else 1)
    assert runtime.start_training_ram_monitor.call_count == int(fit)
    runtime.send_telegram_message.assert_called_once()


def test_classifier_cancellation_drops_owned_model(runtime):
    evaluate = adapter(runtime, 'individual_evaluation', 'evaluate_individual_classifier')
    configure_evaluation(runtime)
    model = DummyClassifier()
    ref = weakref.ref(model)
    owner = [model]
    del model
    X = np.ones((3, 2))
    y = np.zeros(3)
    runtime.gc = SimpleNamespace(collect=lambda: pytest.fail('model retained') if ref() is not None else None)
    with pytest.raises(Cancelled):
        evaluate(owner.pop(), 'Dummy', X, y, X, y, fit_model=False, cancellation_checker=lambda: True)
    assert ref() is None
    runtime.compute_classification_metrics.assert_not_called()
    runtime.send_telegram_message.assert_not_called()


def test_phase_event_atomic_publication_and_finalization(runtime, tmp_path):
    import datetime

    runtime.datetime = datetime
    runtime.MEMORY_WATCHER_EVENT_COUNTER = 0
    runtime.MEMORY_WATCHER_PHASE_STATE_PATH = str(tmp_path / 'phase_state.json')
    runtime.MEMORY_WATCHER_FINALIZED = False
    runtime.memory_watcher_enabled = lambda _: True
    runtime.build_memory_phase_metadata = lambda config, **kwargs: dict(kwargs)
    runtime.sanitize_memory_watcher_value = lambda value: value
    runtime.write_memory_tracemalloc_report = Mock()
    write = adapter(runtime, 'memory_lifecycle', 'write_memory_phase_event')
    finalize = adapter(runtime, 'memory_lifecycle', 'finalize_memory_watcher')
    write('startup', _runtime='user metadata')
    finalize(phase='done', code=7)
    finalize(phase='duplicate')
    state = json.loads(Path(runtime.MEMORY_WATCHER_PHASE_STATE_PATH).read_text())
    assert state['event_id'] == 2 and state['phase'] == 'done' and state['code'] == 7
    rows = [json.loads(line) for line in (tmp_path / 'phase_events.jsonl').read_text().splitlines()]
    assert [row['phase_metadata']['phase'] for row in rows] == ['startup', 'done']
    assert rows[0]['phase_metadata']['_runtime'] == 'user metadata'
    assert runtime.MEMORY_WATCHER_FINALIZED and runtime.MEMORY_WATCHER_EVENT_COUNTER == 2
    assert not list(tmp_path.glob('*.tmp'))


def test_skip_registry_interface_and_shared_flags():
    import multiprocessing as mp
    from utils.stacking import runtime_recovery
    from utils.telegram_control import SkipCommand

    registry = SimpleNamespace(get=Mock(return_value={'global_id': 2}), find_by_metadata=Mock(return_value=[]))
    resolve = runtime_recovery.resolve_runtime_skip_command_target
    assert resolve(SkipCommand('other', 2), 'run', registry=registry) == (None, 'foreign_execution')
    registry.get.assert_not_called()
    assert resolve(SkipCommand('run', 2), 'run', registry=registry) == ({'global_id': 2}, 'matched')
    assert resolve(SkipCommand('run', metadata={'feature': 'f'}), 'run', registry=registry) == (None, 'not_found')
    registry.find_by_metadata.return_value = [{'id': 1}, {'id': 2}]
    assert resolve(SkipCommand('run', metadata={}), 'run', registry=registry)[1] == 'ambiguous'
    state = runtime_recovery.create_feature_process_runtime_skip_state(mp.get_context('spawn'), [{'global_id': 4}])
    assert not runtime_recovery.mark_feature_process_runtime_skip(state, 5)
    assert runtime_recovery.mark_feature_process_runtime_skip(state, 4)
    assert runtime_recovery.feature_process_runtime_skip_requested({'global_id': 4}, {'runtime_skip_state': state})
    assert not runtime_recovery.feature_process_runtime_skip_requested({'global_id': 3}, {'runtime_skip_state': state})


def test_automl_rows_preserve_order_and_distinct_trials(runtime):
    import pandas as pd

    build = adapter(runtime, 'automl_pipeline', 'build_automl_results_list')
    runtime.resolve_path_represents_directory = lambda _: False
    runtime.resolve_persisted_augmentation_ratio = Mock(return_value=0.0)
    runtime.normalize_metadata_for_json = lambda value: value
    metrics: dict[str, Any] = dict.fromkeys(
        [
            'accuracy',
            'weighted_precision',
            'weighted_recall',
            'weighted_f1_score',
            'macro_f1_score',
            'fpr',
            'fnr',
            'elapsed_time_s',
        ],
        0.5,
    )
    metrics['per_class_f1_scores'] = '[]'
    features = ['z', 'a']
    rows = build(
        'RF',
        {'z': 2, 'a': 1},
        metrics,
        metrics,
        {'b': 2},
        'fixture.csv',
        features,
        8,
        2,
        {'automl': {'n_trials': 4, 'stacking_trials': 6, 'cv_folds': 3}},
    )
    assert [r['model_name'] for r in rows] == ['AutoML_RF', 'AutoML_StackingClassifier']
    assert [r['cv_method'] for r in rows] == ['Optuna(4 trials, 3-fold CV)', 'Optuna(6 trials, 3-fold CV)']
    assert rows[0]['hyperparameters'] == '{"a": 1, "z": 2}'
    assert rows[0]['features_list'] is features and rows[1]['features_list'] is features
    assert list(rows[0]) == list(rows[1])
    assert pd.DataFrame(rows).columns.tolist() == list(rows[0])
    assert runtime.resolve_persisted_augmentation_ratio.call_count == 2
