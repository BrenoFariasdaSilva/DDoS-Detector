"""Focused contracts for the extracted domain modules and public adapters.

Load actual adapter definitions without importing the unrelated training stack;
full integration tests separately import stacking and exercise spawned workers.
"""

from typing import Any

import ast
from contextlib import contextmanager, nullcontext
import fcntl
import gc
import importlib
import os
from pathlib import Path
import queue
import sys
import threading
import traceback
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
import weakref

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from utils import dataset_preprocessing, filesystem_sync

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runtime(monkeypatch):
    """Execute original public adapter definitions with a live module namespace."""
    module = ModuleType('_stacking_boundary_probe')
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.__dict__.update(
        sys=sys,
        os=os,
        gc=gc,
        np=np,
        pd=pd,
        fcntl=fcntl,
        threading=threading,
        contextmanager=contextmanager,
        traceback=traceback,
        CONFIG={},
        verbose_output=Mock(),
        send_exception_via_telegram=Mock(),
        write_memory_phase_event=Mock(),
        dataset_preprocessing=dataset_preprocessing,
        BackgroundColors=SimpleNamespace(GREEN='', CYAN='', RED='', YELLOW='', BOLD=''),
        Style=SimpleNamespace(RESET_ALL=''),
    )
    return module


def install_adapter(runtime, name, domain):
    """Compile the real public declaration rather than a copied wrapper."""
    source = ROOT / 'stacking.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == name)
    runtime.__dict__[domain] = importlib.import_module(f'utils.stacking.{domain}')
    code = ast.Module(
        body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(code), str(source), 'exec'), runtime.__dict__)
    return getattr(runtime, name)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('metadata', [False, True])
def test_split_is_exact_and_transfers_frame_ownership(runtime, dtype, metadata):
    frame = pd.DataFrame(np.arange(120, dtype=dtype).reshape(40, 3))
    labels = pd.Series(['A', 'B'] * 20)
    provenance = pd.DataFrame({'row': np.arange(40)}) if metadata else None
    indices = np.arange(40, dtype=np.int64)
    train, test = train_test_split(indices, test_size=0.25, random_state=17, stratify=labels.to_numpy())
    expected_scaler = StandardScaler().fit(frame.to_numpy()[train])
    expected_train = expected_scaler.transform(frame.to_numpy()[train])
    expected_test = expected_scaler.transform(frame.to_numpy()[test])
    frame_ref = weakref.ref(frame)
    holder = [frame]
    del frame
    runtime.LabelEncoder = LabelEncoder
    runtime.StandardScaler = StandardScaler

    def split(*args, **kwargs):
        assert frame_ref() is None, 'adapter retained the released source DataFrame'
        return train_test_split(*args, **kwargs)

    runtime.train_test_split = split
    adapter = install_adapter(runtime, 'scale_and_split', 'preprocessing_pipeline')
    result = adapter(
        holder.pop(), labels, test_size=0.25, config={'evaluation': {'random_state': 17}}, row_metadata=provenance
    )
    np.testing.assert_array_equal(result[0], expected_train)
    np.testing.assert_array_equal(result[1], expected_test)
    np.testing.assert_array_equal(result[2], LabelEncoder().fit_transform(labels.iloc[train]))
    np.testing.assert_array_equal(result[3], LabelEncoder().fit(labels.iloc[train]).transform(labels.iloc[test]))
    np.testing.assert_array_equal(result[4].mean_, expected_scaler.mean_)
    assert result[0].dtype == dtype
    if metadata:
        assert provenance is not None
        pd.testing.assert_frame_equal(result[6], provenance.iloc[train].reset_index(drop=True))
        pd.testing.assert_frame_equal(result[7], provenance.iloc[test].reset_index(drop=True))
    else:
        assert len(result) == 6


@pytest.mark.parametrize('fail', [False, True])
def test_combined_snapshot_release_and_cleanup(runtime, fail):
    frame = pd.DataFrame({'attack_type': ['A', 'B']})
    reference = weakref.ref(frame)
    holder = [frame]
    del frame
    session = Mock()
    runtime.sequential_combined_reuse_enabled = lambda config: True
    runtime.resolve_combined_files_dataset_identity = lambda files: 'dataset/'
    runtime.create_feature_process_temp_directory = Mock(return_value='private')
    # Avoid mock call history retaining the original DataFrame.
    runtime.CombinedDatasetSession = lambda *_args, **_kwargs: session
    runtime.compute_class_distribution = lambda *_: {}
    runtime.cleanup_feature_process_directory = Mock()
    runtime.report_stacking_execution_failure = Mock()
    adapter = install_adapter(runtime, 'process_combined_files_evaluation', 'combined_orchestration')

    def next_run(*args, **kwargs):
        assert reference() is None
        assert args[1] is None and kwargs['_data_session'] is session
        if fail:
            raise RuntimeError('injected run failure')
        return 'result'

    runtime.process_combined_files_evaluation = next_run
    if fail:
        with pytest.raises(RuntimeError, match='injected run failure'):
            adapter(['source'], holder.pop(), ['A', 'B'], 'dataset', config={})
        runtime.report_stacking_execution_failure.assert_called_once()
    else:
        result = adapter(['source'], holder.pop(), ['A', 'B'], 'dataset', config={})
        assert result == 'result'
    session.close.assert_called_once_with()
    runtime.cleanup_feature_process_directory.assert_called_once_with('private')


def test_lock_adapter_preserves_generator_cleanup_and_shared_registry(runtime, tmp_path):
    runtime.CACHE_THREAD_LOCKS = {}
    runtime.CACHE_THREAD_LOCKS_GUARD = threading.Lock()
    runtime.get_cache_lock_path = lambda path: str(path) + '.lock'
    get_lock = install_adapter(runtime, 'get_cache_thread_lock', 'cache_storage')
    lock = install_adapter(runtime, 'cache_file_lock', 'cache_storage')
    path = str(tmp_path / 'cache.csv')
    local_lock = get_lock(path)
    assert local_lock is get_lock(str(tmp_path / '.' / 'cache.csv'))
    with pytest.raises(RuntimeError, match='caller failure'):
        with lock(path) as stream:
            assert not stream.closed
            raise RuntimeError('caller failure')
    assert stream.closed
    acquired = []

    def other_thread():
        acquired.append(local_lock.acquire(timeout=1))
        if acquired[-1]:
            local_lock.release()

    worker = threading.Thread(target=other_thread)
    worker.start()
    worker.join(timeout=3)
    assert acquired == [True]
    with lock(path, exclusive=False) as second:
        assert not second.closed
    assert second.closed


def test_cache_atomic_replace_retains_order_and_live_callback(runtime, tmp_path):
    adapter = install_adapter(runtime, 'replace_cache_file_atomically', 'cache_storage')
    old = tmp_path / 'cache.csv'
    pending = tmp_path / 'staged.csv'
    old.write_text('old')
    pending.write_text('new')
    seen = []

    def sync(path):
        assert Path(path).read_text() == 'new'
        assert not pending.exists()
        seen.append(path)

    runtime.sync_cache_parent_directory = sync
    adapter(str(pending), str(old))
    assert seen == [str(old)]


def test_artifact_export_refuses_missing_identity(runtime):
    adapter = install_adapter(runtime, 'export_model_and_scaler', 'model_artifacts')
    with pytest.raises(ValueError, match='dataset_csv_path is required'):
        adapter(object(), object(), 'dataset', 'classifier', config={})
    runtime.send_exception_via_telegram.assert_called_once()


def test_disabled_explainability_does_not_resolve_expensive_collaborators(runtime):
    adapter = install_adapter(runtime, 'run_explainability_pipeline', 'explainability_pipeline')
    assert adapter(object(), 'classifier', None, None, [], 'file', 'Full', 'combined_files', config={}) is None
    runtime.verbose_output.assert_not_called()


def test_plot_order_and_lifecycle(runtime):
    figure, axes = Mock(), Mock()
    axes.bar.return_value = []
    runtime.plt = Mock()
    runtime.plt.subplots.return_value = (figure, axes)
    runtime.ensure_figure_min_4k_and_save = Mock()
    adapter = install_adapter(runtime, 'plot_global_metrics', 'reporting_pipeline')
    adapter({'accuracy': 0.75, 'weighted_f1': 0.5}, 'output.png', 300, 'png')
    assert axes.bar.call_args.args[0] == ['Accuracy', 'Macro F1', 'Weighted F1', 'Macro Precision', 'Macro Recall']
    assert axes.bar.call_args.args[1] == [0.75, 0.0, 0.5, 0.0, 0.0]
    runtime.ensure_figure_min_4k_and_save.assert_called_once()
    runtime.plt.close.assert_called_once_with(figure)


def test_classifier_fallback_preserves_fit_inputs(runtime):
    unused = type('UnusedEstimator', (), {})
    for name in (
        'XGBClassifier',
        'GradientBoostingClassifier',
        'RandomForestClassifier',
        'AutoencoderClassifier',
        'FTTransformerClassifier',
        'LSTMClassifier',
        'ResNet18Classifier',
        'TabularResNetClassifier',
    ):
        setattr(runtime, name, unused)
    runtime.lgb = SimpleNamespace(LGBMClassifier=unused)
    runtime.build_training_progress = Mock(return_value=nullcontext())
    adapter = install_adapter(runtime, 'fit_classifier_with_progress', 'classifier_execution')
    model = DummyClassifier(strategy='prior')
    X = np.arange(12).reshape(6, 2)
    y = np.array([0, 1, 1, 0, 1, 1])
    fitted = adapter(model, X, y, 'Full', 'Dummy', config={})
    assert fitted is model
    np.testing.assert_array_equal(fitted.predict(X), DummyClassifier(strategy='prior').fit(X, y).predict(X))
    runtime.build_training_progress.assert_called_once()


def test_worker_coordinator_rejects_partition_before_spawn(runtime):
    runtime.run_feature_set_process_worker = Mock()
    adapter = install_adapter(runtime, 'execute_feature_set_processes', 'worker_lifecycle')
    context = Mock()
    with pytest.raises(RuntimeError, match='partition mismatch'):
        adapter({}, {}, [{'global_id': 1}], {}, process_context=context)
    assert not context.mock_calls


def test_worker_startup_failure_reports_and_releases(runtime):
    retention = Mock()
    runtime.acquire_model_retention_session_lock = Mock(return_value=retention)
    runtime.build_feature_worker_process_name = lambda *_: None
    runtime.configure_feature_process_parent_death = Mock(side_effect=RuntimeError('startup failure'))
    runtime.build_feature_process_task_status_fields = lambda *_: {}
    runtime.cleanup_feature_process_original_resources = Mock()
    runtime.cleanup_feature_process_ratio_data = Mock()
    runtime.cleanup_tracked_feature_source_directories = Mock()
    runtime.logger = Mock()
    adapter = install_adapter(runtime, 'run_feature_set_process_worker', 'worker_lifecycle')
    channel: queue.Queue[Any] = queue.Queue()
    with pytest.raises(RuntimeError, match='startup failure'):
        adapter({'coordinator_pid': 123, 'feature_set': 'Full', 'config': {}}, channel, {})
    assert channel.get_nowait()['status'] == 'error'
    runtime.cleanup_feature_process_original_resources.assert_called_once_with(None)
    runtime.cleanup_feature_process_ratio_data.assert_called_once_with(None)
    runtime.logger.close.assert_called_once_with()
    retention.close.assert_called_once_with()


@pytest.mark.parametrize('optional', [False, True])
def test_shared_file_sync_flushes_before_fsync(optional):
    events: list[str | tuple[str, int]] = []
    stream = SimpleNamespace(flush=lambda: events.append('flush'), fileno=lambda: 9)
    backend = SimpleNamespace(fsync=lambda fd: events.append(('fsync', fd)))
    filesystem_sync.flush_and_sync(stream, os_module=backend, optional=optional)
    assert events == ['flush', ('fsync', 9)]
    if optional:
        filesystem_sync.flush_and_sync(stream, os_module=SimpleNamespace(), optional=True)
        assert events[-1] == 'flush'


@pytest.mark.parametrize('phase', ['open', 'sync', 'close', 'none'])
@pytest.mark.parametrize('ignore', [False, True])
def test_directory_sync_failure_policy(phase, ignore):
    events: list[str | tuple[str, int]] = []

    def operation(name, result=None):
        def call(*_):
            events.append(name)
            if phase == name:
                raise OSError(name)
            return result

        return call

    backend = SimpleNamespace(O_RDONLY=0, open=operation('open', 7), fsync=operation('sync'), close=operation('close'))
    if phase != 'none' and not (ignore and phase in {'open', 'sync'}):
        with pytest.raises(OSError, match=phase):
            filesystem_sync.sync_directory('directory', os_module=backend, ignore_open_sync_errors=ignore)
    else:
        filesystem_sync.sync_directory('directory', os_module=backend, ignore_open_sync_errors=ignore)
    assert events == (['open'] if phase == 'open' else ['open', 'sync', 'close'])


def test_dataset_evaluation_rejects_invalid_feature_and_cleans(runtime):
    runtime.sanitize_and_verify_feature_selections = lambda *args, **kwargs: (None, None, None)
    runtime.list_grid_feature_modes = lambda *args, **kwargs: ['Full Features']
    runtime.cleanup_feature_source_arrays = Mock()
    adapter = install_adapter(runtime, 'evaluate_on_dataset', 'dataset_evaluation')
    with pytest.raises(ValueError, match='Unknown evaluation feature mode: Invalid'):
        adapter('dataset', None, ['x'], None, None, None, {}, config={}, feature_mode_name='Invalid')
    runtime.cleanup_feature_source_arrays.assert_called_once_with(None, config={})
    runtime.send_exception_via_telegram.assert_called_once()
