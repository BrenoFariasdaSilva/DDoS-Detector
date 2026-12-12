"""Keep coordinator allocation failures out of scientific fallback results."""

from contextlib import nullcontext
import datetime
import json
import math
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import telegram_bot
from utils import oom_supervisor
from utils.stacking import automl_pipeline, cache_storage, canonical_cache, feature_sets, result_serialization

COLORS = SimpleNamespace(GREEN='', YELLOW='', CYAN='', RED='')
STYLE = SimpleNamespace(RESET_ALL='')
BOUNDARIES = ['cache', 'pca', 'automl', 'json-missing-value', 'json-estimator', 'exception-report']


@pytest.fixture
def coordinator(tmp_path, monkeypatch):
    marker = tmp_path / 'allocation-marker'
    monkeypatch.setenv(oom_supervisor.SUPERVISED_ENV, '1')
    monkeypatch.setenv(oom_supervisor.OOM_MARKER_ENV, str(marker))
    monkeypatch.setenv(oom_supervisor.COORDINATOR_PID_ENV, str(os.getpid()))
    monkeypatch.delenv(oom_supervisor.HANDOFF_ENV, raising=False)
    return marker


def _boundary(name, error_type, tmp_path, monkeypatch):
    """Inject a bounded allocation exception at a production collaborator."""
    failure = error_type('bounded allocation boundary fixture')
    failed = Mock(side_effect=failure)
    if name == 'cache':
        primary = tmp_path / 'cache.csv'
        backup = tmp_path / 'cache.backup.csv'
        primary.write_text('preserved primary bytes\n')
        backup.write_text('preserved backup bytes\n')
        runtime = SimpleNamespace(
            get_cache_file_path=Mock(return_value=str(primary)),
            get_cache_backup_path=Mock(return_value=str(backup)),
            get_current_experiment_run=Mock(return_value=1),
            resolve_path_represents_directory=lambda reference: False,
            resolve_dataset_root_path=lambda reference: str(tmp_path),
            build_experiment_run_filename=lambda filename, *args, **kwargs: filename,
            cache_file_lock=lambda *_args, **_kwargs: nullcontext(),
            os=os,
            cache_file_schema_is_current=Mock(return_value=True),
            read_validated_cache_file=failed,
            persist_cache_dataframe_atomically=Mock(),
            BackgroundColors=COLORS,
            Style=STYLE,
            verbose_output=Mock(),
            send_exception_via_telegram=Mock(),
        )

        monkeypatch.setattr(
            canonical_cache, 'source_paths', lambda *args: [(primary, 'canonical'), (backup, 'canonical_backup')]
        )
        monkeypatch.setattr(canonical_cache, 'snapshot_lock', lambda *args: nullcontext())

        def call():
            return cache_storage.load_cache_results('dataset.csv', config={}, notify_discovery=False, _runtime=runtime)

        def unchanged():
            assert primary.read_text() == 'preserved primary bytes\n'
            assert backup.read_text() == 'preserved backup bytes\n'
            runtime.persist_cache_dataframe_atomically.assert_not_called()

        return SimpleNamespace(call=call, legacy=lambda result: result == {}, failed=failed, unchanged=unchanged)
    if name == 'pca':
        train = np.array([[1.0, 2.0], [3.0, 4.0]])
        test = np.array([[5.0, 6.0]])

        def call():
            return feature_sets.assemble_feature_sets(
                train,
                test,
                ['a', 'b'],
                None,
                1,
                None,
                None,
                'dataset.csv',
                {'use_full': True, 'use_pca': True, 'use_ga': False, 'use_rfe': False, 'use_extra_trees': False},
                {},
                BackgroundColors=COLORS,
                CONFIG={},
                Style=STYLE,
                apply_pca_transformation=failed,
                assert_predictive_feature_schema=lambda names, *_args, **_kwargs: names,
                get_feature_subset=Mock(side_effect=AssertionError('disabled feature strategy executed')),
                sanitize_feature_name=str,
                verbose_output=Mock(),
            )

        return SimpleNamespace(call=call, legacy=lambda result: list(result) == ['Full Features'], failed=failed)
    if name == 'automl':

        class TrialPruned(Exception):
            pass

        runtime = SimpleNamespace(
            get_automl_search_spaces=Mock(return_value={'fixture-model': {}}),
            suggest_hyperparameters_for_model=Mock(return_value={}),
            create_model_from_params=Mock(return_value=object()),
            automl_cross_validate_model=failed,
            optuna=SimpleNamespace(exceptions=SimpleNamespace(TrialPruned=TrialPruned)),
            BackgroundColors=COLORS,
            Style=STYLE,
            verbose_output=Mock(),
            send_exception_via_telegram=Mock(),
        )
        trial = SimpleNamespace(suggest_categorical=Mock(return_value='fixture-model'))

        def call():
            return automl_pipeline.automl_objective(
                trial, np.zeros((4, 1)), np.array([0, 1, 0, 1]), 2, {}, _runtime=runtime
            )

        return SimpleNamespace(call=call, legacy=lambda result: result == 0.0, failed=failed)
    if name in {'json-missing-value', 'json-estimator'}:

        class Estimator:
            def get_params(self, deep=False):
                return failed(deep=deep)

        value = 'preserved scalar' if name == 'json-missing-value' else Estimator()
        pandas = SimpleNamespace(isna=failed if name == 'json-missing-value' else Mock(return_value=False))

        def normalize(item, depth=0):
            return result_serialization.normalize_metadata_for_json(
                item,
                depth,
                Path=Path,
                datetime=datetime,
                json=json,
                math=math,
                normalize_metadata_for_json=normalize,
                np=np,
                pd=pandas,
            )

        def legacy(result):
            return (
                result == 'preserved scalar'
                if name == 'json-missing-value'
                else result == {'estimator_class': f'{Estimator.__module__}.{Estimator.__name__}'}
            )

        return SimpleNamespace(call=lambda: normalize(value), legacy=legacy, failed=failed)
    if name == 'exception-report':
        sender = Mock()
        monkeypatch.setattr(telegram_bot, 'send_telegram_message', sender)
        monkeypatch.setattr(sys, '__excepthook__', Mock())

        def call():
            try:
                failed()
            except error_type as error:
                return telegram_bot.send_exception_via_telegram(type(error), error, error.__traceback__)

        return SimpleNamespace(call=call, legacy=lambda result: result is None, failed=failed, sender=sender)
    raise AssertionError(f'unknown allocation boundary: {name}')


@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_typed_coordinator_allocation_never_becomes_a_scientific_fallback(
    coordinator, tmp_path, monkeypatch, capsys, boundary
):
    operation = _boundary(boundary, MemoryError, tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as failure:
        operation.call()
    assert failure.value.code == oom_supervisor.MEMORY_ERROR_EXIT
    assert coordinator.read_bytes() == b'oom'
    assert operation.failed.call_count == 1
    output = capsys.readouterr().out
    assert 'PCA Components skipped' not in output
    assert 'No valid cache data could be recovered' not in output
    if boundary == 'cache':
        operation.unchanged()
    if boundary == 'exception-report':
        operation.sender.assert_not_called()


@pytest.mark.parametrize('boundary', BOUNDARIES)
@pytest.mark.parametrize('mode', ['missing-marker', 'foreign-worker', 'supervision-disabled'])
def test_unowned_or_unsupervised_allocation_preserves_legacy_fallback(
    coordinator, tmp_path, monkeypatch, boundary, mode
):
    if mode == 'missing-marker':
        monkeypatch.delenv(oom_supervisor.OOM_MARKER_ENV)
    elif mode == 'foreign-worker':
        monkeypatch.setenv(oom_supervisor.COORDINATOR_PID_ENV, str(os.getpid() + 10000))
    else:
        monkeypatch.setenv(oom_supervisor.SUPERVISED_ENV, '0')
    operation = _boundary(boundary, MemoryError, tmp_path, monkeypatch)
    assert operation.legacy(operation.call())
    assert not coordinator.exists()
    if boundary == 'cache':
        assert operation.failed.call_count == 2
        operation.unchanged()
    if boundary == 'exception-report':
        operation.sender.assert_called_once()


@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_ordinary_errors_keep_native_fallback_behavior_even_in_the_coordinator(
    coordinator, tmp_path, monkeypatch, boundary
):
    operation = _boundary(boundary, ValueError, tmp_path, monkeypatch)
    assert operation.legacy(operation.call())
    assert not coordinator.exists()
    if boundary == 'cache':
        operation.unchanged()


def test_background_thread_cannot_publish_a_coordinator_allocation_marker(coordinator):
    outcomes = []

    def background():
        try:
            oom_supervisor.exit_if_coordinator_memory_exhaustion(MemoryError('bounded thread fixture'))
            outcomes.append('continued')
        except BaseException as error:
            outcomes.append(type(error).__name__)

    thread = threading.Thread(target=background)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert outcomes == ['continued']
    assert not coordinator.exists()


def test_main_thread_uses_the_active_exception_without_explicit_forwarding(coordinator):
    with pytest.raises(SystemExit) as failure:
        try:
            raise MemoryError('bounded main-thread fixture')
        except MemoryError:
            oom_supervisor.exit_if_coordinator_memory_exhaustion()
    assert failure.value.code == oom_supervisor.MEMORY_ERROR_EXIT
    assert coordinator.read_bytes() == b'oom'
