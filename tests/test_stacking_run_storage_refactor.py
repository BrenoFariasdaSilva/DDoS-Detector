"""Exercise the extracted storage operations without importing training libraries."""

import os
import re
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils.stacking import run_storage


@pytest.fixture
def runtime():
    """Keep the real storage functions wired through their live dependencies."""
    rt = SimpleNamespace(
        Path=Path,
        re=re,
        CONFIG={},
        get_cache_backup_path=lambda path: path + '.bak',
        validate_experiment_runs=lambda value, _source: value,
        parse_persisted_experiment_run_value=lambda value, _source: int(value),
    )
    rt.parse_result_storage_run_index = lambda *a: (run_storage.parse_result_storage_run_index(*a, _runtime=rt))
    rt.strip_cache_artifact_suffix = lambda filename: (run_storage.strip_cache_artifact_suffix(filename, _runtime=rt))
    rt.parse_cache_artifact_run_index = lambda *a: (run_storage.parse_cache_artifact_run_index(*a, _runtime=rt))
    return rt


def test_discovery_keeps_backup_and_lock_policies(tmp_path, runtime):
    legacy = tmp_path / 'results.csv'
    for name in (
        'results.csv.bak',
        'results_Run_3.csv',
        'results_Run_2.csv.bak',
        'results_Run_4.csv.lock',
        'other.csv',
        'results_Run_x.csv',
    ):
        (tmp_path / name).touch()
    runtime.get_cache_file_path = lambda *a, **kw: legacy
    rows = run_storage.discover_result_storage_files(legacy, _runtime=runtime)
    assert [(p.name, run, old) for p, run, old in rows] == [
        ('results.csv.bak', 1, True),
        ('results_Run_2.csv.bak', 2, False),
        ('results_Run_3.csv', 3, False),
    ]
    assert run_storage.discover_cache_artifact_run_numbers(
        'dataset',
        _runtime=runtime,
    ) == [1, 2, 3, 4]
    with pytest.raises(ValueError, match='does not match'):
        run_storage.parse_result_storage_run_index(
            'other.csv',
            legacy,
            _runtime=runtime,
        )


@pytest.mark.parametrize('existing', [False, True])
def test_legacy_migration_is_nondestructive(tmp_path, runtime, existing):
    legacy = tmp_path / 'results.csv'
    destination = tmp_path / 'results_Run_1.csv'
    legacy.write_bytes(b'header\nold\n')
    if existing:
        destination.write_bytes(b'header\nnew\n')
    runtime.os, runtime.shutil, runtime.tempfile = os, shutil, tempfile
    runtime.BackgroundColors = SimpleNamespace(GREEN='', CYAN='')
    runtime.Style = SimpleNamespace(RESET_ALL='')
    runtime.get_current_experiment_run = lambda _cfg: 1
    runtime.get_stacking_results_file_path = lambda _path, **kw: legacy if kw['legacy'] else destination
    runtime.sync_cache_file_data = lambda stream: stream.flush()
    runtime.replace_cache_file_atomically = Mock(side_effect=os.replace)
    runtime.remove_cache_temporary_file = lambda path: (
        Path(path).unlink(missing_ok=True) if path is not None else None
    )
    run_storage.migrate_legacy_final_results_file_for_run(
        'dataset',
        None,
        _runtime=runtime,
    )
    assert legacy.read_bytes() == b'header\nold\n'
    assert destination.read_bytes() == (b'header\nnew\n' if existing else legacy.read_bytes())
    assert runtime.replace_cache_file_atomically.call_count == int(not existing)
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize(
    'mode, automl_only',
    [
        ('both', False),
        ('combined_files', False),
        ('separate_files', True),
    ],
)
def test_path_dispatch_preserves_migration_and_mode_order(mode, automl_only):
    from utils.stacking import path_orchestration

    files = ['/data/first.csv', '/data/second.csv']
    config = {'execution': {'execution_mode': mode}, 'stacking': {'automl_only': automl_only}}
    rt = SimpleNamespace(
        CONFIG=config,
        os=os,
        verify_filepath_exists=lambda _path: True,
        BackgroundColors=SimpleNamespace(GREEN='', CYAN='', YELLOW='', BOLD=''),
        Style=SimpleNamespace(RESET_ALL=''),
        verbose_output=Mock(),
        determine_files_to_process=Mock(return_value=files),
        write_memory_phase_event=Mock(),
        migrate_experiment_result_files_for_startup=Mock(),
        execute_both_mode_pipeline=Mock(),
        execute_combined_files_mode_pipeline=Mock(),
        execute_binary_mode_pipeline=Mock(),
        report_stacking_execution_failure=Mock(),
    )
    path_orchestration.process_files_in_path('/data', 'dataset', config, _runtime=rt)
    assert rt.migrate_experiment_result_files_for_startup.call_count == int(not automl_only)
    selected = {
        'both': rt.execute_both_mode_pipeline,
        'combined_files': rt.execute_combined_files_mode_pipeline,
        'separate_files': rt.execute_binary_mode_pipeline,
    }[mode]
    selected.assert_called_once_with(files, 'dataset', config=config)
    assert (
        sum(
            mock.call_count
            for mock in (
                rt.execute_both_mode_pipeline,
                rt.execute_combined_files_mode_pipeline,
                rt.execute_binary_mode_pipeline,
            )
        )
        == 1
    )
    assert [call.args[0] for call in rt.write_memory_phase_event.call_args_list] == [
        'before_combined_file_discovery',
        'after_combined_file_discovery',
    ]
