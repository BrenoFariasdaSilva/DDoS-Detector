"""Lossless legacy cache conversion, configuration identity and rollback regressions."""

from pathlib import Path
from unittest import mock
import csv
import io
import json
import subprocess
import sys

import pandas as pd
import pytest

from utils.stacking.cache_runtime import CacheRuntime, default_config
from utils.stacking import cache_migration as migration, canonical_cache
from utils.stacking.cache_identity import result_variant, select_result


def row(run=1, *, mode="original_only", name="KNN"):
    return {
        "experiment_id": "historical-fixture",
        "experiment_run": run,
        "experiment_mode": mode,
        "execution_mode": "combined_files",
        "data_source": "Original" if mode == "original_only" else "TrainingAugmented@25%_CombinedFiles",
        "dataset": "Datasets/Fixture/",
        "attack_types_combined": json.dumps(["A", "B"]),
        "augmentation_ratio": 0.0 if mode == "original_only" else 0.25,
        "feature_selection_enabled": False,
        "hyperparameters_enabled": False,
        "data_augmentation_enabled": mode != "original_only",
        "hyperparameter_mode": "Default Hyperparameters",
        "feature_set": "Full Features",
        "classifier_type": "Individual",
        "model_name": name,
        "model": "KNeighborsClassifier",
        "n_features": 2,
        "n_samples_train": 10,
        "n_samples_test": 2,
        "accuracy": 0.75,
        "precision": 0.8,
        "recall": 0.7,
        "f1_score": 0.74,
        "macro_f1_score": 0.73,
        "per_class_f1_scores": json.dumps(
            [{"class_label": "A", "f1_score": 0.8}, {"class_label": "B", "f1_score": 0.66}]
        ),
        "fpr": 0.2,
        "fnr": 0.3,
        "elapsed_time_s": 12.12345678912345,
        "training_time_s": 9.123456789,
        "inference_time_s": 0.123456789,
        "preprocessing_time_s": 1.25,
        "feature_selection_time_s": 0.0,
        "hyperparameter_optimization_time_s": 0.0,
        "cv_method": "StratifiedKFold(n_splits=10)",
        "features_list": '["a", "b"]',
        "hyperparameters": '{"n_neighbors": 5}',
        "rfe_ranking": '[1, 2]',
        "Hardware": "historical hardware",
    }


@pytest.fixture
def cache(tmp_path):
    dataset = tmp_path / 'dataset'
    dataset.mkdir()
    config = default_config()
    runtime = CacheRuntime(config)
    path = canonical_cache.cache_path(str(dataset), config, runtime)
    path.parent.mkdir(parents=True)
    return dataset, config, runtime, path


def write(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.read_bytes()


def snapshot(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob('*') if p.is_file()}


def test_conversion_preview_apply_verify_idempotence_and_exact_rollback(cache):
    dataset, config, runtime, path = cache
    first = dict(row(), cache_provenance='{"status":"migrated"}', cache_schema_version=2)
    duplicate = dict(first, cache_provenance='{"status":"legacy_trusted"}')
    original = write(path, [first, duplicate])
    backup = Path(str(path) + '.bak')
    backup.write_bytes(original)
    before = snapshot(dataset)
    report = migration.migrate_dataset(str(dataset), config, runtime=runtime)
    assert report['summary']['unique_records'] == 1
    assert report['summary']['migration_required']
    assert before == snapshot(dataset)
    applied = migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert path.read_bytes() == backup.read_bytes()
    assert len(pd.read_csv(path)) == 1
    assert not set(pd.read_csv(path).columns) & {'cache_provenance', 'cache_schema_version', 'hpo_parameter_sources'}
    # Exact source strings survive (legacy metric names are only renamed).
    original_row = next(csv.DictReader(io.StringIO(original.decode())))
    converted = next(csv.DictReader(io.StringIO(path.read_text())))
    for field in ('accuracy', 'elapsed_time_s', 'training_time_s', 'inference_time_s', 'hyperparameters'):
        assert original_row[field] == converted[field]
    stable = snapshot(dataset)
    for mode in ('apply', 'verify'):
        repeated = migration.migrate_dataset(str(dataset), config, mode=mode, runtime=runtime)
        assert not repeated['summary']['migration_required']
        assert not repeated['backup_directory']
    assert snapshot(dataset) == stable
    directory = Path(applied['backup_directory'])
    manifest = json.loads((directory / 'manifest.json').read_text())
    assert [f['rows'] for f in manifest['files']] == [2, 2]
    assert all(len(f['sha256']) == 64 for f in manifest['files'])
    migration.rollback(directory)
    assert path.read_bytes() == backup.read_bytes() == original


@pytest.mark.parametrize(
    'field,value', [('accuracy', 0.33), ('elapsed_time_s', 99), ('training_time_s', 88), ('inference_time_s', 77)]
)
def test_conflicts_are_archived_without_touching_original_files(cache, field, value):
    dataset, config, runtime, path = cache
    original = write(path, [row(), dict(row(), **{field: value})])
    report = migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert report['summary']['conflicts'] == 1
    assert path.read_bytes() == original
    archive = Path(report['backup_directory']) / 'conflicts-run-1.csv'
    assert len(pd.read_csv(archive)) == 2
    assert not canonical_cache.reconcile(str(dataset), config, runtime)


def test_scientific_configuration_variants_cannot_collide(cache):
    _, _, _, _ = cache
    base = dict(row(), experiment_seed=42)
    variants = [
        dict(base, **change)
        for change in (
            {'dataset': 'another/dataset'},
            {'experiment_run': 2},
            {'experiment_seed': 43},
            {'model_name': 'Random Forest'},
            {'features_list': '["b", "a"]'},
            {'augmentation_ratio': 0.5, 'experiment_mode': 'original_training_augmented_training'},
            {'hyperparameters': '{"n_neighbors": 7}'},
            {'hyperparameters_enabled': True, 'hyperparameter_mode': 'Optimized Hyperparameters'},
        )
    ]
    runtime = CacheRuntime()
    keys = [(runtime.build_cache_identity_from_row(r), result_variant(r)[:-1]) for r in [base, *variants]]
    assert len(set(keys)) == len(keys)


def test_missing_or_malformed_removed_metadata_never_gates_recovery(cache):
    dataset, config, runtime, path = cache
    saved = dict(row(), dataset=str(dataset), cache_provenance='{broken', hpo_parameter_sources='{broken')
    write(path, [saved])
    recovered = canonical_cache.reconcile(str(dataset), config, runtime)
    assert len(recovered) == 1
    assert not any('cache_provenance' in entry for entry in recovered.values())
    before = snapshot(dataset)
    assert len(canonical_cache.reconcile(str(dataset), config, runtime)) == 1
    assert before == snapshot(dataset)


def test_explicit_saved_seed_contradiction_prevents_match(cache):
    dataset, config, runtime, path = cache
    write(path, [dict(row(), dataset=str(dataset), seed=99)])
    recovered = canonical_cache.reconcile(str(dataset), config, runtime)
    key, saved = next(iter(recovered.items()))
    task = {
        'classifier_name': 'KNN',
        'dataset': str(dataset),
        'experiment_run': 1,
        'expected_n_features': 2,
        'expected_feature_names': ['a', 'b'],
    }
    assert saved['experiment_seed'] == 99
    assert select_result(recovered, key[:8], task) is None
    task['experiment_seed'] = 99
    assert select_result(recovered, key[:8], task) is saved


def test_conversion_refuses_active_csv_writer(cache):
    import fcntl

    dataset, config, runtime, path = cache
    original = write(path, [dict(row(), cache_provenance='{}')])
    with open(str(path) + '.lock', 'a+b') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match='Active cache writer'):
            migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert path.read_bytes() == original
    assert not (path.parent.parent / 'Legacy_Cache_Backups').exists()


def test_mid_publication_failure_restores_all_original_bytes(cache):
    dataset, config, runtime, path = cache
    original = write(path, [dict(row(), cache_provenance='{}')])
    backup = Path(str(path) + '.bak')
    backup.write_bytes(original)
    real = migration._write
    failed = False

    def fail_once(destination, data):
        nonlocal failed
        if str(destination) == str(backup) and not failed:
            failed = True
            raise OSError('injected replacement failure')
        return real(destination, data)

    with mock.patch.object(migration, '_write', side_effect=fail_once):
        with pytest.raises(OSError, match='injected'):
            migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert path.read_bytes() == backup.read_bytes() == original
    assert list((path.parent.parent / 'Legacy_Cache_Backups').glob('*/manifest.json'))


def test_converter_detects_changed_inputs_before_any_replace(cache):
    dataset, config, runtime, path = cache
    write(path, [dict(row(), cache_provenance='{}')])
    from contextlib import contextmanager

    @contextmanager
    def changed(paths):
        path.write_bytes(path.read_bytes() + b'\n')
        yield

    with (
        mock.patch.object(migration, 'writer_guard', changed),
        pytest.raises(RuntimeError, match='changed since preview'),
    ):
        migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)


def test_invalid_scientific_rows_are_not_destroyed(cache):
    dataset, config, runtime, path = cache
    original = write(path, [row(), dict(row(), accuracy=9)])
    with pytest.raises(ValueError, match='invalid result rows'):
        migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert path.read_bytes() == original


def test_backup_only_and_old_namespace_results_consolidate_into_one_pair(cache):
    dataset, config, runtime, path = cache
    old = path.parent.parent / 'Synthetic-v1-old' / path.parent.name / path.name
    old.parent.mkdir(parents=True)
    original = write(old, [row()])
    report = migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert path.is_file() and Path(str(path) + '.bak').read_bytes() == path.read_bytes()
    assert not old.exists()
    migration.rollback(report['backup_directory'])
    assert old.read_bytes() == original
    assert not path.exists()


def test_cli_standalone_preview_and_expected_counts_gate_mutation(cache, tmp_path):
    dataset, config, runtime, path = cache
    write(path, [dict(row(), cache_provenance='{}')])
    config_file = tmp_path / 'config.yaml'
    config_file.write_text('{}')
    before = snapshot(dataset)
    args = [
        sys.executable,
        'migrate_stacking_cache.py',
        '--dataset-path',
        str(dataset),
        '--config',
        str(config_file),
        '--format',
        'json',
    ]
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)['summary']['unique_records'] == 1
    assert snapshot(dataset) == before
    failed = subprocess.run([*args, '--apply', '--expect-total', '470'], capture_output=True, text=True)
    assert failed.returncode == 2
    assert snapshot(dataset) == before


def test_converter_imports_do_not_load_training_modules():
    code = (
        "import sys; import utils.stacking.cache_migration; assert 'stacking' not in sys.modules; assert 'torch' not in"
        " sys.modules"
    )
    subprocess.run([sys.executable, '-W', 'error', '-c', code], check=True)


def test_equal_integer_and_float_timings_in_separate_snapshots_coalesce(cache):
    dataset, config, runtime, path = cache
    write(path, [dict(row(), elapsed_time_s=12, training_time_s=9)])
    write(Path(str(path) + '.bak'), [dict(row(), elapsed_time_s=12.0, training_time_s=9.0)])
    result = migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert result['summary']['conflicts'] == 0
    assert result['summary']['unique_records'] == 1


@pytest.mark.parametrize('extra', [{'precision': 0.1, 'weighted_precision': 0.9}, {'foreign_column': 'unknown'}])
def test_conversion_rejects_conflicting_aliases_and_unsupported_schema(cache, extra):
    dataset, config, runtime, path = cache
    before = write(path, [dict(row(), **extra)])
    with pytest.raises(ValueError):
        migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert path.read_bytes() == before


def test_new_source_appearing_during_admission_is_not_overwritten(cache):
    from contextlib import contextmanager

    dataset, config, runtime, path = cache
    original = write(path, [dict(row(), cache_provenance='{}')])
    backup = Path(str(path) + '.bak')

    @contextmanager
    def changed(paths):
        write(backup, [dict(row(name='Other'))])
        yield

    with (
        mock.patch.object(migration, 'writer_guard', changed),
        pytest.raises(RuntimeError, match='changed since preview'),
    ):
        migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert path.read_bytes() == original
    assert pd.read_csv(backup).loc[0, 'model_name'] == 'Other'
    assert not (path.parent.parent / 'Legacy_Cache_Backups').exists()


def test_default_discovery_preserves_namespace_only_later_runs(cache):
    dataset, config, runtime, path = cache
    second = canonical_cache.cache_path(str(dataset), config, runtime, experiment_run=2)
    old = path.parent.parent / 'Synthetic-v1-old' / path.parent.name / second.name
    old.parent.mkdir(parents=True)
    write(old, [row(run=2)])
    result = migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert [run['run'] for run in result['runs']] == [2]
    assert second.is_file()
    assert not old.exists()


def test_active_unregistered_experiment_process_blocks_conversion(cache):
    from types import SimpleNamespace

    dataset, config, runtime, path = cache
    original = write(path, [dict(row(), cache_provenance='{}')])
    process = SimpleNamespace(
        info={
            'pid': 999999999,
            'cwd': str(Path(migration.__file__).resolve().parents[2]),
            'cmdline': ['python', 'stacking.py'],
        }
    )
    with (
        mock.patch('psutil.process_iter', return_value=[process]),
        pytest.raises(RuntimeError, match='Active experiment writer'),
    ):
        migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    assert path.read_bytes() == original


def test_registered_unfinished_execution_blocks_conversion(cache, tmp_path):
    from contextlib import nullcontext

    dataset, config, runtime, path = cache
    original = write(path, [dict(row(), cache_provenance='{}')])
    registry = mock.Mock()
    registry.lock.return_value = nullcontext()
    with (
        mock.patch.object(migration.sys, 'platform', 'linux'),
        mock.patch('utils.boot_registry.host_identity', return_value='host'),
        mock.patch('utils.boot_registry.state_path', return_value=tmp_path),
        mock.patch('utils.boot_registry.bind_state_root'),
        mock.patch('utils.boot_registry.Registry', return_value=registry),
        mock.patch(
            'utils.boot_recovery.check_output_ownership',
            side_effect=ValueError('unfinished run fd295e8fd747493c8b8d112866024d8f'),
        ),
        pytest.raises(ValueError, match='unfinished run'),
    ):
        migration.migrate_dataset(str(dataset), config, mode='apply', runtime=runtime)
    registry.lock.assert_called_once_with('admission', blocking=False)
    assert path.read_bytes() == original


def test_plain_mapping_applies_the_same_cv_and_class_scope_checks(cache):
    dataset, config, runtime, path = cache
    write(path, [dict(row(), dataset=str(dataset))])
    loaded = canonical_cache.reconcile(str(dataset), config, runtime)
    key, saved = next(iter(loaded.items()))
    task = {
        'classifier_name': 'KNN',
        'dataset': str(dataset),
        'experiment_run': 1,
        'expected_n_features': 2,
        'expected_feature_names': ['a', 'b'],
    }
    assert select_result(dict(loaded), key[:8], task) is saved
    incompatible_cv = dict(saved, cv_method='LeaveOneOut')
    assert select_result({key: incompatible_cv}, key[:8], task) is None
    incompatible_classes = dict(saved, per_class_f1_scores='[{"class_label":"X","f1_score":0.8}]')
    assert select_result({key: incompatible_classes}, key[:8], task) is None


@pytest.mark.parametrize(
    'missing', ['accuracy', 'weighted_precision', 'weighted_recall', 'weighted_f1_score', 'fpr', 'fnr']
)
def test_plain_mapping_requires_complete_scientific_measurements(cache, missing):
    dataset, config, runtime, path = cache
    write(path, [dict(row(), dataset=str(dataset))])
    key, saved = next(iter(canonical_cache.reconcile(str(dataset), config, runtime).items()))
    task = {
        'classifier_name': 'KNN',
        'dataset': str(dataset),
        'experiment_run': 1,
        'expected_n_features': 2,
        'expected_feature_names': ['a', 'b'],
    }
    assert select_result({key: saved}, key[:8], task) is saved
    incomplete = {name: value for name, value in saved.items() if name != missing}
    assert select_result({key: incomplete}, key[:8], task) is None


@pytest.mark.parametrize('accuracy', [None, float('nan'), float('inf'), -0.1, 1.1])
def test_plain_mapping_rejects_invalid_scientific_measurements(cache, accuracy):
    dataset, config, runtime, path = cache
    write(path, [dict(row(), dataset=str(dataset))])
    key, saved = next(iter(canonical_cache.reconcile(str(dataset), config, runtime).items()))
    task = {
        'classifier_name': 'KNN',
        'dataset': str(dataset),
        'experiment_run': 1,
        'expected_n_features': 2,
        'expected_feature_names': ['a', 'b'],
    }
    assert select_result({key: dict(saved, accuracy=accuracy)}, key[:8], task) is None
