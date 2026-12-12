"""Verify reporting policy, CLI maintenance routing and isolated failures."""

import argparse
import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from utils.stacking import cache_storage, cli_config, defaults

ROOT = Path(__file__).resolve().parents[1]


def parser():
    """Exercise the production option registration."""
    result = argparse.ArgumentParser()
    cli_config.register_pipeline_options(result, int, int)
    return result


def test_configuration_defaults_and_cli():
    config = defaults.get_default_stacking_config(HPO_DEFAULT_POLICY='policy')
    assert config['cache_statistics'] == {'enabled': True}
    for name in ('config.yaml', 'config.yaml.example'):
        assert yaml.safe_load((ROOT / name).read_text())['stacking']['cache_statistics'] == config['cache_statistics']
    assert parser().parse_args(['--cache-statistics-only']).cache_statistics_only
    assert not parser().parse_args([]).cache_statistics_only
    with pytest.raises(SystemExit):
        parser().parse_args(['--cache-statistics-only', '--prune-completed-models', 'apply'])


@pytest.mark.parametrize('bad', [None, [], {'enabled': 'false'}, {'other': True}])
def test_invalid_policy(bad):
    with pytest.raises(ValueError, match='cache_statistics'):
        cache_storage.statistics_enabled({'stacking': {'cache_statistics': bad}})


@pytest.mark.parametrize('enabled', [True, False])
def test_completion_report_failure_does_not_fail_training(monkeypatch, tmp_path, enabled, capsys):
    import os

    cache = tmp_path / 'cache.csv'
    cache.write_text('unchanged')
    calls = []

    def report(*args, **kwargs):
        calls.append(args)
        raise RuntimeError('graph failure')

    monkeypatch.setattr(cache_storage, 'refresh_dataset_statistics', report)
    runtime = SimpleNamespace(
        get_cache_file_path=lambda *a, **kw: str(cache),
        get_cache_backup_path=lambda path: path + '.bak',
        cache_file_lock=lambda *a, **kw: nullcontext(),
        os=os,
        BackgroundColors=SimpleNamespace(GREEN='', CYAN=''),
        Style=SimpleNamespace(RESET_ALL=''),
    )
    cache_storage.remove_cache_file(
        'dataset', {'stacking': {'cache_statistics': {'enabled': enabled}}}, _runtime=runtime
    )
    assert cache.read_text() == 'unchanged'
    assert len(calls) == int(enabled)
    assert ('graph failure' in capsys.readouterr().out) == enabled


def test_maintenance_branch_precedes_logger_and_main():
    tree = ast.parse((ROOT / 'stacking.py').read_text())
    lines = ast.unparse(tree.body[-1])
    assert lines.index('cache_storage.refresh_dataset_statistics') < lines.index('initialize_logger(config=config)')
    assert lines.index('cache_storage.refresh_dataset_statistics') < lines.index('main(config=config)')
    assert 'raise SystemExit(0)' in lines


def test_live_cli_requires_path(monkeypatch):
    pytest.importorskip('colorama')
    pytest.importorskip('arff')
    import sys
    import stacking

    monkeypatch.setattr(sys, 'argv', ['stacking.py', '--cache-statistics-only'])
    with pytest.raises(SystemExit) as exc:
        stacking.parse_cli_args()
    assert exc.value.code == 2


def test_live_cache_reader_and_shared_locks(tmp_path, monkeypatch):
    pytest.importorskip('colorama')
    pytest.importorskip('arff')
    import pandas as pd
    import stacking
    from utils.stacking.statistics_export import refresh_cache_statistics
    from utils.stacking.cache_schema import CACHE_COLUMNS, CACHE_SCHEMA_VERSION

    monkeypatch.setattr(stacking, 'send_exception_via_telegram', lambda *a, **kw: None)
    cache = tmp_path / 'Stacking' / 'Cache_Results'
    cache.mkdir(parents=True)
    config = stacking.get_default_config()
    for run in (1, 5):
        base = dict(
            experiment_run=run,
            cache_schema_version=CACHE_SCHEMA_VERSION,
            hyperparameters_enabled=False,
            hyperparameter_mode="Default Hyperparameters",
            feature_selection_enabled=False,
            data_augmentation_enabled=False,
            weighted_precision=0.8,
            weighted_recall=0.8,
            fpr=0.1,
            fnr=0.1,
            execution_mode='combined_files',
            data_source='Original Combined Files',
            experiment_mode='original_only',
            augmentation_ratio=0.0,
            dataset='dataset',
            attack_types_combined='["DDoS"]',
            feature_set='Full Features',
            model_name='Random Forest',
            model='RandomForestClassifier',
            classifier_type='Individual',
            n_features=2,
            n_samples_test=10,
            n_samples_train=40,
            accuracy=0.8,
            weighted_f1_score=0.8,
            cv_method='split',
            features_list='["x", "y"]',
            hyperparameters='{}',
            Hardware='test',
        )
        augmented = dict(
            base,
            data_source='TrainingAugmented@50%_CombinedFiles',
            data_augmentation_enabled=True,
            experiment_mode='original_training_augmented_training',
            augmentation_ratio=0.5,
            n_samples_train=60,
            accuracy=0.9,
            weighted_f1_score=0.9,
        )
        path = cache / f'CACHE-dataset_Run_{run}.csv'
        pd.DataFrame([base, augmented]).reindex(columns=list(CACHE_COLUMNS)).to_csv(path, index=False)
    before = {p.name: p.read_bytes() for p in cache.glob('*.csv')}
    result = refresh_cache_statistics(
        str(path),
        config,
        stacking.build_cache_identity_from_row,
        stacking.read_validated_cache_file,
        stacking.merge_valid_cache_snapshots,
        stacking.cache_file_lock,
    )
    assert result['rows'] == 4
    assert result['pairs']['Augmentation'] == 2
    assert {p.name: p.read_bytes() for p in cache.glob('*.csv')} == before
