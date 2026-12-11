"""Small real-data regression tests for the versioned HPO contract."""

from typing import Any

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from utils.hpo_features import (
    ARTIFACTS,
    PROTOCOL,
    file_digest,
    normalize_explicit,
    normalize_strategies,
    prepare_dataset,
    resolve_representation,
)
from utils.hpo_search import predict_raw, run_search
from utils.hpo_stacking import (
    select_scoped_rows,
    read_rows,
    active_context,
    parameter_sources,
    result_sources,
    audited_pca_count,
)
from utils.stacking.planning import build_evaluation_plan, models_for_feature


@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(42)
    y = np.tile([0, 1], 100)
    frame = pd.DataFrame(
        {
            'A': y * 10 + rng.normal(size=200),
            'B': rng.normal(size=200),
            'C': rng.normal(size=200),
            'Flow ID': np.arange(200),
            'Label': y,
        }
    )
    path = tmp_path / 'sample.csv'
    frame.to_csv(path, index=False)
    return prepare_dataset(path), frame


def artifact(dataset, mode):
    path = dataset.path.parent / 'Feature_Analysis' / ARTIFACTS[mode]
    path.parent.mkdir(parents=True, exist_ok=True)
    row_sets: dict[str, dict[str, Any]] = {
        'ga': {'run_index': ['best'], 'best_features': ['["B","A"]']},
        'rfe': {'top_features': ['["B","A"]']},
        'extra_trees': {
            'feature_name': ['A', 'B', 'C'],
            'selected': [True, True, False],
            'importance_rank': [2, 1, 3],
            'extra_trees_importance': [0.3, 0.6, 0.1],
        },
        'pca': {'n_components': [1, 2, 3]},
    }
    rows = row_sets[mode]
    pd.DataFrame(rows).to_csv(path, index=False)
    proof = {
        'version': 1,
        'strategy': mode,
        'artifact_sha256': file_digest(path),
        'dataset_sha256': dataset.identity['source_sha256'],
        'scope': 'separate_files',
        'logical_source': dataset.identity['logical_source'],
        'train_rows_sha256': dataset.identity['train_rows_sha256'],
        'predictors': list(dataset.X),
        'classes': dataset.identity['classes'],
        'protocol': PROTOCOL,
        'held_out_test_used': False,
        'method_parameters': {},
        'selection_description': 'synthetic fixture',
    }
    proof.update({'n_components': 2} if mode == 'pca' else {'selected_features': ['B', 'A']})
    sidecar = path.with_suffix(path.suffix + '.hpo-provenance.json')
    sidecar.write_text(json.dumps(proof))
    return path, sidecar


def metrics(model, y, pred, X):
    return {'f1_score': f1_score(y, pred, average='weighted')}


def search(dataset, rep, *, grid=None, parallel=False, skip=False, log=None):
    base = dataset.path.parent
    return run_search(
        dataset,
        rep,
        'Decision Tree',
        DecisionTreeClassifier(random_state=42),
        grid or [{'max_depth': 1}, {'max_depth': 2}],
        metrics,
        base / 'cache',
        base / 'models',
        base / 'Hyperparameter_Optimization' / 'Hyperparameter_Optimization_Results.csv',
        'fixture',
        n_jobs=2,
        parallel_trials=parallel,
        skip_existing=skip,
        progress=(log or []).append if log is None else log.append,
    )


def test_strategies_and_leakage(data):
    dataset, _ = data
    assert normalize_strategies(' FULL,extra-trees,extratrees,GA ') == ['full', 'extra_trees', 'ga']
    assert normalize_explicit('["B","A"]') == ['B', 'A']
    for invalid in ['', 'full,', 'unknown']:
        with pytest.raises(ValueError):
            normalize_strategies(invalid)
    with pytest.raises(ValueError):
        normalize_explicit(['A', ' A '])
    for mode in ARTIFACTS:
        artifact(dataset, mode)
    assert resolve_representation(dataset, 'full').inputs == ('A', 'B', 'C')
    assert resolve_representation(dataset, 'explicit', ['C', 'A']).inputs == ('C', 'A')
    for mode in ['ga', 'rfe', 'extra_trees']:
        assert resolve_representation(dataset, mode).inputs == ('B', 'A')
    assert resolve_representation(dataset, 'pca').outputs == ('PC1', 'PC2')
    for invalid_features in [['Label'], ['Flow ID'], ['missing']]:
        with pytest.raises(ValueError):
            resolve_representation(dataset, 'explicit', invalid_features)
    path, sidecar = artifact(dataset, 'ga')
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='Provenance'):
        resolve_representation(dataset, 'ga')
    sidecar.unlink()
    with pytest.raises(ValueError, match='audited'):
        resolve_representation(dataset, 'ga')
    assert resolve_representation(dataset, 'full').inputs == ('A', 'B', 'C')
    again = prepare_dataset(dataset.path)
    assert dataset.identity == again.identity
    assert not set(dataset.train) & set(dataset.test)
    for a, b in dataset.folds:
        assert not set(a) & set(b)
        assert not set(dataset.sample[a]) & set(dataset.test)


def test_recovery_parallel_export_and_exact_consumer(data, monkeypatch):
    dataset, frame = data
    monkeypatch.setattr('utils.hpo_search.available_jobs', lambda n: 2)
    full = resolve_representation(dataset, 'full')
    explicit = resolve_representation(dataset, 'explicit', ['B', 'C'])
    first = search(dataset, full)
    log: list[Any] = []
    second = search(dataset, explicit, parallel=True, log=log)
    assert first['experiment_id'] != second['experiment_id']
    assert any('trial workers=2' in s for s in log), log
    cache = dataset.path.parent / 'cache' / first['experiment_id']
    (cache / '000001.json').unlink()
    replay = search(dataset, full)
    assert replay['best_params'] == first['best_params']
    bundle_path = dataset.path.parent / 'models' / first['experiment_id'] / 'pipeline.joblib'
    before = file_digest(bundle_path)
    log = []
    replay = search(dataset, full, skip=True, log=log)
    assert any('recovered 2/2' in s for s in log)
    assert file_digest(bundle_path) == before
    bundle = joblib.load(bundle_path)
    assert np.array_equal(predict_raw(bundle, frame), bundle['pipeline'].predict(frame[['A', 'B', 'C']]))
    config = {'stacking': {'combined_files_evaluation': False}}
    rows = read_rows(dataset.path, config)
    models, params, times, ids = select_scoped_rows(
        dataset.path,
        frame,
        ['A', 'B', 'C'],
        {'Full Features': ['A', 'B', 'C'], 'Explicit Features': ['B', 'C']},
        rows,
        config,
        {'Decision Tree': DecisionTreeClassifier(random_state=42)},
    )
    assert set(models) == {'Full Features', 'Explicit Features'}
    assert ids['Full Features']['Decision Tree'] == first['experiment_id']
    assert ids['Explicit Features']['Decision Tree'] == second['experiment_id']
    assert times['Full Features']['Decision Tree'] == float(first['elapsed_time_s'])
    wrong = select_scoped_rows(
        dataset.path,
        frame,
        ['A', 'B', 'C'],
        {'Explicit Features': ['A', 'C']},
        rows,
        config,
        {'Decision Tree': DecisionTreeClassifier(random_state=42)},
    )
    assert wrong[0] == {}
    with pytest.raises(ValueError, match='combined'):
        select_scoped_rows(
            dataset.path, frame, ['A', 'B', 'C'], {}, rows, {'stacking': {'combined_files_evaluation': True}}, {}
        )


def test_pca_pipeline_and_grid_identity(data):
    dataset, frame = data
    artifact(dataset, 'pca')
    rep = resolve_representation(dataset, 'pca')
    row = search(dataset, rep)
    bundle = joblib.load(dataset.path.parent / 'models' / row['experiment_id'] / 'pipeline.joblib')
    scaler = bundle['pipeline']['scaler']
    assert np.allclose(scaler.mean_, dataset.X.iloc[dataset.train].mean().to_numpy())
    assert bundle['pipeline']['pca'].n_components_ == 2
    assert len(predict_raw(bundle, frame)) == len(frame)
    changed = search(dataset, rep, grid=[{'max_depth': 3}])
    assert row['experiment_id'] != changed['experiment_id']
    assert prepare_dataset(dataset.path, 0.5).identity != dataset.identity


def test_failure_does_not_publish(data):
    dataset, _ = data
    rep = resolve_representation(dataset, 'full')
    with pytest.raises(RuntimeError, match='failed trials'):
        search(dataset, rep, grid=[{'max_depth': -1}, {'max_depth': 1}])
    assert (
        not (dataset.path.parent / 'Hyperparameter_Optimization')
        .joinpath('Hyperparameter_Optimization_Results.csv')
        .exists()
    )
    assert list((dataset.path.parent / 'cache').glob('*/000001.json'))


def test_help_is_dependency_free_and_config_defaults():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, '-S', str(root / 'hyperparameters_optimization.py'), '--help'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert '--feature-sets' in result.stdout and '--explicit-features' in result.stdout
    import yaml

    for name in ['config.yaml', 'config.yaml.example']:
        cfg = yaml.safe_load((root / name).read_text())
        assert cfg['hyperparameters_optimization']['feature_sets'] == ['full']
        assert cfg['stacking']['hpo_artifact_policy'] == 'exact_or_single'


def test_unique_fallback_and_provenance_for_all_scheduled_modes(data):
    dataset, frame = data
    row = search(dataset, resolve_representation(dataset, 'full'), grid=[{'max_depth': 2}])
    config: dict[str, Any] = {'stacking': {'combined_files_evaluation': False}}
    prototypes = {'Decision Tree': DecisionTreeClassifier(random_state=42)}
    # The source is not even scheduled: use only parameters, never its matrix.
    targets = {
        'GA Features': ['A', 'B'],
        'RFE Features': ['C'],
        'PCA Components': ['PC1', 'PC2'],
        'Extra Trees Features': ['B', 'C'],
        'Explicit Features': ['C', 'A'],
    }
    rows = read_rows(dataset.path, config)
    models, params, times, ids = select_scoped_rows(
        dataset.path, frame, ['A', 'B', 'C'], targets, rows, config, prototypes
    )
    assert set(models) == set(targets)
    for target in targets:
        assert params[target]['Decision Tree']['max_depth'] == 2
        assert times[target]['Decision Tree'] == float(row['elapsed_time_s'])
        assert ids[target]['Decision Tree'] == row['experiment_id']
    assert models['GA Features']['Decision Tree'] is not models['RFE Features']['Decision Tree']
    assert prototypes['Decision Tree'].get_params()['max_depth'] is None
    config['stacking']['hpo_sources_by_feature'] = parameter_sources(ids, rows)
    source = json.loads(result_sources(config, 'GA Features', 'Decision Tree', True))['Decision Tree']
    assert source == {
        'experiment_id': row['experiment_id'],
        'source_feature_set': 'Full Features',
        'source_ordered_features': ['A', 'B', 'C'],
        'selection': 'fallback',
    }
    assert json.loads(result_sources(config, 'GA Features', 'StackingClassifier', True))['Decision Tree'] == source
    assert result_sources(config, 'GA Features', 'Decision Tree', False) is None
    scoped = {'__hpo_by_feature__': models}
    plan = build_evaluation_plan(
        [(False, prototypes, {}), (True, scoped, {'__hpo_by_feature__': params})], [None, 0.25], list(targets), True
    )
    for target in targets:
        assert (target, True, None, 'Decision Tree') in plan
        assert (target, True, 0.25, 'StackingClassifier') in plan
        assert models_for_feature(scoped, target)['Decision Tree'].get_params()['max_depth'] == 2
    assert audited_pca_count(dataset.path, frame, ['A', 'B', 'C'], rows, config, prototypes) is None
    transfer_context = active_context(dataset.path, config, rows)
    config['stacking']['hpo_artifact_policy'] = 'exact'
    assert select_scoped_rows(dataset.path, frame, ['A', 'B', 'C'], targets, rows, config, prototypes)[0] == {}
    exact_context = active_context(dataset.path, config, rows)
    assert exact_context != transfer_context
    config['stacking']['methods'] = {'feature_selection': False}
    assert active_context(dataset.path, config, rows) != exact_context


def test_exact_priority_and_ambiguous_fallback(data):
    dataset, frame = data
    config: dict[str, Any] = {'stacking': {'combined_files_evaluation': False}}
    model = {'Decision Tree': DecisionTreeClassifier(random_state=42)}
    full = search(dataset, resolve_representation(dataset, 'full'), grid=[{'max_depth': 1}])
    artifact(dataset, 'ga')
    ga = search(dataset, resolve_representation(dataset, 'ga'), grid=[{'max_depth': 3}])
    rows = read_rows(dataset.path, config)
    targets = {'Full Features': ['A', 'B', 'C'], 'GA Features': ['B', 'A'], 'RFE Features': ['C']}
    for ordered_rows in (rows, list(reversed(rows))):
        _, params, _, ids = select_scoped_rows(
            dataset.path, frame, ['A', 'B', 'C'], targets, ordered_rows, config, model
        )
        assert set(params) == {'Full Features', 'GA Features'}
        assert params['Full Features']['Decision Tree']['max_depth'] == 1
        assert params['GA Features']['Decision Tree']['max_depth'] == 3
        assert ids['GA Features']['Decision Tree'] == ga['experiment_id']
    # Explicit experiment allowlist resolves ambiguity without comparing test scores.
    config['stacking']['hpo_experiment_ids'] = [ga['experiment_id']]
    _, params, _, ids = select_scoped_rows(dataset.path, frame, ['A', 'B', 'C'], targets, rows, config, model)
    assert set(params) == set(targets) and all(v['Decision Tree'] == ga['experiment_id'] for v in ids.values())
    # Never claim same-method but different ordered columns as exact or cross-method fallback.
    assert not select_scoped_rows(
        dataset.path, frame, ['A', 'B', 'C'], {'GA Features': ['A', 'B']}, rows, config, model
    )[0]
    # Stale source evidence is not transferable.
    path = dataset.path.parent / 'Feature_Analysis' / ARTIFACTS['ga']
    path.write_text(path.read_text() + '\n')
    assert not select_scoped_rows(dataset.path, frame, ['A', 'B', 'C'], targets, rows, config, model)[0]
    config['stacking']['hpo_experiment_ids'] = [full['experiment_id']]
    config['evaluation'] = {'random_state': 43}
    assert not select_scoped_rows(dataset.path, frame, ['A', 'B', 'C'], targets, rows, config, model)[0]
    config['evaluation'] = {'test_size': 0.3}
    assert not select_scoped_rows(dataset.path, frame, ['A', 'B', 'C'], targets, rows, config, model)[0]


def test_multiple_grids_and_other_classifiers_do_not_supply_ambiguous_fallback(data):
    dataset, frame = data
    rep = resolve_representation(dataset, 'full')
    first = search(dataset, rep, grid=[{'max_depth': 1}])
    search(dataset, rep, grid=[{'max_depth': 2}])
    config: dict[str, Any] = {'stacking': {'combined_files_evaluation': False}}
    model = {'Decision Tree': DecisionTreeClassifier(random_state=42)}
    rows = read_rows(dataset.path, config)
    with pytest.raises(ValueError, match='Ambiguous exact'):
        select_scoped_rows(
            dataset.path, frame, ['A', 'B', 'C'], {'Full Features': ['A', 'B', 'C']}, rows, config, model
        )
    assert not select_scoped_rows(dataset.path, frame, ['A', 'B', 'C'], {'GA Features': ['A']}, rows, config, model)[0]
    config['stacking']['hpo_experiment_ids'] = [first['experiment_id']]
    assert not select_scoped_rows(
        dataset.path,
        frame,
        ['A', 'B', 'C'],
        {'GA Features': ['A']},
        rows,
        config,
        {'Other classifier': model['Decision Tree']},
    )[0]
    # Even a same-name file with different content must never be used as fallback.
    frame.loc[0, 'A'] += 1
    frame.to_csv(dataset.path, index=False)
    assert not select_scoped_rows(dataset.path, frame, ['A', 'B', 'C'], {'GA Features': ['A']}, rows, config, model)[0]


def test_legacy_single_source_transfer_and_ambiguity(data):
    from utils.hpo_stacking import read_legacy_rows, scope_legacy_models, legacy_context

    dataset, _ = data
    path = dataset.path.parent / 'Classifiers_Hyperparameters' / 'Hyperparameter_Optimization_Results.csv'
    path.parent.mkdir()
    row = {
        'base_csv': dataset.path.name,
        'dataset_path': str(dataset.path.parent),
        'model': 'Decision Tree',
        'feature_selection_method': 'Genetic Algorithm',
        'best_params': '{"max_depth": 3}',
        'elapsed_time_s': '1.25',
    }
    config = {'stacking': {'combined_files_evaluation': False, 'hpo_artifact_policy': 'legacy_single'}}

    def match(frame, file, config):
        return frame[frame['dataset_path'] == str(Path(file).parent)]

    pd.DataFrame([row, dict(row, experiment_id='modern'), dict(row, dataset_path='/other')]).to_csv(path, index=False)
    selected_path, rows, source = read_legacy_rows(dataset.path, config, match)
    assert selected_path == path and len(rows) == 1 and source == 'GA Features'
    sources = {'Decision Tree': {'source_feature_set': source, 'experiment_id': None, 'elapsed_time_s': 1.25}}
    models = {'Decision Tree': DecisionTreeClassifier(max_depth=3)}
    params = {'Decision Tree': {'max_depth': 3}}
    scoped, applied, times, metadata = scope_legacy_models(
        {'Full Features': ['A', 'B', 'C'], 'GA Features': ['B', 'A']}, models, params, sources
    )
    assert scoped['Full Features']['Decision Tree'] is not models['Decision Tree']
    assert applied['Full Features']['Decision Tree'] == params['Decision Tree']
    assert times['Full Features']['Decision Tree'] == 1.25
    assert metadata['Full Features']['Decision Tree']['selection'] == 'legacy_fallback'
    assert metadata['GA Features']['Decision Tree']['selection'] == 'legacy_same_method'
    first = legacy_context(dataset.path, config, sources)
    sources['Decision Tree']['elapsed_time_s'] = 2.5
    assert legacy_context(dataset.path, config, sources) != first
    pd.DataFrame([row, dict(row, model='Random Forest', feature_selection_method='Full Features')]).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError, match='one recognized source'):
        read_legacy_rows(dataset.path, config, match)
    pd.DataFrame([row, dict(row, model='decision-tree')]).to_csv(path, index=False)
    with pytest.raises(ValueError, match='Ambiguous legacy'):
        read_legacy_rows(dataset.path, config, match)
    config['stacking']['combined_files_evaluation'] = True
    assert not read_legacy_rows(dataset.path, config, match)[1]
    config['stacking']['combined_files_evaluation'] = False
    config['stacking']['hpo_results_path'] = 'missing.csv'
    assert not read_legacy_rows(dataset.path, config, match)[1]


def test_width_specific_parameters_are_not_transferred():
    from utils.hpo_stacking import transferable_parameters

    assert transferable_parameters({'max_features': 'sqrt'}, 1)
    assert transferable_parameters({'max_features': 1, 'monotonic_cst': None}, 1)
    assert not transferable_parameters({'max_features': 2}, 1)
    assert not transferable_parameters({'monotonic_cst': np.array([0, 1])}, 2)


def test_hardware_provenance_survives_cross_host_resume(data, monkeypatch):
    dataset, _ = data
    representation = resolve_representation(dataset, 'full')
    monkeypatch.setattr('utils.hpo_search.current_hardware', lambda: 'host A')
    initial = search(dataset, representation, grid=[{'max_depth': 1}])
    assert initial['Hardware'] == 'host A'
    path = dataset.path.parent / 'cache' / initial['experiment_id'] / '000000.json'
    assert json.loads(path.read_text())['Hardware'] == 'host A'
    monkeypatch.setattr('utils.hpo_search.current_hardware', lambda: 'host B')
    recovered = search(dataset, representation, grid=[{'max_depth': 1}], skip=True)
    assert recovered['Hardware'] == 'host A'
    record = json.loads(path.read_text())
    del record['Hardware']
    path.write_text(json.dumps(record))
    legacy = search(dataset, representation, grid=[{'max_depth': 1}], skip=True)
    assert legacy['Hardware'] == 'host A'
    results = dataset.path.parent / 'Hyperparameter_Optimization' / 'Hyperparameter_Optimization_Results.csv'
    results.unlink()
    unknown = search(dataset, representation, grid=[{'max_depth': 1}], skip=True)
    assert unknown['Hardware'] is None


def test_modern_file_hpo_transfers_to_same_combined_dataset_with_existing_validation(data):
    from utils.stacking.dataset_hpo import build_models

    dataset, _ = data
    representation = resolve_representation(dataset, 'full')
    search(dataset, representation, grid=[{'max_depth': 2}])
    config: dict[str, Any] = {'stacking': {'combined_files_evaluation': True}}
    models = {'Decision Tree': DecisionTreeClassifier(random_state=42)}
    selected, _ = build_models(dataset.path.parent, config, models, {'Full Features': ['A', 'B', 'C']})
    assert selected['__hpo_by_feature__']['Full Features']['Decision Tree'].max_depth == 2
    assert (
        config['stacking']['hpo_sources_by_feature']['Full Features']['Decision Tree']['source_scope']
        == 'separate_files'
    )
    path = dataset.path.parent / 'Hyperparameter_Optimization/Hyperparameter_Optimization_Results.csv'
    frame = pd.read_csv(path)
    frame['cv_protocol'] = 'incompatible'
    frame.to_csv(path, index=False)
    assert not build_models(dataset.path.parent, config, models, {'Full Features': ['A', 'B', 'C']})[0]
