"""Small real-data regression tests for the versioned HPO contract."""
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

from utils.hpo_features import (ARTIFACTS, PROTOCOL, digest, file_digest, normalize_explicit,
                                normalize_strategies, prepare_dataset, resolve_representation)
from utils.hpo_search import experiment_identity, predict_raw, run_search
from utils.hpo_stacking import select_scoped_rows, read_rows


@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(42)
    y = np.tile([0, 1], 100)
    frame = pd.DataFrame({'A': y * 10 + rng.normal(size=200), 'B': rng.normal(size=200),
                          'C': rng.normal(size=200), 'Flow ID': np.arange(200), 'Label': y})
    path = tmp_path / 'sample.csv'
    frame.to_csv(path, index=False)
    return prepare_dataset(path), frame


def artifact(dataset, mode):
    path = dataset.path.parent / 'Feature_Analysis' / ARTIFACTS[mode]
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {'ga': {'run_index': ['best'], 'best_features': ['["B","A"]']},
            'rfe': {'top_features': ['["B","A"]']},
            'extra_trees': {'feature_name': ['A','B','C'], 'selected': [True,True,False],
                            'importance_rank': [2,1,3], 'extra_trees_importance': [.3,.6,.1]},
            'pca': {'n_components': [1,2,3]}}[mode]
    pd.DataFrame(rows).to_csv(path, index=False)
    proof = {'version': 1, 'strategy': mode, 'artifact_sha256': file_digest(path),
             'dataset_sha256': dataset.identity['source_sha256'], 'scope': 'separate_files',
             'logical_source': dataset.identity['logical_source'], 'train_rows_sha256': dataset.identity['train_rows_sha256'],
             'predictors': list(dataset.X), 'classes': dataset.identity['classes'], 'protocol': PROTOCOL,
             'held_out_test_used': False, 'method_parameters': {}, 'selection_description': 'synthetic fixture'}
    proof.update({'n_components': 2} if mode == 'pca' else {'selected_features': ['B','A']})
    sidecar = path.with_suffix(path.suffix + '.hpo-provenance.json')
    sidecar.write_text(json.dumps(proof))
    return path, sidecar


def metrics(model, y, pred, X):
    return {'f1_score': f1_score(y, pred, average='weighted')}


def search(dataset, rep, *, grid=None, parallel=False, skip=False, log=None):
    base = dataset.path.parent
    return run_search(dataset, rep, 'Decision Tree', DecisionTreeClassifier(random_state=42),
                      grid or [{'max_depth': 1}, {'max_depth': 2}], metrics,
                      base/'cache', base/'models', base/'Hyperparameter_Optimization'/'Hyperparameter_Optimization_Results.csv', 'fixture',
                      n_jobs=2, parallel_trials=parallel, skip_existing=skip, progress=(log or []).append if log is None else log.append)


def test_strategies_and_leakage(data):
    dataset, _ = data
    assert normalize_strategies(' FULL,extra-trees,extratrees,GA ') == ['full','extra_trees','ga']
    assert normalize_explicit('["B","A"]') == ['B','A']
    for invalid in ['', 'full,', 'unknown']:
        with pytest.raises(ValueError): normalize_strategies(invalid)
    with pytest.raises(ValueError): normalize_explicit(['A',' A '])
    for mode in ARTIFACTS:
        artifact(dataset, mode)
    assert resolve_representation(dataset, 'full').inputs == ('A','B','C')
    assert resolve_representation(dataset, 'explicit', ['C','A']).inputs == ('C','A')
    for mode in ['ga','rfe','extra_trees']:
        assert resolve_representation(dataset, mode).inputs == ('B','A')
    assert resolve_representation(dataset, 'pca').outputs == ('PC1','PC2')
    for invalid in [['Label'], ['Flow ID'], ['missing']]:
        with pytest.raises(ValueError): resolve_representation(dataset,'explicit',invalid)
    path, sidecar = artifact(dataset,'ga')
    path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError, match='Provenance'): resolve_representation(dataset,'ga')
    sidecar.unlink()
    with pytest.raises(ValueError, match='audited'): resolve_representation(dataset,'ga')
    assert resolve_representation(dataset,'full').inputs == ('A','B','C')
    again = prepare_dataset(dataset.path)
    assert dataset.identity == again.identity
    assert not set(dataset.train) & set(dataset.test)
    for a,b in dataset.folds:
        assert not set(a)&set(b)
        assert not set(dataset.sample[a]) & set(dataset.test)


def test_recovery_parallel_export_and_exact_consumer(data, monkeypatch):
    dataset, frame = data
    monkeypatch.setattr('utils.hpo_search.available_jobs', lambda n: 2)
    full = resolve_representation(dataset,'full')
    explicit = resolve_representation(dataset,'explicit',['B','C'])
    first = search(dataset, full)
    log = []
    second = search(dataset, explicit, parallel=True, log=log)
    assert first['experiment_id'] != second['experiment_id']
    assert any('trial workers=2' in s for s in log), log
    cache = dataset.path.parent/'cache'/first['experiment_id']
    (cache/'000001.json').unlink()
    replay = search(dataset, full)
    assert replay['best_params'] == first['best_params']
    bundle_path = dataset.path.parent/'models'/first['experiment_id']/'pipeline.joblib'
    before = file_digest(bundle_path)
    log = []
    replay = search(dataset, full, skip=True, log=log)
    assert any('recovered 2/2' in s for s in log)
    assert file_digest(bundle_path) == before
    bundle = joblib.load(bundle_path)
    assert np.array_equal(predict_raw(bundle, frame), bundle['pipeline'].predict(frame[['A','B','C']]))
    config = {'stacking': {'combined_files_evaluation': False}}
    rows = read_rows(dataset.path,config)
    models, params, times, ids = select_scoped_rows(dataset.path,frame,['A','B','C'],
        {'Full Features':['A','B','C'],'Explicit Features':['B','C']}, rows, config,
        {'Decision Tree': DecisionTreeClassifier(random_state=42)})
    assert set(models) == {'Full Features','Explicit Features'}
    assert ids['Full Features']['Decision Tree'] == first['experiment_id']
    assert ids['Explicit Features']['Decision Tree'] == second['experiment_id']
    assert times['Full Features']['Decision Tree'] == float(first['elapsed_time_s'])
    wrong = select_scoped_rows(dataset.path,frame,['A','B','C'], {'Explicit Features':['A','C']},rows,config,
        {'Decision Tree': DecisionTreeClassifier(random_state=42)})
    assert wrong[0] == {}
    with pytest.raises(ValueError, match='combined'):
        select_scoped_rows(dataset.path,frame,['A','B','C'],{},rows,{'stacking':{'combined_files_evaluation':True}}, {})


def test_pca_pipeline_and_grid_identity(data):
    dataset, frame = data
    artifact(dataset, 'pca')
    rep = resolve_representation(dataset,'pca')
    row = search(dataset,rep)
    bundle = joblib.load(dataset.path.parent/'models'/row['experiment_id']/'pipeline.joblib')
    scaler = bundle['pipeline']['scaler']
    assert np.allclose(scaler.mean_, dataset.X.iloc[dataset.train].mean().to_numpy())
    assert bundle['pipeline']['pca'].n_components_ == 2
    assert len(predict_raw(bundle, frame)) == len(frame)
    changed = search(dataset,rep,grid=[{'max_depth':3}])
    assert row['experiment_id'] != changed['experiment_id']
    assert prepare_dataset(dataset.path,.5).identity != dataset.identity


def test_failure_does_not_publish(data):
    dataset,_ = data
    rep = resolve_representation(dataset,'full')
    with pytest.raises(RuntimeError,match='failed trials'):
        search(dataset,rep,grid=[{'max_depth':-1},{'max_depth':1}])
    assert not (dataset.path.parent/'Hyperparameter_Optimization').joinpath('Hyperparameter_Optimization_Results.csv').exists()
    assert list((dataset.path.parent/'cache').glob('*/000001.json'))


def test_help_is_dependency_free_and_config_defaults():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable,'-S',str(root/'hyperparameters_optimization.py'),'--help'],capture_output=True,text=True,check=True)
    assert '--feature-sets' in result.stdout and '--explicit-features' in result.stdout
    import yaml
    for name in ['config.yaml','config.yaml.example']:
        cfg = yaml.safe_load((root/name).read_text())
        assert cfg['hyperparameters_optimization']['feature_sets'] == ['full']
        assert cfg['stacking']['hpo_artifact_policy'] == 'exact'
