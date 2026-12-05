"""Regression tests for shared estimator construction and HPO dispatch."""

from typing import Any

import pickle
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from classifiers import _gradient_training, catalog, knn
from classifiers.execution import fit_pipeline, hpo_owner_config, predict_estimator
from classifiers.hpo_catalog import grid_override, optional_models, validate_configuration
from utils.hpo_features import prepare_dataset, resolve_representation
from utils.hpo_search import run_search


def test_catalog_defaults_and_clone():
    pytest.importorskip('torch')
    config = {'evaluation': {'random_state': 18, 'n_jobs': 2}, 'models': {'random_forest': {'n_estimators': 23}}}
    models = catalog.stacking_prototypes(config)
    assert tuple(models) == catalog.STACKING_NAMES
    assert models['Random Forest'].n_estimators == 23
    assert models['Random Forest'].random_state == 18
    assert models['Random Forest'].n_jobs == 2
    for model in models.values():
        assert type(clone(model)) is type(model)
    assert type(models['ResNet18']).__module__ == 'resnet18'
    config['stacking'] = {'enabled_classifiers': ['Decision Tree', 'Extra Trees']}
    assert tuple(catalog.stacking_prototypes(config))[-2:] == ('Extra Trees', 'Decision Tree')


def test_hpo_policy_is_independent_and_explicit():
    source = {
        'stacking': {'knn_performance': {'native_threads': 0}},
        'hyperparameters_optimization': {'classifier_performance': {'knn_performance': {'native_threads': 2}}},
    }
    baseline = deepcopy(source)
    exclusive = hpo_owner_config(source, exclusive=True)
    shared = hpo_owner_config(source, exclusive=False)
    assert exclusive['evaluation']['n_jobs'] == 1
    assert shared['evaluation']['n_jobs'] == 2
    assert exclusive['stacking']['knn_performance']['native_threads'] == 2
    assert source == baseline
    assert optional_models([], {}, 1) == {}
    with pytest.raises(ValueError, match='Unsupported'):
        validate_configuration({'hyperparameters_optimization': {'search_grids': {'typo': {}}}})
    model, default = knn.hpo_config(1)
    override = {'hyperparameters_optimization': {'search_grids': {'KNN': {'n_neighbors': [3]}}}}
    assert grid_override('KNN', model, default, override) == {'n_neighbors': [3]}
    assert grid_override('KNN', model, default, {}) == default
    override['hyperparameters_optimization']['search_grids']['KNN'] = {'n_jobs': [2]}
    with pytest.raises(ValueError, match='unsupported'):
        grid_override('KNN', model, default, override)


def test_legacy_kernel_imports_and_pipeline_exactness():
    from utils.stacking import gradient_training as legacy

    assert legacy is _gradient_training
    if not legacy._supported():
        pytest.skip('unsupported sklearn private contract')
    rng = np.random.default_rng(18)
    X = rng.normal(size=(4600, 7)).astype(np.float32)
    y = np.argmax(X[:, :3], axis=1)
    params: dict[str, Any] = {'n_estimators': 3, 'random_state': 18, 'subsample': 0.8}
    native = Pipeline([('scale', StandardScaler()), ('model', GradientBoostingClassifier(**params))])
    candidate = clone(native)
    config = hpo_owner_config(
        {'stacking': {'gradient_boosting_performance': {'training_workers': 3, 'prediction_block_rows': 128}}},
        exclusive=True,
    )
    audit: list[Any] = []
    with threadpool_limits(1), patch.object(legacy, '_resources', return_value=(4, 16 * 1024**3)):
        native.fit(X, y)
        assert fit_pipeline(candidate, X, y, config, audit=audit) is candidate
    assert any(event['workers'] > 1 for event in audit)
    assert '_fit_stage' not in vars(candidate[-1])
    np.testing.assert_array_equal(native.predict(X), candidate.predict(X))
    np.testing.assert_array_equal(native.predict_proba(X), candidate.predict_proba(X))
    transformed = candidate[:-1].transform(X)
    np.testing.assert_array_equal(
        native.predict_proba(X), predict_estimator(candidate[-1], transformed, config, 'predict_proba')
    )
    np.testing.assert_array_equal(candidate.predict(X), pickle.loads(pickle.dumps(candidate)).predict(X))


@pytest.mark.parametrize('name', ['KNN', 'Random Forest', 'Gradient Boosting', 'ResNet18'])
def test_active_hpo_route_and_recovery(tmp_path, name):
    if name == 'ResNet18':
        pytest.importorskip('torch')
    rng = np.random.default_rng(12)
    y = np.tile(np.arange(3), 60)
    X = rng.normal(size=(len(y), 8)) + y[:, None]
    frame = pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])])
    frame['Label'] = y
    path = tmp_path / 'fixture.csv'
    frame.to_csv(path, index=False)
    dataset = prepare_dataset(path)
    config = {
        'models': {
            'resnet18': {
                'epochs': 1,
                'batch_size': 20,
                'initial_channels': 4,
                'stage_widths': [4, 4, 4, 4],
                'device': 'cpu',
            }
        }
    }
    module = catalog.module_for(name)
    model = module.from_stacking_config(config)
    params = {
        'KNN': {'n_neighbors': 3},
        'Random Forest': {'n_estimators': 3},
        'Gradient Boosting': {'n_estimators': 2},
        'ResNet18': {'learning_rate': 0.001},
    }[name]

    def metric(estimator, labels, pred, features, *, performance_config):
        np.testing.assert_array_equal(pred, estimator.predict(features))
        probabilities = predict_estimator(estimator, features, performance_config, 'predict_proba')
        np.testing.assert_array_equal(probabilities, estimator.predict_proba(features))
        return {'f1_score': f1_score(labels, pred, average='weighted')}

    args = (
        dataset,
        resolve_representation(dataset, 'full'),
        name,
        model,
        [params],
        metric,
        tmp_path / 'cache',
        tmp_path / 'models',
        tmp_path / 'results.csv',
        'fixture',
    )
    kwargs: dict[str, Any] = {
        'n_jobs': 1,
        'performance_config': config,
        'metric_uses_config': True,
        'progress': lambda _: None,
    }
    first = run_search(*args, **kwargs)
    second = run_search(*args, **kwargs, skip_existing=True)
    assert first['experiment_id'] == second['experiment_id']
    assert first['best_params'] == second['best_params']
