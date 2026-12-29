"""Bounded regressions for combined-files HPO selection and completed variants."""

import copy
import json

import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from utils.hpo_features import PROTOCOL, digest
from utils.hpo_search import software_identity
from utils.hpo_stacking import SCOPED
from utils.stacking.dataset_hpo import artifact_paths, build_models, dataset_key
from utils.stacking.dataset_hpo import _artifact_context as scientific_context


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / 'Datasets/CICDDoS2019/01-12'
    root.mkdir(parents=True)
    config = {'stacking': {'combined_files_evaluation': True}, 'evaluation': {'random_state': 42}}
    model = {'Decision Tree': DecisionTreeClassifier(random_state=42)}
    row = {
        'dataset_path': '/relocated/Datasets/CICDDoS2019/01-12/',
        'dataset_name': 'CICDDoS2019-Dataset',
        'base_csv': 'DrDoS_DNS.csv',
        'dataset': 'DrDoS_DNS.csv',
        'model': 'Decision Tree',
        'best_params': '{"max_depth": 3}',
        'feature_selection_method': 'Genetic Algorithm',
        'elapsed_time_s': '1.25',
    }
    return root, config, model, row


def write(root, rows, historical=True):
    path = (
        root
        / ('Classifiers_Hyperparameters' if historical else 'Hyperparameter_Optimization')
        / 'Hyperparameter_Optimization_Results.csv'
    )
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def select(fixture, rows):
    root, config, models, _ = fixture
    write(root, rows)
    result, _ = build_models(root, config, models, {'Full Features': ['A', 'B']})
    return result.get(SCOPED, {}).get('Full Features', {}).get('Decision Tree')


def test_historical_default_fallback_future_model_and_provenance(fixture):
    root, config, _, row = fixture
    model = select(fixture, [row])
    assert model.max_depth == 3
    source = config['stacking']['hpo_sources_by_feature']['Full Features']['Decision Tree']
    assert source['selection'] == 'same_dataset_file'
    assert source['source_scope'] == 'separate_files'
    assert source['source_file'] == 'DrDoS_DNS.csv'
    assert source['source_ordered_features'] is None
    assert source['experiment_id'] is None
    assert source['source_artifact'] == str(artifact_paths(root, config)[0])


@pytest.mark.parametrize(
    'changes',
    [
        {'dataset_path': './Datasets/CICDDoS2019/03-11/'},
        {'dataset_path': './Datasets/LATAM IoT/'},
        {'dataset': './Datasets/CICDDoS2019/03-11/'},
        {'dataset_name': 'LATAM IoT'},
        {'base_csv': '../03-11/file.csv'},
        {'dataset_scope': 'combined_files'},
    ],
)
def test_reject_unrelated_and_contradictory_sources(fixture, changes):
    assert select(fixture, [dict(fixture[3], **changes)]) is None


def test_dataset_scope_before_file_and_explicit_path(fixture):
    root, config, models, row = fixture
    write(root, [row])
    dataset = dict(row, base_csv='', dataset='', dataset_scope='dataset', best_params='{"max_depth": 4}')
    current = write(root, [dataset], historical=False)
    selected, _ = build_models(root, config, models, {'Full Features': ['A']})
    assert selected[SCOPED]['Full Features']['Decision Tree'].max_depth == 4
    config['stacking']['hpo_results_path'] = str(artifact_paths(root, config)[0])
    assert select(fixture, [row]).max_depth == 3
    config['stacking']['hpo_results_path'] = str(current)
    assert select(fixture, [row]).max_depth == 4
    config['stacking']['hpo_results_path'] = str(root / 'missing.csv')
    assert select(fixture, [row]) is None


def test_ordered_feature_preference_ambiguity_and_stable_equivalence(fixture):
    root, config, models, row = fixture
    same = dict(row, base_csv='DrDoS_UDP.csv', dataset='DrDoS_UDP.csv', best_cv_f1_score='0.1')
    first = select(fixture, [same, row])
    proof = copy.deepcopy(config['stacking']['hpo_sources_by_feature'])
    assert select(fixture, [row, same]).get_params() == first.get_params()
    assert config['stacking']['hpo_sources_by_feature'] == proof
    different = dict(same, best_params='{"max_depth": 5}', best_cv_f1_score='1.0')
    with pytest.raises(ValueError, match='Ambiguous'):
        select(fixture, [row, different])
    compatible = dict(different, feature_selection_method='Full Features', ordered_features='["A", "B"]')
    assert select(fixture, [row, compatible]).max_depth == 5
    config['stacking']['hpo_artifact_policy'] = 'exact'
    assert select(fixture, [row]) is None
    assert not models['Decision Tree'].max_depth


def test_exact_combined_identity_preferred_and_not_fabricated(fixture):
    root, config, models, row = fixture
    config['stacking']['_cache_original_sources'] = [{'name': 'DrDoS_DNS.csv', 'sha256': 'source'}]
    data = {
        'scope': 'combined_files',
        'predictors': ['A', 'B'],
        'logical_source': 'CICDDoS2019/01-12',
        'protocol': PROTOCOL,
        'seed': 42,
        'test_size': 0.2,
        'scientific_context': scientific_context(config, {'experiment_mode': 'original_only'}),
    }
    rep = {'strategy': 'full', 'inputs': ['A', 'B'], 'outputs': ['A', 'B'], 'components': None}
    identity = {
        'version': 1,
        'protocol': PROTOCOL,
        'dataset': data,
        'representation': rep,
        'classifier': 'Decision Tree',
        'software': software_identity(models['Decision Tree']),
        'ordered_grid': [{'max_depth': 6}],
        'estimator_params': {},
        'linear_svc_substitution': False,
    }
    combined = dict(
        row,
        base_csv='',
        dataset='',
        dataset_scope='combined_files',
        feature_selection_method='Full Features',
        best_params='{"max_depth": 6}',
        experiment_id=digest(identity),
        experiment_identity=json.dumps(identity),
        n_trials='1',
        cv_protocol=PROTOCOL,
        ordered_features='["A", "B"]',
        input_features='["A", "B"]',
        strategy='full',
        requested_strategy='full',
        feature_set_identity=digest({'dataset': data, 'representation': rep}),
    )
    assert select(fixture, [row, combined]).max_depth == 6
    assert config['stacking']['hpo_sources_by_feature']['Full Features']['Decision Tree']['selection'] == 'exact'
    config['dataset'] = {'target_column': 'state'}
    for declared, expected_depth in [('state', 6), ('other', 3)]:
        declared_data = dict(data, target=declared)
        declared_identity = dict(identity, dataset=declared_data)
        candidate = dict(
            combined,
            experiment_id=digest(declared_identity),
            experiment_identity=json.dumps(declared_identity),
            feature_set_identity=digest({'dataset': declared_data, 'representation': rep}),
        )
        assert select(fixture, [row, candidate]).max_depth == expected_depth
    del config['dataset']
    contradictory = copy.deepcopy(identity)
    contradictory['dataset']['scientific_context']['seed'] = 99
    combined.update(
        experiment_id=digest(contradictory),
        experiment_identity=json.dumps(contradictory),
        feature_set_identity=digest({'dataset': contradictory['dataset'], 'representation': rep}),
    )
    assert select(fixture, [row, combined]).max_depth == 3


def test_component_normalization_and_feature_position_constraints(fixture):
    assert dataset_key('/old/Datasets/CICDDoS2019/01-12/../01-12/') == ('CICDDoS2019', '01-12')
    assert select(fixture, [dict(fixture[3], best_params='{"max_features": 3}')]) is None


def test_invalid_candidates_do_not_disable_defaults_or_valid_fallback(fixture):
    row = fixture[3]
    assert select(fixture, [dict(row, best_params='{"nonexistent_parameter": 1}')]) is None
    assert select(fixture, [dict(row, best_params='bad'), row]).max_depth == 3
    assert select(fixture, [dict(row, dataset_scope='dataset'), row]).max_depth == 3
    config = fixture[1]
    config['stacking']['hpo_experiment_ids'] = ['specific-modern-identity']
    assert select(fixture, [row]) is None
    config['stacking']['hpo_experiment_ids'] = 'invalid'
    with pytest.raises(ValueError, match='list of experiment IDs'):
        select(fixture, [row])


def test_disabled_targets_do_not_introduce_ambiguity(fixture):
    root, config, models, row = fixture
    ga = dict(row, ordered_features='["A"]')
    rfe = dict(row, feature_selection_method='RFE', ordered_features='["B"]', best_params='{"max_depth": 5}')
    write(root, [ga, rfe])
    config['stacking']['_hpo_feature_modes'] = ['GA Features']
    selected, _ = build_models(root, config, models, {'Full Features': ['A', 'B'], 'GA Features': ['A']})
    assert list(selected[SCOPED]) == ['GA Features']
    assert selected[SCOPED]['GA Features']['Decision Tree'].max_depth == 3


def test_unknown_policy_is_rejected(fixture):
    fixture[1]['stacking']['hpo_artifact_policy'] = 'excat'
    with pytest.raises(ValueError, match='hpo_artifact_policy'):
        select(fixture, [fixture[3]])
