"""Verify fixed validation roles, explicit experimental arms and bounded file evaluation."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from classifiers.logistic_regression import create
from utils.artifact_integrity import sha256_stream
from utils.synthetic_utility import (
    LabeledPopulation,
    evaluate_classifier_validation,
    evaluate_validation_utility,
    main,
    reference_estimators,
)
from utils.synthetic_validation_inputs import read_validation_csv


def _population(offset: float = 0, reverse_labels: bool = False, rows_per_class: int = 30) -> LabeledPopulation:
    x = np.linspace(-0.4, 0.4, rows_per_class)
    labels = np.repeat(['Control', 'Event'], rows_per_class)
    if reverse_labels:
        labels = labels[::-1]
    return LabeledPopulation(np.concatenate((x - 3 + offset, x + 3 + offset))[:, None], labels)


def test_three_training_conditions_use_identical_validation_and_report_label_inversion():
    result = evaluate_validation_utility(
        _population(),
        _population(0.1, reverse_labels=True, rows_per_class=10),
        _population(0.2),
        estimators={'Logistic Regression': create(random_state=42)},
        max_validation_rows_per_class=12,
    )
    cases = result['classifiers']['Logistic Regression']
    assert result['evaluation_population'] == 'real_validation'
    assert set(cases) == {'TRTR', 'TSTR', 'TR+STR', 'TRTR_TSTR_SIZE_MATCHED'}
    for case in cases.values():
        assert case['status'] == 'measured'
        assert case['validation_rows'] == 24
        assert case['per_class']['Control']['support'] == 12
        assert case['per_class']['Event']['support'] == 12
        assert case['training_seconds'] > 0
    assert cases['TRTR']['weighted_f1'] == 1
    assert cases['TRTR']['macro_f1'] == 1
    assert cases['TSTR']['macro_f1'] == 0
    assert cases['TSTR']['balanced_accuracy'] == 0
    assert cases['TSTR']['confusion_matrix'] == [[0, 12], [12, 0]]
    assert cases['TSTR']['per_class']['Event']['false_positive_rate'] == 1
    assert cases['TSTR']['log_loss'] > cases['TRTR']['log_loss']
    assert cases['TSTR']['multiclass_brier_score'] > cases['TRTR']['multiclass_brier_score']
    assert cases['TR+STR']['training_rows'] == 80
    assert cases['TRTR_TSTR_SIZE_MATCHED']['training_per_class'] == {'Control': 10, 'Event': 10}


def test_missing_training_class_applicability_and_weighted_pipeline():
    real = _population()
    synthetic = _population(0.1, rows_per_class=5)
    synthetic = LabeledPopulation(synthetic.X[:5], synthetic.y[:5])
    validation = _population(-0.2)
    report = evaluate_validation_utility(real, synthetic, validation, estimators={'NC': NearestCentroid()})
    assert report['classifiers']['NC']['TSTR']['status'] == 'insufficient_training_classes'
    assert report['classifiers']['NC']['TR+STR']['training_per_class'] == {'Control': 35, 'Event': 30}
    weighted = evaluate_classifier_validation(
        make_pipeline(StandardScaler(), create()),
        real,
        validation,
        classes=np.unique(real.y),
        seed=12,
        sample_weight=np.repeat([0.5, 1.5], 30),
    )
    assert weighted['accuracy'] == 1


@pytest.mark.parametrize('name', ['Nearest Centroid', 'Random Forest', 'LightGBM', 'XGBoost'])
def test_existing_classifier_catalog_runs_without_warnings(name):
    result = evaluate_validation_utility(
        _population(), _population(0.1), _population(0.2), estimators=reference_estimators([name])
    )['classifiers'][name]
    assert result['TRTR']['accuracy'] > 0.9
    assert result['TSTR']['accuracy'] > 0.9


def _csv(path: Path, population: LabeledPopulation) -> None:
    signal = population.X[:, 0]
    pd.DataFrame({' signal ': signal, 'noise': np.sin(signal * 17), 'Label': population.y}).to_csv(path, index=False)


def test_chunking_preserves_deterministic_csv_sampling(tmp_path):
    path = tmp_path / 'real.csv'
    _csv(path, _population(rows_per_class=60))
    x, y, provenance = read_validation_csv(path, ['signal'], 'Label', rows_per_class=9, seed=2, chunk_rows=11)
    large_x, large_y, large_provenance = read_validation_csv(path, ['signal'], 'Label', rows_per_class=9, seed=2)
    np.testing.assert_array_equal(x, large_x)
    np.testing.assert_array_equal(y, large_y)
    assert provenance == large_provenance
    assert provenance['source_rows_per_class'] == {'Control': 60, 'Event': 60}
    assert provenance['selected_rows_per_class'] == {'Control': 9, 'Event': 9}


def test_csv_validation_cannot_hide_nonfinite_rows_outside_reservoir(tmp_path):
    path = tmp_path / 'malformed.csv'
    path.write_text('feature,Label\n1,Control\n2,Control\ninf,Control\n', encoding='utf-8')
    with pytest.raises(ValueError, match='finite prepared features'):
        read_validation_csv(path, ['feature'], 'Label', rows_per_class=1, seed=42, chunk_rows=2)


def test_cli_uses_existing_pca_bundle_and_rejects_role_alias(tmp_path, capsys):
    paths = {role: tmp_path / f'{role}.csv' for role in ('real-training', 'synthetic-training', 'real-validation')}
    for i, path in enumerate(paths.values()):
        _csv(path, _population(0.1 * i))
    training = pd.read_csv(paths['real-training'])[[' signal ', 'noise']].to_numpy()
    scaler = StandardScaler().fit(training)
    transformer = PCA(n_components=1, whiten=True).fit(scaler.transform(training))
    bundle_path = tmp_path / 'model.joblib'
    bundle = {
        'input_feature_names': ['signal', 'noise'],
        'model_feature_names': ['PC1'],
        'scaler': scaler,
        'transformer': transformer,
        'artifact_identity': 'fitted-pca-test-fixture',
    }
    joblib.dump(bundle, bundle_path)
    with bundle_path.open('rb') as stream:
        digest = sha256_stream(stream)
    metadata = {
        **{key: bundle[key] for key in ['input_feature_names', 'model_feature_names', 'artifact_identity']},
        'model_artifact': bundle_path.name,
        'model_sha256': digest,
        'feature_set': 'PCA',
    }
    (tmp_path / 'model_meta.json').write_text(json.dumps(metadata), encoding='utf-8')
    args = [token for role, path in paths.items() for token in (f'--{role}', str(path))]
    assert main([*args, '--trusted-stacking-bundle', str(bundle_path), '--feature-quality', 'euclidean']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['features'] == ['PC1']
    assert result['representation']['sha256'] == digest
    assert result['representation']['feature_set'] == 'PCA'
    assert result['feature_quality']['classes']['Control']['status'] == 'measured'
    assert result['classifiers']['Logistic Regression']['TRTR']['validation_rows'] == 60
    with pytest.raises(SystemExit) as error:
        main([*args[:-1], str(paths['real-training'])])
    assert error.value.code == 2
    assert 'different input files' in capsys.readouterr().err
