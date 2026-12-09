"""Characterize changes in marginals, dependencies and bounded audit reports."""

from functools import partial
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import wgangp
from utils.wgangp_distribution_quality import distribution_quality, exact_label_collision_report


def test_numeric_shift_and_exact_match():
    real = np.arange(101.0)[:, None]
    identical = distribution_quality(real, real, ['x'])
    shifted = distribution_quality(real, real + 1000, ['x'])
    assert identical['features'][0]['kolmogorov_smirnov_d'] == 0
    assert identical['joint']['mmd_squared_biased_rbf'] < 1e-12
    assert identical['joint']['exact_reference_match_fraction'] == 1
    assert identical['joint']['authenticity_local_neighbor_estimate'] == 0
    assert shifted['features'][0]['quantile_differences'] == pytest.approx([1000] * 7)
    assert shifted['features'][0]['wasserstein'] == pytest.approx(1000)
    assert shifted['features'][0]['kolmogorov_smirnov_d'] == 1
    assert shifted['features'][0]['reference_tail_exceedance_differences'][1] > 0.98
    assert shifted['joint']['mmd_squared_biased_rbf'] > 0.5
    assert shifted['joint']['classifier_two_sample_holdout_roc_auc'] > 0.95
    assert shifted['joint']['alpha_precision_centroid_balls'] == [0] * 7


def test_changed_dependence_and_joint_categories_with_exact_marginals():
    x = np.arange(-60.0, 61)
    category = np.arange(len(x)) % 2
    real = np.column_stack((x, x, category, category))
    flipped = np.column_stack((x, -x, category, 1 - category))
    report = distribution_quality(real, flipped, ['x', 'y', 'a', 'b'], categorical_features=['a', 'b'])
    assert report['features'][1]['wasserstein'] == 0
    assert report['features'][2]['total_variation_distance'] == 0
    assert report['features'][3]['total_variation_distance'] == pytest.approx(1 / len(x))
    assert report['joint']['joint_categorical_total_variation'] == 1
    assert report['joint']['pearson'] == {'pairs': 1, 'mean_absolute_difference': pytest.approx(2)}
    assert report['joint']['spearman'] == {'pairs': 1, 'mean_absolute_difference': pytest.approx(2)}


def test_constants_missing_modes_and_bounded_calibration():
    x = np.arange(-1000.0, 1000)
    real = np.column_stack((x, np.zeros(len(x)), x % 2))
    synthetic = np.ones((len(x), 3))
    synthetic[:400, 0] = np.nan
    synthetic[800:1100, 1] = np.inf
    compare = partial(distribution_quality, sample_rows=180, pairwise_rows=64, categorical_features=['mode'])
    outcome = compare(real, synthetic, ['range', 'zero', 'mode'], real_calibration=real + 0.5)
    assert outcome['sample_rows'] == [180] * 3
    calibration = outcome['matched_size_real_calibration']
    assert calibration['real_vs_real']['rows_per_population'] == 64
    assert calibration['synthetic_vs_real']['rows_per_population'] == 64
    assert outcome['features'][1]['variance_ratio'] is None
    assert outcome['features'][1]['wasserstein'] == 1
    assert outcome['features'][1]['zero_frequency_difference'] == -1
    assert outcome['features'][1]['missing_fraction_difference'] > 0
    assert outcome['joint']['beta_recall_centroid_balls'][-1] < 0.1
    assert outcome == compare(real, synthetic, ['range', 'zero', 'mode'], real_calibration=real + 0.5)
    json.dumps(outcome, allow_nan=False)


def test_audit_preserves_decision_and_historical_policy_identity(tmp_path):
    x = np.linspace(0, 1, 200)
    source = pd.DataFrame({'feature': x, 'Label': 'Benign'})
    source_path = tmp_path / 'real.csv'
    source.to_csv(source_path, index=False)
    args = SimpleNamespace(
        csv_path=str(source_path), label_col='Label', seed=42, out_file=str(tmp_path / 'diagnostic.csv')
    )
    config = wgangp.get_default_config()
    baseline = wgangp.assess_generated_flow_quality(args, config, source, persist_report=False, enforce=False)
    config['quality']['distribution_diagnostic_rows'] = 64
    probe = wgangp.assess_generated_flow_quality(args, config, source, persist_report=False, enforce=False)
    report = wgangp.assess_generated_flow_quality(args, config, source, enforce=False)
    assert baseline == probe
    persisted = json.loads((tmp_path / 'diagnostic.quality.json').read_text(encoding='utf-8'))
    assert report == persisted
    new_class = report['classes'][0].pop('distribution_diagnostics')
    assert report == baseline
    assert new_class['joint']['rows_per_population'] == 64
    assert new_class['features'][0]['feature'] == 'feature'


def test_cross_class_exact_matches_distinguish_ambiguity_and_conflicting_evidence():
    real = {'a': np.array([[0.0], [1.0]]), 'b': np.array([[0.0], [2.0]])}
    synthetic = {'a': np.array([[-0.0], [2.0], [2.0], [np.nan]]), 'b': np.array([[2.0]])}
    report = exact_label_collision_report(real, synthetic)
    assert report['real_feature_identities_with_multiple_labels'] == 1
    assert report['classes']['a'] == {
        'finite_synthetic_rows': 3,
        'within_class_repeated_rows': 1,
        'synthetic_cross_class_rows': 2,
        'matches_real_with_other_label': 3,
        'matches_real_only_with_other_label': 2,
    }
