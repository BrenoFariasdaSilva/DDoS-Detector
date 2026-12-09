"""Projection and geometry checks against genuine fitted classifiers' feature inputs."""

import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from utils.synthetic_feature_quality import FittedFeatureSpace, evaluate_feature_space_quality


@pytest.mark.parametrize('name', ['Full', 'GA', 'RFE', 'Extra Trees', 'Explicit', 'PCA'])
def test_projection_reuses_scaler_and_fitted_representation(name):
    train = np.array([[1.0, 14, 3], [4.0, 12, 6], [8.0, 10, 2], [6.0, 1, 9]])
    holdout = np.array([[42.0, 8, 20], [18.0, 9, 5]])
    scaler = StandardScaler().fit(train)
    scaled_train = scaler.transform(train)
    scaled_holdout = scaler.transform(holdout)
    columns = ('a', 'b', 'c')
    transformer = PCA(n_components=2, whiten=True).fit(scaled_train) if name == 'PCA' else None
    selected: tuple[str, ...]
    if transformer is not None:
        selected = ('PC1', 'PC2')
        expected = transformer.transform(scaled_holdout)
    elif name == 'Full':
        selected = columns
        expected = scaled_holdout
    else:
        selected = ('c', 'a')
        expected = scaled_holdout[:, [2, 0]]
    projection = FittedFeatureSpace.from_stacking_bundle(
        {
            'input_feature_names': columns,
            'model_feature_names': selected,
            'scaler': scaler,
            'transformer': transformer,
        }
    )
    assert scaler.mean_ is not None
    before = scaler.mean_.copy()
    matrix = projection.project(holdout[:, [1, 0, 2]], ['b', 'a', 'c'])
    np.testing.assert_allclose(matrix, expected)
    np.testing.assert_array_equal(before, scaler.mean_)
    with pytest.raises(ValueError, match='all fitted scaler input features'):
        projection.project(holdout[:, :2], ['a', 'b'])


def test_reduced_geometry_detects_class_collapse_and_preserves_absent_classes():
    real = np.array([[1.0], [2], [3], [9], [10], [11], [25], [26], [27]])
    synthetic = np.array([[1.0], [2], [3], [1], [2], [3]])
    report = evaluate_feature_space_quality(
        real,
        np.repeat(['a', 'b', 'c'], 3),
        synthetic,
        np.repeat(['a', 'b'], 3),
        ['signal'],
        classifier_distance='cityblock',
    )
    assert report['classifier_centroid_distance'] == 'cityblock'
    assert report['classes']['a']['classifier_centroid_displacement'] == 0
    assert report['classes']['b']['classifier_centroid_displacement'] == 8
    assert report['classes']['b']['distribution']['joint']['centroid_distance'] == 8
    assert report['classes']['c'] == {'status': 'missing_synthetic_class'}
    assert report['between_class_centroid_separations'] == [
        {'class_a': 'a', 'class_b': 'b', 'reference': 8.0, 'synthetic': 0.0, 'difference': -8.0},
    ]
