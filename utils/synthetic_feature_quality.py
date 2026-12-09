"""Statistical diagnostics in the exact fitted representations consumed by Stacking."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.utils.validation import check_is_fitted

from utils.stacking.feature_sets import get_feature_subset
from utils.wgangp_distribution_quality import distribution_quality, quality_sample_indices


@dataclass(frozen=True)
class FittedFeatureSpace:
    """Ordered schema and fitted transforms from an existing classifier representation."""

    input_feature_names: tuple[str, ...]
    model_feature_names: tuple[str, ...]
    scaler: Any
    transformer: Any = None

    @classmethod
    def from_stacking_bundle(cls, bundle: Mapping[str, Any]) -> 'FittedFeatureSpace':
        """Use a trusted Stacking artifact already loaded and validated by the caller."""
        return cls(
            tuple(bundle['input_feature_names']),
            tuple(bundle['model_feature_names']),
            bundle['scaler'],
            bundle['transformer'],
        )

    def project(self, matrix: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
        """Apply the fitted scaler and either actual fitted transform or ordered selection."""
        matrix = np.asarray(matrix)
        names = list(feature_names)
        if matrix.ndim != 2 or matrix.shape[1] != len(names) or not names or len(set(names)) != len(names):
            raise ValueError('Projection requires an unambiguous input feature schema')
        if not self.input_feature_names or len(set(self.input_feature_names)) != len(self.input_feature_names):
            raise ValueError('Projection artifact input names must be nonempty and unique')
        if not self.model_feature_names or len(set(self.model_feature_names)) != len(self.model_feature_names):
            raise ValueError('Projection artifact model names must be nonempty and unique')
        aligned, actual = get_feature_subset(matrix, self.input_feature_names, names, np=np)
        if actual != list(self.input_feature_names):
            raise ValueError('Projection populations must contain all fitted scaler input features')
        check_is_fitted(self.scaler)
        scaler_names = getattr(self.scaler, 'feature_names_in_', None)
        if scaler_names is not None:
            if list(scaler_names) != list(self.input_feature_names):
                raise ValueError('Projection artifact scaler feature names disagree with its input schema')
            # DataFrame-fitted public estimators retain feature names as part of their input contract.
            scaled = np.asarray(self.scaler.transform(pd.DataFrame(aligned, columns=actual)))
        else:
            scaled = np.asarray(self.scaler.transform(aligned))
        if self.transformer is not None:
            check_is_fitted(self.transformer)
            transform_names = getattr(self.transformer, 'feature_names_in_', None)
            if transform_names is not None:
                if list(transform_names) != actual:
                    raise ValueError('Projection artifact transformer feature names disagree with its input schema')
                projected = np.asarray(self.transformer.transform(pd.DataFrame(scaled, columns=actual)))
            else:
                projected = np.asarray(self.transformer.transform(scaled))
        else:
            projected, actual = get_feature_subset(scaled, self.model_feature_names, actual, np=np)
            if actual != list(self.model_feature_names):
                raise ValueError('Projection artifact selects features absent from its fitted scaler schema')
        if projected.shape != (len(matrix), len(self.model_feature_names)):
            raise ValueError('Projection output width differs from the classifier model schema')
        return projected


def _class_positions(labels: np.ndarray, limit: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        str(label): positions[quality_sample_indices(len(positions), limit, rng)]
        for label in np.unique(labels)
        if len(positions := np.flatnonzero(labels == label))
    }


def evaluate_feature_space_quality(
    real_features: np.ndarray,
    real_labels: np.ndarray,
    synthetic_features: np.ndarray,
    synthetic_labels: np.ndarray,
    model_feature_names: Sequence[str],
    *,
    sample_rows: int = 4096,
    pairwise_rows: int = 512,
    seed: int = 42,
    classifier_distance: Literal['euclidean', 'cityblock'] = 'euclidean',
) -> dict[str, Any]:
    """Measure within- and between-class geometry on already projected classifier matrices."""
    features = list(model_feature_names)
    if not features or len(set(features)) != len(features):
        raise ValueError('Feature-space diagnostics require nonempty and unique model feature names')
    if classifier_distance not in {'euclidean', 'cityblock'}:
        raise ValueError('Classifier distance must be euclidean or cityblock')
    if sample_rows < 2 or not 2 <= pairwise_rows <= 2048 or not 0 <= seed < 2**32:
        raise ValueError('Feature-space diagnostics require valid sample limits and an unsigned 32-bit seed')
    for matrix, population_labels in ((real_features, real_labels), (synthetic_features, synthetic_labels)):
        if (
            matrix.ndim != 2
            or population_labels.ndim != 1
            or matrix.shape != (len(population_labels), len(features))
            or not len(population_labels)
        ):
            raise ValueError('Diagnostics require nonempty classifier matrices with aligned labels and feature names')
        if pd.isna(population_labels).any():
            raise ValueError('Feature-space class labels must be nonmissing')
        unique_labels = np.unique(population_labels)
        if len(set(map(str, unique_labels))) != len(unique_labels):
            raise ValueError('Feature-space class names must be unique when reported as strings')
    rng = np.random.default_rng(seed)
    real_by_class = _class_positions(real_labels, sample_rows, rng)
    synthetic_by_class = _class_positions(synthetic_labels, sample_rows, rng)
    matched = sorted(real_by_class.keys() & synthetic_by_class.keys())
    result: dict[str, Any] = {
        'schema_version': 1,
        'seed': seed,
        'feature_names': features,
        'classifier_centroid_distance': classifier_distance,
        'distribution_geometry_distance': 'euclidean_on_classifier_scale',
        'rows_per_class_limit': sample_rows,
        'class_counts': {
            'real': _class_counts(real_labels),
            'synthetic': _class_counts(synthetic_labels),
        },
        'classes': {},
        'between_class_centroid_separations': [],
    }
    centers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label in sorted(real_by_class.keys() | synthetic_by_class.keys()):
        if label not in matched:
            result['classes'][label] = {
                'status': 'missing_synthetic_class' if label in real_by_class else 'missing_real_class'
            }
            continue
        real = real_features[real_by_class[label]]
        synthetic = synthetic_features[synthetic_by_class[label]]
        report = distribution_quality(
            real,
            synthetic,
            features,
            sample_rows=sample_rows,
            pairwise_rows=pairwise_rows,
            seed=seed,
            standardize_geometry=False,
        )
        result['classes'][label] = {'status': 'measured', 'distribution': report}
        finite_real = real[np.isfinite(real).all(axis=1)]
        finite_synthetic = synthetic[np.isfinite(synthetic).all(axis=1)]
        if len(finite_real) and len(finite_synthetic):
            location = np.median if classifier_distance == 'cityblock' else np.mean
            real_center = location(finite_real, axis=0)
            synthetic_center = location(finite_synthetic, axis=0)
            centers[label] = (real_center, synthetic_center)
            drift = cdist(real_center[None], synthetic_center[None], metric=classifier_distance)[0, 0]
            result['classes'][label]['classifier_centroid_displacement'] = float(drift)
    labels = list(centers)
    if len(labels) >= 2:
        real_centers, synthetic_centers = (np.vstack(block) for block in zip(*centers.values()))
        real_distances = cdist(real_centers, real_centers, metric=classifier_distance)
        synthetic_distances = cdist(synthetic_centers, synthetic_centers, metric=classifier_distance)
        result['between_class_centroid_separations'] = [
            {
                'class_a': labels[i],
                'class_b': labels[j],
                'reference': float(real_distances[i, j]),
                'synthetic': float(synthetic_distances[i, j]),
                'difference': float(synthetic_distances[i, j] - real_distances[i, j]),
            }
            for i in range(len(labels))
            for j in range(i + 1, len(labels))
        ]
    return result


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(labels, return_counts=True)
    return {str(label): int(count) for label, count in zip(values, counts)}
