"""Bounded class-conditional diagnostics for generated tabular populations."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist, jensenshannon
from scipy.stats import rankdata, wasserstein_distance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

QUANTILES = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
SUPPORT_LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])


def validate_diagnostic_rows(value: Any) -> int:
    """Validate the opt-in final audit setting before any training or generation."""
    if type(value) is not int or (value != 0 and not 2 <= value <= 2048):
        raise ValueError('quality.distribution_diagnostic_rows must be 0 or an integer from 2 to 2048')
    return value


def quality_sample_indices(rows: int, limit: int, rng: np.random.Generator) -> np.ndarray:
    """Sample without replacement while bounding temporary selection memory."""
    if rows <= limit:
        return np.arange(rows)
    return np.sort(rng.choice(rows, size=limit, replace=False, shuffle=False))


def exact_label_collision_report(
    real: Mapping[str, np.ndarray],
    synthetic: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Describe cross-class overlap on bounded raw-feature samples, using exact numeric row equality."""

    def identities(groups: Mapping[str, np.ndarray]) -> tuple[dict[bytes, set[str]], dict[str, list[bytes]]]:
        index: dict[bytes, set[str]] = {}
        by_class: dict[str, list[bytes]] = {}
        for label, group in groups.items():
            values = group[np.isfinite(group).all(axis=1)].astype("<f8", copy=False)
            values[values == 0] = 0  # Float signed zeros denote equal observed values.
            keys = [row.tobytes() for row in values]
            by_class[label] = keys
            for key in keys:
                index.setdefault(key, set()).add(label)
        return index, by_class

    real_identities, _ = identities(real)
    synthetic_identities, synthetic_keys = identities(synthetic)
    classes = {}
    for label, keys in synthetic_keys.items():
        known = [real_identities.get(key, set()) for key in keys]
        classes[label] = {
            "finite_synthetic_rows": len(keys),
            "within_class_repeated_rows": len(keys) - len(set(keys)),
            "synthetic_cross_class_rows": sum(len(synthetic_identities[key]) > 1 for key in keys),
            "matches_real_with_other_label": sum(bool(labels - {label}) for labels in known),
            "matches_real_only_with_other_label": sum(bool(labels) and label not in labels for labels in known),
        }
    return {
        "scope": "bounded_exact_rows",
        "real_feature_identities_with_multiple_labels": sum(len(labels) > 1 for labels in real_identities.values()),
        "classes": classes,
    }


def _frequency_distances(counts_real: np.ndarray, counts_synthetic: np.ndarray) -> tuple[float, float]:
    p = counts_real / counts_real.sum()
    q = counts_synthetic / counts_synthetic.sum()
    return float(jensenshannon(p, q, base=2) ** 2), float(np.abs(p - q).sum() / 2)


def _discrete_distances(real: np.ndarray, synthetic: np.ndarray) -> tuple[float, float]:
    _, inverse = np.unique(np.concatenate((real, synthetic), axis=0), axis=0, return_inverse=True)
    ids = inverse.ravel()
    count = int(ids.max()) + 1
    return _frequency_distances(
        np.bincount(ids[: len(real)], minlength=count), np.bincount(ids[len(real) :], minlength=count)
    )


def _compare_column(real: np.ndarray, synthetic: np.ndarray, categorical: bool) -> dict[str, Any]:
    x = np.sort(real[np.isfinite(real)])
    y = np.sort(synthetic[np.isfinite(synthetic)])
    report: dict[str, Any] = {
        'real_finite_rows': len(x),
        'synthetic_finite_rows': len(y),
        'missing_fraction_difference': float(len(x) / len(real) - len(y) / len(synthetic)),
    }
    if not len(x) or not len(y):
        return report

    report['zero_frequency_difference'] = float(np.mean(y == 0) - np.mean(x == 0))
    if categorical:
        js, tv = _discrete_distances(x[:, None], y[:, None])
        return {**report, 'jensen_shannon_divergence_bits': js, 'total_variation_distance': tv}

    real_std, synthetic_std = float(x.std()), float(y.std())
    scale = float(np.hypot(real_std, synthetic_std) / np.sqrt(2))
    mean_delta = float(y.mean() - x.mean())
    reference_quantiles = np.quantile(x, QUANTILES)
    distance = float(wasserstein_distance(x, y))
    # Real quantile bins control resolution despite skew. The outer bins include both tails.
    edges = np.unique(reference_quantiles)
    counts = len(edges) + 1
    js, tv = _frequency_distances(
        np.bincount(np.searchsorted(edges, x, side='left'), minlength=counts),
        np.bincount(np.searchsorted(edges, y, side='left'), minlength=counts),
    )
    # Compute the empirical ECDF distance directly without a p-value approximation.
    support = np.concatenate((x, y))
    ecdf_gap = np.searchsorted(x, support, side='right') / len(x) - np.searchsorted(y, support, side='right') / len(y)
    return {
        **report,
        'reference_constant': real_std == 0,
        'synthetic_constant': synthetic_std == 0,
        'mean_difference': mean_delta,
        'standardized_mean_difference': mean_delta / scale if scale else None,
        'variance_difference': synthetic_std**2 - real_std**2,
        'variance_ratio': (synthetic_std / real_std) ** 2 if real_std else None,
        'quantile_differences': (np.quantile(y, QUANTILES) - reference_quantiles).tolist(),
        'reference_tail_exceedance_differences': [
            float(np.mean(y < reference_quantiles[0]) - np.mean(x < reference_quantiles[0])),
            float(np.mean(y > reference_quantiles[-1]) - np.mean(x > reference_quantiles[-1])),
        ],
        'wasserstein': distance,
        'wasserstein_over_real_std': distance / real_std if real_std else None,
        'kolmogorov_smirnov_d': float(np.abs(ecdf_gap).max()),
        'jensen_shannon_divergence_bits': js,
        'total_variation_distance': tv,
        'histogram_bins': counts,
    }


def _correlation_difference(real: np.ndarray, synthetic: np.ndarray, *, rank: bool) -> dict[str, Any]:
    eligible = (np.ptp(real, axis=0) > 0) & (np.ptp(synthetic, axis=0) > 0)
    if int(eligible.sum()) < 2:
        return {'pairs': 0, 'mean_absolute_difference': None}
    x, y = real[:, eligible], synthetic[:, eligible]
    if rank:
        x, y = rankdata(x, axis=0), rankdata(y, axis=0)
    pairs = np.triu_indices(x.shape[1], k=1)
    differences = np.abs(np.corrcoef(x, rowvar=False)[pairs] - np.corrcoef(y, rowvar=False)[pairs])
    return {'pairs': len(differences), 'mean_absolute_difference': float(differences.mean())}


def _geometry(real: np.ndarray, synthetic: np.ndarray) -> dict[str, Any]:
    """Centroid-ball estimates in a fixed Euclidean embedding."""
    within_real = cdist(real, real, 'sqeuclidean')
    within_synthetic = cdist(synthetic, synthetic, 'sqeuclidean')
    cross = cdist(real, synthetic, 'sqeuclidean')
    triangle = within_real[np.triu_indices(len(real), k=1)]
    positive = triangle[triangle > 0]
    bandwidth_squared = float(np.median(positive)) if len(positive) else 1.0
    gamma = 0.5 / bandwidth_squared
    mmd = (
        np.exp(-gamma * within_real).mean()
        + np.exp(-gamma * within_synthetic).mean()
        - 2 * np.exp(-gamma * cross).mean()
    )
    real_center = real.mean(axis=0)
    synthetic_center = synthetic.mean(axis=0)
    real_radii = np.sum((real - real_center) ** 2, axis=1)
    synthetic_radii = np.sum((synthetic - synthetic_center) ** 2, axis=1)
    synthetic_to_real_center = np.sum((synthetic - real_center) ** 2, axis=1)
    precision_cutoffs = np.quantile(real_radii, SUPPORT_LEVELS)
    recall_cutoffs = np.quantile(synthetic_radii, SUPPORT_LEVELS)
    nearest_synthetic = cross.argmin(axis=1)
    nearest_real = cross.argmin(axis=0)
    np.fill_diagonal(within_real, np.inf)
    np.fill_diagonal(within_synthetic, np.inf)
    local_real = within_real.min(axis=1)
    local_synthetic = within_synthetic.min(axis=1)
    synthetic_distance = cross[nearest_real, np.arange(len(synthetic))]
    covered = cross[np.arange(len(real)), nearest_synthetic] <= local_real
    covariance_delta = np.atleast_2d(np.cov(real, rowvar=False)) - np.atleast_2d(np.cov(synthetic, rowvar=False))
    return {
        'mmd_squared_biased_rbf': float(max(0, mmd)),
        'rbf_bandwidth_squared': bandwidth_squared,
        'centroid_distance': float(np.linalg.norm(real_center - synthetic_center)),
        'real_centroid_rms_radius': float(np.sqrt(real_radii.mean())),
        'synthetic_centroid_rms_radius': float(np.sqrt(synthetic_radii.mean())),
        'covariance_frobenius_difference': float(np.linalg.norm(covariance_delta)),
        'nearest_neighbor_distance_quantile_differences': (
            (np.quantile(np.sqrt(local_synthetic), QUANTILES) - np.quantile(np.sqrt(local_real), QUANTILES)).tolist()
        ),
        'support_levels': SUPPORT_LEVELS.tolist(),
        'alpha_precision_centroid_balls': [float(np.mean(synthetic_to_real_center <= r)) for r in precision_cutoffs],
        'beta_recall_centroid_balls': [
            float(np.mean(covered & (synthetic_radii[nearest_synthetic] <= r))) for r in recall_cutoffs
        ],
        'authenticity_local_neighbor_estimate': float(np.mean(synthetic_distance > local_real[nearest_real])),
        'exact_reference_match_fraction': float(np.mean(synthetic_distance == 0)),
    }


def _two_sample_auc(real: np.ndarray, synthetic: np.ndarray, seed: int) -> float | None:
    """Evaluate a fixed-capacity discriminator on held-out origin labels."""
    if min(len(real), len(synthetic)) < 12:
        return None
    features = np.concatenate((real, synthetic))
    # The tree uses float32 internally. Rescale each feature without changing its order.
    scale = np.max(np.abs(features), axis=0)
    scale[scale == 0] = 1
    features /= scale
    origins = np.repeat([0, 1], [len(real), len(synthetic)])
    x_fit, x_eval, y_fit, y_eval = train_test_split(
        features, origins, test_size=0.5, stratify=origins, random_state=seed
    )
    model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, class_weight='balanced', random_state=seed)
    model.fit(x_fit, y_fit)
    probabilities = np.asarray(model.predict_proba(x_eval))
    return float(roc_auc_score(y_eval, probabilities[:, 1]))


def _complete_rows(population: np.ndarray) -> np.ndarray:
    return population[np.isfinite(population).all(axis=1)]


def _compare_complete_rows(
    real: np.ndarray, synthetic: np.ndarray, numerical: np.ndarray, limit: int, seed: int, *, standardize: bool
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    rows = min(len(real), len(synthetic), limit)
    if rows < 2:
        return {'status': 'insufficient_complete_rows', 'rows_per_population': rows}

    x = real[quality_sample_indices(len(real), rows, rng)]
    y = synthetic[quality_sample_indices(len(synthetic), rows, rng)]
    result: dict[str, Any] = {
        'status': 'measured',
        'rows_per_population': rows,
        'classifier_two_sample_holdout_roc_auc': _two_sample_auc(x, y, seed),
    }
    categorical = ~numerical
    if categorical.any():
        js, tv = _discrete_distances(x[:, categorical], y[:, categorical])
        result.update(joint_categorical_jensen_shannon_divergence_bits=js, joint_categorical_total_variation=tv)
    if numerical.any():
        x, y = x[:, numerical], y[:, numerical]
        result.update(
            pearson=_correlation_difference(x, y, rank=False),
            spearman=_correlation_difference(x, y, rank=True),
        )
        scale = x.std(axis=0) if standardize else np.ones(x.shape[1])
        scale[scale == 0] = 1
        center = x.mean(axis=0)
        result.update(_geometry((x - center) / scale, (y - center) / scale))
    return result


def distribution_quality(
    real: np.ndarray,
    synthetic: np.ndarray,
    feature_names: Sequence[str],
    *,
    categorical_features: Sequence[str] = (),
    real_calibration: np.ndarray | None = None,
    sample_rows: int = 4096,
    pairwise_rows: int = 512,
    seed: int = 42,
    standardize_geometry: bool = True,
) -> dict[str, Any]:
    """Compare bounded samples, optionally with a separately supplied real calibration population.

    Numeric geometry uses only numeric columns. For already projected classifier-scale features,
    pass standardize_geometry=False to preserve Euclidean relationships. Support estimates and
    origin-classifier scores are descriptive and do not constitute equivalence or privacy tests.
    """
    names = list(feature_names)
    categorical = set(categorical_features)
    if not names or len(set(names)) != len(names) or categorical.difference(names):
        raise ValueError('Quality features must be nonempty, unique and contain the declared categorical features')
    if not 2 <= pairwise_rows <= 2048 or sample_rows < 2:
        raise ValueError('Quality requires 2–2048 pairwise rows and at least two marginal sample rows')
    if seed < 0 or seed >= 2**32:
        raise ValueError('Quality seed must be an unsigned 32-bit integer')
    populations = [real, synthetic] if real_calibration is None else [real, synthetic, real_calibration]
    samples = []
    rng = np.random.default_rng(seed)
    for population in populations:
        if population.ndim != 2 or population.shape[1] != len(names) or not len(population):
            raise ValueError('Quality populations must be nonempty matrices in the declared feature order')
        indices = quality_sample_indices(len(population), sample_rows, rng)
        samples.append(population[indices].astype(np.float64, copy=False))
    numeric = np.array([name not in categorical for name in names])
    x, y = samples[:2]
    complete_real, complete_synthetic = _complete_rows(x), _complete_rows(y)
    report = {
        'schema_version': 1,
        'classification': 'statistical_diagnostic',
        'seed': seed,
        'sample_rows': [len(sample) for sample in samples],
        'pairwise_row_limit': pairwise_rows,
        'numeric_geometry': 'real_standardized_euclidean' if standardize_geometry else 'input_scale_euclidean',
        'quantile_probabilities': QUANTILES.tolist(),
        'features': [
            {'feature': name, **_compare_column(x[:, index], y[:, index], not numeric[index])}
            for index, name in enumerate(names)
        ],
        'joint': _compare_complete_rows(
            complete_real, complete_synthetic, numeric, pairwise_rows, seed, standardize=standardize_geometry
        ),
    }
    if real_calibration is not None:
        calibration = _complete_rows(samples[2])
        rows = min(len(complete_real), len(complete_synthetic), len(calibration), pairwise_rows)
        matched = [
            population[quality_sample_indices(len(population), rows, rng)]
            for population in (complete_real, complete_synthetic, calibration)
        ]
        report['matched_size_real_calibration'] = {
            'rows_per_population': rows,
            'synthetic_vs_real': _compare_complete_rows(
                matched[0], matched[1], numeric, rows, seed, standardize=standardize_geometry
            ),
            'real_vs_real': _compare_complete_rows(
                matched[0], matched[2], numeric, rows, seed, standardize=standardize_geometry
            ),
        }
    return report
