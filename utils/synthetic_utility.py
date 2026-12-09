"""Bounded validation utility comparisons for synthetic tabular data."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter, process_time
from typing import Any

import numpy as np
import pandas as pd
import psutil
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import has_fit_parameter
from threadpoolctl import threadpool_limits

from classifiers.catalog import module_for
from classifiers.execution import fit_estimator, predict_estimator
from utils.wgangp_distribution_quality import quality_sample_indices

TABULAR_CLASSIFIERS = (
    'Logistic Regression',
    'Nearest Centroid',
    'Random Forest',
    'LightGBM',
    'XGBoost',
    'MLP (Neural Net)',
    'FT-Transformer',
)


@dataclass(frozen=True)
class LabeledPopulation:
    """A named-role caller's observations in one fixed classifier representation."""

    X: np.ndarray
    y: np.ndarray


def reference_estimators(
    names: Sequence[str],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reuse Stacking prototypes for supported row-level reference classifiers."""
    if not names or len(set(names)) != len(names):
        raise ValueError('Specify at least one unique reference classifier')
    invalid = [name for name in names if name not in TABULAR_CLASSIFIERS]
    if invalid:
        raise ValueError(f'Unsupported tabular utility classifiers: {invalid}')
    return {name: module_for(name).from_stacking_config(config or {}) for name in names}


def _validate_population(population: LabeledPopulation) -> None:
    features, labels = population.X, population.y
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels) or features.shape[1] == 0:
        raise ValueError('Utility populations must have aligned matrix features and vector labels')
    if not len(labels):
        raise ValueError('Utility populations must contain rows')
    if pd.isna(labels).any():
        raise ValueError('Utility populations must have nonmissing labels')


def _sample_positions(
    y: np.ndarray,
    classes: np.ndarray,
    limits: int | Mapping[Any, int],
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = []
    for label in classes:
        indices = np.flatnonzero(y == label)
        limit = limits[label] if isinstance(limits, Mapping) else limits
        relative = quality_sample_indices(len(indices), limit, rng)
        selected.append(indices[relative])
    return np.sort(np.concatenate(selected))


def _take(population: LabeledPopulation, indices: np.ndarray) -> LabeledPopulation:
    return LabeledPopulation(population.X[indices], population.y[indices])


def _configured_clone(model: Any, seed: int, workers: int) -> Any:
    result = clone(model)
    updates = {}
    for key in result.get_params():
        if key.rsplit('__', maxsplit=1)[-1] == 'random_state':
            updates[key] = seed
        elif key.rsplit('__', maxsplit=1)[-1] == 'n_jobs':
            updates[key] = workers
    return result.set_params(**updates)


def _fit_options(model: Any, sample_weight: np.ndarray | None, rows: int) -> dict[str, np.ndarray]:
    if sample_weight is None:
        return {}
    weights = np.asarray(sample_weight)
    if weights.shape != (rows,) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Sample weights must be positive, finite and aligned with training rows')
    if isinstance(model, Pipeline):
        name, final = model.steps[-1]
        if has_fit_parameter(final, 'sample_weight'):
            return {f'{name}__sample_weight': weights}
    elif has_fit_parameter(model, 'sample_weight'):
        return {'sample_weight': weights}
    raise ValueError(f'{type(model).__name__} does not support sample_weight through its fit API')


def _prediction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray,
    probabilities: np.ndarray | None,
) -> dict[str, Any]:
    labels = np.arange(len(classes))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    true_positive = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    precision = true_positive / np.maximum(predicted_count, 1)
    recall = true_positive / np.maximum(support, 1)
    f1 = 2 * true_positive / np.maximum(predicted_count + support, 1)
    false_positive = predicted_count - true_positive
    report: dict[str, Any] = {
        'weighted_f1': float(np.average(f1, weights=support)),
        'macro_f1': float(np.mean(f1)),
        'accuracy': float(true_positive.sum() / len(y_true)),
        'balanced_accuracy': float(np.mean(recall[support > 0])),
        'confusion_matrix': matrix.tolist(),
        'per_class': {
            str(label): {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'support': int(support[i]),
                'false_positive_rate': (
                    float(false_positive[i] / (len(y_true) - support[i])) if len(y_true) > support[i] else None
                ),
            }
            for i, label in enumerate(classes)
        },
        'probability_status': 'unavailable',
    }
    if probabilities is not None:
        correct_probability = probabilities[np.arange(len(y_true)), y_true]
        confidence = probabilities.max(axis=1)
        correct = probabilities.argmax(axis=1) == y_true
        bins = np.minimum((10 * confidence).astype(int), 9)
        calibration = sum(
            float(np.mean(mask) * abs(correct[mask].mean() - confidence[mask].mean()))
            for mask in (bins == bin_id for bin_id in np.unique(bins))
        )
        report.update(
            probability_status='measured',
            log_loss=float(log_loss(y_true, probabilities, labels=labels)),
            multiclass_brier_score=float(np.mean(np.square(probabilities).sum(axis=1) - 2 * correct_probability + 1)),
            top_label_calibration_error_10_fixed_bins=calibration,
        )
    return report


def evaluate_classifier_validation(
    model: Any,
    training: LabeledPopulation,
    validation: LabeledPopulation,
    *,
    classes: np.ndarray,
    seed: int,
    workers: int = 1,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit a new classifier and score one explicit real validation population."""
    _validate_population(training)
    _validate_population(validation)
    if workers < 1 or not 0 <= seed < 2**32:
        raise ValueError('Utility requires a positive worker count and an unsigned 32-bit seed')
    classes = np.asarray(classes)
    if classes.ndim != 1 or len(classes) < 2 or not np.array_equal(classes, np.unique(classes)):
        raise ValueError('Utility class names must be a sorted, unique vector of at least two labels')
    if len(set(map(str, classes))) != len(classes):
        raise ValueError('Utility labels must have unique report names')
    if training.X.shape[1] != validation.X.shape[1]:
        raise ValueError('Utility training and validation feature widths must agree')
    if not np.isfinite(training.X).all() or not np.isfinite(validation.X).all():
        raise ValueError('Utility requires finite classifier inputs after fitted preprocessing')
    if not np.isin(training.y, classes).all() or not np.isin(validation.y, classes).all():
        raise ValueError('Utility labels must come from the real training class vocabulary')

    train_labels = np.searchsorted(classes, training.y)
    y_eval = np.searchsorted(classes, validation.y)
    fit_classes, y_fit = np.unique(train_labels, return_inverse=True)
    population = {
        'training_rows': len(training.y),
        'validation_rows': len(validation.y),
        'training_per_class': {str(label): int(np.sum(train_labels == i)) for i, label in enumerate(classes)},
    }
    if len(fit_classes) < 2:
        return {'status': 'insufficient_training_classes', **population}

    estimator = _configured_clone(model, seed, workers)
    options = _fit_options(estimator, sample_weight, len(training.y))
    process = psutil.Process()
    baseline_rss = process.memory_info().rss
    starting_cpu = process_time()
    started = perf_counter()
    execution_config = {'evaluation': {'n_jobs': workers}}
    with threadpool_limits(limits=workers):
        fit_estimator(estimator, training.X, y_fit, config=execution_config, options=options)
        training_seconds = perf_counter() - started
        training_cpu_seconds = process_time() - starting_cpu
        after_fit_rss = process.memory_info().rss
        inference_start = perf_counter()
        evaluation_features: np.ndarray | pd.DataFrame = validation.X
        # LightGBM assigns fitted names even for numpy inputs and enforces them at prediction.
        fitted_names = getattr(estimator, 'feature_names_in_', None)
        if fitted_names is not None:
            evaluation_features = pd.DataFrame(validation.X, columns=fitted_names)
        local_predictions = np.asarray(predict_estimator(estimator, evaluation_features, execution_config), dtype=int)
        prediction = fit_classes[local_predictions]
        probabilities = None
        if hasattr(estimator, 'predict_proba'):
            source_probabilities = np.asarray(
                predict_estimator(estimator, evaluation_features, execution_config, method='predict_proba')
            )
            columns = fit_classes[np.asarray(estimator.classes_, dtype=int)]
            probabilities = np.zeros((len(y_eval), len(classes)))
            probabilities[:, columns] = source_probabilities
        inference_seconds = perf_counter() - inference_start
    return {
        'status': 'measured',
        **population,
        **_prediction_metrics(y_eval, prediction, classes, probabilities),
        'training_seconds': training_seconds,
        'training_process_cpu_seconds': training_cpu_seconds,
        'inference_seconds': inference_seconds,
        'process_rss_bytes_before_fit': baseline_rss,
        'process_rss_bytes_after_fit': after_fit_rss,
    }


def evaluate_validation_utility(
    real_training: LabeledPopulation,
    synthetic_training: LabeledPopulation,
    real_validation: LabeledPopulation,
    *,
    estimators: Mapping[str, Any],
    seed: int = 42,
    max_rows_per_class: int = 4096,
    max_validation_rows_per_class: int = 4096,
    workers: int = 1,
) -> dict[str, Any]:
    """Compare reuse of real training, synthetic training, and their combination on fixed real validation."""
    if not estimators or min(max_rows_per_class, max_validation_rows_per_class, workers) <= 0:
        raise ValueError('Utility requires estimators, positive row caps and a positive worker count')
    if not 0 <= seed < 2**32:
        raise ValueError('Utility seed must be an unsigned 32-bit integer')
    for population in (real_training, synthetic_training, real_validation):
        _validate_population(population)
        if population.X.shape[1] != real_training.X.shape[1]:
            raise ValueError('Utility populations must use the same feature representation')
    if real_validation is real_training or real_validation is synthetic_training:
        raise ValueError('Supply a separate real validation population')
    classes = np.unique(real_training.y)
    if len(classes) < 2:
        raise ValueError('Utility needs at least two real training classes')
    if not np.isin(real_validation.y, classes).all() or not np.isin(synthetic_training.y, classes).all():
        raise ValueError('Utility populations contain labels absent from real training')
    real_rows = _sample_positions(real_training.y, classes, max_rows_per_class, seed)
    synthetic_rows = _sample_positions(synthetic_training.y, classes, max_rows_per_class, seed)
    validation_rows = _sample_positions(real_validation.y, classes, max_validation_rows_per_class, seed)
    real = _take(real_training, real_rows)
    synthetic = _take(synthetic_training, synthetic_rows)
    validation = _take(real_validation, validation_rows)
    augmented = LabeledPopulation(np.concatenate((real.X, synthetic.X)), np.concatenate((real.y, synthetic.y)))
    conditions = {'TRTR': real, 'TSTR': synthetic, 'TR+STR': augmented}
    real_counts = {label: int(np.sum(real.y == label)) for label in classes}
    synthetic_counts = {label: int(np.sum(synthetic.y == label)) for label in classes}
    if len(synthetic_rows) < len(real_rows) and all(0 < synthetic_counts[c] <= real_counts[c] for c in classes):
        matched = _sample_positions(real.y, classes, synthetic_counts, seed)
        conditions['TRTR_TSTR_SIZE_MATCHED'] = _take(real, matched)
    return {
        'schema_version': 1,
        'evaluation_population': 'real_validation',
        'seed': seed,
        'workers': workers,
        'max_rows_per_class': max_rows_per_class,
        'max_validation_rows_per_class': max_validation_rows_per_class,
        'class_order': classes.tolist(),
        'classifier_types': {name: type(model).__name__ for name, model in estimators.items()},
        'classifiers': {
            name: {
                condition: evaluate_classifier_validation(
                    model, data, validation, classes=classes, seed=seed, workers=workers
                )
                for condition, data in conditions.items()
            }
            for name, model in estimators.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate explicit training and validation CSV roles without running a Stacking experiment."""
    import argparse
    from itertools import combinations
    import json
    from pathlib import Path

    from sklearn.preprocessing import StandardScaler
    import yaml

    from utils.synthetic_feature_quality import FittedFeatureSpace, evaluate_feature_space_quality
    from utils.synthetic_validation_inputs import (
        infer_training_features,
        load_stacking_feature_space,
        read_validation_csv,
    )

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--real-training', required=True, type=Path, help='Real classifier training CSV')
    parser.add_argument('--synthetic-training', required=True, type=Path, help='Synthetic training CSV')
    parser.add_argument(
        '--real-validation', required=True, type=Path, help='Real validation CSV reserved by the caller'
    )
    parser.add_argument('--label-column', default='Label', help='Shared label column')
    features = parser.add_mutually_exclusive_group()
    features.add_argument('--feature', action='append', help='Ordered predictive column (repeat for each feature)')
    features.add_argument('--trusted-stacking-bundle', type=Path, help='Trusted fitted Stacking joblib and its sidecar')
    parser.add_argument(
        '--classifier', action='append', choices=TABULAR_CLASSIFIERS, help='Reference model (repeatable)'
    )
    parser.add_argument('--config', type=Path, help='YAML containing Stacking classifier settings')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-rows-per-class', type=int, default=4096, help='Cap for each class in each training arm')
    parser.add_argument('--max-validation-rows-per-class', type=int, default=4096)
    parser.add_argument('--workers', type=int, default=1, help='Native CPU and estimator worker budget')
    parser.add_argument(
        '--feature-quality',
        choices=('euclidean', 'cityblock'),
        help='Add feature-space diagnostics and measure centroids in this classifier metric',
    )
    parser.add_argument('--quality-pairwise-rows', type=int, default=512, help='Pairwise diagnostic rows per class')
    parser.add_argument('--output', type=Path, help='New JSON output path (default is stdout)')
    args = parser.parse_args(argv)
    try:
        roles = {
            'real_training': args.real_training,
            'synthetic_training': args.synthetic_training,
            'real_validation': args.real_validation,
        }
        if any(a.samefile(b) for a, b in combinations(roles.values(), 2)):
            raise ValueError('Supply different input files for all three population roles')
        if min(args.max_rows_per_class, args.max_validation_rows_per_class, args.workers) <= 0:
            raise ValueError('Row caps and worker count must be positive')
        if not 0 <= args.seed < 2**32:
            raise ValueError('Utility seed must be an unsigned 32-bit integer')
        if args.feature_quality and not 2 <= args.quality_pairwise_rows <= 2048:
            raise ValueError('Quality requires 2–2048 pairwise rows')
        if args.output and args.output.exists():
            raise ValueError(f'Output already exists: {args.output}')
        config: dict[str, Any] = {}
        if args.config:
            loaded = yaml.safe_load(args.config.read_text(encoding='utf-8'))
            if not isinstance(loaded, dict):
                raise ValueError('Classifier configuration must be a YAML mapping')
            config = loaded
        estimator_names = args.classifier or ['Logistic Regression']
        models = reference_estimators(estimator_names, config)
        projection = None
        provenance: dict[str, str]
        if args.trusted_stacking_bundle:
            projection, provenance = load_stacking_feature_space(args.trusted_stacking_bundle)
            input_names = projection.input_feature_names
        else:
            input_names = tuple(args.feature or infer_training_features(args.real_training, args.label_column))
            provenance = {
                'feature_set': 'explicit' if args.feature else 'standalone_full_numeric',
                'scaler_fit': 'bounded_real_training',
            }
        populations = []
        source_info = {}
        seeds = np.random.SeedSequence(args.seed).generate_state(len(roles)).tolist()
        for (role, path), seed in zip(roles.items(), seeds):
            cap = args.max_validation_rows_per_class if role == 'real_validation' else args.max_rows_per_class
            x, y, source_info[role] = read_validation_csv(
                path, input_names, args.label_column, rows_per_class=cap, seed=seed
            )
            populations.append(LabeledPopulation(x, y))
        if projection is None:
            scaler = StandardScaler().fit(populations[0].X)
            projection = FittedFeatureSpace(input_names, input_names, scaler)
        real, synthetic, validation = [
            LabeledPopulation(projection.project(pop.X, input_names), pop.y) for pop in populations
        ]
        report = evaluate_validation_utility(
            real,
            synthetic,
            validation,
            estimators=models,
            seed=args.seed,
            max_rows_per_class=args.max_rows_per_class,
            max_validation_rows_per_class=args.max_validation_rows_per_class,
            workers=args.workers,
        )
        report.update(
            source_populations=source_info, representation=provenance, features=list(projection.model_feature_names)
        )
        if args.feature_quality:
            report['feature_quality'] = evaluate_feature_space_quality(
                real.X,
                real.y,
                synthetic.X,
                synthetic.y,
                projection.model_feature_names,
                sample_rows=max(2, args.max_rows_per_class),
                pairwise_rows=args.quality_pairwise_rows,
                seed=args.seed,
                classifier_distance=args.feature_quality,
            )
        serialized = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            with args.output.open('x', encoding='utf-8') as stream:
                stream.write(serialized + '\n')
        else:
            print(serialized)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
