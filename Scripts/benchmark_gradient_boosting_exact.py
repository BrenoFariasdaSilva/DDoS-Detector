#!/usr/bin/env python3
"""Isolated paired GB benchmark. No production files or caches are written."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402 - direct-script path bootstrap
import psutil  # noqa: E402 - direct-script path bootstrap
import sklearn  # noqa: E402 - direct-script path bootstrap
from sklearn.datasets import make_classification  # noqa: E402 - direct-script path bootstrap
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402 - direct-script path bootstrap
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402 - direct-script path bootstrap
from sklearn.model_selection import train_test_split  # noqa: E402 - direct-script path bootstrap
from threadpoolctl import threadpool_limits  # noqa: E402 - direct-script path bootstrap
from utils.stacking.gradient_prediction import predict_gradient_bounded  # noqa: E402 - direct-script path bootstrap
from utils.stacking.gradient_profile import (  # noqa: E402 - CLI/path bootstrap
    fit_gradient_profiled,
    resource_snapshot,
)  # noqa: E402 - direct-script path bootstrap


def array_hash(a):
    a = np.asarray(a)
    if a.dtype.hasobject:
        return hashlib.sha256(repr(a.tolist()).encode()).hexdigest()
    digest = hashlib.sha256()
    digest.update(str(a.dtype).encode())
    digest.update(repr(a.shape).encode())
    if a.ndim == 0:
        digest.update(a.tobytes())
    else:
        for start in range(0, len(a), 100_000):
            digest.update(np.ascontiguousarray(a[start : start + 100_000]).tobytes())
    return digest.hexdigest()


def rng_hash(rng):
    name, keys, pos, has_gauss, gauss = rng.get_state()
    return (name, array_hash(keys), int(pos), int(has_gauss), float(gauss))


def tree_hash(tree):
    names = (
        'children_left',
        'children_right',
        'feature',
        'threshold',
        'value',
        'impurity',
        'n_node_samples',
        'weighted_n_node_samples',
        'missing_go_to_left',
    )
    return {
        'arrays': {name: array_hash(getattr(tree, name)) for name in names if hasattr(tree, name)},
        'node_count': tree.node_count,
        'max_depth': tree.max_depth,
        'n_features': tree.n_features,
    }


def learned_state(model):
    arrays = ('classes_', 'train_score_', 'oob_improvement_', 'oob_scores_', 'oob_score_')
    return {
        'params': model.get_params(deep=False),
        'rng': rng_hash(model._rng),
        'estimators_shape': model.estimators_.shape,
        'trees': [tree_hash(est.tree_) for est in model.estimators_.flat],
        'arrays': {name: array_hash(getattr(model, name)) for name in arrays if hasattr(model, name)},
        'n_estimators': model.n_estimators_,
        'n_features': model.n_features_in_,
        'max_features': model.max_features_,
        'n_classes': model.n_classes_,
        'init_type': type(model.init_).__name__,
        'init_arrays': {
            name: array_hash(getattr(model.init_, name))
            for name in ('classes_', 'class_prior_')
            if hasattr(model.init_, name)
        },
    }


def assert_exact(a, b, label):
    if a != b:
        raise AssertionError(f'Exact equivalence failure: {label}')


class PeakSampler:
    def __enter__(self):
        self.stop = threading.Event()
        self.values = []
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def run(self):
        process = psutil.Process()
        while not self.stop.is_set():
            try:
                memory = process.memory_full_info()
                self.values.append(
                    (
                        memory.rss,
                        getattr(memory, 'pss', None),
                        getattr(memory, 'uss', None),
                        psutil.virtual_memory().available,
                    )
                )
            except psutil.Error:
                pass
            self.stop.wait(0.1)

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()

    def summary(self):
        def aggregate(index, op):
            values = [v[index] for v in self.values if v[index] is not None]
            return op(values) if values else None

        return {
            'peak_rss': aggregate(0, max),
            'peak_pss': aggregate(1, max),
            'peak_uss': aggregate(2, max),
            'min_available': aggregate(3, min),
            'samples': len(self.values),
        }


def timed(fn):
    before = resource_snapshot()
    with PeakSampler() as sampler:
        start = time.perf_counter()
        result = fn()
        seconds = time.perf_counter() - start
    after = resource_snapshot()
    return result, {'seconds': seconds, **sampler.summary(), 'before': before, 'after': after}


def fit_with_evidence(X, y, weights, params, candidate=False, profile_dir=None, integration=False):
    m = GradientBoostingClassifier(**params)
    stages = []

    def monitor(index, model, local):
        # Stage hashes are expensive and intentionally outside timed performance trials.
        stages.append(
            {
                'index': index,
                'raw': array_hash(local['raw_predictions']),
                'mask': array_hash(local['sample_mask']),
                'rng': rng_hash(model._rng),
                'trees': [tree_hash(t.tree_) for t in model.estimators_[index]],
                'score': array_hash(model.train_score_[index]),
                'validation_loss_history': array_hash(local['loss_history']) if 'loss_history' in local else None,
            }
        )
        return False

    options = {'sample_weight': weights, 'monitor': monitor}
    if candidate and integration:
        import stacking

        cfg = {'stacking': {'gradient_boosting_performance': {'profile_directory': profile_dir}}}
        stacking.fit_classifier_with_progress(m, X, y, 'Benchmark', 'Gradient Boosting', config=cfg, fit_kwargs=options)
    elif candidate:
        fit_gradient_profiled(m, X, y, options, profile_dir)
    else:
        m.fit(X, y, **options)
    return m, stages


def verify_exact(X, y, T, labels, weights, params, block_rows, profile_dir=None, integration=False):
    first, first_stages = fit_with_evidence(X, y, weights, params)
    control, control_stages = fit_with_evidence(X, y, weights, params)
    candidate, candidate_stages = fit_with_evidence(X, y, weights, params, True, profile_dir, integration)
    assert_exact(learned_state(first), learned_state(control), 'baseline repeatability')
    assert_exact(first_stages, control_stages, 'baseline stage repeatability')
    assert_exact(learned_state(first), learned_state(candidate), 'candidate learned state')
    assert_exact(first_stages, candidate_stages, 'candidate stage raw predictions, masks and RNG')
    for method in ('predict', 'predict_proba', 'decision_function'):
        assert_exact(
            array_hash(getattr(first, method)(T)),
            array_hash(predict_gradient_bounded(candidate, T, block_rows, method)),
            method,
        )
    # Staged predictions on a bounded diagnostic subset; fit monitor checked every training row.
    subset = T[: min(1024, len(T))]
    for name in ('staged_predict', 'staged_predict_proba', 'staged_decision_function'):
        assert_exact(
            [array_hash(a) for a in getattr(first, name)(subset)],
            [array_hash(a) for a in getattr(candidate, name)(subset)],
            name,
        )
    p0, p1 = first.predict(T), predict_gradient_bounded(candidate, T, block_rows)
    assert_exact(array_hash(confusion_matrix(labels, p0)), array_hash(confusion_matrix(labels, p1)), 'confusion matrix')
    assert_exact(f1_score(labels, p0, average='macro'), f1_score(labels, p1, average='macro'), 'macro F1')
    return {'exact': True, 'stages': int(first.n_estimators_), 'fit_state_and_rng': True, 'staged_outputs': True}


def summary(values):
    return {
        'median_seconds': statistics.median(values),
        'min_seconds': min(values),
        'max_seconds': max(values),
        'trials': values,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=800)
    parser.add_argument('--test-rows', type=int, default=1200)
    parser.add_argument('--features', type=int, default=12)
    parser.add_argument('--classes', type=int, default=3)
    parser.add_argument('--stages', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--block-rows', type=int, default=200)
    parser.add_argument(
        '--npz',
        type=Path,
        help='Trusted isolated NPZ: X_train,y_train,X_test,y_test, optional sample_weight; never production cache',
    )
    parser.add_argument('--params-json', type=Path, help='Resolved effective sklearn params JSON (scalar JSON only)')
    parser.add_argument(
        '--integration', action='store_true', help='Exercise actual stacking.py fit wrapper (requires repository deps)'
    )
    parser.add_argument(
        '--profile-dir', type=Path, help='Optional isolated stage evidence profiles for exactness trial only'
    )
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (
        args.reps < 3
        or args.block_rows < 1
        or min(args.rows, args.test_rows, args.features, args.classes, args.stages) < 1
    ):
        parser.error('require positive dimensions, blocks and at least three repetitions')
    if args.output.exists():
        parser.error('output already exists; use new isolated filename')
    params = {'random_state': args.seed, 'n_estimators': args.stages, 'max_depth': 3}
    if args.params_json:
        params = json.loads(args.params_json.read_text())
    if args.npz:
        with np.load(args.npz, allow_pickle=False) as data:
            X, y, T, labels = (data[k] for k in ('X_train', 'y_train', 'X_test', 'y_test'))
            weights = data['sample_weight'] if 'sample_weight' in data.files else None
        source = str(args.npz.resolve())
    else:
        features, targets = make_classification(
            n_samples=args.rows + args.test_rows,
            n_features=args.features,
            n_informative=min(args.features, max(4, args.classes * 2)),
            n_redundant=0,
            n_classes=args.classes,
            random_state=args.seed,
        )
        X, T, y, labels = train_test_split(
            features, targets, test_size=args.test_rows, stratify=targets, random_state=args.seed
        )
        weights = None
        del features, targets
        source = 'synthetic stratified fixture, NOT CICDDoS2019'
    with threadpool_limits(limits=1):
        exact = verify_exact(
            X,
            y,
            T,
            labels,
            weights,
            params,
            args.block_rows,
            str(args.profile_dir) if args.profile_dir else None,
            args.integration,
        )
        # Warm each path on a separate completed model; no timed fit state reuse.
        warm = GradientBoostingClassifier(**params).fit(X, y, sample_weight=weights)
        warm.predict(T)
        predict_gradient_bounded(warm, T, args.block_rows)
        del warm
        trials = []
        for rep in range(args.reps):
            for mode in (('baseline', 'bounded') if rep % 2 == 0 else ('bounded', 'baseline')):
                model = GradientBoostingClassifier(**params)
                _, fit = timed(lambda model=model: model.fit(X, y, sample_weight=weights))
                # No fit change: compare identical fits, not a claimed training optimization.
                predicted, prediction = timed(
                    lambda model=model: (
                        model.predict(T) if mode == 'baseline' else predict_gradient_bounded(model, T, args.block_rows)
                    )
                )
                metrics, evaluation = timed(
                    lambda predicted=predicted: (
                        confusion_matrix(labels, predicted),
                        f1_score(labels, predicted, average='macro'),
                    )
                )
                trials.append(
                    {
                        'rep': rep,
                        'mode': mode,
                        'fit': fit,
                        'prediction': prediction,
                        'metrics': evaluation,
                        'prediction_hash': array_hash(predicted),
                        'metric_hash': array_hash(metrics[0]),
                        'macro_f1': metrics[1],
                    }
                )
                del model, predicted
        assert_exact(len({t['prediction_hash'] for t in trials}), 1, 'all timing trial predictions')
    result = {
        'source': source,
        'sklearn': sklearn.__version__,
        'numpy': np.__version__,
        'params': params,
        'exact': exact,
        'block_rows': args.block_rows,
        'train_shape': X.shape,
        'test_shape': T.shape,
        'dtype': str(X.dtype),
        'class_counts': {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        'input_hashes': {
            key: array_hash(value) for key, value in [('X_train', X), ('y_train', y), ('X_test', T), ('y_test', labels)]
        },
        'environment': resource_snapshot(full=True),
        'trials': trials,
        'summary': {},
    }
    for phase in ('fit', 'prediction', 'metrics'):
        base = summary([t[phase]['seconds'] for t in trials if t['mode'] == 'baseline'])
        candidate = summary([t[phase]['seconds'] for t in trials if t['mode'] == 'bounded'])
        speedup = base['median_seconds'] / candidate['median_seconds']
        result['summary'][phase] = {
            'baseline': base,
            'candidate': candidate,
            'speedup': speedup,
            'runtime_reduction_percent': 100 * (1 - 1 / speedup),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, default=repr, allow_nan=False)
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
