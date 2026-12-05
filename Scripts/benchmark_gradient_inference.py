"""Paired exact, inference-only benchmark for the opt-in Gradient Boosting auto mode."""

from typing import Any

import argparse
import hashlib
import json
import pickle
import platform
import statistics
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_info, threadpool_limits

from Scripts.benchmark_gradient_boosting_exact import array_hash, timed
from utils.stacking.gradient_profile import resource_snapshot
from utils.stacking.gradient_prediction import (
    automatic_gradient_prediction_rows,
    predict_gradient_bounded,
)


def exact(a, b):
    if a.dtype != b.dtype or a.shape != b.shape or array_hash(a) != array_hash(b):
        raise AssertionError('Prediction bytes differ')


def digest(value):
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def run(args):
    source: str | dict[str, str]
    params: dict[str, Any] = dict(
        random_state=args.seed,
        n_estimators=args.stages,
        max_depth=7 if args.optimized else 3,
        learning_rate=0.01 if args.optimized else 0.1,
        subsample=0.8 if args.optimized else 1.0,
    )
    if args.params_json:
        params = json.loads(args.params_json.read_text())
    if args.model:
        # Joblib/pickle deserialization is safe only for trusted local artifacts.
        loaded = joblib.load(args.model)
        model = loaded['model'] if isinstance(loaded, dict) else loaded
        if type(model) is not GradientBoostingClassifier:
            raise ValueError('expected an ordinary fitted GradientBoostingClassifier')
        params = model.get_params(deep=False)
        T = np.load(args.query_npy, mmap_mode='r', allow_pickle=False)
        labels = np.load(args.labels_npy, mmap_mode='r', allow_pickle=False)
        X = None
        source = {
            'model': str(args.model.resolve()),
            'query': str(args.query_npy.resolve()),
            'labels': str(args.labels_npy.resolve()),
        }
    elif args.npz:
        with np.load(args.npz, allow_pickle=False) as data:
            X, y, T, labels = (data[key] for key in ('X_train', 'y_train', 'X_test', 'y_test'))
            weights = data['sample_weight'] if 'sample_weight' in data else None
        source = str(args.npz.resolve())
    else:
        X, y = make_classification(
            n_samples=args.train_rows,
            n_features=args.features,
            n_informative=min(args.features, 12),
            n_redundant=0,
            n_classes=args.classes,
            random_state=args.seed,
        )
        # Query is independent, with no fitting or feature changes during trials.
        T = np.random.default_rng(args.seed + 1).normal(size=(args.test_rows, args.features))
        T = T.astype(args.dtype, copy=False)
        labels = np.arange(len(T)) % args.classes
        weights = None
        source = 'synthetic, not CICDDoS2019'
    if not args.model:
        assert X is not None
        model = GradientBoostingClassifier(**params).fit(X, y, sample_weight=weights)
    if labels.ndim != 1 or len(labels) != len(T):
        raise ValueError('labels must be a row-aligned 1D vector in fitted class order')
    if not np.isin(labels, model.classes_).all():
        raise ValueError('labels must use the fitted model label encoding')
    environment = resource_snapshot(full=True)
    rows = automatic_gradient_prediction_rows(model, T)
    if not rows:
        raise ValueError('auto route not eligible; use a supported version and larger dense query')
    before = digest(model)
    rng_before = digest(np.random.get_state())
    evidence = {}
    for method in ('predict', 'predict_proba', 'decision_function'):
        native = getattr(model, method)
        baseline = native(T)
        exact(baseline, native(T))
        exact(baseline, predict_gradient_bounded(model, T, 'auto', method))
        evidence[method] = array_hash(baseline)
        del baseline
    original = model.predict(T)
    candidate = predict_gradient_bounded(model, T, 'auto')
    exact(confusion_matrix(labels, original), confusion_matrix(labels, candidate))
    if f1_score(labels, original, average='macro') != f1_score(labels, candidate, average='macro'):
        raise AssertionError('Macro F1 differs')
    del original, candidate
    # Warm both paths separately, then alternate ordering across paired trials.
    model.predict(T)
    predict_gradient_bounded(model, T, 'auto')
    trials = []
    for rep in range(args.reps):
        for mode in (('native', 'auto') if rep % 2 == 0 else ('auto', 'native')):
            call = model.predict if mode == 'native' else lambda q: predict_gradient_bounded(model, q, 'auto')
            result, sample = timed(lambda: call(T))
            if array_hash(result) != evidence['predict']:
                raise AssertionError('Timed prediction differs')
            trials.append({'rep': rep, 'mode': mode, **sample})
            del result
    if digest(model) != before or digest(np.random.get_state()) != rng_before:
        raise AssertionError('Model or global RNG changed during inference')
    medians = {
        mode: statistics.median(t['seconds'] for t in trials if t['mode'] == mode) for mode in ('native', 'auto')
    }
    speedup = medians['native'] / medians['auto']
    return {
        'source': source,
        'python': platform.python_version(),
        'platform': platform.platform(),
        'sklearn': sklearn.__version__,
        'numpy': np.__version__,
        'pools': threadpool_info(),
        'params': params,
        'train_shape': X.shape if X is not None else None,
        'test_shape': T.shape,
        'environment': environment,
        'label_digest': array_hash(labels),
        'test_dtype': str(T.dtype),
        'input_digest': array_hash(T),
        'model_digest': before,
        'auto_block_rows': rows,
        'exact_outputs': evidence,
        'model_and_rng_unchanged': True,
        'trials': trials,
        'median_seconds': medians,
        'speedup': speedup,
        'runtime_reduction': 1 - 1 / speedup,
        'passes_5_percent_latency_gate': speedup >= 1 / 0.95,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-rows', type=int, default=650)
    parser.add_argument('--test-rows', type=int, default=100000)
    parser.add_argument('--features', type=int, default=68)
    parser.add_argument('--classes', type=int, default=13)
    parser.add_argument('--stages', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dtype', choices=('float32', 'float64'), default='float64')
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--optimized', action='store_true')
    parser.add_argument('--npz', type=Path, help='Trusted isolated data, not a production cache')
    parser.add_argument('--params-json', type=Path)
    parser.add_argument('--model', type=Path, help='Trusted isolated joblib model/bundle; never fit or modify it')
    parser.add_argument('--query-npy', type=Path, help='Read-only exact transformed held-out query matrix')
    parser.add_argument('--labels-npy', type=Path, help='Read-only exact row-aligned encoded labels')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.model and (args.npz or args.params_json or not args.query_npy or not args.labels_npy):
        parser.error('--model requires both .npy paths and excludes --npz/--params-json')
    if not args.model and (args.query_npy or args.labels_npy):
        parser.error('.npy paths require --model')
    if args.reps < 3:
        parser.error('at least 3 measured repetitions required')
    if args.output.exists():
        parser.error('output exists; choose a new path')
    with threadpool_limits(limits=1):
        result = run(args)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, default=str)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    'auto_block_rows',
                    'median_seconds',
                    'speedup',
                    'runtime_reduction',
                    'passes_5_percent_latency_gate',
                )
            }
        )
    )


if __name__ == '__main__':
    main()
