#!/usr/bin/env python3
"""Paired exact training benchmark; isolated synthetic or trusted NPZ data."""

from typing import Any

import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402 - direct-script path bootstrap
import sklearn  # noqa: E402 - direct-script path bootstrap
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402 - direct-script path bootstrap
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402 - direct-script path bootstrap
from threadpoolctl import threadpool_limits  # noqa: E402 - direct-script path bootstrap
from Scripts.benchmark_gradient_boosting_exact import (  # noqa: E402 - CLI/path bootstrap
    array_hash,
    learned_state,
    rng_hash,
    tree_hash,
    timed,
)  # noqa: E402 - direct-script path bootstrap
from utils.stacking.gradient_training import (  # noqa: E402 - CLI/path bootstrap
    fit_gradient_training,
    validate_gradient_training_workers,
)  # noqa: E402 - direct-script path bootstrap


def run_fit(X, y, weights, params, workers, *, evidence=False):
    model = GradientBoostingClassifier(**params)
    audit: list[Any]
    stages, audit = [], []

    def monitor(i, estimator, local):
        stages.append(
            {
                'raw': array_hash(local['raw_predictions']),
                'mask': array_hash(local['sample_mask']),
                'rng': rng_hash(estimator._rng),
                'trees': [tree_hash(t.tree_) for t in estimator.estimators_[i]],
                'score': array_hash(estimator.train_score_[i]),
                'loss_history': array_hash(local['loss_history']) if 'loss_history' in local else None,
            }
        )
        return False

    options = {'sample_weight': weights, 'monitor': monitor if evidence else None}
    config = {'stacking': {'gradient_boosting_performance': {'training_workers': workers}}}
    fit_gradient_training(model, X, y, options, lambda m, a, b, kw: m.fit(a, b, **kw), config, audit=audit)
    return model, stages, audit


def signature(model, X, y):
    return {
        'learned': learned_state(model),
        'shared_rng': all(tree.random_state is model._rng for tree in model.estimators_.flat),
        'predict': array_hash(model.predict(X)),
        'probability': array_hash(model.predict_proba(X)),
        'decision': array_hash(model.decision_function(X)),
        'staged': {
            name: [array_hash(a) for a in getattr(model, name)(X[:1024])]
            for name in ('staged_predict', 'staged_predict_proba', 'staged_decision_function')
        },
        'confusion': array_hash(confusion_matrix(y, model.predict(X))),
        'macro_f1': f1_score(y, model.predict(X), average='macro'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=10000)
    parser.add_argument('--features', type=int, default=68)
    parser.add_argument('--classes', type=int, default=13)
    parser.add_argument('--stages', type=int, default=2)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--subsample', type=float, default=1.0)
    parser.add_argument('--learning-rate', type=float, default=0.1)
    parser.add_argument('--workers', type=validate_gradient_training_workers, default=2)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--npz', type=Path)
    parser.add_argument('--params-json', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.reps < 3 or args.workers in (0, 1) or args.output.exists():
        parser.error('require >=3 repetitions, candidate workers >=2/auto, new output')
    params = dict(
        random_state=args.seed,
        n_estimators=args.stages,
        max_depth=args.depth,
        subsample=args.subsample,
        learning_rate=args.learning_rate,
    )
    if args.params_json:
        params = json.loads(args.params_json.read_text())
    if args.npz:
        with np.load(args.npz, allow_pickle=False) as data:
            X, y, T, labels = (data[k] for k in ('X_train', 'y_train', 'X_test', 'y_test'))
            weights = data['sample_weight'] if 'sample_weight' in data.files else None
    else:
        rng = np.random.default_rng(args.seed)
        X = rng.normal(size=(args.rows, args.features)).astype(np.float32)
        y = np.argmax(X[:, : args.classes], axis=1)
        T = rng.normal(size=(1000, args.features)).astype(np.float32)
        labels = np.argmax(T[:, : args.classes], axis=1)
        weights = None
    trials = []
    with threadpool_limits(limits=1):
        # Full stage equality and baseline repeatability; also warms both modes.
        reference = None
        for workers in (1, 1, args.workers):
            model, stages, audit = run_fit(X, y, weights, params, workers, evidence=True)
            current = (signature(model, T, labels), stages)
            if reference is None:
                reference = current
            elif current != reference:
                raise AssertionError('learned state, outputs or stage state differ')
            if workers != 1 and not any(a['workers'] > 1 for a in audit):
                raise RuntimeError(f'Candidate not exercised: {audit}')
        del model, current
        for rep in range(args.reps):
            for workers in ((1, args.workers) if rep % 2 == 0 else (args.workers, 1)):
                (model, _, audit), timing = timed(lambda: run_fit(X, y, weights, params, workers))
                assert reference is not None
                if signature(model, T, labels) != reference[0]:
                    raise AssertionError('timed fit differs')
                if workers != 1 and not all(a['workers'] > 1 for a in audit):
                    raise RuntimeError(f'Candidate fell back: {audit}')
                trials.append({'mode': 'native' if workers == 1 else 'candidate', 'rep': rep, 'audit': audit, **timing})
                del model
    base = statistics.median(t['seconds'] for t in trials if t['mode'] == 'native')
    candidate = statistics.median(t['seconds'] for t in trials if t['mode'] == 'candidate')
    result = {
        'sklearn': sklearn.__version__,
        'numpy': np.__version__,
        'shape': X.shape,
        'source': str(args.npz) if args.npz else 'synthetic, not production',
        'params': params,
        'workers': args.workers,
        'exact': True,
        'trials': trials,
        'native_median': base,
        'candidate_median': candidate,
        'speedup': base / candidate,
        'runtime_reduction': 1 - candidate / base,
        'passes_5pct': candidate <= 0.95 * base,
        'input_hashes': {name: array_hash(value) for name, value in [('X', X), ('y', y), ('T', T), ('labels', labels)]},
    }
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, default=repr)
    print(json.dumps({key: value for key, value in result.items() if key not in ('trials', 'input_hashes')}, indent=2))


if __name__ == '__main__':
    main()
