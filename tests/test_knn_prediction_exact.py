"""Exact output and fallback tests for the real native estimator."""

from typing import Literal

from typing import Any

import ast
import os
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
from threadpoolctl import threadpool_limits
from utils.stacking.knn_prediction import predict_knn, _resources

CONFIG = {
    'evaluation': {'n_jobs': 1, 'feature_extraction_n_jobs': 1},
    'stacking': {'knn_performance': {'native_threads': 2}},
}


def exact(test, a, b):
    if isinstance(a, tuple):
        for x, y in zip(a, b):
            exact(test, x, y)
    else:
        test.assertEqual(a.dtype, b.dtype)
        test.assertEqual(a.shape, b.shape)
        test.assertEqual(a.tobytes(), b.tobytes())


class KNNExactTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'OMP_NUM_THREADS': '1', 'DDOS_KNN_NATIVE_THREADS': '2', 'DDOS_KNN_PROFILE': '0'})
        env.start()
        self.addCleanup(env.stop)

    def test_actual_kernels_with_duplicates_ties_and_zero_distance(self):
        if (_resources() or (0, 0))[0] < 2:
            self.skipTest('two admitted CPUs required')
        algorithm: Literal["auto", "brute"]
        weights: Literal["uniform", "distance"]
        for seed in (21, 43):
            rng = np.random.default_rng(seed)
            for dim, algorithm in ((20, 'auto'), (48, 'auto'), (68, 'auto'), (10, 'brute')):
                for dtype in ('float32', 'float64'):
                    # > 4*256*2 queries, so both native calls use the same strategy.
                    X = rng.integers(-2, 3, size=(700, dim)).astype(dtype)
                    X[:35] = 0
                    Q = np.ascontiguousarray(np.tile(X, (4, 1)))
                    Q[40:80] = 1
                    y = rng.choice([2, 7, 19], size=len(X), p=[0.7, 0.2, 0.1])
                    # Query count > train count also guarantees parallel-on-X.
                    for k, weights in ((5, 'uniform'), (11, 'distance')):
                        with self.subTest(seed=seed, dim=dim, algorithm=algorithm, dtype=dtype, weights=weights):
                            model = KNeighborsClassifier(
                                n_jobs=1, n_neighbors=k, algorithm=algorithm, weights=weights
                            ).fit(X, y)
                            state = pickle.dumps(model)
                            with threadpool_limits(limits=1):
                                for method in ('kneighbors', 'predict_proba', 'predict'):
                                    a = getattr(model, method)(Q)
                                    audit: dict[Any, Any] = {}
                                    b = predict_knn(model, Q, CONFIG, method, _audit=audit)
                                    self.assertTrue(audit['applied'], audit)
                                    exact(self, a, b)
                                    self.assertEqual(_openmp_effective_n_threads(), 1)
                                true = np.resize(y, len(Q))
                                exact(self, confusion_matrix(true, a), confusion_matrix(true, b))
                                self.assertEqual(f1_score(true, a, average='macro'), f1_score(true, b, average='macro'))
                            self.assertEqual(state, pickle.dumps(model))

    def test_fallbacks_do_not_touch_model_and_preserve_errors(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(80, 20))
        y = np.arange(80) % 3
        model = KNeighborsClassifier(n_jobs=1).fit(X, y)
        q: Any
        config: Any
        for q, config in [
            (X[:3], CONFIG),
            (csr_matrix(X), CONFIG),
            (X[::-1], CONFIG),
            (X, {'evaluation': {'feature_set_workers': {'full': 1}}}),
            (X, {'evaluation': {'n_jobs': 2}}),
        ]:
            audit: dict[Any, Any] = {}
            exact(self, model.predict(q), predict_knn(model, q, config, _audit=audit))
            self.assertFalse(audit['applied'])
        with patch.dict(os.environ, {'DDOS_KNN_NATIVE_THREADS': '0'}):
            with patch.object(model, 'predict', wraps=model.predict) as spy:
                predict_knn(model, X, CONFIG)
                spy.assert_called_once_with(X)
        for algorithm in ('kd_tree', 'ball_tree'):
            tree_model = KNeighborsClassifier(n_jobs=1, algorithm=algorithm).fit(X, y)
            audit = {}
            exact(self, tree_model.predict(X), predict_knn(tree_model, X, CONFIG, _audit=audit))
            self.assertFalse(audit['applied'])
        with patch('utils.stacking.knn_prediction._resources', return_value=None):
            audit = {}
            predict_knn(model, np.tile(X, (40, 1)), CONFIG, _audit=audit)
            self.assertFalse(audit['applied'])
        invalid = np.tile(X, (40, 1))
        invalid[-1, 0] = np.nan
        with self.assertRaises(ValueError) as baseline:
            model.predict(invalid)
        audit = {}
        with threadpool_limits(limits=1):
            with self.assertRaises(ValueError) as candidate:
                predict_knn(model, invalid, CONFIG, _audit=audit)
            self.assertEqual(_openmp_effective_n_threads(), 1)
        self.assertEqual(str(baseline.exception), str(candidate.exception))

    def test_memmap_and_non_knn(self):
        from sklearn.dummy import DummyClassifier

        X = np.arange(300, dtype='float64').reshape(30, 10)
        y = np.arange(len(X)) % 2
        model = KNeighborsClassifier(n_jobs=1).fit(X, y)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'X.npy'
            np.save(path, X)
            mapped = np.load(path, mmap_mode='r')
            exact(self, model.predict(mapped), predict_knn(model, mapped, CONFIG))
            exact(self, mapped, X)
        other = DummyClassifier().fit(X, y)
        with patch.object(other, 'predict', wraps=other.predict) as spy:
            predict_knn(other, X, CONFIG)
            spy.assert_called_once_with(X)

    def test_integration_preserves_precomputed_and_other_estimator_paths(self):
        # Exercise the actual evaluator dispatch assignment without importing
        # the optional full application dependency stack.
        path = Path(__file__).resolve().parents[1] / 'utils' / 'stacking' / 'individual_evaluation.py'
        tree = ast.parse(path.read_text())
        func = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate_individual_classifier'
        )
        stmt = next(
            n
            for n in ast.walk(func)
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'y_pred'
        )
        code = compile(ast.Module(body=[stmt], type_ignores=[]), str(path), 'exec')
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
        from sklearn.dummy import DummyClassifier

        X = np.arange(300, dtype='float64').reshape(30, 10)
        y = np.arange(30) % 3
        model = KNeighborsClassifier(n_jobs=1).fit(X, y)
        namespace: dict[str, Any] = dict(
            model=model,
            X_test=X,
            config=CONFIG,
            CONFIG={},
            np=np,
            GradientBoostingClassifier=GradientBoostingClassifier,
            RandomForestClassifier=RandomForestClassifier,
            predict_random_forest=lambda *_args, **_kwargs: self.fail('RF path'),
            predict_gradient_bounded=lambda *_: self.fail('GB path'),
            gradient_prediction_rows=lambda *_: 0,
            predict_knn=predict_knn,
            precomputed_predictions=None,
        )
        namespace['_runtime'] = SimpleNamespace(**namespace)
        exec(code, namespace)
        exact(self, model.predict(X), namespace['y_pred'])
        namespace['precomputed_predictions'] = y
        namespace['_runtime'].predict_knn = lambda *_: self.fail('precomputed route must not predict')
        exec(code, namespace)
        exact(self, y, namespace['y_pred'])
        namespace.update(model=DummyClassifier().fit(X, y), precomputed_predictions=None)
        namespace['_runtime'].predict_knn = predict_knn
        exec(code, namespace)
        exact(self, namespace['model'].predict(X), namespace['y_pred'])


if __name__ == '__main__':
    unittest.main()
