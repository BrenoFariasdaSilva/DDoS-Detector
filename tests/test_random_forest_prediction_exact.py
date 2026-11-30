"""Real-estimator exact inference and dispatch tests; no full app imports needed."""
import ast
import copy
import os
from pathlib import Path
import pickle
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
from joblib import dump
from scipy.sparse import csr_matrix
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score

from utils.stacking.disk_forest import DiskForestTrees, append_tree, write_disk_forest_bundle, load_classifier_bundle
from utils.stacking.random_forest_prediction import predict_random_forest, _resources

CONFIG = {'evaluation': {'n_jobs': 1, 'feature_extraction_n_jobs': 1, 'feature_set_workers': {}},
          'stacking': {'random_forest_performance': {'prediction_workers': 2}}}
MODULE = 'utils.stacking.random_forest_prediction'


def exact(a, b):
    np.testing.assert_array_equal(a, b)
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype.kind != 'O':
        assert a.tobytes() == b.tobytes()


class RandomForestPredictionTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'DDOS_RF_PREDICTION_WORKERS': '2', 'DDOS_RF_PROFILE': '0'})
        env.start(); self.addCleanup(env.stop)
        self.X, self.y = make_classification(n_samples=303, n_features=20, n_informative=9,
                                              n_classes=3, weights=[.75, .15, .1], random_state=23)
        self.X[:, 1] = self.X[:, 0]
        self.X[:8] = 0
        self.y = np.array([7, 13, 29])[self.y]
        self.model = RandomForestClassifier(n_estimators=7, n_jobs=1, random_state=31).fit(self.X, self.y)
        self.q = np.tile(self.X, (4, 1))
        # Exercise many waves cheaply in tests, including a partial final wave.
        rows = patch(MODULE + '._BLOCK_ROWS', 97)
        rows.start(); self.addCleanup(rows.stop)

    def candidate(self, model, X, method='predict'):
        if (_resources() or (0, 0))[0] < 2 or (_resources() or (0, 0))[1] < 600 * 1024**2:
            self.skipTest('requires admitted CPUs and memory')
        audit = {}
        out = predict_random_forest(model, X, CONFIG, method, _audit=audit)
        self.assertTrue(audit['applied'], audit)
        return out

    def test_exact_fit_state_and_metrics(self):
        for seed, classes, dim, depth, n_trees in [(7, 2, 48, None, 13), (9, 3, 68, 30, 9), (17, 3, 20, None, 11)]:
            X, y = make_classification(n_samples=313, n_features=dim, n_informative=8, n_classes=classes, random_state=seed)
            X[:, 1] = X[:, 0]; X[:10] = 0
            y = np.asarray([11, 21, 31])[y]
            # Same fitted model, including weighted/imbalanced/tied leaves.
            m = RandomForestClassifier(n_estimators=n_trees, max_depth=depth, n_jobs=1, random_state=seed,
                                       class_weight='balanced_subsample').fit(X, y, sample_weight=np.linspace(.1, 2, len(y)))
            before = pickle.dumps(m)
            rng_before = pickle.dumps(np.random.get_state())
            q = np.tile(X, (3, 1)); q[3:8] = np.nan
            for query in (q, q.astype('float32'), np.asfortranarray(q)):
                for method in ('predict', 'predict_proba'):
                    a = getattr(m, method)(query)
                    b = self.candidate(m, query, method)
                    exact(a, b)
                true = np.tile(y, 3)
                baseline_labels = m.predict(query)
                candidate_labels = self.candidate(m, query)
                exact(confusion_matrix(true, baseline_labels), confusion_matrix(true, candidate_labels))
                self.assertEqual(f1_score(true, baseline_labels, average='macro'), f1_score(true, candidate_labels, average='macro'))
            self.assertEqual(before, pickle.dumps(m))
            self.assertEqual(rng_before, pickle.dumps(np.random.get_state()))

    def test_memmap_and_legacy_bundle_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            np.save(path/'X.npy', self.q)
            mapped = np.load(path/'X.npy', mmap_mode='r')
            dump({'model': self.model}, path/'model.joblib')
            loaded = load_classifier_bundle(path/'model.joblib')['model']
            for method in ('predict', 'predict_proba'):
                exact(getattr(self.model, method)(self.q), self.candidate(loaded, mapped, method))
            exact(mapped, self.q)

    def test_disk_forest_keeps_native_single_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trees.zip'
            with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
                for i, tree in enumerate(self.model.estimators_):
                    append_tree(archive, i, tree)
            m = copy.copy(self.model)
            m.estimators_ = DiskForestTrees(path, m.n_estimators)
            artifact = Path(directory)/'published.joblib'
            try:
                write_disk_forest_bundle({'model': m}, artifact)
                recovered = load_classifier_bundle(artifact)['model']
                try:
                    audit = {}
                    with patch.object(recovered, 'predict', wraps=recovered.predict) as spy:
                        exact(self.model.predict(self.q), predict_random_forest(recovered, self.q, CONFIG, _audit=audit))
                        spy.assert_called_once_with(self.q)
                    self.assertFalse(audit['applied'])
                finally:
                    recovered.estimators_.close()
            finally:
                m.estimators_.close()

    def test_unsupported_and_disabled_paths(self):
        for model, q, config in [
                (self.model, self.q[:3], CONFIG), (self.model, self.q[::-1], CONFIG),
                (self.model, csr_matrix(self.q), CONFIG),
                (self.model, self.q, {'evaluation': {'feature_set_workers': {'full': 1}}}),
                (self.model, self.q, {'evaluation': {'n_jobs': 2}}),
                (self.model, self.q, {'evaluation': {'feature_extraction_n_jobs': 2}}),
                (RandomForestClassifier(n_jobs=1, n_estimators=3, random_state=2).fit(self.X, np.c_[self.y, self.y]), self.q, CONFIG)]:
            audit = {}
            exact(model.predict(q), predict_random_forest(model, q, config, _audit=audit))
            self.assertFalse(audit['applied'], audit)
        frame = pd.DataFrame(self.X, columns=[f'f{i}' for i in range(self.X.shape[1])])
        named = RandomForestClassifier(n_jobs=1, n_estimators=3, random_state=5).fit(frame, self.y)
        q = pd.concat([frame] * 4, ignore_index=True)
        audit = {}
        exact(named.predict(q), predict_random_forest(named, q, CONFIG, _audit=audit))
        self.assertFalse(audit['applied'])
        with patch(MODULE + '.multiprocessing.parent_process', return_value=object()):
            audit = {}
            exact(self.model.predict(self.q), predict_random_forest(self.model, self.q, CONFIG, _audit=audit))
            self.assertFalse(audit['applied'])
        for resource in (None, (1, 10**12), (2, 1)):
            with patch(MODULE+'._resources', return_value=resource):
                audit = {}
                exact(self.model.predict(self.q), predict_random_forest(self.model, self.q, CONFIG, _audit=audit))
                self.assertFalse(audit['applied'])
        for value in ('0', '8', 'invalid'):
            with patch.dict(os.environ, {'DDOS_RF_PREDICTION_WORKERS': value}), patch.object(self.model, 'predict', wraps=self.model.predict) as spy:
                predict_random_forest(self.model, self.q, CONFIG)
                spy.assert_called_once_with(self.q)

    def test_failure_and_cancellation_join_workers(self):
        if (_resources() or (0, 0))[0] < 2 or (_resources() or (0, 0))[1] < 600 * 1024**2:
            self.skipTest('requires admitted CPUs and memory')
        invalid = self.q.copy(); invalid[-1, 0] = np.inf
        with self.assertRaises(ValueError):
            self.model.predict(invalid)
        audit = {}
        with self.assertRaises(ValueError):
            predict_random_forest(self.model, invalid, CONFIG, _audit=audit)
        self.assertTrue(audit['applied']); self.assertEqual(audit['outcome'], 'failed')
        calls = []
        def cancel():
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError('cancelled')
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            predict_random_forest(self.model, self.q, CONFIG, cancellation_check=cancel)
        self.assertEqual(len(calls), 2)
        self.assertFalse(any(t.name.startswith('rf-predict') for t in threading.enumerate()))
        exact(self.model.predict(self.q), self.candidate(self.model, self.q))

    def test_evaluator_dispatch_and_precomputed(self):
        path = Path(__file__).resolve().parents[1]/'stacking.py'
        tree = ast.parse(path.read_text())
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate_individual_classifier')
        stmt = next(n for n in ast.walk(func) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'y_pred')
        code = compile(ast.Module(body=[stmt], type_ignores=[]), str(path), 'exec')
        env = dict(model=self.model, X_test=self.q, config=CONFIG, np=np,
                   GradientBoostingClassifier=GradientBoostingClassifier, RandomForestClassifier=RandomForestClassifier,
                   predict_random_forest=predict_random_forest, check_rf_prediction_cancelled=lambda: None,
                   predict_knn=lambda *_: self.fail('not KNN'), precomputed_predictions=None)
        exec(code, env); exact(self.model.predict(self.q), env['y_pred'])
        env.update(precomputed_predictions=self.y, predict_random_forest=lambda *_a, **_kw: self.fail('must not predict'))
        exec(code, env); exact(self.y, env['y_pred'])


if __name__ == '__main__':
    unittest.main()
