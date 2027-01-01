"""Real-estimator exact inference and dispatch tests; no full app imports needed."""

from typing import Any

import ast
import copy
import os
from types import SimpleNamespace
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
from utils.stacking.random_forest_prediction import (
    predict_random_forest,
    _resources,
    resolve_rf_prediction_settings,
    validate_rf_prediction_workers,
)

CONFIG = {
    'evaluation': {'n_jobs': 1, 'feature_extraction_n_jobs': 1, 'feature_set_workers': {}},
    'stacking': {'random_forest_performance': {'prediction_workers': 2}},
}
MODULE = 'utils.stacking.random_forest_prediction'


def exact(a, b):
    np.testing.assert_array_equal(a, b)
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype.kind != 'O':
        assert a.tobytes() == b.tobytes()


class RandomForestPredictionTests(unittest.TestCase):
    def setUp(self):
        self.X, self.y = make_classification(
            n_samples=303, n_features=20, n_informative=9, n_classes=3, weights=[0.75, 0.15, 0.1], random_state=23
        )
        self.X[:, 1] = self.X[:, 0]
        self.X[:8] = 0
        self.y = np.array([7, 13, 29])[self.y]
        self.model = RandomForestClassifier(n_estimators=7, n_jobs=1, random_state=31).fit(self.X, self.y)
        self.q = np.tile(self.X, (4, 1))
        # Exercise many waves cheaply in tests, including a partial final wave.
        rows = patch(MODULE + '._BLOCK_ROWS', 97)
        rows.start()
        self.addCleanup(rows.stop)

    def candidate(self, model, X, method='predict'):
        if (_resources() or (0, 0))[0] < 2 or (_resources() or (0, 0))[1] < 1500 * 1024**2:
            self.skipTest('requires admitted CPUs and memory')
        audit: dict[Any, Any] = {}
        out = predict_random_forest(model, X, CONFIG, method, _audit=audit)
        self.assertTrue(audit['applied'], audit)
        return out

    def test_exact_fit_state_and_metrics(self):
        for seed, classes, dim, depth, n_trees in [(7, 2, 48, None, 13), (9, 3, 68, 30, 9), (17, 3, 20, None, 11)]:
            X, y = make_classification(
                n_samples=313, n_features=dim, n_informative=8, n_classes=classes, random_state=seed
            )
            X[:, 1] = X[:, 0]
            X[:10] = 0
            y = np.asarray([11, 21, 31])[y]
            # Same fitted model, including weighted/imbalanced/tied leaves.
            m = RandomForestClassifier(
                n_estimators=n_trees, max_depth=depth, n_jobs=1, random_state=seed, class_weight='balanced_subsample'
            ).fit(X, y, sample_weight=np.linspace(0.1, 2, len(y)))
            before = pickle.dumps(m)
            rng_before = pickle.dumps(np.random.get_state())
            q = np.tile(X, (3, 1))
            q[3:8] = np.nan
            for query in (q, q.astype('float32'), np.asfortranarray(q)):
                for method in ('predict', 'predict_proba'):
                    a = getattr(m, method)(query)
                    b = self.candidate(m, query, method)
                    exact(a, b)
                true = np.tile(y, 3)
                baseline_labels = m.predict(query)
                candidate_labels = self.candidate(m, query)
                exact(confusion_matrix(true, baseline_labels), confusion_matrix(true, candidate_labels))
                self.assertEqual(
                    f1_score(true, baseline_labels, average='macro'), f1_score(true, candidate_labels, average='macro')
                )
            self.assertEqual(before, pickle.dumps(m))
            self.assertEqual(rng_before, pickle.dumps(np.random.get_state()))

    def test_memmap_and_legacy_bundle_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            np.save(path / 'X.npy', self.q)
            mapped = np.load(path / 'X.npy', mmap_mode='r')
            dump({'model': self.model}, path / 'model.joblib')
            loaded = load_classifier_bundle(path / 'model.joblib')['model']
            for method in ('predict', 'predict_proba'):
                exact(getattr(self.model, method)(self.q), self.candidate(loaded, mapped, method))
            exact(mapped, self.q)

    def test_disk_forest_keeps_native_single_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trees.zip'
            with zipfile.ZipFile(
                path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
            ) as archive:
                for i, tree in enumerate(self.model.estimators_):
                    append_tree(archive, i, tree)
            m = copy.copy(self.model)
            setattr(m, 'estimators_', DiskForestTrees(path, m.get_params()['n_estimators']))
            artifact = Path(directory) / 'published.joblib'
            try:
                write_disk_forest_bundle({'model': m}, artifact)
                recovered = load_classifier_bundle(artifact)['model']
                try:
                    audit: dict[Any, Any] = {}
                    with patch.object(recovered, 'predict', wraps=recovered.predict) as spy:
                        exact(
                            self.model.predict(self.q), predict_random_forest(recovered, self.q, CONFIG, _audit=audit)
                        )
                        spy.assert_called_once_with(self.q)
                    self.assertFalse(audit['applied'])
                finally:
                    recovered.estimators_.close()
            finally:
                getattr(m.estimators_, 'close')()

    def test_unsupported_and_disabled_paths(self):
        q: Any
        config: Any
        for model, q, config in [
            (self.model, self.q[:3], CONFIG),
            (self.model, self.q[::-1], CONFIG),
            (self.model, csr_matrix(self.q), CONFIG),
            (self.model, self.q, {'evaluation': {'feature_set_workers': {'full': 1}}}),
            (self.model, self.q, {'evaluation': {'n_jobs': 2}}),
            (self.model, self.q, {'evaluation': {'feature_extraction_n_jobs': 2}}),
            (
                RandomForestClassifier(n_jobs=1, n_estimators=3, random_state=2).fit(self.X, np.c_[self.y, self.y]),
                self.q,
                CONFIG,
            ),
        ]:
            audit: dict[Any, Any] = {}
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
            with patch(MODULE + '._resources', return_value=resource):
                audit = {}
                exact(self.model.predict(self.q), predict_random_forest(self.model, self.q, CONFIG, _audit=audit))
                self.assertFalse(audit['applied'])
        for value in (0, 1):
            disabled = {'stacking': {'random_forest_performance': {'prediction_workers': value}}}
            with patch.object(self.model, 'predict', wraps=self.model.predict) as spy:
                predict_random_forest(self.model, self.q, disabled)
                spy.assert_called_once_with(self.q)

    def test_auto_resource_caps_and_exact_outputs(self):
        native = self.model.predict(self.q)
        probabilities = self.model.predict_proba(self.q)
        mib = 1024**2
        cases: list[Any] = [
            ({}, (64, 32 * 1024 * mib), 4),
            ({}, (4, 32 * 1024 * mib), 3),
            ({}, (2, 32 * 1024 * mib), 2),
            ({}, (1, 32 * 1024 * mib), 1),
            ({}, (64, 1700 * mib), 4),
            ({}, (64, 1450 * mib), 3),
            ({}, (64, 1300 * mib), 2),
            ({}, (64, 1100 * mib), 1),
            ({}, None, 1),
        ]
        cases.append(({'stacking': {'random_forest_performance': {'prediction_workers': 8}}}, (64, 32 * 1024 * mib), 8))
        cases.append((CONFIG, (64, 32 * 1024 * mib), 2))
        for config, resource, expected in cases:
            for method, reference in [('predict', native), ('predict_proba', probabilities)]:
                with (
                    self.subTest(resource=resource, expected=expected, method=method),
                    patch(MODULE + '._resources', return_value=resource),
                ):
                    audit: dict[Any, Any] = {}
                    exact(reference, predict_random_forest(self.model, self.q, config, method, _audit=audit))
                    self.assertEqual(audit['workers'], expected, audit)
                    self.assertEqual(audit['applied'], expected > 1, audit)
        with patch(MODULE + '._resources', return_value=(64, 32 * 1024 * mib)):
            audit = {}
            q = self.q[: 3 * 97]
            exact(self.model.predict(q), predict_random_forest(self.model, q, _audit=audit))
            self.assertEqual(audit['workers'], 3)

    def test_settings_and_legacy_environment_ignored(self):
        self.assertEqual(resolve_rf_prediction_settings({}), {'prediction_workers': 'auto', 'profile': False})
        file_config = {'stacking': {'random_forest_performance': {'prediction_workers': 2, 'profile': True}}}
        self.assertEqual(
            resolve_rf_prediction_settings(file_config, SimpleNamespace(rf_prediction_workers=None, rf_profile=None)),
            {'prediction_workers': 2, 'profile': True},
        )
        self.assertEqual(
            resolve_rf_prediction_settings(file_config, SimpleNamespace(rf_prediction_workers=0, rf_profile=False)),
            {'prediction_workers': 0, 'profile': False},
        )
        for value in (False, True, -1, 9, 2.0, None, 'invalid'):
            with self.assertRaises(ValueError):
                validate_rf_prediction_workers(value)
        for value in (None, 'false', 1):
            with self.assertRaises(ValueError):
                resolve_rf_prediction_settings({'stacking': {'random_forest_performance': {'profile': value}}})
        with (
            patch.dict(os.environ, {'DDOS_RF_PREDICTION_WORKERS': '0', 'DDOS_RF_PROFILE': '1'}),
            patch(MODULE + '._resources', return_value=(64, 32 * 1024**3)),
        ):
            audit: dict[Any, Any] = {}
            exact(self.model.predict(self.q), predict_random_forest(self.model, self.q, _audit=audit))
            self.assertEqual(audit['workers'], 4)

    def test_cli_and_yaml_wiring(self):
        import argparse
        import yaml

        root = Path(__file__).resolve().parents[1]
        for filename in ('config.yaml', 'config.yaml.example'):
            with (root / filename).open() as stream:
                self.assertEqual(
                    resolve_rf_prediction_settings(yaml.safe_load(stream)),
                    {'prediction_workers': 'auto', 'profile': False},
                )
        tree = ast.parse((root / 'utils/stacking/cli_config.py').read_text())
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'build_cli_parser')
        # Compile the actual option declarations without importing heavyweight app dependencies.
        declarations = [
            n
            for n in ast.walk(func)
            if isinstance(n, (ast.Expr, ast.Assign))
            and (
                '--rf-prediction-workers' in ast.unparse(n)
                or 'rf_profile_group' in ast.unparse(n)
                or 'set_defaults(rf_profile=None)' in ast.unparse(n)
            )
        ]
        parser = argparse.ArgumentParser()
        exec(
            compile(ast.Module(body=sorted(declarations, key=lambda n: n.lineno), type_ignores=[]), '<rf cli>', 'exec'),
            {'parser': parser, 'validate_rf_prediction_workers': validate_rf_prediction_workers},
        )
        args = parser.parse_args(['--rf-prediction-workers', '8', '--rf-profile'])
        self.assertEqual(resolve_rf_prediction_settings({}, args), {'prediction_workers': 8, 'profile': True})
        self.assertEqual(
            resolve_rf_prediction_settings({}, parser.parse_args([])), {'prediction_workers': 'auto', 'profile': False}
        )
        configuration = ast.parse((root / 'utils' / 'stacking' / 'run_configuration.py').read_text())
        merge = next(n for n in configuration.body if isinstance(n, ast.FunctionDef) and n.name == 'merge_configs')
        assignment = next(
            n
            for n in ast.walk(merge)
            if isinstance(n, ast.Assign) and 'resolve_rf_prediction_settings(config, cli_args)' in ast.unparse(n)
        )
        config = {'stacking': {'random_forest_performance': {'prediction_workers': 2, 'profile': False}}}
        exec(
            compile(ast.Module(body=[assignment], type_ignores=[]), '<rf merge>', 'exec'),
            {'config': config, 'cli_args': args, 'resolve_rf_prediction_settings': resolve_rf_prediction_settings},
        )
        self.assertEqual(config['stacking']['random_forest_performance'], {'prediction_workers': 8, 'profile': True})

    def test_failure_and_cancellation_join_workers(self):
        if (_resources() or (0, 0))[0] < 2 or (_resources() or (0, 0))[1] < 1500 * 1024**2:
            self.skipTest('requires admitted CPUs and memory')
        invalid = self.q.copy()
        invalid[-1, 0] = np.inf
        with self.assertRaises(ValueError):
            self.model.predict(invalid)
        audit: dict[Any, Any] = {}
        with self.assertRaises(ValueError):
            predict_random_forest(self.model, invalid, CONFIG, _audit=audit)
        self.assertTrue(audit['applied'])
        self.assertEqual(audit['outcome'], 'failed')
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
        env: dict[str, Any] = dict(
            model=self.model,
            X_test=self.q,
            config=CONFIG,
            np=np,
            GradientBoostingClassifier=GradientBoostingClassifier,
            RandomForestClassifier=RandomForestClassifier,
            predict_random_forest=predict_random_forest,
            check_rf_prediction_cancelled=lambda: None,
            predict_knn=lambda *_: self.fail('not KNN'),
            precomputed_predictions=None,
        )
        env['_runtime'] = SimpleNamespace(**env)
        exec(code, env)
        exact(self.model.predict(self.q), env['y_pred'])
        env['precomputed_predictions'] = self.y
        env['_runtime'].predict_random_forest = lambda *_a, **_kw: self.fail('must not predict')
        exec(code, env)
        exact(self.y, env['y_pred'])


if __name__ == '__main__':
    unittest.main()
