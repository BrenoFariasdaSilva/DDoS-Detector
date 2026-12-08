"""Exact prediction, configuration, cancellation, and actual dispatch coverage."""

from typing import Literal

from typing import Any

import ast
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score

from utils.stacking.gradient_prediction import (
    automatic_gradient_prediction_rows,
    gradient_prediction_rows,
    predict_gradient_bounded,
    validate_gradient_prediction_rows,
)

MODULE = 'utils.stacking.gradient_prediction'
CONFIG = {'stacking': {'gradient_boosting_performance': {'prediction_block_rows': 'auto'}}}


def exact(a, b):
    np.testing.assert_array_equal(a, b)
    assert a.dtype == b.dtype and a.shape == b.shape
    if not a.dtype.hasobject:
        assert a.tobytes() == b.tobytes()


class AutoPredictionTests(unittest.TestCase):
    def setUp(self):
        self.X, self.y = make_classification(
            n_samples=203, n_features=68, n_informative=8, n_classes=3, random_state=42
        )
        self.X[:, 1] = self.X[:, 0]
        self.model = GradientBoostingClassifier(n_estimators=5, random_state=42).fit(self.X, self.y)
        self.query = np.tile(self.X, (4, 1))
        # Force small diagnostic blocks, without changing the actual kernel.
        for name, value in (
            ('_AUTO_WORKING_BYTES', 32768),
            ('_AUTO_MIN_ROWS', 16),
            ('_AUTO_MIN_QUERY_ROWS', 64),
            ('_AUTO_MIN_CLASSES', 2),
            ('_AUTO_MIN_STAGES', 1),
        ):
            mock = patch(f'{MODULE}.{name}', value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_exact_methods_and_fitted_state(self):
        loss: Literal["log_loss", "exponential"]
        for classes, loss, init in (
            (2, 'log_loss', None),
            (2, 'exponential', 'zero'),
            (3, 'log_loss', None),
            (3, 'log_loss', 'zero'),
        ):
            y = np.array([10, 20, 30])[self.y % classes]
            for seed in (42, 43):
                m = GradientBoostingClassifier(
                    n_estimators=7,
                    max_depth=7,
                    subsample=0.8,
                    learning_rate=0.01,
                    loss=loss,
                    init=init,
                    random_state=seed,
                    n_iter_no_change=2,
                ).fit(self.X, y, sample_weight=np.linspace(0.1, 2, len(y)))
                before = pickle.dumps(m)
                rng = pickle.dumps(np.random.get_state())
                for query in (
                    self.query,
                    self.query.astype('float32'),
                    np.asfortranarray(self.query),
                    self.query[::-1],
                ):
                    self.assertGreater(automatic_gradient_prediction_rows(m, query), 0)
                    for method in ('predict', 'predict_proba', 'decision_function'):
                        exact(getattr(m, method)(query), predict_gradient_bounded(m, query, 'auto', method))
                expected = m.predict(self.query)
                actual = predict_gradient_bounded(m, self.query, 'auto')
                labels = np.tile(y, 4)
                exact(confusion_matrix(labels, expected), confusion_matrix(labels, actual))
                self.assertEqual(f1_score(labels, expected, average='macro'), f1_score(labels, actual, average='macro'))
                self.assertEqual(before, pickle.dumps(m))
                self.assertEqual(rng, pickle.dumps(np.random.get_state()))

    def test_memmap_and_cancel(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'query.npy'
            np.save(path, self.query)
            query = np.load(path, mmap_mode='r')
            exact(self.model.predict(query), predict_gradient_bounded(self.model, query, 'auto'))
            exact(self.query, query)
        calls: list[Any] = []

        def cancel():
            calls.append(None)
            if len(calls) == 2:
                raise ValueError('cancelled')  # Must not be caught as validation failure.

        with self.assertRaisesRegex(ValueError, 'cancelled'):
            predict_gradient_bounded(self.model, self.query, 'auto', cancellation_check=cancel)
        self.assertEqual(len(calls), 2)

    def test_unsupported_and_invalid_input(self):
        custom = GradientBoostingClassifier(n_estimators=2, init=DummyClassifier(strategy='prior')).fit(self.X, self.y)
        for model, query in (
            (self.model, csr_matrix(self.query)),
            (self.model, self.query[:1]),
            (self.model, pd.DataFrame(self.query)),
            (custom, self.query),
        ):
            with patch.object(model, 'predict', wraps=model.predict) as spy:
                predict_gradient_bounded(model, query, 'auto')
                spy.assert_called_once_with(query)
        reduced_model = GradientBoostingClassifier(n_estimators=2, random_state=42).fit(self.X[:, :20], self.y)
        reduced_query = self.query[:, :20]
        self.assertEqual(automatic_gradient_prediction_rows(reduced_model, reduced_query), 0)
        with patch.object(reduced_model, 'predict', wraps=reduced_model.predict) as spy:
            predict_gradient_bounded(reduced_model, reduced_query, 'auto')
            spy.assert_called_once_with(reduced_query)
        with patch(f'{MODULE}._AUTO_MIN_STAGES', 100):
            self.assertEqual(automatic_gradient_prediction_rows(self.model, self.query), 0)
        with patch(f'{MODULE}._AUTO_MIN_CLASSES', 13):
            self.assertEqual(automatic_gradient_prediction_rows(self.model, self.query), 0)
        with patch(f'{MODULE}._AUTO_MIN_QUERY_ROWS', 65536):
            self.assertEqual(automatic_gradient_prediction_rows(self.model, self.query), 0)
        with patch(f'{MODULE}.sklearn.__version__', '9.9.9'):
            self.assertEqual(automatic_gradient_prediction_rows(self.model, self.query), 0)
        for invalid in (np.nan, np.inf):
            q = self.query.copy()
            q[-1, 0] = invalid
            with self.assertRaises(ValueError) as native:
                self.model.predict(q)
            with self.assertRaises(ValueError) as auto:
                predict_gradient_bounded(self.model, q, 'auto')
            self.assertEqual(str(native.exception), str(auto.exception))

    def test_settings(self):
        for value, expected in (('auto', 'auto'), ('12', 12), (0, 0), (40, 40)):
            self.assertEqual(validate_gradient_prediction_rows(value), expected)
        for invalid_value in (-1, 'bad', True, 1.5, None):
            with self.assertRaises(ValueError):
                validate_gradient_prediction_rows(invalid_value)
        with patch.dict('os.environ', {}, clear=True):
            config: Any
            for config in (None, {}, {'stacking': {}}, {'stacking': {'gradient_boosting_performance': {}}}):
                self.assertEqual(gradient_prediction_rows(config), 'auto')
            self.assertEqual(
                gradient_prediction_rows({'stacking': {'gradient_boosting_performance': {'prediction_block_rows': 0}}}),
                0,
            )
            self.assertEqual(gradient_prediction_rows(CONFIG), 'auto')
        with patch.dict('os.environ', {'DDOS_GB_PREDICTION_BLOCK_ROWS': '0'}):
            self.assertEqual(gradient_prediction_rows(CONFIG), 0)
        with patch.dict('os.environ', {'DDOS_GB_PREDICTION_BLOCK_ROWS': '+37'}):
            self.assertEqual(gradient_prediction_rows(CONFIG), 37)

    def test_default_configuration_and_cli_precedence(self):
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / 'utils' / 'stacking' / 'run_configuration.py').read_text())
        defaults_tree = ast.parse((root / 'utils' / 'stacking' / 'defaults.py').read_text())
        defaults = next(
            n for n in defaults_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_default_stacking_config'
        )
        settings = next(
            value
            for node in ast.walk(defaults)
            if isinstance(node, ast.Dict)
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and key.value == 'gradient_boosting_performance'
        )
        self.assertEqual(ast.literal_eval(settings)['prediction_block_rows'], 'auto')
        for name in ('config.yaml', 'config.yaml.example'):
            config = yaml.safe_load((root / name).read_text())
            self.assertEqual(config['stacking']['gradient_boosting_performance']['prediction_block_rows'], 'auto')
        merge = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'merge_configs')
        stmts = next(n for n in ast.walk(merge) if isinstance(n, ast.Try)).body[2:5]
        code = compile(ast.Module(body=stmts, type_ignores=[]), '<merge GB settings>', 'exec')
        for file_settings, cli_value, expected in (
            ({}, None, 'auto'),
            ({'prediction_block_rows': 0}, None, 0),
            ({'prediction_block_rows': 0}, 'auto', 'auto'),
            ({'prediction_block_rows': 'auto'}, 0, 0),
            ({'prediction_block_rows': 'auto'}, 123, 123),
        ):
            config = {'stacking': {'gradient_boosting_performance': file_settings.copy()}}
            namespace = dict(
                config=config,
                cli_args=SimpleNamespace(gb_prediction_block_rows=cli_value),
                validate_gradient_prediction_rows=validate_gradient_prediction_rows,
            )
            exec(code, namespace)
            self.assertEqual(config['stacking']['gradient_boosting_performance']['prediction_block_rows'], expected)

    def test_default_dispatch_and_explicit_native(self):
        expected = self.model.predict(self.query)
        with patch.object(self.model, 'predict', wraps=self.model.predict) as spy:
            exact(expected, predict_gradient_bounded(self.model, self.query))
            self.assertGreater(spy.call_count, 1)
        with patch.object(self.model, 'predict', wraps=self.model.predict) as spy:
            exact(expected, predict_gradient_bounded(self.model, self.query, 0))
            spy.assert_called_once_with(self.query)

    def test_actual_individual_dispatch(self):
        path = Path(__file__).resolve().parents[1] / 'utils' / 'stacking' / 'individual_evaluation.py'
        tree = ast.parse(path.read_text())
        function = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate_individual_classifier'
        )
        stmt = next(
            n
            for n in ast.walk(function)
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'y_pred'
        )
        code = compile(ast.Module(body=[stmt], type_ignores=[]), str(path), 'exec')
        env: dict[str, Any] = dict(
            model=self.model,
            X_test=self.query,
            config=CONFIG,
            np=np,
            GradientBoostingClassifier=GradientBoostingClassifier,
            RandomForestClassifier=RandomForestClassifier,
            predict_gradient_bounded=predict_gradient_bounded,
            gradient_prediction_rows=gradient_prediction_rows,
            check_rf_prediction_cancelled=lambda: None,
            precomputed_predictions=None,
        )
        env['_runtime'] = SimpleNamespace(**env)
        exec(code, env)
        exact(self.model.predict(self.query), env['y_pred'])
        env['precomputed_predictions'] = self.y
        env['_runtime'].predict_gradient_bounded = lambda *a, **kw: self.fail('must not predict')
        exec(code, env)
        exact(self.y, env['y_pred'])

    def test_actual_augmented_batch_dispatch(self):
        path = Path(__file__).resolve().parents[1] / 'utils' / 'stacking' / 'classifier_execution.py'
        tree = ast.parse(path.read_text())
        function = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == 'evaluate_feature_process_augmented_task'
        )
        stmt = next(
            n
            for n in ast.walk(function)
            if isinstance(n, ast.If)
            and ast.unparse(n.test) == 'type(loaded_model) is _runtime.GradientBoostingClassifier'
        )
        code = compile(ast.Module(body=[stmt], type_ignores=[]), str(path), 'exec')
        env: dict[str, Any] = dict(
            loaded_model=self.model,
            model_batch=self.query,
            process_payload={'config': CONFIG},
            task={'classifier_name': 'Gradient Boosting'},
            GradientBoostingClassifier=GradientBoostingClassifier,
            predict_gradient_bounded=predict_gradient_bounded,
            gradient_prediction_rows=gradient_prediction_rows,
            feature_process_runtime_skip_requested=lambda *_: False,
            RuntimeSkipRequested=RuntimeError,
        )
        env["_runtime"] = SimpleNamespace(**env)
        exec(code, env)
        exact(self.model.predict(self.query), env['batch_predictions'])
        env['_runtime'].feature_process_runtime_skip_requested = lambda *_: True
        with self.assertRaisesRegex(RuntimeError, 'Runtime skip'):
            exec(code, env)
        other = DummyClassifier(strategy='prior').fit(self.X, self.y)
        env['loaded_model'] = other
        env['_runtime'].predict_gradient_bounded = lambda *a, **kw: self.fail('non-GB must stay native')
        exec(code, env)
        exact(other.predict(self.query), env['batch_predictions'])
