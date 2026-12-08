from typing import Literal

from typing import Any
import pickle
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from Scripts.benchmark_gradient_training import run_fit, signature
from utils.stacking import gradient_training as gt


class GradientTrainingTests(unittest.TestCase):
    X: np.ndarray
    y: np.ndarray
    weights: np.ndarray

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(18)
        cls.X = rng.normal(size=(4600, 7)).astype(np.float32)
        cls.X[:, 1] = cls.X[:, 0]  # tied features
        cls.X[:, 2] = np.round(cls.X[:, 2])
        cls.y = np.argmax(cls.X[:, [0, 2, 3]], axis=1)
        cls.weights = rng.uniform(0.1, 2, size=len(cls.y))
        cls.weights[::19] = 0

    def test_workers_validation(self):
        for value, expected in [('auto', 'auto'), ('2', 2), (0, 0), (4, 4)]:
            self.assertEqual(gt.validate_gradient_training_workers(value), expected)
        for value in (True, -1, 5, 'AUTO', 2.0, None):
            with self.assertRaises(ValueError):
                gt.validate_gradient_training_workers(value)

    def test_exact_stage_state_and_outputs(self):
        if not gt._supported():
            self.skipTest('private contract not supported on this sklearn version')
        with threadpool_limits(limits=1), patch.object(gt, '_resources', return_value=(4, 16 * 1024**3)):
            dtype: Literal['float32', 'float64']
            order: Literal['C', 'F']
            variants: list[
                tuple[Literal['float32', 'float64'], Literal['C', 'F'], float, int | None, np.ndarray | None]
            ] = [
                ('float32', 'C', 1.0, None, None),
                ('float64', 'F', 0.8, None, self.weights),
                ('float32', 'C', 0.7, 2, self.weights),
            ]
            for dtype, order, subsample, stopping, weights in variants:
                with self.subTest(dtype=dtype, order=order, subsample=subsample, stopping=stopping):
                    X = np.array(self.X, dtype=dtype, order=order)
                    params = dict(
                        random_state=18,
                        n_estimators=4,
                        max_depth=4,
                        subsample=subsample,
                        n_iter_no_change=stopping,
                        max_features='sqrt',
                    )
                    base, bs, _ = run_fit(X, self.y, weights, params, 1, evidence=True)
                    candidate, cs, audit = run_fit(X, self.y, weights, params, 3, evidence=True)
                    self.assertTrue(any(a['workers'] > 1 for a in audit), audit)
                    self.assertEqual(bs, cs)
                    self.assertEqual(signature(base, X, self.y), signature(candidate, X, self.y))
                    self.assertNotIn('_fit_stage', vars(candidate))
                    restored = pickle.loads(pickle.dumps(candidate))
                    self.assertEqual(signature(candidate, X, self.y), signature(restored, X, self.y))

    def test_native_fallbacks(self):
        with patch.object(gt, '_resources', return_value=(1, 100 * 1024**3)):
            for X, y in ((self.X, self.y), (self.X, self.y == 0), (csr_matrix(self.X), self.y)):
                model, _, audit = run_fit(X, y, None, dict(random_state=18, n_estimators=1), 'auto')
                self.assertTrue(all(a['workers'] == 1 for a in audit))
                self.assertNotIn('_fit_stage', vars(model))

    def test_rng_mismatch_falls_back_before_stage_mutation(self):
        if not gt._supported():
            self.skipTest('private contract not supported')
        params = dict(random_state=18, n_estimators=2, subsample=0.8)
        with (
            patch.object(gt, '_resources', return_value=(4, 16 * 1024**3)),
            patch.object(gt, '_rng_equal', return_value=False),
        ):
            base, bs, _ = run_fit(self.X, self.y, None, params, 1, evidence=True)
            candidate, cs, audit = run_fit(self.X, self.y, None, params, 3, evidence=True)
        self.assertTrue(all(a['reason'] == 'unexpected splitter RNG consumption' for a in audit))
        self.assertEqual(bs, cs)
        self.assertEqual(signature(base, self.X, self.y), signature(candidate, self.X, self.y))

    def test_monitor_stop_exception_and_serialization(self):
        if not gt._supported():
            self.skipTest('private contract not supported')
        cfg = {'stacking': {'gradient_boosting_performance': {'training_workers': 2}}}
        for raises in (False, True):
            model = GradientBoostingClassifier(random_state=18, n_estimators=3)

            def monitor(i, estimator, local):
                self.assertNotIn('_fit_stage', vars(estimator))
                pickle.dumps(estimator)
                if raises:
                    raise RuntimeError('cancel')
                return True

            def fit(m, X, y, options):
                return m.fit(X, y, **options)

            with patch.object(gt, '_resources', return_value=(4, 16 * 1024**3)):
                if raises:
                    with self.assertRaisesRegex(RuntimeError, 'cancel'):
                        gt.fit_gradient_training(model, self.X, self.y, {'monitor': monitor}, fit, cfg)
                else:
                    self.assertIs(
                        gt.fit_gradient_training(model, self.X, self.y, {'monitor': monitor}, fit, cfg), model
                    )
                    self.assertEqual(model.n_estimators_, 1)
            self.assertNotIn('_fit_stage', vars(model))

    def test_resource_budget(self):
        for resource, expected in [(None, 1), ((1, 100 * 1024**3), 1), ((4, 1), 1), ((3, 16 * 1024**3), 3)]:
            with patch.object(gt, '_resources', return_value=resource):
                self.assertEqual(gt._worker_budget(self.X, 13, 4), expected)

    def test_config_and_cli_precedence(self):
        import ast
        from pathlib import Path
        from types import SimpleNamespace
        import yaml

        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / 'utils' / 'stacking' / 'run_configuration.py').read_text())
        defaults_tree = ast.parse((root / 'utils' / 'stacking' / 'defaults.py').read_text())
        defaults = next(
            n for n in defaults_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_default_stacking_config'
        )
        settings_ast = next(
            value
            for node in ast.walk(defaults)
            if isinstance(node, ast.Dict)
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and key.value == 'gradient_boosting_performance'
        )
        self.assertEqual(ast.literal_eval(settings_ast)['training_workers'], 'auto')
        self.assertEqual(ast.literal_eval(settings_ast)['prediction_block_rows'], 'auto')
        for name in ('config.yaml', 'config.yaml.example'):
            config = yaml.safe_load((root / name).read_text())
            self.assertEqual(config['stacking']['gradient_boosting_performance']['training_workers'], 'auto')
            self.assertEqual(config['stacking']['gradient_boosting_performance']['prediction_block_rows'], 'auto')
        merge = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'merge_configs')
        body = next(n for n in ast.walk(merge) if isinstance(n, ast.Try)).body
        start = next(
            i
            for i, node in enumerate(body)
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == 'gb_train_workers'
        )
        code = compile(ast.Module(body=body[start : start + 2], type_ignores=[]), '<merge GB training>', 'exec')
        setting_cases: list[tuple[dict[str, Any], int | str | None, int | str]] = [
            ({}, None, 'auto'),
            ({'training_workers': 'auto'}, None, 'auto'),
            ({'training_workers': 0}, None, 0),
            ({'training_workers': 1}, None, 1),
            ({'training_workers': 'auto'}, 0, 0),
            ({'training_workers': 1}, 3, 3),
            ({'training_workers': 0}, 'auto', 'auto'),
        ]
        for settings, cli, expected in setting_cases:
            namespace: dict[str, Any] = dict(
                gb_settings=settings.copy(),
                cli_args=SimpleNamespace(gb_training_workers=cli),
                validate_gradient_training_workers=gt.validate_gradient_training_workers,
            )
            exec(code, namespace)
            self.assertEqual(namespace['gb_settings']['training_workers'], expected)

    def test_default_training_admission_and_explicit_opt_out(self):
        if not gt._supported():
            self.skipTest('private contract not supported')
        params: dict[str, Any] = dict(random_state=18, n_estimators=2, subsample=0.8)
        baseline = GradientBoostingClassifier(**params).fit(self.X, self.y)
        expected = signature(baseline, self.X, self.y)
        configs: list[Any] = [(None, True), ({}, True), ({'stacking': {}}, True)]
        configs.extend(
            ({'stacking': {'gradient_boosting_performance': {'training_workers': setting}}}, setting == 'auto')
            for setting in ('auto', 0, 1)
        )
        with threadpool_limits(limits=1), patch.object(gt, '_resources', return_value=(4, 16 * 1024**3)):
            for config, parallel in configs:
                with self.subTest(config=config):
                    model = GradientBoostingClassifier(**params)
                    audit: list[Any] = []
                    fitted = gt.fit_gradient_training(
                        model, self.X, self.y, {}, lambda m, X, y, kw: m.fit(X, y, **kw), config, audit=audit
                    )
                    self.assertIs(fitted, model)
                    self.assertTrue(audit)
                    self.assertEqual(any(event['workers'] > 1 for event in audit), parallel)
                    self.assertEqual(signature(model, self.X, self.y), expected)
                    self.assertNotIn('_fit_stage', vars(model))

    def test_real_stacking_integration(self):
        if not gt._supported():
            self.skipTest('private contract not supported')
        try:
            import stacking
        except ModuleNotFoundError as exc:
            if exc.name == 'arff':
                self.skipTest('liac-arff unavailable; rerun on the project environment')
            raise
        import contextlib
        import io

        model = GradientBoostingClassifier(random_state=18, n_estimators=3, subsample=0.8)
        base = GradientBoostingClassifier(random_state=18, n_estimators=3, subsample=0.8).fit(self.X, self.y)
        cfg = {'stacking': {'gradient_boosting_performance': {'training_workers': 2}}}
        output = io.StringIO()
        with patch.object(gt, '_resources', return_value=(4, 16 * 1024**3)), contextlib.redirect_stdout(output):
            result = stacking.fit_classifier_with_progress(
                model, self.X, self.y, 'Full Features', 'Gradient Boosting', config=cfg
            )
        self.assertIs(result, model)
        self.assertIn('[GRADIENT BOOSTING TRAINING WORKERS]', output.getvalue())
        self.assertIn('parallel', output.getvalue())
        self.assertEqual(signature(base, self.X, self.y), signature(model, self.X, self.y))
