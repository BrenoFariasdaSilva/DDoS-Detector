import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from utils.stacking.gradient_profile import fit_gradient_profiled


class GradientProfileTests(unittest.TestCase):
    def test_real_fit_and_monitor(self):
        X, y = make_classification(n_samples=160, n_features=8, random_state=12)
        reference = GradientBoostingClassifier(n_estimators=5, random_state=4).fit(X, y)
        stages = []

        def monitor(i, model, local):
            stages.append(i)
            return False

        with tempfile.TemporaryDirectory() as directory:
            result = fit_gradient_profiled(
                GradientBoostingClassifier(n_estimators=5, random_state=4),
                X,
                y,
                {'monitor': monitor},
                directory,
                True,
                {'experiment_run': 2},
            )
            record = json.loads(next(Path(directory).glob('*.json')).read_text())
        np.testing.assert_array_equal(reference.predict_proba(X), result.predict_proba(X))
        self.assertEqual(stages, list(range(5)))
        self.assertEqual(record['fitted_stages'], 5)
        self.assertEqual(record['context']['experiment_run'], 2)
        self.assertEqual(len(record['stages']), 5)
        self.assertTrue(record['cprofile_top_cumulative'])

    def test_stop_and_exception(self):
        X, y = make_classification(n_samples=100, random_state=2)
        with tempfile.TemporaryDirectory() as directory:
            result = fit_gradient_profiled(
                GradientBoostingClassifier(n_estimators=8), X, y, {'monitor': lambda *args: True}, directory
            )
            self.assertEqual(result.n_estimators_, 1)
            with self.assertRaisesRegex(ValueError, 'test'):

                def fail(*args):
                    raise ValueError('test')

                fit_gradient_profiled(GradientBoostingClassifier(), X, y, {'monitor': fail}, directory)
            records = [json.loads(p.read_text()) for p in Path(directory).glob('*.json')]
            self.assertEqual({r['outcome'] for r in records}, {'completed', 'ValueError'})


def test_resource_snapshot_without_posix_resource(monkeypatch):
    from utils.stacking import gradient_profile

    monkeypatch.setattr(gradient_profile, "resource", None)
    snapshot = gradient_profile.resource_snapshot()
    assert snapshot["major_faults"] is None
    assert snapshot["peak_rss_native_units"] is None
    assert snapshot["cpu_seconds"] is not None
