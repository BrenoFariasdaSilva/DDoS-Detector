import tempfile
import unittest

import numpy as np
from sklearn.datasets import make_classification
from Scripts.benchmark_gradient_boosting_exact import verify_exact


class GradientFitEquivalenceTests(unittest.TestCase):
    def test_fit_profiles_and_prediction_exact(self):
        for classes, loss in [(2, 'log_loss'), (2, 'exponential'), (3, 'log_loss')]:
            for subsample, stopping in [(1.0, None), (0.7, 2)]:
                with self.subTest(classes=classes, loss=loss, subsample=subsample):
                    X, y = make_classification(
                        n_samples=140, n_features=8, n_informative=5, n_classes=classes, random_state=13
                    )
                    X[:, 1] = X[:, 0]
                    params = dict(
                        random_state=13, n_estimators=5, loss=loss, subsample=subsample, n_iter_no_change=stopping
                    )
                    with tempfile.TemporaryDirectory() as directory:
                        result = verify_exact(
                            X, y, X[::-1], y[::-1], np.linspace(0.2, 1.7, len(X)), params, 17, directory
                        )
                    self.assertTrue(result['exact'])
