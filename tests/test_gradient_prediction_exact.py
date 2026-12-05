from typing import Any

from typing import Literal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from utils.stacking.gradient_prediction import predict_gradient_bounded, gradient_prediction_rows


class GradientPredictionTests(unittest.TestCase):
    def test_exact_outputs_across_fit_variants(self):
        loss: Literal["log_loss", "exponential"]
        cases: list[tuple[int, Literal['log_loss', 'exponential']]] = [
            (2, 'log_loss'),
            (2, 'exponential'),
            (3, 'log_loss'),
        ]
        for n_classes, loss in cases:
            for seed in (3, 18):
                for subsample, early_stop in [(1.0, None), (0.7, 2)]:
                    with self.subTest(n_classes=n_classes, loss=loss, seed=seed, subsample=subsample):
                        X, y = make_classification(
                            n_samples=201,
                            n_features=8,
                            n_informative=5,
                            n_classes=n_classes,
                            weights=[0.7] if n_classes == 2 else [0.6, 0.25],
                            random_state=seed,
                        )
                        X[:, 1] = X[:, 0]  # Tied feature values; don't change estimator tie-breaking.
                        weights = np.linspace(0.1, 2.0, len(y))
                        m = GradientBoostingClassifier(
                            n_estimators=8,
                            max_depth=3,
                            loss=loss,
                            random_state=seed,
                            subsample=subsample,
                            n_iter_no_change=early_stop,
                        ).fit(X, y, sample_weight=weights)
                        for test_X in (X, np.asfortranarray(X), X.astype('float32'), X[::-1], csr_matrix(X)):
                            for method in ('predict', 'predict_proba', 'decision_function'):
                                np.testing.assert_array_equal(
                                    getattr(m, method)(test_X), predict_gradient_bounded(m, test_X, 17, method)
                                )
                        predicted = predict_gradient_bounded(m, X, 17)
                        np.testing.assert_array_equal(confusion_matrix(y, m.predict(X)), confusion_matrix(y, predicted))
                        self.assertEqual(
                            f1_score(y, m.predict(X), average='macro'), f1_score(y, predicted, average='macro')
                        )

    def test_memmap_no_mutation_and_validation_fallback(self):
        X, y = make_classification(n_samples=101, random_state=5)
        m = GradientBoostingClassifier(n_estimators=4, random_state=5).fit(X, y)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.npy'
            np.save(path, X)
            data = np.load(path, mmap_mode='r')
            np.testing.assert_array_equal(m.predict(X), predict_gradient_bounded(m, data, 13))
            np.testing.assert_array_equal(X, data)
        X[50, 1] = np.nan
        with self.assertRaises(ValueError) as original:
            m.predict(X)
        with self.assertRaises(ValueError) as candidate:
            predict_gradient_bounded(m, X, 13)
        self.assertEqual(str(original.exception), str(candidate.exception))

    def test_fallback_and_config(self):
        X, y = make_classification(n_samples=80, random_state=5)
        data: Any
        for m, data in [
            (GradientBoostingClassifier(n_estimators=3, init=DummyClassifier()), X),
            (GradientBoostingClassifier(n_estimators=3), pd.DataFrame(X, columns=[str(i) for i in range(X.shape[1])])),
        ]:
            m.fit(data, y)
            with patch.object(m, 'predict', wraps=m.predict) as spy:
                predict_gradient_bounded(m, data, 10)
                spy.assert_called_once_with(data)
        with patch.dict('os.environ', {'DDOS_GB_PREDICTION_BLOCK_ROWS': '37'}):
            self.assertEqual(gradient_prediction_rows({}), 37)
        with patch.dict('os.environ', {'DDOS_GB_PREDICTION_BLOCK_ROWS': 'bad'}):
            self.assertEqual(gradient_prediction_rows({}), 0)
