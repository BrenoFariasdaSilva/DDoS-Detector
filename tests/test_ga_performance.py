"""Real sklearn tests for opt-in GA compute primitives."""

from typing import Any

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix
from utils.ga_performance import ordered_tree_probabilities, reserved_results, write_shared_splits, load_shared_splits


class GAComputeTests(unittest.TestCase):
    def test_ordered_probabilities(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(500, 4))
        for y in (
            (X[:, 0] > 0).astype(int),
            np.arange(len(X)) % 3,
            np.where(X[:, 0] > 1.5, 9, 2),
            np.zeros(len(X), dtype=int),
        ):
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1).fit(X[:400], y[:400])
            # Include a missing full-space class where mapping remains valid.
            classes = np.unique(y)
            for full in (classes, np.sort(np.append(classes, 99))):
                expected = np.zeros((100, len(full)), dtype=np.float64)
                for tree in model.estimators_:
                    expected[:, np.searchsorted(full, tree.classes_)] += tree.predict_proba(X[400:])
                expected /= len(model.estimators_)
                for jobs, memory in ((1, 64 * 1024**2), (4, 64 * 1024**2), (20, 1)):
                    actual = ordered_tree_probabilities(model, X[400:], full, jobs, memory)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(full[actual.argmax(1)], full[expected.argmax(1)])
                    # sklearn warns for a 1x1 confusion matrix, even when
                    # labels are explicitly supplied. Include one absent
                    # class while preserving every observed prediction.
                    matrix_labels = full if len(full) > 1 else np.append(full, 99)
                    actual_matrix = confusion_matrix(
                        y[400:],
                        full[actual.argmax(1)],
                        labels=matrix_labels,
                    )
                    expected_matrix = confusion_matrix(
                        y[400:],
                        full[expected.argmax(1)],
                        labels=matrix_labels,
                    )
                    np.testing.assert_array_equal(
                        actual_matrix,
                        expected_matrix,
                    )
                    if len(full) == 1:
                        np.testing.assert_array_equal(
                            actual_matrix,
                            np.array([[len(y[400:]), 0], [0, 0]]),
                        )

    def test_ties(self):
        X = np.zeros((20, 2))
        y = np.arange(20) % 2
        model = RandomForestClassifier(n_estimators=100, random_state=42, bootstrap=False).fit(X, y)
        actual = ordered_tree_probabilities(model, X, np.array([0, 1]), 4)
        np.testing.assert_array_equal(actual, np.full((20, 2), 0.5))
        np.testing.assert_array_equal(actual.argmax(1), np.zeros(20))

    def test_reservations(self):
        for budget in (1, 10, 16, 20):
            slots = min(6, budget)
            seen = []
            events = []
            running = 0
            lock = threading.Lock()

            def evaluate(mask, jobs):
                nonlocal running
                with lock:
                    running += jobs
                    self.assertLessEqual(running, budget)
                    seen.append(jobs)
                try:
                    time.sleep(0.002 * (1 + mask % 3))
                    return mask
                finally:
                    with lock:
                        running -= jobs

            with ThreadPoolExecutor(slots) as pool:
                result = list(
                    reserved_results(pool, list(range(17)), evaluate, budget, slots, lambda *e: events.append(e))
                )
            self.assertEqual(sorted(result), [(i, i) for i in range(17)])
            self.assertEqual(running, 0)
            self.assertEqual(events[-1][-1], 0)
            self.assertEqual(sum(e[2] for e in events[:slots]), budget)
            if budget == 16:
                self.assertEqual([e[2] for e in events[:slots]], [3, 3, 3, 3, 2, 2])

    def test_failure_aborts_admission(self):
        def evaluate(mask, jobs):
            if mask == 0:
                raise RuntimeError('failed mask')
            time.sleep(0.01)

        with ThreadPoolExecutor(2) as pool:
            with self.assertRaisesRegex(RuntimeError, 'failed mask'):
                list(reserved_results(pool, list(range(20)), evaluate, 2, 2))

    def test_shared_splits(self):
        X = np.zeros((200, 4))
        y = np.arange(200) % 3
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / 'splits'
            write_shared_splits(folder, X, y, 10)
            actual = load_shared_splits(folder, y, 10)
            expected = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X, y))
            for pair, original in zip(actual, expected):
                for a, b in zip(pair, original):
                    self.assertIsInstance(a, np.memmap)
                    self.assertFalse(a.flags.writeable)
                    self.assertEqual(a.dtype, b.dtype)
                    np.testing.assert_array_equal(a, b)
            with self.assertRaises(RuntimeError):
                load_shared_splits(folder, y[::-1], 10)
            with self.assertRaises(RuntimeError):
                load_shared_splits(folder, y, 5)


class HybridIdentityTests(unittest.TestCase):
    def test_unapproved_hybrid_source_rejected(self):
        from utils.ga_execution import verified_hybrid_sources

        with tempfile.TemporaryDirectory() as root:
            (Path(root) / 'genetic_algorithm.py').write_text('not approved')
            with self.assertRaisesRegex(RuntimeError, 'Unsupported GA hybrid'):
                verified_hybrid_sources(root)

    def test_tail_quotas_increase_at_boundary(self):
        quotas: dict[Any, Any] = {}
        gate = threading.Event()
        events = []

        def evaluate(mask, slot):
            if mask == 0:
                return quotas[slot]
            if not gate.wait(2):
                raise RuntimeError('no tail redistribution')
            return quotas[slot]

        def report(action, mask, jobs, total):
            self.assertLessEqual(total, 16)
            events.append((action, mask, jobs, total))
            if action == 'increase':
                gate.set()

        with ThreadPoolExecutor(2) as pool:
            result = dict(reserved_results(pool, [0, 1], evaluate, 16, 2, report, quotas=quotas))
        self.assertEqual(result, {0: 8, 1: 16})
        self.assertFalse(quotas)

    def test_final_fit_tree_contents_and_params(self):
        from utils.ga_performance import fit_with_reserved_jobs

        rng = np.random.default_rng(42)
        X = rng.normal(size=(500, 5))
        y = (X[:, 0] > 0).astype(int)
        a = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1).fit(X, y)
        b = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
        fit_with_reserved_jobs(b, X, y, 4)
        self.assertEqual(a.get_params(), b.get_params())
        for left, right in zip(a.estimators_, b.estimators_):
            self.assertEqual(left.get_params()['random_state'], right.get_params()['random_state'])
            for name in (
                'children_left',
                'children_right',
                'feature',
                'threshold',
                'value',
                'impurity',
                'n_node_samples',
                'weighted_n_node_samples',
            ):
                np.testing.assert_array_equal(getattr(left.tree_, name), getattr(right.tree_, name))
        np.testing.assert_array_equal(a.predict(X), b.predict(X))
        np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))

    def test_hybrid_generation_schema_including_generation_zero(self):
        import pickle
        import random
        from utils.ga_execution import validate_hybrid_checkpoint

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'checkpoint_gen.pkl'
            checkpoint: dict[str, Any] = dict(
                gen=0,
                population=[([1, 0], ()), ([0, 1], ())],
                hof=None,
                history={},
                random_state=random.getstate(),
                numpy_state=np.random.get_state(),
            )
            path.write_bytes(pickle.dumps(checkpoint))
            self.assertEqual(validate_hybrid_checkpoint(path, 2, 200, 2), 0)
            checkpoint['population'][0] = ([2, 0], ())
            path.write_bytes(pickle.dumps(checkpoint))
            with self.assertRaises(RuntimeError):
                validate_hybrid_checkpoint(path, 2, 200, 2)
