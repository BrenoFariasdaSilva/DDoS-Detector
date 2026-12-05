"""Exact regression tests for ResNet18's bounded CPU preparation paths."""

from typing import Any

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import torch
from sklearn.base import clone

import resnet18


def reference_encode(labels):
    classes = np.unique(labels)
    contiguous = np.array_equal(classes, np.arange(classes.shape[0]))
    encoded = (
        np.asarray(labels, dtype=np.int64)
        if contiguous
        else np.searchsorted(classes, labels).astype(np.int64, copy=False)
    )
    return classes, encoded, np.bincount(encoded, minlength=len(classes))


def reference_gather(features, indices):
    return features[indices]


class ResNet18ExactTests(unittest.TestCase):
    def test_label_mapping(self):
        fixtures = [
            np.array([2, 0, 1, 2, 0], dtype=dtype)
            for dtype in (np.int8, np.int32, np.int64, np.uint64, '>i8', np.float64)
        ]
        fixtures += [
            np.array([-5, 0, 10, -5]),
            np.array([0, 2, 0]),
            np.array([0, 2**63], dtype=np.uint64),
            np.array(['b', 'a', 'b']),
            np.array([True, False, True]),
            np.arange(5000),
        ]
        for labels in fixtures:
            with self.subTest(dtype=labels.dtype, size=labels.size):
                for expected, actual in zip(reference_encode(labels), resnet18.encode_training_labels(labels)):
                    self.assertEqual(expected.dtype, actual.dtype)
                    np.testing.assert_array_equal(expected, actual)

    def test_gather_layouts_and_memmap(self):
        x = np.arange(120, dtype=np.float32).reshape(20, 6)
        x[0, :3] = [np.nan, -0.0, np.inf]
        indices = np.array([4, 0, 4, 19], dtype=np.int64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'features.npy'
            np.save(path, x)
            mapped = np.load(path, mmap_mode='r')
            for array in (
                x,
                x.astype(np.float64),
                np.asfortranarray(x),
                x[::-1],
                x[:, ::2],
                x.astype('>f4'),
                np.asarray(mapped),
                mapped,
            ):
                with self.subTest(dtype=array.dtype, strides=array.strides):
                    expected = array[indices]
                    actual = resnet18.gather_feature_rows(array, indices)
                    self.assertEqual(expected.dtype, actual.dtype)
                    self.assertEqual(expected.strides, actual.strides)
                    self.assertEqual(expected.tobytes(), actual.tobytes())
                    self.assertFalse(np.shares_memory(array, actual))

    def test_fitted_state_and_serialization(self):
        rng = np.random.default_rng(23)
        for dtype, class_weight, classes, fortran in (
            (np.float32, 'none', 2, False),
            (np.float64, 'balanced', 3, False),
            (np.float32, 'balanced', 3, True),
        ):
            with self.subTest(dtype=dtype, class_weight=class_weight, classes=classes, fortran=fortran):
                x = rng.normal(size=(120, 12)).astype(dtype)
                if fortran:
                    x = np.asfortranarray(x)
                y = np.arange(len(x)) % classes
                model = resnet18.ResNet18Classifier(
                    device='cpu',
                    epochs=3,
                    batch_size=16,
                    prediction_batch_size=17,
                    initial_channels=4,
                    stage_widths=(4, 8, 8, 8),
                    class_weight=class_weight,
                    gradient_clip_norm=1.0,
                    random_state=23,
                )
                old, new = clone(model), clone(model)
                old_progress: list[Any]
                new_progress: list[Any]
                old_progress, new_progress = [], []
                old.progress_callback, new.progress_callback = old_progress.append, new_progress.append
                with (
                    patch.object(resnet18, 'encode_training_labels', reference_encode),
                    patch.object(resnet18, 'gather_feature_rows', reference_gather),
                ):
                    old.fit(x, y)
                    old_rng = torch.get_rng_state().clone()
                new.fit(x, y)
                self.assertTrue(torch.equal(old_rng, torch.get_rng_state()))
                self.assertEqual(old_progress, new_progress)
                self.assertEqual(old.training_config_, new.training_config_)
                self.assertEqual(old.get_params(), new.get_params())
                for name, tensor in old.model_.state_dict().items():
                    self.assertTrue(torch.equal(tensor, new.model_.state_dict()[name]), name)
                for method in ('predict_logits', 'predict_proba', 'predict'):
                    expected = getattr(old, method)(x)
                    actual = getattr(new, method)(x)
                    self.assertEqual(expected.tobytes(), actual.tobytes())
                del new.progress_callback
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'estimator.joblib'
                    joblib.dump(new, path)
                    restored = joblib.load(path)
                    np.testing.assert_array_equal(new.predict(x), restored.predict(x))

    def test_step_state_and_early_stopping(self):
        class TracedClassifier(resnet18.ResNet18Classifier):
            trace: list[tuple[Any, ...]]

            def build_network(self, n_features, n_classes):
                network = super().build_network(n_features, n_classes)
                network.register_forward_hook(
                    lambda _m, _i, output: self.trace.append(('forward', output.detach().cpu().numpy().tobytes()))
                )
                return network

            def build_optimizer(self, network):
                optimizer = super().build_optimizer(network)

                def record_step(opt, _args, _kwargs):
                    for param in network.parameters():
                        self.trace.append(('parameter', param.detach().cpu().numpy().tobytes()))
                        if param.grad is not None:
                            self.trace.append(('gradient', param.grad.detach().cpu().numpy().tobytes()))
                        for key, value in sorted(opt.state[param].items()):
                            if isinstance(value, torch.Tensor):
                                value = value.detach().cpu().numpy().tobytes()
                            self.trace.append((key, value))
                    for value in network.buffers():
                        self.trace.append(('buffer', value.detach().cpu().numpy().tobytes()))

                optimizer.register_step_post_hook(record_step)
                return optimizer

        x = np.random.default_rng(91).normal(size=(96, 12)).astype(np.float32)
        y = np.array([0] * 64 + [1] * 24 + [2] * 8)
        params: dict[str, Any] = dict(
            device='cpu',
            epochs=5,
            batch_size=16,
            initial_channels=4,
            stage_widths=(4, 8, 8, 8),
            min_delta=1e6,
            patience=1,
            class_weight='balanced',
            random_state=91,
        )
        old, new = TracedClassifier(**params), TracedClassifier(**params)
        old.trace, new.trace = [], []
        with (
            patch.object(resnet18, 'encode_training_labels', reference_encode),
            patch.object(resnet18, 'gather_feature_rows', reference_gather),
        ):
            old.fit(x, y)
        new.fit(x, y)
        self.assertEqual(old.trace, new.trace)
        self.assertEqual(old.training_config_, new.training_config_)
        self.assertEqual(new.training_config_['epochs_completed'], 2)
        self.assertEqual(new.training_config_['best_epoch'], 1)

    def test_single_class_rejected(self):
        with self.assertRaisesRegex(ValueError, 'at least two classes'):
            resnet18.ResNet18Classifier().fit(np.ones((8, 3)), np.zeros(8, dtype=int))


if __name__ == '__main__':
    unittest.main()
