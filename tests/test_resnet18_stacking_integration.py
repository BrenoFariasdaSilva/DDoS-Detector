"""Exercise the actual stacking factory, cloning and progress integration."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.base import clone

import stacking
import resnet18


class ResNet18StackingIntegrationTests(unittest.TestCase):
    def test_model_factory_and_progress_fit(self):
        config = {
            'stacking': {'enabled_classifiers': ['ResNet18']},
            'models': {
                'resnet18': {
                    'device': 'cpu',
                    'epochs': 2,
                    'batch_size': 16,
                    'initial_channels': 4,
                    'stage_widths': [4, 8, 8, 8],
                }
            },
            'evaluation': {'n_jobs': 1},
        }
        models = stacking.get_models(config)
        self.assertEqual(list(models), ['ResNet18'])
        model = models['ResNet18']
        self.assertIs(type(model), resnet18.ResNet18Classifier)
        expected = clone(model)
        x = np.random.default_rng(42).normal(size=(100, 12)).astype(np.float32)
        y = np.arange(len(x)) % 2
        expected.fit(x, y)
        with patch.object(resnet18, 'gather_feature_rows', wraps=resnet18.gather_feature_rows) as gather:
            result = stacking.fit_classifier_with_progress(model, x, y, 'Full Features', 'ResNet18', config=config)
        self.assertIs(result, model)
        self.assertGreater(gather.call_count, 0)
        self.assertFalse(hasattr(model, 'progress_callback'))
        self.assertEqual(model.training_config_, expected.training_config_)
        for name, tensor in expected.model_.state_dict().items():
            self.assertTrue(torch.equal(tensor, model.model_.state_dict()[name]), name)
        np.testing.assert_array_equal(model.predict(x), expected.predict(x))


if __name__ == '__main__':
    unittest.main()
