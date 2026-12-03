import unittest
from utils.stacking.gradient_capacity import gradient_feature_fit_cap


class GradientCapacityTests(unittest.TestCase):
    def test_unknown_model_peak_is_serial(self):
        self.assertEqual(
            gradient_feature_fit_cap(
                {'Full': [{'classifier_name': 'Gradient Boosting'}], 'GA': [{'classifier_name': 'SVM'}]}, {}
            ),
            1,
        )
        self.assertEqual(gradient_feature_fit_cap({'Full': [{'classifier_name': 'StackingClassifier'}]}, {}), 1)
        self.assertIsNone(
            gradient_feature_fit_cap(
                {'Full': [{'classifier_name': 'StackingClassifier'}]}, {'stacking': {'enabled_classifiers': ['SVM']}}
            )
        )
        self.assertIsNone(gradient_feature_fit_cap({'Full': [{'classifier_name': 'SVM'}]}, {}))
        self.assertIsNone(
            gradient_feature_fit_cap(
                {'Full': [{'classifier_name': 'Gradient Boosting'}]},
                {'stacking': {'gradient_boosting_performance': {'serialize_feature_workers_for_gb': False}}},
            )
        )
