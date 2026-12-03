import ast
from pathlib import Path
import unittest

from utils.oom_restart import build_exact_oom_skip_rule
from utils.skip_combinations import build_alias_lookup, compile_only_combination_rules, parse_skip_combination_rule

PRODUCTION_SKIP = '0||svm||extra_trees&random_forest||pca&gradient_boosting||full&lstm||pca&lstm||optimized&ft_transformer||optimized&tabular_resnet||optimized&resnet18||optimized&autoencoder||optimized&lstm'


class GradientProductionSkipTests(unittest.TestCase):
    @staticmethod
    def _registries():
        # The actual literal registries in stacking.py, not copied aliases.
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'stacking.py').read_text())
        names = ('SKIP_RULE_FEATURE_ALIASES', 'SKIP_RULE_CLASSIFIER_ALIASES', 'SKIP_RULE_HYPERPARAMETER_ALIASES')
        constants = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in names:
                        constants[target.id] = ast.literal_eval(node.value)
        return tuple(constants[name] for name in names)

    def test_exact_production_or_and_clauses(self):
        lookup = build_alias_lookup(*self._registries())
        rule = parse_skip_combination_rule(PRODUCTION_SKIP, 'production CLI', lookup)
        self.assertEqual(
            rule.clauses,
            (
                (('augmentation_ratio', 0),),
                (('classifier', 'SVM'),),
                (('feature_set', 'Extra Trees Features'), ('classifier', 'Random Forest')),
                (('feature_set', 'PCA Components'), ('classifier', 'Gradient Boosting')),
                (('feature_set', 'Full Features'), ('classifier', 'LSTM')),
                (('feature_set', 'PCA Components'), ('classifier', 'LSTM')),
                (('classifier', 'FT-Transformer'), ('hyperparameters', 'Optimized Hyperparameters')),
                (('classifier', 'Tabular ResNet'), ('hyperparameters', 'Optimized Hyperparameters')),
                (('classifier', 'ResNet18'), ('hyperparameters', 'Optimized Hyperparameters')),
                (('classifier', 'AutoEncoder'), ('hyperparameters', 'Optimized Hyperparameters')),
                (('classifier', 'LSTM'), ('hyperparameters', 'Optimized Hyperparameters')),
            ),
        )

    def test_extra_trees_feature_and_classifier_are_distinct(self):
        lookup = build_alias_lookup(*self._registries())
        feature = parse_skip_combination_rule("extra_trees", "CLI", lookup)
        self.assertEqual(feature.clauses, ((('feature_set', 'Extra Trees Features'),),))
        for expression in ("classifier=Extra Trees", "extra_trees_classifier"):
            with self.subTest(expression=expression):
                classifier = parse_skip_combination_rule(expression, "CLI", lookup)
                self.assertEqual(classifier.clauses, ((('classifier', 'Extra Trees'),),))
                self.assertNotEqual(feature.canonical, classifier.canonical)
                self.assertEqual(parse_skip_combination_rule(classifier.canonical, "CLI", lookup), classifier)
        both = compile_only_combination_rules(["extra_trees&extra_trees_classifier"], "CLI", lookup)[0]
        self.assertEqual(both.clauses, ((('feature_set', 'Extra Trees Features'), ('classifier', 'Extra Trees')),))
        self.assertEqual(parse_skip_combination_rule(both.canonical, "CLI", lookup), both)

    def test_extra_trees_oom_rule_remains_exact(self):
        registries = self._registries()
        lookup = build_alias_lookup(*registries)
        task = {
            "feature_set": "Extra Trees Features",
            "classifier_name": "Extra Trees",
            "hyperparameters_enabled": False,
            "augmentation_ratio": 0.25,
        }
        result = build_exact_oom_skip_rule(task, *registries)
        self.assertTrue(result["ok"])
        parsed = parse_skip_combination_rule(result["rule"], "OOM", lookup)
        self.assertEqual(
            parsed.clauses,
            (
                (
                    ('feature_set', 'Extra Trees Features'),
                    ('classifier', 'Extra Trees'),
                    ('hyperparameters', 'Default Hyperparameters'),
                    ('augmentation_ratio', 25),
                ),
            ),
        )

    def test_unrelated_ambiguous_alias_still_rejected(self):
        lookup = build_alias_lookup({"Full Features": ("shared",)}, {"KNN": ("shared",)}, {})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            parse_skip_combination_rule("shared", "CLI", lookup)
