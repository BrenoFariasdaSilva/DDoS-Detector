import ast
from pathlib import Path
import unittest

from utils.skip_combinations import build_alias_lookup, parse_skip_combination_rule


PRODUCTION_SKIP = '0||svm||extra_trees&random_forest||pca&gradient_boosting||full&lstm||pca&lstm||optimized&ft_transformer||optimized&tabular_resnet||optimized&resnet18||optimized&autoencoder||optimized&lstm'


class GradientProductionSkipTests(unittest.TestCase):
    def test_exact_production_or_and_clauses(self):
        # The actual literal registries in stacking.py, not copied aliases.
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'stacking.py').read_text())
        names = ('SKIP_RULE_FEATURE_ALIASES', 'SKIP_RULE_CLASSIFIER_ALIASES', 'SKIP_RULE_HYPERPARAMETER_ALIASES')
        constants = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in names:
                        constants[target.id] = ast.literal_eval(node.value)
        lookup = build_alias_lookup(*(constants[name] for name in names))
        rule = parse_skip_combination_rule(PRODUCTION_SKIP, 'production CLI', lookup)
        self.assertEqual(rule.clauses, (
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
        ))
