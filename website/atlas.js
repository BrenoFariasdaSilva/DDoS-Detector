/** Build the source-linked method index from an audited snapshot, independent of the Python runtime. */
const source = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/db7d80a79c59597dce89780bcfbc4b44b01e579c/';

/** Pair each group of methods with its scope and primary implementation references in both locales. */
function groups(pt) {
  return [
    [pt ? 'Classificadores' : 'Classifiers',
      ['Random Forest', 'SVM', 'XGBoost', 'Logistic Regression', 'KNN', 'Nearest Centroid', 'Gradient Boosting', 'LightGBM', 'MLP (Neural Net)', 'FT-Transformer', 'Tabular ResNet', 'ResNet18', 'AutoEncoder', 'LSTM', 'Extra Trees', 'Decision Tree'],
      pt ? 'A configuração inclui os primeiros 14 no Stacking. Extra Trees e Decision Tree exigem ativação. GaussianNB pertence ao exemplo Wine.' : 'The Stacking configuration lists the first 14. Extra Trees and Decision Tree are opt-in. GaussianNB belongs to the Wine example.',
      ['classifiers/catalog.py', 'config.yaml', 'examples/wine/README.md']],
    [pt ? 'Busca e combinação' : 'Search and ensembles',
      ['StackingClassifier', 'Optuna', 'AutoML', 'HPO'],
      pt ? 'O empilhamento pode aprender com previsões fora da dobra. O AutoML aceita 15 famílias, sem Nearest Centroid. A busca manual tem nove famílias padrão e sete opcionais. Confira o plano da execução.' : 'Stacking can learn from out-of-fold predictions. AutoML accepts 15 families, excluding Nearest Centroid. Manual search has nine default and seven optional families. Check the actual run plan.',
      ['classifiers/hpo_catalog.py', 'tests/test_automl_training_boundary.py', 'utils/stacking/dataset_evaluation.py']],
  ];
}
