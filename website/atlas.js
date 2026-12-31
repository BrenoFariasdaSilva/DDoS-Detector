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
    [pt ? 'Seleção e projeção' : 'Selection and projection',
      [pt ? 'Todas as colunas' : 'Full set', pt ? 'Lista explícita' : 'Explicit columns', pt ? 'Algoritmo genético (GA)' : 'Genetic algorithm (GA)', 'RFE', 'Extra Trees', 'PCA'],
      pt ? 'A seleção mantém colunas. A PCA cria componentes. Uma classificação de atributos importada fica fixa. A validação interna não repete a seleção externa. O modo estrito de ensemble exige todas as colunas ou uma lista explícita.' : 'Selection retains columns. PCA creates components. An imported ranking stays fixed. Inner validation does not repeat upstream selection. Strict ensemble mode requires full or explicit features.',
      ['genetic_algorithm.py', 'rfe.py', 'extratrees.py', 'pca.py', 'utils/stacking/selection_validation.py']],
    [pt ? 'Geração no treino' : 'Training augmentation',
      ['Conditional WGAN-GP'],
      pt ? 'A proporção de exemplos sintéticos usa o tamanho original do treino. Verifique a origem das linhas antes de reutilizá-las. Preserve o teste.' : 'The synthetic ratio uses the original training size. Check row lineage before reuse. Keep the test partition untouched.',
      ['wgangp.py', 'utils/stacking/synthetic_lineage.py', 'docs/augmentation.md']],
    [pt ? 'Controles de validação' : 'Validation controls',
      [pt ? 'Sobreamostragem aleatória' : 'Random oversampling', pt ? 'Peso por frequência inversa' : 'Inverse-frequency weighting', 'SMOTE', 'SMOTENC', 'CTGAN', 'TVAE'],
      pt ? 'Estes controles servem para comparação na validação. A ponderação altera a importância de cada exemplo sem adicionar linhas.' : 'These baselines belong to validation comparisons. Weighting changes the contribution of observations without adding rows.',
      ['utils/augmentation_baselines.py', 'utils/interpolation_baselines.py', 'utils/generative_baselines.py']],
    [pt ? 'Explicabilidade' : 'Explainability',
      ['SHAP', 'LIME', pt ? 'Importância por permutação' : 'Permutation importance', pt ? 'Importância do modelo' : 'Model importance'],
      pt ? 'A implementação depende do modelo, da configuração e do uso de dados originais. A importância ajuda a interpretar a previsão. Não demonstra causalidade.' : 'Dispatch depends on the estimator, settings and original-only training. Attribution can explain a prediction without establishing causality.',
      ['utils/stacking/explainability_pipeline.py']],
    [pt ? 'Estudos de ablação' : 'Ablation studies',
      ['feature_selection', 'feature_extraction', 'augmentation', 'augmentation_ratios', 'augmentation_methods', 'hyperparameters', 'classifiers', 'stacking', 'ensemble_composition', 'feature_groups', 'deep_learning', 'interactions', 'computational_efficiency', 'stability', 'per_class', 'cross_dataset', 'optimization_convergence', 'generator_convergence', 'feature_reduction', 'pareto', 'pipeline_components', 'xai_agreement'],
      pt ? 'As 22 análises usam resultados salvos. O grau B é descritivo. Para inferência, exija grau A, validação real e unidades independentes declaradas, cinco por padrão. Repetir sementes não cria novas fontes independentes.' : 'All 22 analyses read saved results. Grade B is descriptive. Inference requires grade A, real validation and declared independent units, with a default minimum of five. Repeating seeds does not create independent sources.',
      ['utils/ablation/studies.py', 'utils/ablation/matching.py', 'utils/ablation/statistics.py', 'docs/ablation/README.md']],
  ];
}
