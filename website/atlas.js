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

/** Render a complete static index. Filtering only hides unrelated groups after the controls initialize. */
export function atlas(pt) {
  let cards = '';
  const icons = [
    'M6 6h12v12H6z M30 6h12v12H30z M6 30h12v12H6z M30 30h12v12H30z',
    'M4 8C26 8 22 24 44 24 M4 24H44 M4 40C26 40 22 24 44 24',
    'M6 8v32 M18 16v16 M30 20v8 M42 4v40',
    'M3 24h12l6-14 8 28 5-14h11 M36 8h10 M41 3v10',
    'M4 40h40 M8 32v-8 M20 32V8 M32 32V16 M44 32V4',
    'M6 24Q24-4 42 24Q24 52 6 24Z M18 24a6 6 0 1 0 12 0a6 6 0 1 0-12 0',
    'M4 9h40 M4 24h17 M32 24h12 M4 39h9 M24 39h20',
  ];
  for (const [index, [name, methods, note, paths]] of groups(pt).entries()) {
    let list = '';
    let links = '';
    for (const item of methods) list += `<li>${item}</li>`;
    for (const path of paths) links += `<a href="${source}${path}">${path.split('/').at(-1)} ↗</a>`;
    cards += `<article class="shelf">
      <div><svg width="42" height="42" viewBox="0 0 48 48" aria-hidden="true"><path d="${icons[index]}" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"/></svg>
        <h3>${name}</h3></div>
      <div><ul>${list}</ul><p>${note}</p>
        <details><summary>${pt ? 'Inspecionar fontes' : 'Inspect sources'}</summary><div class="sources">${links}</div></details>
      </div></article>`;
  }
  return `<section class="wrap guide" id="methods" aria-labelledby="index-title">
    <div class="eyebrow">${pt ? 'Catálogo de métodos' : 'Method catalog'} / db7d80a7</div>
    <h2 id="index-title">${pt ? 'Qual decisão você quer testar?' : 'Which decision do you want to test?'}</h2>
    <p>${pt ? 'Explore 16 famílias de classificadores e 22 estudos de ablação. Cada grupo aponta para o código. A disponibilidade de uma técnica não comprova que foi avaliada em um conjunto de dados.' : 'Explore 16 classifier families and 22 ablation studies. Each group links to code. Availability alone does not establish that a method was evaluated on a particular dataset.'}</p>
    <div id="finder" hidden>
      <label for="filter">${pt ? 'Buscar métodos' : 'Find methods'}</label>
      <input id="filter" type="search" placeholder="LightGBM, SHAP, PCA…" maxlength="96">
      <button id="clear">${pt ? 'Limpar' : 'Clear'}</button>
      <output for="filter" id="matches"></output>
    </div>
    ${cards}
    <a href="#methods">↑ ${pt ? 'Voltar à busca' : 'Back to search'}</a>
  </section>`;
}
