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
  const decisions = [
    pt ? 'Compare uma árvore legível com a média de várias árvores.' : 'Compare one readable tree with the average of many trees.',
    pt ? 'Reserve parte do orçamento para validar as escolhas da busca.' : 'Reserve part of your compute budget for validating the search choices.',
    pt ? 'Mantenha os nomes das variáveis ou reduza a dimensão com componentes.' : 'Keep named variables or reduce dimensionality with components.',
    pt ? 'Teste se novas linhas ajudam além dos controles simples.' : 'Test whether new rows add value beyond simple controls.',
    pt ? 'Compare a ponderação com a mudança da composição da amostra.' : 'Compare reweighting with changing the sample composition.',
    pt ? 'Explique uma previsão local ou investigue o desempenho ao permutar uma coluna.' : 'Explain one prediction or examine performance after shuffling a column.',
    pt ? 'Isole uma decisão e mantenha as demais condições comparáveis.' : 'Isolate one decision while holding other conditions comparable.',
  ];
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
    cards += `<details class="shelf">
      <summary><svg width="36" height="36" viewBox="0 0 48 48" aria-hidden="true"><path d="${icons[index]}" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"/></svg>
        <strong>${name}</strong><span>${decisions[index]}</span></summary>
      <div><ul>${list}</ul><p>${note}</p>
        <details><summary>${pt ? 'Inspecionar fontes' : 'Inspect sources'}</summary><div class="sources">${links}</div></details>
      </div></details>`;
  }
  return `<section class="wrap guide" id="methods" aria-labelledby="index-title">
    <div class="eyebrow">${pt ? 'Catálogo de métodos' : 'Method catalog'} / db7d80a7</div>
    <h2 id="index-title">${pt ? 'Qual decisão você quer testar?' : 'Which decision do you want to test?'}</h2>
    <p>${pt ? 'Explore 16 famílias de classificadores e 22 estudos de ablação. Cada grupo aponta para o código. A disponibilidade de uma técnica não comprova que foi avaliada em um conjunto de dados.' : 'Explore 16 classifier families and 22 ablation studies. Each group links to code. Availability alone does not establish that a method was evaluated on a particular dataset.'}</p>
    <div id="finder" hidden>
      <label for="filter">${pt ? 'Buscar métodos' : 'Find methods'}</label>
      <input id="filter" aria-describedby="search-note" type="search" placeholder="${pt ? 'Ex. SVM ou PCA' : 'e.g. SVM or PCA'}" maxlength="96">
      <button id="clear">${pt ? 'Limpar' : 'Clear'}</button>
      <output for="filter" id="matches"></output>
      <small id="search-note">${pt ? 'A busca aparece no endereço. Use apenas nomes públicos de métodos.' : 'Searches appear in the URL. Use public method names only.'}</small>
    </div>
    ${cards}
    <a href="#methods">↑ ${pt ? 'Voltar aos métodos' : 'Back to methods'}</a>
  </section>`;
}

/** Connect reproducibility questions to the files that let a reader challenge each claim. */
export function rigor(pt) {
  const questions = [
    [pt ? 'O teste influenciou o treino?' : 'Did the test influence training?',
      pt ? 'Confira como as transformações são ajustadas em cada dobra. Verifique os limites da busca AutoML e descubra se a seleção de atributos veio de um arquivo externo.' : 'Inspect how transformations fit within folds. Check the AutoML training boundary and find out whether feature selection came from an external file.',
      ['utils/stacking/fold_preprocessing.py', 'tests/test_automl_training_boundary.py', 'tests/test_selection_imports.py']],
    [pt ? 'O que mudou entre execuções?' : 'What changed between runs?',
      pt ? 'Compare manifestos, parâmetros e identidade dos artefatos antes de aceitar um resultado em cache. Ao retomar o trabalho, verifique se os dados e o código continuam compatíveis.' : 'Compare manifests, parameters and artifact identity before accepting a cached result. When recovering work, verify data and source compatibility.',
      ['docs/provenance.md', 'utils/stacking/cache_identity.py', 'utils/stacking/cache_storage.py']],
    [pt ? 'O efeito se sustenta?' : 'Does the effect hold up?',
      pt ? 'Compare configurações pareadas. Examine duplicatas, exclusões e independência das unidades antes de interpretar testes estatísticos. O exemplo interativo usa dados sintéticos.' : 'Match configurations. Inspect duplicates, exclusions and independence of the units before interpreting statistical tests. The interactive example uses synthetic data.',
      ['tests/test_ablation_grade_controls.py', 'tests/test_ablation_statistics.py']],
    [pt ? 'Como inspecionar o código Python?' : 'How can I audit the Python?',
      pt ? 'O projeto exige docstrings no estilo PEP 257 e acompanha lacunas de documentação por ocorrência. Black, Ruff e mypy têm configuração explícita para Python 3.12. As verificações comparam alterações com uma referência. Ainda há lacunas no repositório.' : 'The project requires PEP 257-style docstrings and tracks documentation gaps per occurrence. Black, Ruff and mypy have explicit Python 3.12 settings. Regression checks compare changes to a baseline. Repository-wide gaps remain.',
      ['pyproject.toml', 'Scripts/language_inventory.py', 'Scripts/documentation_totals.py']],
    [pt ? 'Onde entra o SOLID?' : 'Where does SOLID show up?',
      pt ? 'Responsabilidade única separa construção e execução. O catálogo permite estender famílias de modelos. Testes de clonagem e previsão verificam substituição. A identidade do cache recebe funções específicas para resolver parâmetros, um exemplo de segregação de interfaces e inversão de dependências.' : 'Single responsibility separates model construction from execution. A catalog gives new families an extension point. Clone and prediction tests check substitutability. Cache identity accepts narrow parameter resolvers, illustrating interface segregation and dependency inversion.',
      ['classifiers/catalog.py', 'classifiers/execution.py', 'tests/test_shared_classifiers.py', 'utils/stacking/cache_identity.py']],
  ];
  let lines = '';
  for (const [title, detail, files] of questions) {
    let links = '';
    for (const path of files) links += `<a href="${source}${path}">${path.split('/').at(-1)} ↗</a>`;
    lines += `<li><details><summary>${title}</summary><p>${detail}</p><div class="sources">${links}</div></details></li>`;
  }
  return `<section class="chapter" id="rigor"><div class="wrap split">
    <div><div class="eyebrow">${pt ? 'Validação e engenharia' : 'Validation and engineering'}</div>
      <h2>${pt ? 'Uma linha em dois grupos?' : 'One row in both folds?'}</h2>
      <p>${pt ? 'No teste do AutoML, a linha 1 aparece no treino [0, 1] e na validação [1, 3]. A verificação rejeita a sobreposição antes do ajuste.' : 'In the AutoML test, row 1 appears in training [0, 1] and validation [1, 3]. The overlap check rejects this split before fitting.'}</p>
      <p><a href="${source}tests/test_automl_training_boundary.py">${pt ? 'Ver teste de isolamento' : 'Read the isolation test'} ↗</a></p>
      <p>${pt ? 'Inspecione os contratos em Python, das docstrings PEP 257 aos testes de substituição de estimadores.' : 'Inspect the Python contracts, from PEP 257 docstrings to tests of estimator substitution.'}</p>
      <a href="#evaluation">${pt ? 'Abrir roteiro de revisão' : 'Open the evaluator guide'} ↓</a></div>
    <ol class="steps">${lines}</ol>
  </div></section>`;
}

/** Illustrate the input and target contract using three distinct examples without inventing observations. */
export function domains(pt) {
  const cases = [
    ['traffic', pt ? 'Redes' : 'Traffic', pt ? 'Medições de fluxos rotulados' : 'Labeled flow measurements',
      pt ? 'Classe de tráfego' : 'Traffic class', 'RESULTS.md', 'M12 18L44 40L12 62M44 40H80L112 18M80 40L112 62M12 40H44M80 40H112'],
    ['wine', 'Wine', 'alcohol · malic_acid · …', pt ? 'Cultivar da uva' : 'Grape cultivar', 'examples/wine/README.md', 'M16 40L30 16H58L72 40L58 64H30ZM72 40L86 16H110M72 40L86 64H110M32 24H54'],
    ['sensors', pt ? 'Sensores simulados' : 'Synthetic sensors', 'temperature · vibration',
      pt ? 'Condição da máquina' : 'Machine condition', 'docs/sensor-example.md', 'M4 40H26L34 20L46 60L60 8L74 72L86 26L94 40H116'],
  ];
  const protocols = {
    traffic: pt ? 'CICDDoS2019 · confira a cobertura das configurações registradas antes de comparar as pontuações.' : 'CICDDoS2019 · check recorded configuration coverage before comparing scores.',
    wine: pt ? 'GaussianNB · 133 no treino, 44 acertos em 45 no teste.' : 'GaussianNB · 133 for training, 44 of 45 correct on holdout.',
    sensors: pt ? 'Regressão logística · 160 no treino, 36 acertos em 40 no teste simulado.' : 'Logistic regression · 160 for training, 36 of 40 correct on simulated holdout.',
  };
  let tabs = '';
  let lenses = '';
  for (const [key, name, features, target, path, shape] of cases) {
    tabs += `<input type="radio" id="${key}" name="domain"${key === 'traffic' ? ' checked' : ''}><label for="${key}">${name}</label>`;
    lenses += `<div class="domain ${key}">
      <svg viewBox="0 0 120 80" aria-hidden="true"><path d="${shape}" fill="none" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round" stroke-width="3" pathLength="100"/></svg>
      <div><b>${pt ? 'Entrada' : 'Input'} / ${name}</b>${features}</div>
      <div><b>${pt ? 'Alvo' : 'Target'}</b>${target}</div>
      <a href="${source}${path}">${pt ? 'Fonte' : 'Source'} ↗</a>
      <p>${protocols[key]} ${pt ? 'Referência fixa, independente das opções no mapa.' : 'Fixed reference, independent of the map controls.'}</p>
    </div>`;
  }
  return `<fieldset class="domains wrap"><legend>${pt ? 'Troque o domínio' : 'Switch the domain'}</legend>
    <div class="selector">${tabs}</div>${lenses}
  </fieldset>`;
}
