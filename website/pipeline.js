/** Explain a representative Stacking path with links to the reviewed source revision. */
const base = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/4c30cc6cd9e364f1e9e6d75b46ecbe624ea163e6/';
const viewer = 'https://brenofariasdasilva.github.io/DDoS-Detector/';

/** Pair each localized boundary with the implementation or guide that defines it. */
function pathNotes(pt) {
  const steps = [
    ['converter', 'Check the schema', 'Confira o esquema',
      'Conversion and profiling run independently. The converter and Stacking reader accept CSV, tab-separated TXT, Parquet and ARFF. Check types after conversion. PCAP extraction gives packet fields. Aggregate flows and add labels separately. Align units and class definitions before combining files.',
      'Conversão e descrição são independentes. O conversor e o leitor de Stacking aceitam CSV, TXT tabulado, Parquet e ARFF. Confira os tipos após a conversão. A leitura de PCAP extrai campos dos pacotes. Agregue fluxos e acrescente rótulos à parte. Alinhe unidades e classes antes de combinar arquivos.',
      ['Formats', 'Formatos', 'docs/dataset-compatibility.md'], ['Conversion', 'Conversão', 'dataset_converter.py'], ['Profile', 'Descrição', 'dataset_descriptor.py']],
    ['preprocess', 'Protect the test rows', 'Reserve as linhas de teste',
      'Check sanitized headers, nonfinite values and rows lost to missing fields. Name the target explicitly. Keep numeric predictors and enough observations per class for a stratified split and every fold. Fit the label encoder and standard scaler on original training data. Reserve the test set for evaluation.',
      'Confira os nomes após a limpeza, valores não finitos e perdas por dados ausentes. Declare o alvo. Mantenha atributos numéricos e exemplos suficientes por classe para a divisão estratificada e cada dobra. Ajuste a codificação dos rótulos e a padronização no treino original. Reserve o teste para avaliação.',
      ['Reader', 'Leitor', 'utils/stacking/input_formats.py'], ['Split', 'Divisão', 'utils/stacking/preprocessing_pipeline.py#L200-L263']],
    ['featurescripts', 'Choose a representation', 'Escolha a representação',
      'Keep all eligible features or select columns with a genetic algorithm, recursive feature elimination or Extra Trees. PCA projects into components. Imported rankings stay fixed during fitting. Check the training split, target and feature order before reuse. A ranking learned on test rows leaks information.',
      'Use todos os atributos elegíveis ou selecione colunas com algoritmo genético, eliminação recursiva ou Extra Trees. A PCA projeta os dados em componentes. A ordem importada fica fixa durante o ajuste. Verifique divisão, alvo e ordem das colunas. Usar o teste na seleção causa vazamento de informação.',
      ['GA', 'AG', 'genetic_algorithm.py#L1930'], ['RFE', 'RFE', 'rfe.py#L2907'], ['Extra Trees', 'Extra Trees', 'extratrees.py'], ['PCA', 'PCA', 'pca.py#L2899'], ['Validation', 'Validação', 'utils/stacking/selection_validation.py']],
    ['augment', 'Keep generation separate', 'Separe a geração',
      'Optional WGAN-GP samples supplement training only. Check generator lineage and overlap with held-out observations. Treat legacy generation exposed to the holdout as exploratory. Network-specific constraints need new validation in other domains.',
      'Amostras opcionais do WGAN-GP complementam apenas o treino. Verifique a origem do gerador e a sobreposição com o teste. Se um gerador antigo viu o teste, a análise é exploratória. Restrições de rede exigem nova validação em outros domínios.',
      ['Generator', 'Gerador', 'wgangp.py'], ['Guard', 'Controle', 'utils/stacking/dataset_evaluation.py#L1287'], ['Overlap', 'Sobreposição', 'utils/stacking/synthetic_lineage.py#L202-L307']],
    ['train', 'Fit and compare', 'Ajuste e compare',
      'Fit individual classifiers. Optional stacking learns from out-of-fold predictions when the method and eligible model plan allow it. AutoML can use Optuna to tune on validation folds. Keep the final test outside search. Compare original and augmented training on the same original test rows.',
      'Ajuste classificadores individuais. Se o método e o plano permitirem, o empilhamento aprende com previsões fora da dobra de treino. O AutoML pode usar Optuna na validação cruzada. Exclua o teste da busca. Compare treino original e ampliado nas mesmas linhas originais de teste.',
      ['Models', 'Modelos', 'classifiers/catalog.py'], ['Stacking', 'Empilhamento', 'utils/stacking/dataset_evaluation_plan.py#L96-L112'], ['AutoML', 'AutoML', 'utils/stacking/dataset_evaluation.py#L1271'], ['Optuna', 'Optuna', 'utils/stacking/automl_pipeline.py#L337'], ['Test', 'Teste', 'utils/stacking/dataset_evaluation.py#L1381']],
    ['resource', 'Check available capacity', 'Confira os recursos',
      'Before dispatch, bound workers by CPU and memory. A GPU job also needs device capacity. When memory is tight a smaller assignment may proceed first. Inspect worker counters for progress. Resume GA from a compatible checkpoint and verify cached classifier identity before reuse. A partial run leaves gaps.',
      'Antes da execução, limite processos por CPU e memória. Uma tarefa em GPU também requer espaço no dispositivo. Com pouca memória, uma tarefa menor pode avançar primeiro. Consulte os contadores de progresso. Retome o AG de um ponto compatível e confira a identidade do classificador no cache. Execuções parciais deixam lacunas.',
      ['Admission', 'Admissão', 'utils/stacking/run_budget.py#L334'], ['Queue', 'Fila', 'utils/stacking/run_scheduler.py#L917'], ['Progress', 'Progresso', 'utils/stacking/worker_status.py'], ['Checkpoint', 'Retomada', 'genetic_algorithm.py#L3520'], ['Cache', 'Cache', 'utils/stacking/cache_storage.py#L628']],
    ['xai', 'Read the outputs', 'Leia as saídas',
      'Inspect metric tables and statistical comparisons of cached experiments. With explainability enabled, SHAP or LIME can explain test predictions for eligible classifiers trained without augmentation. Augmented runs skip this dispatch. An attribution describes a prediction without proving cause.',
      'Examine as tabelas de métricas e comparações estatísticas dos experimentos em cache. Com explicabilidade ativa, SHAP ou LIME podem explicar previsões no teste de classificadores elegíveis treinados sem ampliação. Execuções ampliadas ficam fora dessa etapa. A atribuição descreve uma previsão sem provar causa.',
      ['CSV', 'CSV', 'utils/stacking/dataset_evaluation.py#L1269'], ['Statistics', 'Estatística', 'utils/stacking/statistics_analysis.py'], ['SHAP · LIME', 'SHAP · LIME', 'utils/stacking/explainability_pipeline.py#L1354-L1399']],
  ];
  let notes = '';
  for (const [node, en, br, text, translation, ...links] of steps) {
    let refs = '';
    for (const [name, label, path] of links) refs += `<a href="${base}${path}">${pt ? label : name}</a>`;
    notes += `<li><details><summary>${pt ? br : en}</summary><p>${pt ? translation : text}</p>
      <div class="sources">${refs}<a href="${viewer}#focus=${node}">${pt ? 'Ver no diagrama' : 'Locate in diagram'} ↗</a></div></details></li>`;
  }
  return notes;
}

/** Render the labeled input, baseline and optional branches without requiring client-side scripts. */
export function pipeline(pt) {
  const route = pt
    ? ['Tabela', 'Divisão', 'Treino', 'Teste', 'Métricas']
    : ['Table', 'Split', 'Training', 'Test', 'Metrics'];
  const choices = pt
    ? ['', 'Seleção ou PCA', 'WGAN-GP no treino · Optuna · empilhamento', '', 'SHAP ou LIME no teste de modelos treinados sem ampliação']
    : ['', 'Selection or PCA', 'Training-only WGAN-GP · Optuna · stacking', '', 'SHAP or LIME on test rows for models trained without augmentation'];
  let flow = '';
  for (const [index, label] of route.entries()) {
    const option = choices[index];
    flow += `<li>${label}${option ? `<small>${option}</small>` : ''}</li>`;
  }
  return `<section id="pipeline" class="wrap guide">
    <div class="eyebrow">${pt ? 'Referência ⁄ Stacking' : 'Reference ⁄ Stacking'}</div>
    <h2>${pt ? 'Decisões e código.' : 'Decisions and code.'}</h2>
    <div class="split">
      <div><p>${pt ? 'No exemplo sintético, temperatura e vibração ajudam a prever a condição de uma máquina. A condição é o alvo.' : 'In the synthetic example, temperature and vibration help predict a machine’s condition. The condition is the target.'}</p>
        <p><strong>${pt ? 'Linha ilustrativa' : 'Illustrative row'}</strong><br>temperature 12 · vibration 18 → condition <code>normal</code></p>
        <div class="sources"><a href="${base}docs/sensor-example.md">${pt ? 'Sensores simulados' : 'Synthetic sensors'}</a>
          <a href="${base}examples/wine/README.md">${pt ? 'Outro domínio' : 'Another domain'} · UCI Wine</a></div>
        <label class="switch"><input type="checkbox"> ${pt ? 'Mostrar caminhos opcionais' : 'Show optional paths'}</label>
        <ol class="flow">${flow}</ol>
        <a href="${viewer}">${pt ? 'Abrir arquitetura interativa' : 'Open interactive architecture'} ↗</a>
      </div>
      <ol class="steps">${pathNotes(pt)}</ol>
    </div>
  </section>`;
}

/** Keep a stage's input, output and source together. One native disclosure expands at a time. */
function stations(pt) {
  const label = pt ? 'Treino' : 'Training';
  const stages = [
    ['preprocess', pt ? 'Dados' : 'Input', pt ? 'Divisão' : 'Split',
      pt ? 'Tabela rotulada → treino e teste. Ajuste a escala apenas no treino original.'
         : 'Labeled table → train and test rows. Fit the scaler on original training rows alone.'],
    ['plan', label, pt ? 'Atributos' : 'Features',
      pt ? 'Preditores → matriz de atributos. Preserve a ordem das colunas no teste. Exclua a coluna alvo.'
         : 'Predictors → feature matrix. Keep the same column order at test time. Exclude the target.'],
    ['augment', label, pt ? 'Amostras' : 'Samples',
      pt ? 'Linhas originais → treino sem alterações. Nenhum gerador participa desta rota.'
         : 'Original rows → unchanged training set. This route bypasses generation.',
      pt ? 'Treino + amostras geradas → treino ampliado. Verifique a origem do gerador e a sobreposição com o teste.'
         : 'Training rows + generated samples → expanded training set. Check generator lineage and overlap with the test set.'],
    ['train', label, pt ? 'Ajuste' : 'Fit',
      pt ? 'Treino original → modelo ajustado. Faça a seleção de parâmetros dentro do treino.'
         : 'Original training set → fitted model. Keep parameter selection within training.',
      pt ? 'Treino ampliado → modelo ajustado. Mantenha o teste fora da escolha de parâmetros.'
         : 'Expanded training set → fitted model. Keep the test set out of parameter selection.'],
    ['eval', pt ? 'Teste' : 'Test', pt ? 'Avaliação' : 'Score',
      pt ? 'Modelo + teste original → previsões e métricas de referência.'
         : 'Model + original holdout → baseline predictions and metrics.',
      pt ? 'Modelo + mesmo teste original → métricas comparáveis se o restante do protocolo for igual.'
         : 'Model + same original holdout → comparable metrics if the rest of the protocol matches.'],
  ];
  let markup = '';
  for (const [index, [node, phase, title, text, alternate]] of stages.entries()) {
    const sample = node === 'augment';
    const mode = sample ? `<small class="raw">${pt ? 'Originais' : 'Original'}</small><small class="aug">+ WGAN-GP</small>` : '';
    const note = alternate ? `<p class="raw">${text}</p><p class="aug">${alternate}</p>` : `<p>${text}</p>`;
    markup += `<details name="station" class="stop${sample ? ' gen' : ''}">
      <summary><b>0${index + 1} · ${phase}</b>${title}${mode}</summary>
      ${note}<a href="${viewer}#focus=${node}">${pt ? 'Diagrama do código' : 'Source diagram'} ↗</a>
    </details>`;
  }
  return markup;
}

/** Follow the active domain in a schematic Stacking route. The fixed reference runs stay independent. */
export function mapExperiment(pt) {
  return `<section class="wrap guide" id="map" aria-labelledby="route-title">
    <div class="eyebrow">${pt ? 'Arquitetura interativa' : 'Interactive architecture'}</div>
    <h2 id="route-title">${pt ? 'Mude o treino. Preserve o teste.' : 'Change training. Keep the test fixed.'}</h2>
    <p>${pt ? 'Escolha a rota e abra cada etapa para examinar as entradas e saídas. Este esquema de Stacking não executa o experimento. Valide a geração para cada domínio.' : 'Choose a route and open each stage to inspect its inputs and outputs. This Stacking schematic runs no experiment. Validate any generator for your domain.'}</p>
    <fieldset class="board">
      <legend>${pt ? 'Dados de treino' : 'Training data'}</legend>
      <div class="route-head">
        <div class="selector">
          <input type="radio" id="route-original" name="path" checked><label for="route-original">${pt ? 'Só originais' : 'Original only'}</label>
          <input type="radio" id="route-synthetic" name="path"><label for="route-synthetic">${pt ? 'Com WGAN-GP' : 'Add WGAN-GP'}</label>
        </div>
        <div class="route-domain">
          <span class="flows">${pt ? 'Fluxos → classe de tráfego' : 'Flows → traffic class'}</span>
          <span class="chem">${pt ? '13 medições → cultivar' : '13 measurements → cultivar'}</span>
          <span class="machine">${pt ? 'Temperatura e vibração → condição' : 'Temperature and vibration → condition'}</span>
          <a href="#origin">${pt ? 'Trocar domínio' : 'Switch domain'} ↑</a>
        </div>
      </div>
      <div class="rails">
        ${stations(pt)}
        <div class="hold">${pt ? 'Teste original reservado' : 'Original holdout'} → 05</div>
      </div>
      <div class="consequence">
        <a href="${viewer}#focus=xai">SHAP / LIME ↗</a>
        <p class="raw">${pt ? 'Com explicabilidade ativa, modelos elegíveis treinados com dados originais podem explicar previsões no teste.' : 'With explanations enabled, eligible models trained on original rows can explain test predictions.'}</p>
        <p class="aug">${pt ? 'O WGAN-GP adiciona exemplos apenas ao treino. O teste permanece igual. Este fluxo de Stacking pula SHAP e LIME para modelos treinados com ampliação.' : 'WGAN-GP adds rows to training alone. The test set stays fixed. This Stacking path skips SHAP and LIME for models trained with augmentation.'}</p>
      </div>
    </fieldset>
    <div class="sources"><a href="${viewer}">${pt ? 'Explorar o diagrama completo' : 'Explore the full graph'} ↗</a><a href="#pipeline">${pt ? 'Examinar decisões e código' : 'Inspect decisions and code'} ↓</a></div>
  </section>`;
}
