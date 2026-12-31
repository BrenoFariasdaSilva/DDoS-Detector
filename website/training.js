/** Present bounded CPU exercises independently of saved analysis or network benchmarks. */
import { command, revision } from './replay.js';

const base = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/' + revision + '/';
const demo = 'make demo PYTHON_CMD="$DEMO/bin/python"';

/** Render observed fit counts, a separate Wine adapter and the controlled recovery exercise. */
export function training(pt) {
  return `<section id="training" class="wrap guide">
    <div class="eyebrow">${pt ? 'Opcional ⁄ CPU' : 'Optional ⁄ CPU'}</div>
    <h2>${pt ? 'O que muda na segunda execução?' : 'What changes on the second run?'}</h2>
    <p><a href="#local">${pt ? 'Prepare o ambiente' : 'Prepare the environment'}</a>.
      ${pt ? 'Continue no mesmo terminal com o HOME temporário. Estes exemplos didáticos não medem a detecção de ataques.' : 'Continue in the same shell with the temporary HOME. These teaching examples do not measure attack detection.'}</p>
    <div class="fit-cycle">
      <div><b>1</b><span>${pt ? 'ajuste inicial' : 'initial fit'}</span></div>
      <span aria-hidden="true">→</span>
      <div><b>0</b><span>${pt ? 'novos ajustes na repetição' : 'new fits on replay'}</span></div>
    </div>
    <div class="walk">
      <div><h3>03 · ${pt ? 'Treine uma vez' : 'Fit once'}</h3>
        <p>${pt ? 'Em um perfil vazio, uma árvore de profundidade dois usa 48 linhas sintéticas no treino e 16 no teste. A acurácia e o F1 ponderado são 0,75. A segunda execução verifica os arquivos salvos no mesmo diretório.' : 'With an empty profile, a depth-two tree uses 48 synthetic training rows and 16 test rows. Accuracy and weighted F1 are both 0.75. The second run verifies the saved files in the same directory.'}</p>
        <p>${pt ? 'Um byte alterado em predictions.json impede o reúso. A execução preserva o arquivo conflitante. Use --fresh em ARGS para iniciar uma pasta separada.' : 'A changed byte in predictions.json blocks reuse. The run preserves the conflicting file. Pass --fresh in ARGS to start in a separate directory.'}</p>
        <div class="sources"><a href="${base}tests/test_demo_experiment.py#L106-L118">${pt ? 'Teste de integridade' : 'Integrity test'} ↗</a>
        <a href="${base}tests/test_demo_experiment.py#L35-L69">${pt ? 'Teste de reúso' : 'Reuse test'} ↗</a>
        <a href="${base}docs/pipeline-benchmarks.md">${pt ? 'Como medir o tempo' : 'Benchmark methodology'} ↗</a></div>
      </div>
      <div>${command(pt ? 'Duas execuções' : 'Two runs', demo + ' &&\n' + demo, pt)}
        <table class="counts"><caption>${pt ? 'Valores no JSON final' : 'Final JSON values'}</caption>
          <thead><tr><th>${pt ? 'Execução' : 'Run'}</th><th>fits</th><th>pending</th></tr></thead>
          <tbody><tr><th>${pt ? 'Inicial' : 'First'}</th><td>1</td><td>0</td></tr>
          <tr><th>${pt ? 'Repetição' : 'Repeat'}</th><td>0</td><td>0</td></tr></tbody></table>
      </div>
      <div><h3>04 · UCI Wine</h3>
        <p>${pt ? 'O adaptador separa a primeira coluna, a cultivar, dos 13 atributos numéricos. Com semente 42, a divisão estratificada reserva 133 linhas para treino e 45 para teste. O exemplo usa GaussianNB sem ajuste de hiperparâmetros.' : 'The adapter separates the first column, the cultivar, from 13 numeric predictors. A stratified split with seed 42 assigns 133 rows to training and 45 to testing. The example uses GaussianNB without hyperparameter search.'}</p>
        <div class="sources"><a href="https://doi.org/10.24432/C5PC7J">Aeberhard &amp; Forina (1992)</a>
          <a href="${base}examples/wine/README.md">Wine · CC BY 4.0</a></div>
      </div>
      <div id="wine-command">
        <p><a href="#local">${pt ? 'Conclua as etapas 00–02' : 'Complete steps 00–02'}</a>.
          ${pt ? 'Na raiz da cópia, use o mesmo terminal e um perfil Wine vazio. Repita o comando e confira fits=0 e pending=0.' : 'At the checkout root, use the same shell and an empty Wine profile. Repeat the command and check for fits=0 and pending=0.'}</p>
        ${command('Wine', demo + ' ARGS="--demo-profile wine"', pt)}
        <a href="#wine-run">${pt ? 'Conferir previsões de referência' : 'Check reference predictions'} ↑</a>
        <p>${pt ? 'Para outro perfil, registre a ordem dos atributos, a codificação do alvo e as previsões de referência.' : 'For a new profile, record feature order, target encoding and reference predictions.'}</p>
        <div class="sources"><a href="${base}utils/demo_wine.py">${pt ? 'Adaptador' : 'Adapter'}</a>
          <a href="${base}tests/test_demo_wine.py">${pt ? 'Testes de extensão' : 'Extension tests'}</a></div>
      </div>
    </div>
    ${recovery(pt)}
  </section>`;
}

/** Distinguish a simulated restart and cancellation from real failure recovery. */
function recovery(pt) {
  return `<div id="restart" class="receipt">
    <h3>05 · ${pt ? 'Teste a retomada' : 'Check the restart'}</h3>
    <p>${pt ? 'Em outra pasta privada, o controle conclui dois perfis. O cenário de retomada salva o primeiro resultado, verifica o cache e a cópia de segurança e simula uma falha de alocação. Não esgota a memória nem reinicia o sistema.' : 'In a separate private directory the control completes two profiles. The restart scenario saves the first result, checks the cache and backup and simulates an allocation failure. It neither exhausts memory nor reboots the host.'}</p>
    ${command(pt ? 'Simulação' : 'Simulation', 'make demo-recovery PYTHON_CMD="$DEMO/bin/python"', pt)}
    <p>${pt ? 'Após verificar o ponto de controle, uma nova tentativa conclui o perfil pendente. Confira completed=2, preserved=1, repeated=0 e pending=0 em verified.json no diretório indicado por directory. O cancelamento separado deixa um perfil pendente sem nova tentativa.' : 'After checking the checkpoint, one retry finishes the pending profile. Check completed=2, preserved=1, repeated=0 and pending=0 in verified.json under the printed directory. The separate cancellation leaves one profile pending without retrying.'}</p>
    <details><summary>${pt ? 'Se os valores divergirem' : 'If values differ'}</summary>
      <p>${pt ? 'Pare e preserve a pasta privada e os erros. Confira a revisão, o perfil e o ambiente. Compare report.json, predictions.json, cache.csv e cache.bak.csv na pasta do perfil. Uma pasta de recuperação sem verified.json não prova conclusão. Repita em um novo HOME temporário.' : 'Stop and preserve the private directory and errors. Check the revision, profile and environment. Compare report.json, predictions.json, cache.csv and cache.bak.csv in the profile directory. A recovery folder without verified.json cannot establish completion. Repeat in a fresh temporary HOME.'}</p>
      <div class="sources"><a href="${base}docs/demo-install.md#demonstrate-checkpoint-recovery">${pt ? 'Protocolo' : 'Protocol'}</a>
        <a href="${base}tests/test_demo_recovery.py#L36-L44">${pt ? 'Testes' : 'Tests'}</a></div>
    </details></div>`;
}
