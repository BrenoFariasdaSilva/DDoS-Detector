/** Connect evaluator questions to the historical matrix and separate immutable revisions. */
import { checks } from './checks.js';
import { revision } from './replay.js';

const repo = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector';
const reviewed = '2542ac508a01179f60e84c23808d672424f2cdd3';
const files = repo + '/blob/' + reviewed + '/';

/** Group by question while retaining the original item, phase, environment and limitation. */
function questions(pt) {
  const groups = [
    ['Availability · What can I obtain?', 'Disponibilidade · O que posso obter?', [13, 14, 15, 16, 19, 20]],
    ['Functionality · What does it do?', 'Funcionalidade · O que faz?', [1, 2, 3, 4, 10, 17, 18, 22, 23]],
    ['Sustainability · What survives a restart?', 'Sustentabilidade · O que persiste após uma retomada?', [5, 12, 21, 24, 25, 26]],
    ['Reproducibility · What can I verify?', 'Reprodutibilidade · O que posso verificar?', [6, 7, 8, 9, 11, 27]],
  ];
  let sections = '';
  for (const [en, br, ids] of groups) {
    let entries = '';
    for (const id of ids) {
      const [item, phase, issue, pull, test, platform, check, limit, action, boundary] = checks[id - 1];
      const guard = item === 27 ? `<p>${pt
        ? 'A paridade compara contagens de duplicatas. A recusa de uma segunda execução é testada separadamente no Linux.'
        : 'Parity compares duplicate row counts. A separate Linux test checks refusal of a second worker launch.'}</p>
        <div class="sources"><a href="${files}tests/test_detached_launch.py#L355-L374">Linux · test_detached_launch.py</a></div>` : '';
      entries += `<article data-item="${item}">
        <div class="eyebrow">Item ${item} · ${pt ? 'Fase' : 'Phase'} ${phase} · ${platform}</div>
        <h4>${pt ? action : check}</h4><p>${pt ? boundary : limit}</p>
        <div class="sources"><a href="${repo}/issues/${issue}">#${issue}</a>
          <a href="${repo}/pull/${pull}">PR #${pull}</a>
          <a href="${files}tests/${test}">${test}</a></div>${guard}
      </article>`;
    }
    sections += `<li><details><summary>${pt ? br : en}</summary>${entries}</details></li>`;
  }
  return sections;
}

/** Identify the trust boundary, builder history and observable outcomes without distributing a package. */
export function evaluation(pt) {
  return `<section id="evaluation" class="guide wrap">
    <div class="eyebrow">${pt ? 'Verificação ⁄ 17 fases' : 'Verification ⁄ 17 phases'}</div>
    <h2>${pt ? 'Que evidência sustenta cada afirmação?' : 'Which evidence supports each claim?'}</h2>
    <ol class="review-route">
      <li><a href="#offline">${pt ? 'Validar os arquivos' : 'Validate files'}</a>
        <p>${pt ? 'Prepare uma cópia confiável e a plataforma compatível. Interrompa a análise se os bytes divergirem.' : 'Prepare a trusted checkout and supported platform. Stop if the bytes differ.'}</p></li>
      <li><a href="#receipt">${pt ? 'Conferir contagens' : 'Check counts'}</a>
        <p>${pt ? 'Após a preparação local, confira a duplicata e o F1 ausente. Preserve o relatório se as contagens divergirem.' : 'After local setup, check the duplicate and missing F1. Retain the report if counts differ.'}</p></li>
      <li><a href="#restart">${pt ? 'Testar a retomada' : 'Test restart'}</a>
        <p>${pt ? 'Confirme que nenhum ajuste foi repetido. Registre a revisão, a plataforma e o tempo de cada etapa.' : 'Check that no fit repeated. Record the revision, platform and elapsed time for each step.'}</p></li>
    </ol>
    <div class="split">
      <div><p>${pt ? 'Estes 27 controles do projeto identificam o que verificar e onde a evidência termina. São referências para inspeção, sem certificação ou replicação independente.' : 'These 27 project checks identify what to verify and where the evidence stops. Use them as an inspection guide. They establish neither certification nor independent replication.'}</p>
        <div class="sources"><a href="${repo}/issues/312">${pt ? 'Plano' : 'Plan'} #312</a>
          <a href="${repo}/pull/346">${pt ? 'Paridade' : 'Parity'} · PR #346</a>
          <a href="${repo}/blob/2d1ea1319e7c502c1919791197cc6878ed39eb0a/docs/reviewer-quickstart.md">${pt ? 'Matriz histórica' : 'Historical matrix'}</a></div>
        <p><a href="${repo}/blob/${revision}/examples/wine/README.md#expected-values-and-limits">${pt ? 'Referência de tempo' : 'Timing reference'}</a> · ${pt ? 'Em um Mac arm64 com CPython 3.12.16, uma execução do Wine levou 1,35 s e o teste de navegador com outras tarefas levou 43,30 s. Reserve tempo adicional para preparar o ambiente e avaliar as 17 fases.' : 'On one arm64 Mac with CPython 3.12.16, Wine ran in 1.35 s and the browser check including other tasks took 43.30 s. Allow extra time for setup and the full 17-phase review.'}</p>
        ${pins(pt)}
      </div>
      <ol class="steps proofs">${questions(pt)}</ol>
    </div>
    ${offline(pt)}
  </section>`;
}

/** Keep package inputs, packaging code and the website's evidence baseline distinct. */
function pins(pt) {
  return `<h3>${pt ? 'Qual versão?' : 'Which revision?'}</h3>
    <p>${pt ? 'O pacote v1 mudou de revisão. O construtor anterior fixou' : 'The v1 source pin changed. The previous builder pinned'}
      <a href="${repo}/blob/35e615903c9f0c36d768819b8e1f91b0efee3ad4/utils/reviewer.py#L15">b44a3b01</a>.
      ${pt ? 'O construtor' : 'Builder'} <a href="${repo}/blob/9a4925b06a6899a0ca3d6453dbb4f519f6a8dcb1/utils/reviewer.py#L15">9a4925b0</a>
      ${pt ? 'fixa o código de CPU e análise em' : 'pins the CPU and analysis code to'}
      <a href="${repo}/commit/ff33157b64c7b985a2621a43f7063c8f29effbfd">ff33157b</a>.</p>
    <p>${pt ? 'Referência desta página' : 'Site evidence baseline'} <a href="${files}docs/reviewer.md">2542ac50</a>.
      ${pt ? 'Registre à parte a revisão do experimento e o identificador de execução.' : 'Record the experiment revision and run identity separately.'}</p>`;
}

/** State how to verify local bytes and which offline route was exercised. */
function offline(pt) {
  return `<div class="receipt" id="offline">
    <h3>${pt ? 'Verifique antes de extrair' : 'Verify before extraction'}</h3>
    <p>${pt ? 'Use o verificador de uma cópia confiável e intacta do repositório. Ele reconstrói o ZIP e compara cada byte, incluindo o CSV sintético compactado e os metadados. Se houver diferença, pare. Não execute arquivos do pacote recebido. Inspecione licenças e conteúdo antes de compartilhar.' : 'Use the verifier from a trusted, unmodified checkout. It rebuilds the ZIP and compares every byte, including the nested synthetic CSV archive and metadata. Stop on any difference. Never run files from the supplied archive. Review contents and licenses before sharing.'}</p>
    <p>${pt ? 'O teste automatizado compara métricas e pares da execução direta com os da cópia extraída. Identificadores locais podem variar. Essa paridade não recupera o ambiente de um estudo histórico.' : 'The automated test compares metrics and pairs from direct and extracted runs. Local identifiers can differ. This parity cannot reconstruct a historical study environment.'}</p>
    <details><summary>${pt ? 'Preparação sem rede' : 'Prepare for offline use'}</summary>
      <p>${pt ? 'Na mesma plataforma e arquitetura, prepare online os pacotes wheel, o arquivo de bloqueio e o ZIP do Chromium com demo-assets. Transfira a pasta completa e a revisão correspondente. Instale antes as bibliotecas nativas do navegador. Se faltar um arquivo ou o hash divergir, prepare uma nova pasta online.' : 'On the same platform and architecture, use demo-assets online to prepare wheels, the lock and Chromium ZIP. Transfer the entire folder and matching checkout. Install the native browser libraries beforehand. If a file is missing or a digest differs, prepare a new directory online.'}</p>
      <p>${pt ? 'Em macOS Apple silicon com CPython 3.12, a instalação offline e a releitura sintética passaram com a rede bloqueada. A imagem Linux x86-64 usa usuário 10001 sem privilégios e volume em /results. Não avaliamos aqui o contêiner nem GPUs.' : 'Offline setup and synthetic replay passed on Apple silicon macOS with CPython 3.12 and networking denied. The Linux x86-64 image uses non-root user 10001 and an output volume at /results. The container and GPUs were untested here.'}</p>
      <div class="sources"><a href="${files}docs/demo-install.md#disconnected-use">${pt ? 'Comandos offline' : 'Offline commands'}</a>
        <a href="${files}docs/demo-install.md#local-cpu-container">${pt ? 'Contêiner' : 'Container'}</a>
        <a href="${files}tests/test_ablation_reviewer_parity.py#L71">${pt ? 'Teste de paridade' : 'Parity test'}</a></div>
    </details></div>`;
}
