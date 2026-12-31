/** Compose accessible English and Brazilian Portuguese documents at build time. */
import { atlas, rigor, domains } from "./atlas.js";
import { provenance } from './record.js';
import { dashboard } from './dashboard.js';
import { evaluation } from './evaluation.js';
import { training } from './training.js';
import { replay } from './replay.js';
import { pipeline, mapExperiment } from './pipeline.js';
import { results } from './results.js';
import { plate, prism } from './figure.js';

export const origin = 'https://ddos-detector.pages.dev';
const repo = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector';
const collection = 'https://zenodo.org/communities/brenofariasdasilva/records?q=&amp;l=list&amp;p=1&amp;s=10&amp;sort=newest';

/** Render one complete reading path. The two documents share stable fragment names and public destinations. */
export function page(pt) {
  const lang = pt ? 'pt-BR' : 'en';
  const other = pt ? 'en' : 'pt-br';
  const canonical = `${origin}/${lang.toLowerCase()}/`;
  const title = `DDoS-Detector · ${pt ? 'Aprendizado de máquina de ponta a ponta' : 'End-to-end machine learning'}`;
  const description = pt
    ? 'Use um pipeline de aprendizado de máquina de ponta a ponta em diferentes domínios. Explore um exemplo sintético salvo, compare métricas de aprendizado de máquina e reproduza a análise localmente com o DDoS-Detector.'
    : 'Run an end-to-end machine learning pipeline across domains. Explore a saved synthetic example, compare machine learning metrics and replay the analysis locally with DDoS-Detector.';
  const alt = pt
    ? 'DDoS-Detector. Muitos domínios, um pipeline. Traços atravessam três painéis entre dados, aprendizado e classes.'
    : 'DDoS-Detector. Many domains. One pipeline. Traces cross three panels from data through learning to classes.';
  const links = `<a href="#overview">${pt ? 'Visão geral' : 'Overview'}</a>
    <a href="#evaluation">${pt ? 'Verificação' : 'Verify'}</a>
    <a href="#methods">${pt ? 'Métodos' : 'Methods'}</a>
    <a href="#map">${pt ? 'Arquitetura' : 'Architecture'} ↓</a>
    <a href="${collection}">Zenodo ↗</a>
    <a href="${repo}">GitHub ↗</a>`;
  return `<!doctype html>
<html lang="${lang}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${title}</title>
  <meta name="description" content="${description}">
  <link rel="icon" href="/mark.svg" type="image/svg+xml">
  <meta property="og:type" content="website">
  <meta property="og:title" content="${title}">
  <meta property="og:description" content="${description}">
  <meta property="og:locale" content="${pt ? 'pt_BR' : 'en_US'}">
  <link rel="canonical" href="${canonical}">
  <meta property="og:url" content="${canonical}">
  <meta property="og:image" content="${origin}/social.png">
  <meta property="og:image:width" content="1200">
  <meta property="og:image:height" content="630">
  <meta property="og:image:alt" content="${alt}">
  <meta name="twitter:image:alt" content="${alt}">
  <meta name="twitter:card" content="summary_large_image">
  <link rel="alternate" hreflang="en" href="${origin}/en/">
  <link rel="alternate" hreflang="pt-BR" href="${origin}/pt-br/">
  <script src="/motion.js"></script>
  <link rel="stylesheet" href="/site.css">
  <script type="module" src="/navigation.js"></script>
  <script type="module" src="/lab.js"></script>
  <script type="module" src="/copy.js"></script>
  <script type="module" src="/trace.js"></script>
</head>
<body>
<a class="skip" href="#overview">${pt ? 'Ir ao conteúdo' : 'Skip to content'}</a>
<header><div class="wrap mast">
  <a class="brand" href="/${lang.toLowerCase()}/"><img width="36" height="36" src="/mark.svg" alt="">DDoS-Detector</a>
  <nav class="wide">${links}</nav>
  <button type="button" id="motion" hidden>${pt ? 'Movimento' : 'Motion'}</button>
  <button type="button" id="theme" aria-label="${pt ? 'Tema escuro' : 'Dark theme'}" hidden></button>
  <a id="locale" lang="${other}" hreflang="${other}" href="/${other}/" aria-label="${pt ? 'EN — English' : 'PT-BR — Português do Brasil'}">${pt ? 'EN' : 'PT-BR'}</a>
  <details class="compact"><summary>Menu</summary><nav>${links}</nav></details>
</div></header>
<main id="overview" tabindex="-1">
  <div class="wrap intro">
    <div>
      <div class="eyebrow beacon">${pt ? 'Aprendizado de máquina de ponta a ponta' : 'End-to-end machine learning'}</div>
      <h1>${pt ? 'Novos domínios. <br><em>Um pipeline.</em>' : 'Many domains. <br><em>One pipeline.</em>'}</h1>
      <p>${pt ? 'De fluxos de rede à química de vinhos. Selecione atributos, compare modelos e explique previsões com o DDoS-Detector. Compartilhe um experimento que outra pessoa possa repetir.' : 'From network traffic to wine chemistry. Select features, compare models and explain predictions with DDoS-Detector. Give other researchers an experiment they can rerun.'}</p>
      <div class="actions">
        <a class="primary" href="#results">${pt ? 'Explorar resultados salvos' : 'Explore saved results'} <span>↓</span></a>
        <a href="#local">${pt ? 'Executar localmente' : 'Run locally'} <span>↓</span></a>
      </div>
    </div>
    ${prism(pt)}
  </div>
  <nav class="chapters" aria-label="${pt ? 'Capítulos' : 'Chapters'}">
    <div class="wrap">
      <a href="#overview" aria-label="${pt ? 'Início' : 'Back to top'}">↑</a>
      <a href="#origin" class="long">${pt ? 'Origem' : 'Origins'}</a>
      <a href="#map">${pt ? 'Mapa' : 'Map'}</a>
      <a href="#methods">${pt ? 'Métodos' : 'Methods'}</a>
      <a href="#rigor" class="long">${pt ? 'Validação' : 'Validation'}</a>
      <a href="#results">${pt ? 'Dados' : 'Results'}</a>
      <a href="#research" class="long">${pt ? 'Fontes' : 'Sources'}</a>
      <a href="#pipeline" class="long">Pipeline</a>
      <a href="#local">${pt ? 'Executar' : 'Replay'}</a>
      <a href="#evaluation" class="long">${pt ? 'Verificar' : 'Verify'}</a>
    </div>
  </nav>
  <section class="chapter" id="origin"><div class="wrap split">
    <div class="eyebrow">01 &nbsp; / &nbsp; ${pt ? 'Origem' : 'Origins'}</div>
    <div><h2>${pt ? 'Um artigo pode mostrar o resultado. E o caminho?' : 'A paper can report a score. Can you rerun it?'}</h2>
    <p>${pt ? 'Sem o código, a divisão dos dados e os parâmetros, um resultado publicado deixa decisões importantes em aberto. Breno Farias da Silva criou o DDoS-Detector como projeto individual de código aberto na UTFPR para tornar essas decisões verificáveis.' : 'When a paper omits the code, data split or model settings, reproducing a score becomes guesswork. Breno Farias da Silva built DDoS-Detector as a solo open-source project at UTFPR to make those decisions inspectable.'}</p>
    <p>${pt ? 'O primeiro desafio foi detectar ataques distribuídos de negação de serviço (DDoS), que sobrecarregam um serviço com tráfego de várias origens. Troque os fluxos por medições químicas e o alvo pela classe do vinho. A configuração muda, mas o processo continua. Para outro domínio, prepare uma tabela rotulada compatível e defina uma validação adequada.' : 'The first problem was detecting distributed denial-of-service (DDoS) attacks, where traffic from many sources overwhelms a service. Swap network flows for chemical measurements and predict a wine class instead. Change the configuration and keep the workflow. For a new domain, bring a compatible labeled table and choose a validation design that fits your question.'}</p>
    <a href="${repo}/blob/main/examples/wine/README.md">${pt ? 'Conhecer o exemplo Wine' : 'Read the Wine example'} ↗</a></div>
  </div>${domains(pt)}</section>
  ${mapExperiment(pt)}
  ${atlas(pt)}
  ${rigor(pt)}
  <div class="wrap instrument">${plate(pt)}</div>
  ${results(pt)}
  ${provenance(pt, collection)}
  ${pipeline(pt)}
  ${replay(pt)}
  ${training(pt)}
  ${dashboard(pt)}
  ${evaluation(pt)}
</main>
<footer class="wrap">
  <a href="${collection}">${pt ? 'Resultados mais recentes publicados no Zenodo' : 'Latest published results on Zenodo'} ↗</a>
  <a href="${repo}/blob/main/LICENSE">${pt ? 'Licença' : 'License'}</a>
  <a href="${repo}/blob/main/CONTRIBUTING.md">${pt ? 'Contribuir' : 'Contribute'}</a>
  <a href="${repo}/issues">${pt ? 'Relatar problemas' : 'Issues'}</a>
</footer>
</body></html>`;
}

/** Provide direct language choices even when the requested path and scripts are unavailable. */
export const missing = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="robots" content="noindex">
  <title>Page not found · DDoS-Detector</title>
  <link rel="icon" href="/mark.svg" type="image/svg+xml">
  <script src="/motion.js"></script>
  <link rel="stylesheet" href="/site.css">
</head>
<body>
<main class="wrap"><div class="guide">
  <div class="eyebrow">DDoS-Detector ⁄ 404</div>
  <h1 aria-label="Page not found.">Page not <em>found.</em></h1>
  <div class="actions"><a class="primary" href="/en/">Open the English site</a></div>
  </div>
  <section lang="pt-BR" class="guide">
    <h2>Página não encontrada.</h2>
    <a href="/pt-br/">Abrir o site em português</a>
  </section>
</main>
</body></html>`;
