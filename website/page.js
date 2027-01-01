/** Compose accessible English and Brazilian Portuguese documents at build time. */
import { replay, revision } from './replay.js';
import { wine } from './wine.js';
import { atlas, rigor, domains } from "./atlas.js";
import { provenance } from './record.js';
import { dashboard } from './dashboard.js';
import { evaluation } from './evaluation.js';
import { training } from './training.js';
import { pipeline, mapExperiment } from './pipeline.js';
import { results } from './results.js';
import { plate, prism } from './figure.js';

export const origin = 'https://ddos-detector.pages.dev';
const repo = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector';
const collection = 'https://zenodo.org/communities/brenofariasdasilva/records?q=&amp;l=list&amp;p=1&amp;s=10&amp;sort=newest';

/** Keep complete bilingual guides available to native disclosure and fragment navigation. */
function guide(title, content) {
  return `<details class="volume"><summary class="wrap">${title}</summary>${content}</details>`;
}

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
    ? 'DDoS-Detector. Muitos domínios, um pipeline. Traços atravessam três painéis. O Wine mostra 45 previsões e um erro.'
    : 'DDoS-Detector. Many domains. One pipeline. Traces cross three panels. Wine shows 45 predictions and one error.';
  const links = `<a href="#overview">${pt ? 'Visão geral' : 'Overview'}</a>
    <a href="#wine-run">Wine</a>
    <a href="#evaluation">${pt ? 'Verificar' : 'Verify'}</a>
    <a href="#methods">${pt ? 'Métodos' : 'Methods'}</a>
    <a href="#map">${pt ? 'Arquitetura' : 'Architecture'}</a>
    <a href="${collection}">Zenodo ↗</a>`;
  const star = pt ? 'Dar estrela no GitHub' : 'Star on GitHub';
  const authorize = pt
    ? 'O GitHub abre em outra aba. Após o login e a autorização, o projeto recebe sua estrela automaticamente. Se a autorização estiver indisponível, escolha Star no GitHub.'
    : 'GitHub opens in a new tab. After sign-in and authorization, the project receives your star automatically. If authorization is unavailable, choose Star on GitHub.';
  const confirm = pt
    ? 'Abre uma nova aba. Escolha Star no GitHub para dar uma estrela ao projeto.'
    : 'Opens a new tab. Choose Star on GitHub to star the project.';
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
  <link rel="stylesheet" href="/studio.css">
  <link rel="stylesheet" href="/routes.css">
  <link rel="stylesheet" href="/interaction.css">
  <link rel="stylesheet" href="/evidence.css">
  <script type="module" src="/navigation.js"></script>
  <script type="module" src="/stars.js"></script>
  <script type="module" src="/lab.js"></script>
  <script type="module" src="/copy.js"></script>
  <script type="module" src="/trace.js"></script>
</head>
<body id="top">
<a class="skip" href="#overview">${pt ? 'Ir ao conteúdo' : 'Skip to content'}</a>
<header><div class="wrap mast">
  <a class="brand" href="/${lang.toLowerCase()}/"><img width="36" height="36" src="/mark.svg" alt="">DDoS-Detector</a>
  <nav class="wide">${links}</nav>
  <a class="star" href="${repo}" target="_blank" rel="noopener noreferrer"
    aria-label="${star}. ${confirm}" title="${confirm}" aria-describedby="star-count">
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
      <path d="M12 2 15 8.5 22 9.4 16.9 14.3 18.2 21.5 12 18 5.8 21.5 7.1 14.3 2 9.4 9 8.5Z"/>
    </svg>
    <span>${star}</span><span class="short">${pt ? 'Estrela' : 'Star'}</span>
    <span id="star-count" role="img" aria-label="${pt ? 'Contagem indisponível' : 'Star count unavailable'}">—</span>
  </a>
  <form id="star-form" method="post" action="/api/star" target="_blank" rel="noopener" hidden>
    <input type="hidden" name="lang" value="${lang.toLowerCase()}">
    <button class="star" type="submit" disabled aria-label="${star}. ${authorize}" title="${authorize}" aria-describedby="star-count"></button>
  </form>
  <div class="tools">
    <button type="button" id="theme" aria-label="${pt ? 'Tema escuro' : 'Dark theme'}" hidden></button>
    <details class="language" name="header-menu">
      <summary aria-label="${pt ? 'PT · Idioma, Português' : 'EN · Language, English'}"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">
        <circle cx="12" cy="12" r="10"/><ellipse cx="12" cy="12" rx="4.5" ry="10"/><path d="M2 12h20"/>
      </svg><span class="locale-name">${pt ? 'Português' : 'English'}</span><span class="locale-code">${pt ? 'PT' : 'EN'}</span></summary>
      <div role="group" aria-label="${pt ? 'Idioma' : 'Language'}">
        <span aria-current="true">${pt ? 'Português' : 'English'}<span aria-hidden="true">✓</span></span>
        <a id="locale" lang="${other}" hreflang="${other}" href="/${other}/">${pt ? 'English' : 'Português'}</a>
      </div>
    </details>
    <details class="compact" name="header-menu"><summary aria-label="Menu">
      <svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
        <path d="M3 6h18M3 12h18M3 18h18"/><path d="M5 5l14 14M19 5 5 19"/>
      </svg>
    </summary><nav>${links}</nav></details>
  </div>
</div></header>
<main id="overview" tabindex="-1">
  <div class="wrap intro">
    <div>
      <div class="eyebrow beacon">${pt ? 'Aprendizado de máquina de ponta a ponta' : 'End-to-end machine learning'}</div>
      <h1>${pt ? 'Novos domínios. <br><em>Um pipeline.</em>' : 'Many domains. <br><em>One pipeline.</em>'}</h1>
      <p>${pt ? 'De uma tabela rotulada a previsões explicáveis. Compare modelos, registre as decisões e entregue um experimento que outro laboratório possa repetir.' : 'Turn a labeled table into a classification experiment another lab can verify. Compare models, explain predictions and replay the run.'}</p>
      <div class="actions">
        <a class="primary" href="#wine-run">${pt ? 'Ver experimento' : 'Explore the run'} <span>↓</span></a>
        <a href="#map">${pt ? 'Arquitetura' : 'Architecture'} <span>↘</span></a>
      </div>
      <div class="byline">${pt ? 'Projeto individual de' : 'Built independently by'} <a href="https://github.com/BrenoFariasdaSilva">Breno Farias da Silva</a></div>
    </div>
    ${prism(pt)}
  </div>
  <nav class="chapters" aria-label="${pt ? 'Capítulos' : 'Chapters'}">
    <div class="wrap">
      <a href="#top" aria-label="${pt ? 'Início' : 'Back to top'}">↑</a>
      <a href="#wine-run">Wine</a>
      <a href="#origin">${pt ? 'Origem' : 'Origins'}</a>
      <a href="#map">${pt ? 'Arquitetura' : 'Architecture'}</a>
      <a href="#pipeline">Pipeline</a>
      <a href="#trace">${pt ? 'Trajeto' : 'Trace'}</a>
      <a href="#methods">${pt ? 'Métodos' : 'Methods'}</a>
      <a href="#rigor">${pt ? 'Validação' : 'Validation'}</a>
      <a href="#results">${pt ? 'Resultados' : 'Results'}</a>
      <a href="#research">${pt ? 'Fontes' : 'Sources'}</a>
      <a href="#guides">${pt ? "Guias" : "Guides"}</a>
      <a href="#local">${pt ? 'Executar' : 'Replay'}</a>
      <a href="#training">${pt ? 'Treino' : 'Training'}</a>
      <a href="#dashboard">${pt ? 'Painel' : 'Dashboard'}</a>
      <a href="#evaluation">${pt ? 'Verificar' : 'Verify'}</a>
    </div>
  </nav>
  ${wine(pt)}
  <section class="chapter" id="origin"><div class="wrap split">
    <div class="eyebrow">${pt ? 'Origem' : 'Origins'}</div>
    <div><h2>${pt ? 'Um artigo pode mostrar o resultado. E o caminho?' : 'A paper can report a score. Can you rerun it?'}</h2>
    <p>${pt ? 'Sem o código, a divisão dos dados e os parâmetros, um resultado publicado deixa decisões importantes em aberto. Breno Farias da Silva criou o DDoS-Detector como projeto individual de código aberto na UTFPR para tornar essas decisões verificáveis.' : 'When a paper omits the code, data split or model settings, reproducing a score becomes guesswork. Breno Farias da Silva built DDoS-Detector as a solo open-source project at UTFPR to make those decisions inspectable.'}</p>
    <p>${pt ? 'O primeiro desafio foi detectar ataques distribuídos de negação de serviço (DDoS), que sobrecarregam um serviço com tráfego de várias origens. Troque os fluxos por medições químicas e o alvo pela classe do vinho. A configuração muda, mas o processo continua. Para outro domínio, prepare uma tabela rotulada compatível e defina uma validação adequada.' : 'The first problem was detecting distributed denial-of-service (DDoS) attacks, where traffic from many sources overwhelms a service. Swap network flows for chemical measurements and predict a wine class instead. Change the configuration and keep the workflow. For a new domain, bring a compatible labeled table and choose a validation design that fits your question.'}</p>
    <a href="${repo}/blob/${revision}/examples/wine/README.md">${pt ? 'Conhecer o exemplo Wine' : 'Read the Wine example'} ↗</a></div>
  </div>${domains(pt)}</section>
  ${mapExperiment(pt)}
  ${guide(pt ? 'Inspecionar caminhos opcionais' : 'Inspect optional paths', pipeline(pt))}
  ${guide(pt ? 'Acompanhar os dados' : 'Follow the data', `<div class="wrap instrument">${plate(pt)}</div>`)}
  ${atlas(pt)}
  ${rigor(pt)}
  ${guide(pt ? 'Comparar resultados sintéticos' : 'Compare synthetic results', results(pt))}
  ${guide(pt ? 'Conferir fontes e versões' : 'Inspect sources and versions', provenance(pt, collection))}
  <section class="wrap directory" id="guides"><div class="eyebrow">${pt ? 'Guias práticos' : 'Field guides'}</div>
    <h2>${pt ? 'Reproduza o experimento.' : 'Make the run yours.'}</h2>
    <p>${pt ? 'Comece pelo ambiente local. Para avaliar os artefatos, abra o roteiro independente de 17 fases.' : 'Start with the local environment. For an independent artifact review, use the 17-phase verification guide.'}</p>
  </section>
  ${guide(pt ? 'Preparar o ambiente e executar' : 'Set up and run locally', replay(pt))}
  ${guide(pt ? 'Treinar, repetir e recuperar' : 'Train, replay and recover', training(pt))}
  ${guide(pt ? 'Explorar o painel' : 'Explore the dashboard', dashboard(pt))}
  ${guide(pt ? 'Verificar artefatos · 27 itens' : 'Verify artifacts · 27 checks', evaluation(pt))}
  <section class="closing"><div class="wrap">
    <div class="eyebrow">DDoS-Detector &nbsp; / &nbsp; Breno Farias da Silva</div>
    <h2>${pt ? 'Qual é a sua pergunta?' : 'What will you test?'}</h2>
    <div class="actions">
      <a href="#local" class="primary">${pt ? 'Executar localmente' : 'Run locally'} ↑</a>
      <a href="${repo}/blob/${revision}/CITATION.cff">${pt ? 'Citar o software' : 'Cite the software'} ↗</a>
    </div>
  </div></section>
</main>
<footer class="wrap">
  <a href="${collection}">${pt ? 'Resultados mais recentes publicados no Zenodo' : 'Latest published results on Zenodo'} ↗</a>
  <a href="${repo}/blob/main/LICENSE">${pt ? 'Licença' : 'License'}</a>
  <a href="${repo}/blob/main/CONTRIBUTING.md">${pt ? 'Contribuir' : 'Contribute'}</a>
  <a href="${repo}/issues">${pt ? 'Relatar problemas' : 'Issues'}</a>
</footer>
<a class="back-top" href="#top" aria-label="${pt ? 'Voltar ao topo' : 'Back to top'}">
  <svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M5 11l7-7 7 7M12 4v16"/>
  </svg>
</a>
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
  <div class="actions"><a class="primary" href="/en/">Open the English site</a><a href="/en/#local">Run locally</a></div>
  </div>
  <section lang="pt-BR" class="guide">
    <h2>Página não encontrada.</h2>
    <a href="/pt-br/">Abrir o site em português</a> · <a href="/pt-br/#local">Executar localmente</a>
  </section>
</main>
</body></html>`;
