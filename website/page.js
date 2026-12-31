/** Compose accessible English and Brazilian Portuguese documents at build time. */
import { provenance } from './record.js';
import { dashboard } from './dashboard.js';
import { evaluation } from './evaluation.js';
import { training } from './training.js';
import { replay } from './replay.js';
import { pipeline } from './pipeline.js';
import { results } from './results.js';
import { plate } from './figure.js';

export const origin = 'https://ddos-detector.pages.dev';
const repo = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector';
const collection = 'https://zenodo.org/communities/brenofariasdasilva/records?q=&amp;l=list&amp;p=1&amp;s=10&amp;sort=newest';

/** Render one complete reading path. The two documents share stable fragment names and public destinations. */
export function page(pt) {
  const lang = pt ? 'pt-BR' : 'en';
  const other = pt ? 'en' : 'pt-br';
  const canonical = `${origin}/${lang.toLowerCase()}/`;
  const title = `DDoS-Detector · ${pt ? 'Experimentos reproduzíveis' : 'Reproducible experiments'}`;
  const description = pt
    ? 'Explore um exemplo sintético salvo, compare métricas de aprendizado de máquina e reproduza a análise localmente com o DDoS-Detector.'
    : 'Explore a saved synthetic example, compare machine learning metrics and replay the analysis locally with DDoS-Detector.';
  const links = `<a href="#overview">${pt ? 'Visão geral' : 'Overview'}</a>
    <a href="#evaluation">${pt ? 'Verificação' : 'Verify'}</a>
    <a href="#pipeline">${pt ? 'Método' : 'Method'}</a>
    <a href="https://brenofariasdasilva.github.io/DDoS-Detector/">${pt ? 'Arquitetura' : 'Architecture'} ↗</a>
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
  <meta property="og:image:alt" content="${pt ? 'Ilustração de uma tabela que se transforma em um pulso e se divide em dois caminhos' : 'Illustration of a table becoming a pulse that splits into two paths'}">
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
  <a id="locale" lang="${other}" hreflang="${other}" href="/${other}/" aria-label="${pt ? 'EN — English' : 'PT-BR — Português do Brasil'}">${pt ? 'EN' : 'PT-BR'}</a>
  <details class="compact"><summary>Menu</summary><nav>${links}</nav></details>
</div></header>
<main id="overview" tabindex="-1">
  <div class="wrap intro">
    <div>
      <div class="eyebrow">UTFPR &nbsp; / &nbsp; ${pt ? 'Pesquisa aberta' : 'Open research'}</div>
      <h1 aria-label="${pt ? 'Do resultado ao experimento.' : 'Trace a result back to the experiment.'}">${pt ? 'Do resultado ao <em>experimento.</em>' : 'Trace a result back to the <em>experiment.</em>'}</h1>
      <p>${pt ? 'O DDoS-Detector é um framework de código aberto que cobre todas as etapas de experimentos reproduzíveis de aprendizado de máquina com dados tabulares rotulados compatíveis.' : 'DDoS-Detector is an open-source, end-to-end machine learning framework for reproducible experiments on compatible labeled tables.'}</p>
      <div class="actions">
        <a class="primary" href="#results">${pt ? 'Explorar resultados salvos' : 'Explore saved results'} <span>↓</span></a>
        <a href="#local">${pt ? 'Executar localmente' : 'Run locally'} <span>↓</span></a>
      </div>
    </div>
    ${plate(pt)}
  </div>
  <section class="chapter" id="origin"><div class="wrap split">
    <div class="eyebrow">01 &nbsp; / &nbsp; ${pt ? 'Origem' : 'Origins'}</div>
    <div><h2>${pt ? 'Dos fluxos de rede a outras tabelas' : 'From network flows to other tables'}</h2>
    <p>${pt ? 'Um ataque distribuído de negação de serviço (DDoS) sobrecarrega um serviço com tráfego de várias origens. Na UTFPR, o projeto começou com a classificação de fluxos de rede. O exemplo Wine mostra como aplicar o mesmo processo a outro domínio.' : 'A distributed denial-of-service attack overwhelms a service with traffic from many sources. At UTFPR, the project began by classifying network flows. The Wine example shows how the same approach travels to another domain.'}</p>
    <a href="${repo}/blob/main/examples/wine/README.md">${pt ? 'Conhecer o exemplo Wine' : 'Read the Wine example'} ↗</a></div>
  </div></section>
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
  <button type="button" id="motion" hidden>${pt ? 'Movimento' : 'Motion'}</button>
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
