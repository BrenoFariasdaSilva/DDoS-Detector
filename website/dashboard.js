/** Interpret real browser captures from isolated fixtures without connecting to a dashboard. */
import { command, revision } from './replay.js';
const base = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/' + revision + '/';

/** Link a lazy local capture to the native-resolution file with its scope available as text. */
function capture(name, width, height, caption, pt) {
  return `<figure class="capture"><a href="/${name}.png"><img src="/${name}.png" loading="lazy"
    width="${width}" height="${height}" alt="${pt ? 'Ampliar' : 'Enlarge'} · ${caption}"></a>
    <figcaption>${caption} · ${pt ? "Abrir em tamanho original" : "Open at full size"}</figcaption></figure>`;
}

/** Reconstruct the ten filtered test rows in server order from the pinned pagination fixture. */
function sample(pt) {
  let rows = '';
  for (let i = 129; i >= 120; i--) {
    rows += `<tr><th scope="row">item_00${i}</th><td>group_${i % 2}</td><td>${i}</td></tr>`;
  }
  return `<details class="saved-grid">
    <summary>${pt ? 'Explorar as dez linhas salvas' : 'Explore all ten sample rows'}</summary>
    <table><caption>${pt ? 'Exemplo estático reconstruído a partir do teste' : 'Static example reconstructed from the test'}</caption>
      <thead><tr><th scope="col">case_id</th><th scope="col">series</th><th scope="col">${pt ? 'Linha' : 'Row'}</th></tr></thead>
      <tbody>${rows}</tbody></table>
    <a href="${base}Scripts/demo_dashboard_check.py#L30-L39">${pt ? 'Gerador de dados' : 'Fixture generator'} ↗</a>
  </details>`;
}

/** Distinguish the synthetic effect, pagination fixture and original file scopes. */
export function dashboard(pt) {
  return `<section class="wrap guide" id="dashboard">
    <div class="eyebrow">${pt ? 'Painel local ⁄ Teste de navegador' : 'Local dashboard ⁄ Browser test'}</div>
    <h2>${pt ? 'Quais linhas entram na exportação?' : 'Which rows make it into the export?'}</h2>
    <p>${pt ? 'Estas capturas mostram o aplicativo local. O teste automatizado cria dados temporários, usa o Chromium sem janela, confere os downloads e fecha o servidor. Esta página é estática.' : 'These captures show the local application. The automated test creates temporary reports, runs headless Chromium, checks the downloads and shuts down its server. This page is static.'}</p>
    <p>${pt ? 'Este roteiro registra uma sessão de teste. Os relatórios e identificadores abaixo pertencem a essa sessão e podem faltar no seu ambiente. Explore os exemplos salvos aqui mesmo.' : 'This walkthrough documents a test session. Its reports and identifiers may be absent in your own workspace. Explore the saved examples here.'}</p>
    <div class="sources"><a href="${base}DASHBOARDS.md#setup">${pt ? 'Abrir o painel com seus próprios relatórios locais' : 'Open the dashboard with your own local reports'} ↗</a></div>
    <div class="walk">
      <div><h3>01 · ${pt ? 'Confira o efeito' : 'Read the effect'}</h3>
        <p>${pt ? 'Em Ablation Studies, selecione All datasets e abra o relatório sintético. Em Effects, confira a diferença de acurácia. Em Data Explorer, selecione Recovery e abra JSON metadata para ver o que foi repetido.' : 'In Ablation Studies, choose All datasets and open the synthetic report. Check the accuracy difference under Effects. In Data Explorer, choose Recovery and open JSON metadata to see which work repeated.'}</p>
        <div class="sources"><a href="#contrast">${pt ? 'Par sintético' : 'Synthetic pair'} ↑</a><a href="#restart">${pt ? 'Retomada' : 'Restart'} ↑</a></div>
      </div>
      <div><div class="score-strip">
        <span>0${pt ? ',' : '.'}500</span><span aria-hidden="true">→</span><span>0${pt ? ',' : '.'}625</span>
        <b>+0${pt ? ',' : '.'}125</b></div>
      ${capture('effect', 980, 291, pt ? 'Efeito sintético · +0,125 na acurácia · um par de grau B' : 'Synthetic effect · +0.125 accuracy · one grade B pair', pt)}</div>
      <div><h3>02 · ${pt ? 'Filtre a tabela' : 'Filter the table'}</h3>
        <p>${pt ? 'Volte a Ablation Studies → All datasets. Em Report, escolha Pagination/ablation. Este inventário separado tem 50.001 linhas artificiais. Abra a página 2 do relatório sem filtros. Em Table controls, ordene case_id em ordem decrescente e escolha 50 linhas por página. Em Search table, procure item_0012.' : 'Return to Ablation Studies → All datasets. Under Report, choose Pagination/ablation. This separate inventory has 50,001 artificial rows. Open report page 2 without filters. Under Table controls, sort case_id in descending order and choose 50 rows per page. Enter item_0012 in Search table.'}</p>
      </div>
      <div>${capture('records', 1004, 450, pt ? '10 linhas de 100 · da linha 129 à 120 · ampliar para ler' : '10 of 100 rows · source rows 129 down to 120 · enlarge to read', pt)}
      ${sample(pt)}</div>
    </div>
    <h3>03 · ${pt ? 'Compare os arquivos' : 'Compare the files'}</h3>
    <ol class="steps">
      <li><details><summary>${pt ? 'CSV das colunas visíveis' : 'Visible columns CSV'}</summary>
        <p>${pt ? 'Inclui todas as correspondências da tabela carregada, mesmo em outras páginas da grade. A ordem vem do servidor. Clicar no cabeçalho muda apenas a exibição local. A busca acima retorna dez linhas.' : 'Includes every match in the loaded table across grid pages, in server order. Clicking a grid heading sorts only the local view. The search above returns ten rows.'}</p></details></li>
      <li><details><summary>${pt ? 'ZIP de publicação' : 'Publication ZIP'}</summary>
        <p>${pt ? 'O CSV e o LaTeX com caracteres escapados usam a seleção do estudo antes dos controles da tabela. Neste relatório grande, a página 2 sem filtro global ainda inclui as linhas 101 a 200. Confira o escopo e a página no manifesto.' : 'CSV and escaped LaTeX use the study selection before table controls. For this oversized report, page 2 with no global filter still covers source rows 101–200. Check scope and page in the manifest.'}</p></details></li>
      <li><details><summary>${pt ? 'Arquivo original' : 'Original file'}</summary>
        <p>${pt ? 'O original mantém todos os bytes sem filtro. Neste teste são 50.001 linhas. Acima do limite de download, use o hash e as instruções de verificação.' : 'The original keeps every byte without filtering. This fixture contains 50,001 rows. Above the download limit, use the digest and verification instructions.'}</p></details></li>
    </ol>
    <div class="sources"><a href="#local">${pt ? 'Preparar o terminal' : 'Prepare the shell'} ↑</a>
      <a href="${base}docs/demo-install.md#verify-dashboard-downloads">${pt ? 'Guia local' : 'Local guide'} ↗</a>
      <a href="${base}Scripts/demo_dashboard_check.py#L244-L297">${pt ? 'Teste de exportação' : 'Export test'} ↗</a></div>
    ${command(pt ? 'Teste local · dados temporários' : 'Local test · temporary fixtures', 'make demo-dashboard-test PYTHON_CMD="$DEMO/bin/python"', pt)}
  </section>`;
}
