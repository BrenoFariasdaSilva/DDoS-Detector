/** Provide a manual, isolated replay using the documented default configuration. */
export const revision = '13b95d8a69b1b70adb6c660d6c6b5628604cc40c';
const source = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/' + revision;

/** Render maintained shell text literally with a named, progressively enabled copy control. */
export function command(title, text, pt) {
  const safe = text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
  const copy = pt ? 'Copiar' : 'Copy';
  return `<div class="command"><div><strong>${title}</strong>
    <button hidden aria-label="${copy} · ${title}">${copy}</button></div>
    <pre tabindex="0"><code>${safe}</code></pre><small role="status"></small></div>`;
}

/** Keep installation and saved analysis distinct. Only the visitor supplies the absolute environment path. */
export function replay(pt) {
  const checkout = `mkdir ddos-replay &&
cd ddos-replay &&
git init &&
git fetch --depth=1 https://github.com/BrenoFariasdaSilva/DDoS-Detector.git ${revision} &&
git checkout --detach FETCH_HEAD &&
git rev-parse HEAD`;
  const bootstrap = `test "$(git rev-parse HEAD)" = "${revision}" &&
make demo-bootstrap PYTHON_CMD=python3.12`;
  const analysis = `DEMO="/path/from/environment"
test -x "$DEMO/bin/python" &&
export PLAYWRIGHT_BROWSERS_PATH="$DEMO/browsers" &&
scratch="$(mktemp -d)" &&
HOME="$(cd "$scratch" && pwd -P)" &&
export HOME &&
make demo-analysis PYTHON_CMD="$DEMO/bin/python"`;
  return `<section class="guide wrap" id="local">
    <div class="eyebrow">${pt ? 'Reprodução ⁄ CPU' : 'Reproduction ⁄ CPU'}</div>
    <h2>${pt ? 'Confira os resultados no seu computador' : 'Check the saved results locally'}</h2>
    <div class="walk">
      <div><h3>00 · ${pt ? 'Fixe a revisão' : 'Pin the checkout'}</h3>
        <p>${pt ? 'Comece em uma pasta privada vazia com Git e acesso ao GitHub. Compare a última linha com o código completo indicado no comando. Se houver divergência, pare. Revise os arquivos antes de executar o Make. Continue no diretório ddos-replay.' : 'Start in an empty private folder with Git and access to GitHub. Match the last line against the full revision in the command. Stop on any mismatch. Review the files before running Make. Stay in ddos-replay.'}</p>
        <p>${pt ? 'Os exemplos locais usam a configuração padrão da revisão' : 'The local examples use the default configuration at'}
          <a href="${source}/docs/reviewer-quickstart.md">${revision.slice(0, 12)}</a>.
          ${pt ? 'A avaliação histórica mantém revisões próprias.' : 'The historical evaluation keeps its own revisions.'}</p>
      </div>
      ${command(pt ? 'Cópia isolada' : 'Isolated checkout', checkout, pt)}
      <div><h3>01 · ${pt ? 'Prepare o ambiente' : 'Prepare the environment'}</h3>
        <p>${pt ? 'Use GNU Make, CPython 3.12 com venv e ensurepip e bibliotecas de sistema do Chromium no macOS com Apple silicon ou Linux x86-64 com glibc. Outras plataformas ficam fora desta matriz. O bloco exige PyPI e download do navegador. Sem rede, use o comando demo-bootstrap com --offline --demo-assets do guia offline e siga para a etapa 02 após a instalação.' : 'Use GNU Make, CPython 3.12 with venv and ensurepip, and Chromium system libraries on Apple silicon macOS or glibc Linux x86-64. Other platforms are outside this matrix. This block needs PyPI and browser downloads. Without a network, use the offline guide’s demo-bootstrap command with --offline --demo-assets instead. Continue at step 02 after installation.'}</p>
        <div class="sources"><a href="${source}/docs/demo-install.md">${pt ? 'Instalação' : 'Installation'} ↗</a>
          <a href="${source}/docs/demo-install.md#disconnected-use">${pt ? 'Uso offline' : 'Offline setup'} ↗</a></div>
      </div>
      <div>${command(pt ? 'Primeiro terminal · online' : 'First shell · online', bootstrap, pt)}
        <p>${pt ? 'Espere a conclusão. Guarde o caminho absoluto em environment na última linha JSON. Se falhar, confira a versão, as bibliotecas e a etapa com erro. Recomece em um ambiente novo.' : 'Wait for success. Save the absolute environment path from the environment field on the last JSON line. On failure, check the version, libraries and failed stage. Start again in a fresh environment.'}</p>
      </div>
      <div><h3>02 · ${pt ? 'Releia o exemplo' : 'Replay the example'}</h3>
        <p>${pt ? 'Abra um novo terminal na mesma raiz. Substitua o caminho de DEMO pelo valor de environment, mantendo as aspas. Execute o bloco completo. Se qualquer etapa falhar, pare. Mantenha este terminal e o HOME temporário para as próximas etapas.' : 'Open a fresh shell at the same root. Replace the DEMO path with the environment value, keeping the quotes. Run the entire block. Stop if any step fails. Keep this shell and temporary HOME for the following steps.'}</p>
      </div>
      ${command(pt ? 'Novo terminal' : 'Fresh shell', analysis, pt)}
    </div>
    ${receipt(pt)}
  </section>`;
}

/** Describe the expected synthetic receipt and the limits of verifying an external inventory. */
function receipt(pt) {
  return `<div class="receipt" id="receipt">
    <h3>${pt ? 'O que conferir' : 'What to check'}</h3>
    <p>${pt ? 'O exemplo sintético não treina modelos. Confirme a saída bem-sucedida, o caminho report e o identificador snapshot na última linha JSON. Procure verified.json na pasta privada da execução, acima de reports. Sem esse arquivo, o resultado está incompleto.' : 'The synthetic replay fits no models. Check the successful exit, report path and snapshot identifier in the final JSON line. Look for verified.json in the private run directory above reports. Without that file the run is incomplete.'}</p>
    <p>${pt ? '3 registros → 2 observações · 1 duplicata · 1 F1 ponderado ausente. Em Effects.csv, confira a média (Mean) de +0,125 na acurácia para um par de grau B. A cobertura é desconhecida.' : '3 records → 2 observations · 1 duplicate · 1 missing weighted F1. In Effects.csv, check the Mean accuracy difference of +0.125 for one grade B pair. Coverage is unknown.'}</p>
    <a href="#contrast">${pt ? 'Comparar com o exemplo sintético' : 'Compare with the synthetic example'} ↑</a>
    <details><summary>${pt ? 'Arquivos, limites e divergências' : 'Files, limits and mismatches'}</summary>
      <p>${pt ? 'Confira as contagens e os hashes SHA-256 com um manifesto confiável. Use CSVs declarados ou um ZIP só com esses arquivos. Limites de 32 arquivos, 4 MiB e 100.000 células por CSV, 8 MiB para o ZIP e para o total descompactado e 2.000 registros. Um hash igual confirma os bytes, não a origem. Preserve entradas, mensagens de erro e relatórios anteriores em local privado. Confira a revisão e a identidade do conjunto antes de repetir.' : 'Check counts and SHA-256 hashes against a trusted manifest. Use declared CSVs or a ZIP with exactly those files. Limits are 32 files, 4 MiB and 100,000 cells per CSV, 8 MiB each for the archive and decoded total, and 2,000 records. Matching hashes establish byte equality only. Preserve inputs, errors and earlier reports privately. Check the revision and dataset identity before retrying.'}</p>
      <div class="sources"><a href="${source}/examples/demo-analysis/manifest.json">${pt ? 'Manifesto' : 'Manifest'}</a>
      <a href="${source}/docs/demo-install.md#supply-a-private-subset">${pt ? 'Regras de entrada' : 'Input rules'}</a></div>
    </details></div>`;
}
