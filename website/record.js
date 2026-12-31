/** Bind the public file index to a dated comparison without retrieving archives. */
import { createHash } from 'node:crypto';
const source = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/bc7a231211cb5ce3dd62985fcd88a2a0c9a0060e/';
export const record = Object.freeze({
  checked: '2026-12-31',
  snapshot: '2026-12-14',
  deposited: '2026-12-21',
  dataset: 'CICDDoS2019',
  task: '01-12',
  version: '10.5281/zenodo.25498106',
  concept: '10.5281/zenodo.25498105',
  url: 'https://zenodo.org/records/25498106',
  stem: 'DDoS-Detector-CICDDoS2019-2026-12-21T162628.394475Z-results-only-314028f4171c63f0',
  license: 'CC BY 4.0',
  paper: '10.1109/CCST.2019.8888419',
  terms: 'https://www.unb.ca/cic/datasets/ddos-2019.html',
  first: '5a23c4c21a6d2348a80bc9eea04ff2bc1f193ce3786eb5de7711b91b3942c2d9',
  second: 'cb3db007edabe13de8a1ab22f1c603b6573997c0639f7a2d0b962071a2f9770d',
  fileOne: '911670c267051656ae08220e0fe7dd2a051ea6f9ef6784d1320f0fb7a6d7d607',
  fileTwo: '175d3e3ceec62b6abf5e6776ea320a1c4cd643233b8dfd6f5337c8c0d39288c0',
});

/** Render only the reviewed mismatch. Reject partial, stale or enriched inputs including scores. */
export function provenance(pt, collection, entry = record) {
  const approved = '82e0ea4df3beb410874d0fc2ddedc505bbd0b0eea8918a286b2d47223311e10d';
  if (!entry || createHash('sha256').update(JSON.stringify(entry)).digest('hex') !== approved) {
    throw new Error('Unreviewed result record');
  }
  const r = record;
  const snapshot = source + 'RESULTS.md';
  return `<section class="wrap guide" id="research">
    <div class="eyebrow">${r.dataset} ⁄ ${pt ? 'Conferido em' : 'Checked'} ${r.checked}</div>
    <h2>${pt ? 'É possível confirmar os resultados?' : 'Can we verify the scores?'}</h2>
    <div class="walk">
      <div><h3>${pt ? 'Resultados em aberto' : 'Scores withheld'}</h3>
        <p>${pt ? 'O resumo de 14 de dezembro e o depósito de 21 de dezembro identificam arquivos diferentes para as duas execuções. Sem os arquivos originais correspondentes, não podemos atribuir os valores ao depósito.' : 'The December 14 summary and the December 21 deposit identify different files for both runs. Until the original files match, we cannot attribute the scores to the deposit.'}</p>
        <p class="alternative">${pt ? 'Para conferir previsões com uma divisão conhecida, use um estudo independente em outro domínio.' : 'To check predictions against a known split, try a separate experiment in another domain.'}
          <a href="#wine-run">UCI Wine →</a></p>
        <div class="sources">
          <a href="${snapshot}#L55-L56">${pt ? 'Resumo' : 'Snapshot'} · ${r.snapshot}</a>
          <a href="${r.url}">${pt ? 'Depósito' : 'Deposit'} · ${r.deposited}</a>
          <a href="${collection}">${pt ? 'Resultados mais recentes publicados no Zenodo' : 'Latest published results on Zenodo'} ↗</a>
        </div>
      </div>
      <div class="receipt">
        <h3>${pt ? 'Compare os arquivos' : 'Compare the files'}</h3>
        <p>${pt ? 'Prefixos SHA-256 dos CSVs principais, do resumo para o depósito' : 'Primary CSV fingerprints from snapshot to deposit (SHA-256 prefixes)'}</p>
        <p><code>Run 1 · ${r.first.slice(0,8)} ≠ ${r.fileOne.slice(0,8)}</code><br>
        <code>Run 2 · ${r.second.slice(0,8)} ≠ ${r.fileTwo.slice(0,8)}</code></p>
        <details><summary>${pt ? 'Examinar a comparação' : 'Inspect the comparison'}</summary>
        <p>${pt ? 'Arquivos combinados de' : 'Combined files from'} ${r.task} · 13 ${pt ? 'classes, incluindo BENIGN. O resumo parcial reúne 484 observações em cinco execuções. Comparamos apenas duas linhas do resumo de 14 de dezembro, uma da execução 1 e outra da 2, ambas de LSTM padrão com dez atributos por RFE.' : 'classes including BENIGN. The partial snapshot covers 484 observations across five runs. We compare only two rows from the December 14 summary, one each from Runs 1 and 2. Both use a default LSTM configuration with ten RFE features.'}</p>
        <p>${pt ? 'Execução 1 · treino ampliado em 25%, 48.699.791 exemplos. Execução 2 · treino original, 38.959.823 exemplos. O teste original tem 9.739.899 exemplos em cada caso. Não foi possível confirmar se são os mesmos exemplos nem a revisão do código experimental. A revisão do pacote só identifica o empacotamento.' : 'Run 1 · 25% training augmentation, 48,699,791 samples. Run 2 · original training, 38,959,823 samples. Each original test set has 9,739,899 samples. Test membership and experiment revision remain unverified. The packaging revision identifies only the packaging step.'}</p>
        <p>${pt ? 'O F1 ponderado pelo suporte pode ocultar erros nas classes raras. As taxas ponderadas de uma classe contra as demais não medem alarmes falsos em tráfego benigno. Faltam contagens verificadas de erros por classe.' : 'Support-weighted F1 can hide errors on rare classes. Weighted one-vs-rest rates cannot tell us how often benign traffic triggers a false alarm. Verified class error counts are unavailable.'}</p>
        <div class="sources"><a href="${snapshot}#L77-L108">${pt ? 'Rótulos e cobertura' : 'Labels and coverage'}</a>
        <a href="${snapshot}#L216-L221">${pt ? 'Configurações' : 'Configurations'}</a>
        <a href="${r.url}/files/${r.stem}.json?download=1">${pt ? 'Índice de arquivos' : 'File index'} · JSON</a></div>
        </details>
      </div>
    </div>
    <h3 id="cite">${pt ? 'Como citar' : 'How to cite'}</h3>
    <p>${pt ? 'A coleção reúne estudos distintos. O DOI de todas as versões acompanha revisões deste conjunto. Para identificar os arquivos de 21 de dezembro, use o DOI da versão abaixo. Se o DOI estiver indisponível, consulte o depósito diretamente.' : 'The collection spans multiple studies. The all-versions DOI tracks revisions of this record. To identify the December 21 files, use the version DOI below. If the DOI resolver is unavailable, open the deposit directly.'}</p>
    <p>${pt ? 'Cite o software com a revisão utilizada e o DOI da versão exata dos resultados (índice JSON e arquivo tar.zst). A licença CC BY 4.0 cobre apenas os resultados de pesquisa originais de Breno Farias da Silva. Indique eventuais alterações. Consulte os termos do conjunto de dados separadamente.' : 'Cite the software with its revision and the exact version DOI of the results (JSON index and tar.zst archive). CC BY 4.0 covers only the original research outputs of Breno Farias da Silva. Indicate any changes. Check the dataset terms separately.'}</p>
    <div class="sources">
      <a href="${source}CITATION.cff">Software · CITATION.cff</a><a href="${source}LICENSE">Apache 2.0</a>
      <a href="${r.terms}">${pt ? 'Dados e termos' : 'Data and terms'} · CIC</a>
      <a href="https://doi.org/${r.paper}">Sharafaldin et al. (2019)</a>
      <a href="https://doi.org/${r.version}">${pt ? 'Versão' : 'Version'} · ${r.version}</a>
      <a href="https://doi.org/${r.concept}">${pt ? 'Todas as versões' : 'All versions'} · ${r.concept}</a>
      <a href="https://creativecommons.org/licenses/by/4.0/">${r.license}</a>
    </div>
  </section>`;
}
