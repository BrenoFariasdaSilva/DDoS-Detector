/** Render the same verified observations and source links for both reading paths. */
import { plot } from './plot.js';
import { observations, revision, file } from './fixture.js';

const source = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/' + revision + '/examples/demo-analysis/';

/** Format a recorded score as a localized proportion with three decimal places, preserving missingness. */
function metric(value, pt) {
  if (value === null) return `<strong class="missing">${pt ? 'Ausente' : 'Missing'}</strong>`;
  return value.toFixed(3).replace('.', pt ? ',' : '.');
}

/** Link one numbered record to its exact CSV line, accounting for the header. */
function record(line) {
  return `<a href="${source + file}?plain=1#L${line}">R${line - 1}</a>`;
}

/** Show the original rows, deduplicated sample sizes and metric limitations without running any models. */
export function results(pt) {
  const pair = observations();
  let rows = '';
  for (const row of pair) {
    const name = row.ratio === 0 ? 'Original' : (pt ? 'Treino ampliado em 37%' : '37% more training rows');
    rows += `<tr id="${row.id}"><th scope="row">${name}</th>
      <td>${row.lines.map(record).join(' + ')}</td><td>${row.train}</td><td>${row.test}</td>
      <td>${metric(row.accuracy, pt)}</td><td>${metric(row.f1, pt)}</td></tr>`;
  }
  return `<section id="results" class="wrap lab" aria-labelledby="question">
    <div class="eyebrow">02 &nbsp; / &nbsp; ${pt ? 'Resultados salvos · exemplo sintético' : 'Saved results · synthetic example'}</div>
    <h2 id="question">${pt ? 'Três linhas. Quantas observações?' : 'Three rows. How many observations?'}</h2>
    <p>${pt ? 'Compare as linhas do arquivo. A terceira repete a primeira em todos os campos. Contar as duas daria peso extra à mesma observação.' : 'Compare the source rows. The third repeats the first in every field. Counting both would give one observation extra weight.'}</p>
    <ol class="records">
      <li>${record(2)} <span>Original</span></li>
      <li>${record(3)} <span>${pt ? 'Treino ampliado' : 'Augmented training'}</span></li>
      <li>${record(4)} <span>${pt ? 'Duplicata de R1' : 'Duplicate of R1'}</span></li>
    </ol>
    <h3 id="counts">${pt ? '3 linhas − 1 duplicata = 2 observações sintéticas' : '3 rows − 1 duplicate = 2 synthetic observations'}</h3>
    <p class="hint">${pt ? 'Deslize a tabela para consultar todas as métricas.' : 'Scroll the table horizontally to inspect every metric.'}</p>
    <div class="scroll" role="region" tabindex="0" aria-labelledby="counts">
      <table aria-labelledby="counts">
      <thead><tr><th scope="col">${pt ? 'Condição' : 'Condition'}</th><th scope="col">${pt ? 'Origem' : 'Source'}</th>
        <th scope="col">${pt ? 'Treino' : 'Train'}</th><th scope="col">${pt ? 'Teste' : 'Test'}</th>
        <th scope="col">${pt ? 'Acurácia' : 'Accuracy'}</th><th scope="col">${pt ? 'F1 ponderado' : 'Weighted F1'}</th></tr></thead>
      <tbody>${rows}</tbody></table>
    </div>
    <p class="note">${pt ? 'O F1 ponderado da segunda observação não foi registrado. O tamanho informado para o teste é igual nas duas condições, mas a identidade das linhas não foi verificada.' : 'Weighted F1 was not recorded for the second observation. Both report the same test size, but the identities of the test rows are unverified.'}</p>
    <a href="${source}manifest.json">${pt ? 'Conferir o manifesto sintético' : 'Check the synthetic manifest'} ↗</a>
    ${plot(pair, pt)}
  </section>`;
}
