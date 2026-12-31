/** Render the fixed Wine regression fixture without executing or estimating a model in the browser. */
import { revision } from './replay.js';
const snapshot = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/' + revision;
const cultivars = [[15, 0, 0], [1, 17, 0], [0, 0, 12]];

/** Plot one mark per held-out prediction, grouped vertically by predicted class. Diamonds denote errors. */
export function predictions() {
  let marks = '';
  for (let predicted = 0; predicted < cultivars.length; predicted++) {
    let slot = 0;
    const y = 95 + predicted * 138;
    for (const [actual, row] of cultivars.entries()) {
      for (let i = 0; i < row[predicted]; i++) {
        const x = 587 + (slot % 6) * 17;
        const cy = y - 17 + Math.floor(slot / 6) * 17;
        marks += predicted === actual
          ? `<circle cx="${x}" cy="${cy}" r="5.5"/>`
          : `<path class="error" d="M${x} ${cy - 8}l8 8-8 8-8-8Z"/>`;
        slot++;
      }
    }
    marks += `<text x="587" y="${y + 51}">C${predicted + 1} · ${slot}</text>`;
  }
  return marks;
}

/** Build three native radio views from actual-by-predicted counts in the pinned Wine guide. */
export function wine(pt) {
  let choices = '';
  let plots = '';
  for (const [index, row] of cultivars.entries()) {
    const actual = index + 1;
    const total = row[0] + row[1] + row[2];
    choices += `<input type="radio" id="class-${actual}" name="cultivar"${index === 1 ? ' checked' : ''}>
      <label for="class-${actual}">${pt ? 'Classe' : 'Class'} ${actual}</label>`;
    let bars = '';
    for (const [predicted, count] of row.entries()) {
      bars += `<div><span>${pt ? 'Prevista' : 'Predicted'} ${predicted + 1}</span>
        <svg aria-hidden="true" viewBox="0 0 18 1" preserveAspectRatio="none"><rect width="${count}" height="1" rx=".3"${predicted === index ? '' : ' class="miss"'}/></svg><strong>${count}</strong></div>`;
    }
    plots += `<div class="distribution">${bars}<b>${row[index]} / ${total} ${pt ? 'acertos' : 'correct'}</b></div>`;
  }
  return `<section class="wrap wine-run" id="wine-run">
    <div><div class="eyebrow">${pt ? 'Resultado de referência' : 'Reference result'} &nbsp; / &nbsp; UCI Wine</div>
      <h2>${pt ? 'Um único erro.' : 'One wrong call.'}</h2>
      <p>${pt ? 'O modelo acertou 44 de 45 amostras reservadas. A única exceção foi um vinho da classe 2, identificado como classe 1.' : 'The model got 44 of 45 held-out samples right. It mistook one class 2 wine for class 1. Select an actual class to see where each prediction landed.'}</p>
      <dl>
        <div><dt>${pt ? 'Modelo' : 'Model'}</dt><dd>GaussianNB</dd></div>
        <div><dt>${pt ? 'Treino / teste' : 'Train / test'}</dt><dd>133 / 45</dd></div>
        <div><dt>${pt ? 'F1 ponderado' : 'Weighted F1'}</dt><dd>${pt ? '0,977819' : '0.977819'}</dd></div>
      </dl>
      <a class="reproduce" href="#wine-command">${pt ? 'Reproduzir localmente' : 'Run locally'} →</a>
    </div>
    <div class="readout">
      <fieldset><legend>${pt ? 'Classe real' : 'Actual class'}</legend>${choices}${plots}</fieldset>
      <p>${pt ? 'Uma divisão estratificada, semente 42. O resultado vale para este teste, sem estimar desempenho em outras regiões ou no tráfego de rede.' : 'One stratified split, seed 42. This regression check cannot establish performance in other regions or on network traffic.'}</p>
      <a href="${snapshot}/examples/wine/README.md#expected-values-and-limits">${pt ? 'Matriz completa' : 'Full matrix'} ↗</a> ·
      <a href="${snapshot}/tests/test_demo_wine.py">${pt ? 'Testes' : 'Tests'} ↗</a> ·
      <a href="https://doi.org/10.24432/C5PC7J">Aeberhard &amp; Forina (1992) ↗</a>
    </div>
  </section>`;
}
