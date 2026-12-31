/** Prepare static evidence, including the default contrast, before any browser interaction. */
import { explanation, view } from './public/contrast.js';

/** Render the fixed unit axis and one marker per observation, with optional controls for the browser. */
export function plot(pair, pt) {
  const state = view(new URLSearchParams());
  const original = 'Original';
  const augmented = pt ? 'Treino ampliado' : 'Augmented';
  const accuracy = pt ? 'Acurácia' : 'Accuracy';
  let tracks = '';
  for (const row of pair) {
    const label = row.id === 'original' ? original : augmented;
    tracks += `<button type="button" class="track" disabled data-id="${row.id}" data-accuracy="${row.accuracy}" data-f1="${row.f1 ?? ''}">
      <span>${label}</span><span class="axis"><i style="left:${100 * row.accuracy}%"></i></span>
      <b>${row.accuracy.toFixed(3).replace('.', pt ? ',' : '.')}</b></button>`;
  }
  return `<section id="contrast" aria-labelledby="compare">
    <div class="eyebrow">${pt ? 'Exemplo sintético · um par registrado' : 'Synthetic example · one recorded pair'}</div>
    <h3 id="compare">${pt ? 'O que mudou com o aumento do treino?' : 'What changed with more training rows?'}</h3>
    <div class="controls" hidden>
      <label>${pt ? 'Métrica' : 'Metric'} <select id="metric">
        <option value="accuracy">${accuracy}</option><option value="f1">${pt ? 'F1 ponderado' : 'Weighted F1'}</option>
      </select></label>
      <label>${pt ? 'Excluir' : 'Exclude'} <select id="exclude">
        <option value="none">${pt ? 'Nenhuma' : 'Neither'}</option><option value="original">${original}</option>
        <option value="augmented">${augmented}</option>
      </select></label>
      <button id="reset">${pt ? 'Redefinir' : 'Reset'}</button>
      <button id="copy">${pt ? 'Copiar link' : 'Copy link'}</button>
      <a id="share">${pt ? 'Link do exemplo sintético' : 'Synthetic permalink'}</a>
      <small role="status" id="feedback"></small>
    </div>
    <div class="plot" role="group" aria-labelledby="scale">
      <div class="ticks"><strong id="scale">${accuracy}</strong><span>0</span><span>${pt ? '0,5' : '0.5'}</span><span>1</span></div>
      ${tracks}
    </div>
    <div role="status" aria-atomic="true"><p id="selection"></p>
      <p id="delta">${explanation(pair, state, pt)}</p></div>
    <p class="note">${pt ? 'Na comparação completa, subtraímos a acurácia original da obtida com treino ampliado. Grau B, um par e cobertura do plano desconhecida. Excluir uma observação elimina a comparação. Este exemplo não demonstra um ganho geral.' : 'The full contrast subtracts original accuracy from augmented accuracy. Grade B, one pair and unknown plan coverage. Excluding either observation removes the comparison. This example cannot establish a general improvement.'}</p>
  </section>`;
}
