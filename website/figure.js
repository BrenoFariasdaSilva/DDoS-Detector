/** Draw an illustrative workflow and the fixed Wine output distribution. */
import { predictions } from './wine.js';

/** Project a table of parallel traces into a feature bottleneck and two schematic outcome bands. */
export function plate(pt) {
  let paths = '';
  for (let row = -17; row <= 17; row++) {
    const y = 172 + row * 5;
    const tail = row > 0 ? 237 : 108;
    const path = `M12 ${y} H90 C165 ${y} 148 ${172 + row} 217 ${172 + row}
      C260 ${172 + row} 308 ${172 + row * 4} 359 ${172 + row}
      C410 ${172 + row} 428 ${tail + row * 3} 493 ${tail + row * 3} H546`;
    paths += `<path d="${path}" class="${row === 0 ? 'signal' : row > 0 ? 'lower' : 'upper'}"/>`;
    for (let col = 0; col < 5; col++) {
      paths += `<rect x="${12 + col * 15}" y="${y - 2}" width="12" height="4" opacity="${(Math.abs(row * 7 + col * 5) % 11 + 1) / 12}"/>`;
    }
  }
  const steps = pt
    ? ['Linhas rotuladas', 'Atributos', 'Avaliação', 'Exemplo']
    : ['Labeled rows', 'Predictors', 'Evaluation', 'Example'];
  let labels = '';
  for (const step of steps) labels += `<li>${step}</li>`;
  return `<div id="trace"><figure aria-labelledby="plate-title">
    <div class="rule"><span id="plate-title">${pt ? 'FIG. 01 ⁄ EXEMPLO' : 'FIG. 01 ⁄ EXAMPLE PATH'}</span><span>${pt ? 'ILUSTRAÇÃO' : 'ILLUSTRATION'}</span></div>
    <svg viewBox="0 0 560 330" aria-hidden="true" class="plate">
      <defs><pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse"><circle cx="10" cy="10" r="1" fill="currentColor" opacity=".24"/></pattern></defs>
      <rect width="560" height="330" fill="url(#grid)"/>
      <path d="M90 30V300 M217 30V300 M359 30V300 M493 30V300" stroke="currentColor" stroke-dasharray="2 5" opacity=".5"/>
      <g fill="currentColor">${paths}</g>
      <g class="lens" fill="none" stroke="var(--ink)" stroke-width="3">
        <rect width="84" height="194" x="5" y="75" rx="6"/>
        <path d="M48 86V258 M78 86V258" stroke-width="10" class="columns"/>
      </g>
      <path d="M552 36V302" stroke="var(--ink)" stroke-width="4"/>
      <g fill="var(--paper)" stroke="var(--ink)" stroke-width="2.5">
        <circle cx="90" cy="172" r="6"/><circle cx="217" cy="172" r="6"/>
        <circle cx="359" cy="172" r="6"/><circle cx="493" cy="108" r="6"/>
      </g>
    </svg>
    <figcaption id="caption">
      <ol>${labels}</ol>
      <div id="notes">
        <p>${pt ? 'Cada linha reúne medições e um rótulo conhecido.' : 'Each row holds measurements and a known class label.'}</p>
        <p>${pt ? 'Selecione atributos usando apenas dados de treino.' : 'Use training data alone to select informative columns.'}</p>
        <p>${pt ? 'Avalie o modelo em dados reservados. A ilustração termina aqui.' : 'Score the model on held-out rows. The illustration ends here.'}</p>
        <p>${pt ? 'Os números vêm de outro exemplo, salvo e sintético.' : 'The scores come from a separate saved synthetic example.'}</p>
      </div>
    </figcaption></figure>
    <div id="playback" hidden>
      <button id="play" data-pause="${pt ? 'Pausar' : 'Pause'}" data-again="${pt ? 'Repetir' : 'Replay'}">${pt ? 'Iniciar' : 'Play'}</button>
      <input id="scrub" type="range" min="0" max="3" value="0" aria-label="${pt ? 'Etapa' : 'Stage'}">
      <button id="prev" aria-label="${pt ? 'Anterior' : 'Previous'}">←</button>
      <button id="next" aria-label="${pt ? 'Próxima' : 'Next'}">→</button>
    </div>
    <a class="break" href="#contrast">${pt ? 'Fim da ilustração ⁄ Ver o par sintético' : 'End of illustration ⁄ Inspect the synthetic pair'} ↓</a>
  </div>`;
}

/** Construct a deterministic illustration of observations crossing three planes and separating into classes. Only the final marks encode the pinned held-out predictions. */
export function prism(pt) {
  let field = '';
  for (let row = 0; row < 52; row++) {
    const t = row / 51;
    const inlet = Math.round(230 + 135 * Math.sin(t * 5) - 48 * t);
    const focus = Math.round(235 + 75 * (t - .5));
    const exit = Math.round(95 + (row % 3) * 138 + (t - .5) * 60);
    const curve = `M-12 ${inlet} C100 ${inlet - 200 + row * 7} 145 ${430 - row * 7} 275 ${focus} S410 ${280 - row * 2} 454 230 C520 230 530 ${exit} 566 ${exit}`;
    field += `<path d="${curve}" opacity="${.2 + (row % 6) * .075}"/>`;
    if (row % 4 === 0) field += `<path class="photon" pathLength="100" stroke-dasharray="3 97" stroke-dashoffset="0" d="${curve}"/>`;
  }
  let glass = '';
  for (let plane = 0; plane < 3; plane++) {
    glass += `<g transform="translate(${231 + plane * 110} 230) skewY(-29)">
      <rect x="-66" y="-148" width="132" height="296" rx="16" fill="url(#pane)" stroke="currentColor" stroke-opacity=".24"/>
      <rect x="-72" y="-152" width="132" height="296" rx="16" fill="url(#pane)" stroke="url(#spectrum)" stroke-width="2"/>
      <rect x="-63" y="-143" width="114" height="278" rx="10" fill="url(#mesh)"/>
      <path d="M-72 -100v55m0 92v56" stroke="currentColor" stroke-width="3"/>
    </g>`;
  }
  return `<figure class="prism">
    <svg viewBox="0 0 700 460" aria-hidden="true">
      <defs>
        <linearGradient id="spectrum"><stop stop-color="var(--violet)"/><stop offset=".46" stop-color="var(--accent)"/><stop offset="1" stop-color="var(--lower)"/></linearGradient>
        <linearGradient id="pane" x2="1" y2="1"><stop stop-color="var(--accent)" stop-opacity=".5"/><stop offset=".44" stop-color="var(--paper)" stop-opacity=".04"/><stop offset="1" stop-color="var(--lower)" stop-opacity=".32"/></linearGradient>
        <pattern id="mesh" width="12" height="12" patternUnits="userSpaceOnUse"><circle cx="6" cy="6" r="1.2" fill="currentColor" opacity=".44"/></pattern>
      </defs>
      ${glass}<g fill="none" stroke="url(#spectrum)">${field}</g>
      <g class="outcomes">${predictions()}</g>
    </svg>
    <figcaption>UCI Wine <i></i> ${pt ? '45 previsões' : '45 predictions'} <i></i> <span>◆ ${pt ? '1 erro' : '1 error'}</span></figcaption>
  </figure>`;
}
