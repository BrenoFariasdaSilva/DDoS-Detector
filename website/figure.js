/** Draw the framework's illustrative signal as a print-ready SVG with no measured values. */

/** Project a table of parallel traces into a pulse and two outcome bands for the localized introduction. */
export function plate(pt) {
  let paths = '';
  for (let row = -17; row <= 17; row++) {
    const y = 172 + row * 5;
    const tail = row > 0 ? 237 : 108;
    const path = `M12 ${y} H90 C165 ${y} 148 ${172 + row} 217 ${172 + row}
      L258 ${58 + row * 2} L311 ${278 + row * 2} L359 ${172 + row}
      C410 ${172 + row} 428 ${tail + row * 3} 493 ${tail + row * 3} H546`;
    paths += `<path d="${path}" class="${row === 0 ? 'signal' : row > 0 ? 'lower' : 'upper'}"/>`;
    for (let col = 0; col < 5; col++) {
      paths += `<rect x="${12 + col * 15}" y="${y - 2}" width="12" height="4" opacity="${(Math.abs(row * 7 + col * 5) % 11 + 1) / 12}"/>`;
    }
  }
  return `<figure aria-labelledby="caption">
    <div class="rule"><span>${pt ? 'FIG. 01 ⁄ EXEMPLO' : 'FIG. 01 ⁄ EXAMPLE PATH'}</span><span>${pt ? 'ILUSTRAÇÃO' : 'ILLUSTRATION'}</span></div>
    <svg viewBox="0 0 560 330" aria-hidden="true" class="plate">
      <defs><pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse"><circle cx="10" cy="10" r="1" fill="currentColor" opacity=".24"/></pattern></defs>
      <rect width="560" height="330" fill="url(#grid)"/>
      <path d="M90 30V300 M217 30V300 M359 30V300 M493 30V300" stroke="currentColor" stroke-dasharray="2 5" opacity=".5"/>
      <g fill="currentColor">${paths}</g>
      <g fill="var(--paper)" stroke="var(--ink)" stroke-width="2.5">
        <circle cx="90" cy="172" r="6"/><circle cx="217" cy="172" r="6"/>
        <circle cx="359" cy="172" r="6"/><circle cx="493" cy="108" r="6"/>
      </g>
    </svg>
    <figcaption id="caption">${pt ? 'Dados rotulados → seleção de atributos → avaliação' : 'Labeled rows → feature selection → evaluation'}</figcaption>
  </figure>`;
}
