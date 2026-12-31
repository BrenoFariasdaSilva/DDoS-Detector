/** Connect verified static scores to native controls without fetching data or running models. */
import { explanation, view } from './contrast.js';

const pt = document.documentElement.lang === 'pt-BR';
const lab = document.querySelector('#contrast');
const tracks = lab.querySelectorAll('.track');
const pair = [];
const metric = lab.querySelector('#metric');
const exclude = lab.querySelector('#exclude');
const share = lab.querySelector('#share');
const feedback = lab.querySelector('#feedback');
const title = document.title;

/** Restore a bounded view and synchronize chart, table, description and permalink without moving focus. */
function render() {
  const state = view(new URLSearchParams(location.search));
  metric.value = state.metric;
  exclude.value = state.exclude;
  const name = metric.selectedOptions[0].textContent;
  lab.querySelector('#scale').textContent = name;
  let selection = '';
  for (const [index, track] of tracks.entries()) {
    const item = pair[index];
    const chosen = item.id === state.row;
    const omitted = item.id === state.exclude;
    const score = item[state.metric];
    const marker = track.querySelector('i');
    marker.hidden = omitted || score === null;
    if (!marker.hidden) marker.style.left = score * 100 + '%';
    let value = score === null ? (pt ? 'Ausente' : 'Missing') : score.toFixed(3).replace('.', pt ? ',' : '.');
    if (omitted) value = pt ? 'Excluída' : 'Excluded';
    track.querySelector('b').textContent = value;
    track.setAttribute('aria-pressed', String(chosen));
    const row = document.getElementById(item.id);
    row.querySelector('button').setAttribute('aria-pressed', String(chosen));
    row.classList.toggle('selected', chosen);
    row.classList.toggle('omitted', omitted);
    if (chosen) selection = track.firstElementChild.textContent + ' · ' + name + ' · ' + value;
  }
  lab.querySelector('#selection').textContent = selection;
  lab.querySelector('#delta').textContent = explanation(pair, state, pt);
  share.href = '?' + new URLSearchParams({ fixture: 'synthetic', ...state }) + '#contrast';
  document.title = title + (location.hash === '#contrast' ? (pt ? ' · Exemplo sintético' : ' · Synthetic example') : '');
  feedback.textContent = '';
}

/** Push only validated comparison state. Preserve the route and keep locale links in sync. */
function change(event) {
  const before = view(new URLSearchParams(location.search));
  const state = { ...before };
  const target = event.currentTarget;
  if (target === metric || target === exclude) state[target.id] = target.value;
  else if (target.dataset.id) state.row = target.dataset.id;
  const next = target.id === 'reset' ? view(new URLSearchParams()) : state;
  if (next.metric === before.metric && next.row === before.row && next.exclude === before.exclude) return;
  const search = new URL(document.querySelector('#locale').href).searchParams;
  search.set('fixture', 'synthetic');
  for (const [key, value] of Object.entries(next)) search.set(key, value);
  history.pushState(null, '', '?' + search + '#contrast');
  render();
  window.dispatchEvent(new Event('viewchange'));
}

/** Copy only the local synthetic view. Keep a selectable link available if permission is denied. */
async function copyView() {
  try {
    await navigator.clipboard.writeText(share.href);
    feedback.textContent = pt ? 'Link copiado.' : 'Link copied.';
  } catch {
    feedback.textContent = pt ? 'Copie o link do exemplo manualmente.' : 'Copy the synthetic permalink manually.';
  }
}

for (const track of tracks) {
  const { id, accuracy, f1 } = track.dataset;
  pair.push({ id, accuracy: Number(accuracy), f1: f1 === '' ? null : Number(f1) });
  const cell = document.getElementById(id).querySelector('th');
  const select = document.createElement('button');
  select.textContent = cell.textContent;
  select.dataset.id = id;
  select.addEventListener('click', change);
  cell.replaceChildren(select);
  track.disabled = false;
  track.addEventListener('click', change);
}
metric.addEventListener('change', change);
exclude.addEventListener('change', change);
lab.querySelector('#reset').addEventListener('click', change);
lab.querySelector('#copy').addEventListener('click', copyView);
window.addEventListener('popstate', render);
render();
lab.querySelector('.controls').hidden = false;
