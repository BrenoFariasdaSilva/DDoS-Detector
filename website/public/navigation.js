/** Enhance locale continuity, keyboard navigation and the persistent motion preference. */
const locale = document.querySelector('#locale');
const base = locale.href;
const searchable = /^[\p{L}\p{N} _().-]{1,96}$/u;

/** Retain only recognized sections and bounded experiment view parameters across translations. */
function updateLocale() {
  const next = new URL(base);
  const current = new URL(location.href);
  if (document.getElementById(current.hash.slice(1))) next.hash = current.hash;
  for (const [key, values] of Object.entries({
    stage: ['input', 'features', 'evaluation', 'result'],
    metric: ['accuracy', 'f1'],
    row: ['original', 'augmented'],
    exclude: ['none', 'original', 'augmented'],
    fixture: ['synthetic'],
    cultivar: ['1', '2', '3'],
    domain: ['traffic', 'wine', 'sensors'],
    path: ['original', 'synthetic'],
    optional: ['1'],
    station: ['1', '2', '3', '4', '5'],
  })) {
    const entries = current.searchParams.getAll(key);
    if (entries.length === 1 && values.includes(entries[0])) next.searchParams.set(key, entries[0]);
  }
  const terms = current.searchParams.getAll('method');
  if (terms.length === 1 && searchable.test(terms[0])) next.searchParams.set('method', terms[0]);
  locale.href = next.href;
}

updateLocale();
window.addEventListener('viewchange', updateLocale);
window.addEventListener('hashchange', updateLocale);
window.addEventListener('popstate', updateLocale);
const menu = document.querySelector('.compact');

/** Dismiss the navigation and restore the opening control when the reader presses Escape. */
function dismiss(event) {
  if (menu.open && event.key === 'Escape') {
    menu.open = false;
    menu.querySelector('summary').focus();
  }
}

/** Collapse the mobile list after a destination has been selected. */
function collapse() {
  menu.open = false;
}

document.addEventListener('keydown', dismiss);
menu.querySelector('nav').addEventListener('click', collapse);

const button = document.querySelector('#motion');
const system = matchMedia('(prefers-reduced-motion: reduce)');
const root = document.documentElement;
const label = button.textContent;
let frame = 0;

/** Expose the effective preference even when the operating system requires reduced motion. */
function describeMotion() {
  const enabled = !system.matches && root.dataset.reduce !== 'yes';
  if (!enabled) {
    for (const item of document.querySelectorAll('.arrived')) item.classList.remove('arrived');
  }
  button.setAttribute('aria-pressed', String(enabled));
  button.disabled = system.matches;
  const pt = root.lang === 'pt-BR';
  button.textContent = label + ' · ' + (enabled ? (pt ? 'sim' : 'on') : (pt ? 'não' : 'off'));
  button.hidden = false;
  if (enabled) queueChapter();
}

/** Toggle optional transitions for this page and persist the choice when permitted. */
function toggleMotion() {
  root.dataset.reduce = root.dataset.reduce === 'yes' ? 'no' : 'yes';
  describeMotion();
  try {
    localStorage.setItem('reduce', root.dataset.reduce);
  } catch {
    // The page keeps its in-memory preference.
  }
}

button.addEventListener('click', toggleMotion);
system.addEventListener('change', describeMotion);
describeMotion();

const palette = document.querySelector('#theme');
const dark = matchMedia('(prefers-color-scheme: dark)');

/** Reflect the active color scheme, including system changes until a visitor overrides it. */
function showPalette() {
  const night = root.dataset.theme ? root.dataset.theme === 'dark' : dark.matches;
  palette.setAttribute('aria-pressed', String(night));
  palette.textContent = night ? '☀︎' : '☾';
  palette.title = root.lang === 'pt-BR' ? (night ? 'Usar tema claro' : 'Usar tema escuro') : (night ? 'Use light theme' : 'Use dark theme');
  palette.hidden = false;
}

/** Apply a manual theme even if browser storage rejects the preference. */
function switchPalette() {
  root.dataset.theme = palette.getAttribute('aria-pressed') === 'true' ? 'light' : 'dark';
  showPalette();
  try {
    localStorage.setItem('theme', root.dataset.theme);
  } catch {
    // The visitor can still switch colors in this document.
  }
}

showPalette();
palette.addEventListener('click', switchPalette);
dark.addEventListener('change', showPalette);

const prism = document.querySelector('.prism');
const entrances = document.querySelectorAll('main h2, .shelf > summary svg');
const visible = new Set();

/** Track headings and method marks in view, pause offscreen photons and trigger one-shot diagrams. */
function reveal(entries, observer) {
  for (const entry of entries) {
    const item = entry.target;
    if (item === prism) item.classList.toggle('running', entry.isIntersecting);
    else if (item.matches('h2, .shelf > summary svg')) {
      if (entry.isIntersecting) visible.add(item);
      else visible.delete(item);
    } else if (entry.isIntersecting) {
      if (button.getAttribute('aria-pressed') === 'true') item.classList.add('arrived');
      observer.unobserve(item);
    }
  }
  queueChapter();
}

if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(reveal);
  for (const item of document.querySelectorAll('.prism, .instrument, .domain svg, .rails, .flow')) observer.observe(item);
  for (const item of entrances) observer.observe(item);
} else {
  for (const item of entrances) visible.add(item);
}

/** Suspend the decorative animation while this document is in the background. */
function visibility() {
  root.toggleAttribute('data-background', document.hidden);
}
document.addEventListener('visibilitychange', visibility);
visibility();

const finder = document.querySelector('#finder');
const field = document.querySelector('#filter');
const groups = document.querySelectorAll('.shelf');

/** Compare accent-insensitive labels, treating study separators like spaces. */
function normalize(value) {
  return value.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/[_-]/g, ' ').trim();
}

const aliases = new Map([
  ['support vector machine', 'svm'], ['maquina de vetores de suporte', 'svm'],
  ['random forests', 'random forest'], ['floresta aleatoria', 'random forest'],
  ['principal component analysis', 'pca'], ['analise de componentes principais', 'pca'],
  ['recursive feature elimination', 'rfe'], ['k nearest neighbors', 'knn'],
  ['genetic algorithm', 'ga'], ['algoritmo genetico', 'ga'],
  ['hyperparameter optimization', 'hpo'], ['wgangp', 'wgan gp'],
]);

/** Keep short acronyms distinct from substrings in unrelated names and filenames. */
function matches(label, query) {
  const value = normalize(label);
  return query.length <= 3 ? value.split(/[^\p{L}\p{N}]+/u).includes(query) : value.includes(query);
}

/** Open matching families with the original source context and mark exact method hits. */
function filterMethods() {
  const term = normalize(field.value);
  const query = aliases.get(term) ?? term;
  let count = 0;
  for (const group of groups) {
    let hit = !query || matches(group.querySelector('strong').textContent, query);
    if (query === 'xai' && group.textContent.includes('SHAP')) hit = true;
    for (const item of group.querySelectorAll('li')) {
      const match = Boolean(query) && matches(item.textContent, query);
      item.classList.toggle('match', match);
      if (match) hit = true;
    }
    group.hidden = !hit;
    if (query || group.hasAttribute('data-filtered')) group.open = hit && Boolean(query);
    group.toggleAttribute('data-filtered', Boolean(query));
    if (hit) count++;
  }
  const pt = root.lang === 'pt-BR';
  document.querySelector('#matches').textContent = count
    ? count + " / " + groups.length + (pt ? " grupos" : " groups")
    : (pt ? 'Nenhum grupo encontrado. Limpe a busca.' : 'No matching groups. Clear the search.');
}

const optional = document.querySelector('#pipeline .switch input');
const stations = [...document.querySelectorAll('details[name="station"]')];

/** Use the sanitized locale query as the common state, replacing transient text edits. */
function choose(key, value, hash, replace = false) {
  const url = new URL(location.href);
  url.search = new URL(locale.href).search;
  if (value) url.searchParams.set(key, value);
  else url.searchParams.delete(key);
  url.hash = hash;
  if (url.href === location.href) return;
  if (replace) history.replaceState(null, '', url);
  else history.pushState(null, '', url);
  updateLocale();
}

/** Keep one history entry per edited query. Only bounded plain text goes into URLs. */
function search() {
  filterMethods();
  choose('method', searchable.test(field.value) ? field.value : '', '#methods', true);
}

/** Restore the full index and keep keyboard focus at the search field. */
function clearMethods() {
  field.value = '';
  search();
  field.focus();
}

/** Record native radio and checkbox choices without changing the reader's scroll position. */
function configure(event) {
  const input = event.target;
  if (input.name === 'cultivar') choose('cultivar', input.id.slice(6), '#wine-run');
  if (input.name === 'domain') choose('domain', input.id, '#origin');
  if (input.name === 'path') choose('path', input.id.slice(6), '#map');
  if (input === optional) choose('optional', input.checked ? '1' : '', '#pipeline');
}

/** Reflect the mutually exclusive station selection, ignoring programmatic restoration. */
function inspectStation() {
  const index = stations.indexOf(document.querySelector('details[name="station"][open]'));
  const station = index === -1 ? '' : String(index + 1);
  if (station !== (new URL(locale.href).searchParams.get('station') || '')) choose('station', station, '#map');
}

/** Expand hidden ancestors for bookmarked sections and direct in-document links. */
function openSection(hash) {
  const target = document.getElementById(hash.slice(1));
  if (!target) return;
  let parent = target.parentElement?.closest('details');
  while (parent) {
    parent.open = true;
    parent = parent.parentElement?.closest('details');
  }
}

/** Reveal nested content before default fragment scrolling, including repeated links. */
function follow(event) {
  const link = event.target.closest('a[href^="#"]');
  if (link && !event.ctrlKey && !event.metaKey && !event.shiftKey) openSection(link.hash);
}

/** Restore controls from an allowlisted URL on page load and history traversal. */
function restoreControls() {
  const params = new URL(locale.href).searchParams;
  document.getElementById('class-' + (params.get('cultivar') || '2')).checked = true;
  document.getElementById(params.get('domain') || 'traffic').checked = true;
  document.getElementById('route-' + (params.get('path') || 'original')).checked = true;
  if (optional) optional.checked = params.has('optional');
  for (const [i, station] of stations.entries()) station.open = Number(params.get('station')) === i + 1;
  const term = params.get('method') || '';
  if (field.value !== term) {
    field.value = term;
    filterMethods();
  }
  openSection(location.hash);
}

field.addEventListener('input', search);
document.querySelector('#clear').addEventListener('click', clearMethods);
finder.hidden = false;
filterMethods();
document.addEventListener('click', follow);
document.addEventListener('change', configure);
for (const station of stations) station.addEventListener('toggle', inspectStation);
window.addEventListener('popstate', restoreControls);
window.addEventListener('hashchange', restoreControls);
restoreControls();

const mast = document.querySelector('header');
const chapters = document.querySelector('.chapters');
const jumps = chapters.querySelectorAll('a');

/** Sample the native scroll range and visible artwork before writing any styles.
 * Header height is in CSS pixels. Motion values stay in [0, 1] even during elastic overscroll.
 * The prism uses its stationary container. Entrances keep their top edge fixed to avoid feedback.
 */
function paintReading(height) {
  if (button.getAttribute('aria-pressed') !== 'true' || document.hidden) return;
  const viewport = root.clientHeight;
  const range = Math.max(1, root.scrollHeight - viewport);
  const progress = Math.max(0, Math.min(1, window.scrollY / range));
  const scene = prism.getBoundingClientRect();
  const depth = Math.max(0, Math.min(1, (height - scene.top) / Math.max(1, scene.height)));
  const band = Math.max(1, Math.min(viewport * .3, 260));
  const offsets = [];
  for (const item of visible) {
    const remaining = (item.getBoundingClientRect().top - viewport + band) / band;
    offsets.push([item, Math.max(0, Math.min(1, remaining)) ** 2]);
  }
  mast.style.setProperty('--reading', String(progress));
  prism.style.setProperty('--depth', String(depth));
  for (const [item, offset] of offsets) item.style.setProperty('--entry', String(offset));
}

/** Align the chapter bar and reading line with the rendered header, including wrapped controls. */
function markChapter() {
  frame = 0;
  let current = jumps[0];
  const height = mast.offsetHeight;
  const line = height + chapters.offsetHeight + 36;
  for (const link of jumps) {
    const target = document.getElementById(link.hash.slice(1));
    if (target?.getClientRects().length && target.getBoundingClientRect().top <= line) current = link;
  }
  const changed = !current.hasAttribute('aria-current');
  const rail = current.parentElement;
  let destination;
  if (changed && current === jumps[0]) destination = 0;
  else if (changed) {
    const left = current.getBoundingClientRect().left - rail.getBoundingClientRect().left;
    if (left < jumps[0].offsetWidth || left + current.offsetWidth > rail.clientWidth) {
      destination = rail.scrollLeft + left - (rail.clientWidth - current.offsetWidth) / 2;
    }
  }
  paintReading(height);
  if (root.style.getPropertyValue('--mast-height') !== height + 'px') {
    root.style.setProperty('--mast-height', height + 'px');
  }
  if (!changed) return;
  if (destination !== undefined) rail.scrollLeft = destination;
  for (const link of jumps) {
    if (link === current) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}

/** Coalesce layout and scrolling events without overriding native navigation or focus. */
function queueChapter() {
  if (!frame) frame = requestAnimationFrame(markChapter);
}

window.addEventListener('scroll', queueChapter, { passive: true });
window.addEventListener('resize', queueChapter);
document.addEventListener('visibilitychange', queueChapter);
if ('ResizeObserver' in window) {
  const layout = new ResizeObserver(queueChapter);
  layout.observe(document.body);
  layout.observe(mast);
}
queueChapter();
