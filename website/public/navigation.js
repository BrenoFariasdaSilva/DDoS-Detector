/** Enhance locale continuity, keyboard navigation and the persistent motion preference. */
const locale = document.querySelector('#locale');
const base = locale.href;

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
  })) {
    const entries = current.searchParams.getAll(key);
    if (entries.length === 1 && values.includes(entries[0])) next.searchParams.set(key, entries[0]);
  }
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

/** Expose the effective preference even when the operating system requires reduced motion. */
function describeMotion() {
  const enabled = !system.matches && root.dataset.reduce !== 'yes';
  button.setAttribute('aria-pressed', String(enabled));
  button.disabled = system.matches;
  const pt = root.lang === 'pt-BR';
  button.textContent = label + ' · ' + (enabled ? (pt ? 'sim' : 'on') : (pt ? 'não' : 'off'));
  button.hidden = false;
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

/** Start a brief entrance once per section and suspend signal movement outside the viewport. */
function reveal(entries, observer) {
  for (const entry of entries) {
    if (entry.target.matches('.prism')) entry.target.classList.toggle('running', entry.isIntersecting);
    else if (entry.isIntersecting) {
      entry.target.classList.add('arrived');
      observer.unobserve(entry.target);
    }
  }
}

if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(reveal);
  for (const item of document.querySelectorAll('.prism, main > section, .instrument')) observer.observe(item);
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

/** Retain the complete context and source links of every matching family. */
function filterMethods() {
  const query = normalize(field.value);
  let count = 0;
  for (const group of groups) {
    group.hidden = !normalize(group.textContent).includes(query);
    if (!group.hidden) count++;
    for (const item of group.querySelectorAll('li')) {
      item.classList.toggle('match', Boolean(query) && normalize(item.textContent).includes(query));
    }
  }
  const pt = root.lang === 'pt-BR';
  document.querySelector('#matches').textContent = count
    ? count + " / " + groups.length + (pt ? " grupos" : " groups")
    : (pt ? 'Nenhum grupo encontrado. Limpe a busca.' : 'No matching groups. Clear the search.');
}

/** Restore the full index and keep keyboard focus at the search field. */
function clearMethods() {
  field.value = '';
  filterMethods();
  field.focus();
}

field.addEventListener('input', filterMethods);
document.querySelector('#clear').addEventListener('click', clearMethods);
finder.hidden = false;
filterMethods();

const chapters = document.querySelector('.chapters');
const jumps = chapters.querySelectorAll('a');
let frame = 0;

/** Mark the last visible destination above the reading line, excluding hidden links on narrow screens. */
function markChapter() {
  frame = 0;
  let current = jumps[0];
  const line = chapters.offsetHeight + 36;
  for (const link of jumps) {
    if (link.offsetWidth && document.querySelector(link.hash).getBoundingClientRect().top <= line) current = link;
  }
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
if ('ResizeObserver' in window) new ResizeObserver(queueChapter).observe(document.body);
markChapter();
