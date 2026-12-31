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
