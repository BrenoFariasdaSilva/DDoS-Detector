/** Advance an illustrative sequence on request. The stage index represents reading order only. */
const panel = document.querySelector('#trace');
const stages = ['input', 'features', 'evaluation', 'result'];
const notes = panel.querySelector('#notes');
const scrub = panel.querySelector('#scrub');
const play = panel.querySelector('#play');
const start = play.textContent;
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const buttons = [];
let timer;
let index = 0;

/** Cancel scheduled steps and keep the control focused when playback ends. */
function pause() {
  clearTimeout(timer);
  timer = undefined;
  play.textContent = index === 3 ? play.dataset.again : start;
}

/** Synchronize the graphic and notes. Save direct steps as history entries and coalesce scrubbing and timed playback. */
function show(value, write, direct = false) {
  const prior = index;
  index = Math.max(0, Math.min(3, value));
  panel.dataset.stage = stages[index];
  scrub.value = String(index);
  scrub.setAttribute('aria-valuetext', buttons[index].textContent);
  for (const [i, button] of buttons.entries()) {
    button.setAttribute('aria-pressed', String(i === index));
    notes.children[i].hidden = i !== index;
  }
  if (write) {
    const url = new URL(location.href);
    url.search = new URL(document.querySelector('#locale').href).search;
    url.hash = '#trace';
    url.searchParams.set('stage', stages[index]);
    if (direct && prior !== index) history.pushState(null, '', url);
    else history.replaceState(null, '', url);
    window.dispatchEvent(new Event('viewchange'));
  }
}

/** Stop on a direct selection, including a range input or one-step keyboard action. */
function select(event) {
  pause();
  const control = event.currentTarget;
  let value = buttons.indexOf(control);
  if (control === scrub) value = scrub.valueAsNumber;
  if (control.id === 'prev') value = index - 1;
  if (control.id === 'next') value = index + 1;
  show(value, true, control !== scrub);
  pause();
}

/** Schedule a single passage with no looping or automatic start. */
function advance() {
  if (document.hidden || reduced.matches || document.documentElement.dataset.reduce === 'yes') return pause();
  show(index === 3 ? 0 : index + 1, true);
  if (index === 3) return pause();
  play.textContent = play.dataset.pause;
  timer = setTimeout(advance, 2600);
}

/** Toggle timed reading while leaving direct stepping available in the still version. */
function toggle() {
  if (timer !== undefined) pause();
  else advance();
}

/** Restore a unique known stage on navigation, rejecting repeated keys. */
function restore() {
  const values = new URLSearchParams(location.search).getAll('stage');
  show(values.length === 1 ? stages.indexOf(values[0]) : 0, false);
  pause();
}

/** Suspend when the reader leaves the figure. Never restart without input. */
function observe(entries) {
  if (!entries.at(-1).isIntersecting) pause();
}

/** Disable timed reading under either motion preference. */
function preference() {
  pause();
  play.hidden = reduced.matches || document.documentElement.dataset.reduce === 'yes';
}

for (const item of panel.querySelectorAll('li')) {
  const button = document.createElement('button');
  button.textContent = item.textContent;
  button.addEventListener('click', select);
  buttons.push(button);
  item.replaceChildren(button);
}
for (const id of ['prev', 'next']) panel.querySelector('#' + id).addEventListener('click', select);
scrub.addEventListener('input', select);
play.addEventListener('click', toggle);
document.addEventListener('visibilitychange', pause);
document.addEventListener('freeze', pause);
window.addEventListener('blur', pause);
window.addEventListener('pagehide', pause);
window.addEventListener('popstate', restore);
window.addEventListener('hashchange', pause);
reduced.addEventListener('change', preference);
document.querySelector('#motion').addEventListener('click', preference);
new IntersectionObserver(observe).observe(panel);
restore();
preference();
notes.setAttribute('aria-live', 'polite');
panel.querySelector('#playback').hidden = false;
