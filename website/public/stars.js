/** Enhance the project link on production and read the public repository total independently of sign-in. */
const form = document.querySelector('#star-form');
const count = document.querySelector('#star-count');
const unavailable = count.getAttribute('aria-label');
const pt = document.documentElement.lang === 'pt-BR';
let pending = false;
let refreshAfter = 0;
let blockedUntil = 0;

/** Allow an immediate refresh when the visitor returns, leaving any provider cooldown intact. */
function anticipateReturn() {
  refreshAfter = 0;
}

if (location.origin === 'https://ddos-detector.pages.dev') {
  const link = document.querySelector('a.star');
  const button = form.querySelector('button');
  button.append(...link.childNodes);
  link.remove();
  form.hidden = false;
  button.disabled = false;
  form.addEventListener('submit', anticipateReturn);
}

/** Fetch at most one anonymous total at a time while visible. Back off on rate limits and never infer a star from a click. */
async function refreshStars() {
  const now = Date.now();
  if (pending || document.hidden || now < Math.max(refreshAfter, blockedUntil)) return;
  pending = true;
  refreshAfter = now + 120_000;
  try {
    const response = await fetch('https://api.github.com/repos/BrenoFariasdaSilva/DDoS-Detector', {
      credentials: 'omit', referrerPolicy: 'no-referrer', cache: 'no-store', redirect: 'error',
      signal: AbortSignal.timeout(10_000),
    });
    if (response.status === 403 || response.status === 429) {
      const reset = Number(response.headers.get('x-ratelimit-reset')) * 1000;
      const retry = Number(response.headers.get('retry-after')) * 1000;
      blockedUntil = Math.max(now + 300_000, reset || 0, now + (retry || 0));
    }
    if (!response.ok) throw new Error('Star count unavailable');
    const total = (await response.json()).stargazers_count;
    if (!Number.isSafeInteger(total) || total < 0) throw new Error('Invalid count');
    count.textContent = String(total);
    count.setAttribute('aria-label', (pt ? 'Estrelas no GitHub, ' : 'GitHub stars, ') + total);
  } catch {
    count.textContent = '—';
    count.setAttribute('aria-label', unavailable);
  } finally {
    pending = false;
  }
}

window.addEventListener('focus', refreshStars);
document.addEventListener('visibilitychange', refreshStars);
setInterval(refreshStars, 120_000);
refreshStars();
