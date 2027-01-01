/** Authorize a single explicit star request. No session, identity or access token is retained. */
const origin = 'https://ddos-detector.pages.dev';
const callback = origin + '/api/star';
const repository = 'BrenoFariasdaSilva/DDoS-Detector';
const project = 'https://github.com/' + repository;
const cookie = '__Host-ddos-star';
const lifetime = 600;
const headers = {
  'Cache-Control': 'private, no-store',
  'Referrer-Policy': 'no-referrer',
  'X-Content-Type-Options': 'nosniff',
  'X-Robots-Tag': 'noindex, nofollow',
  'Content-Security-Policy': "default-src 'none'; style-src 'self'; img-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
};

/** Encode random bytes or a SHA-256 digest as unpadded URL-safe Base64 for GitHub. */
function encode(bytes) {
  return btoa(String.fromCharCode(...bytes)).replaceAll('+', '-').replaceAll('/', '_').replaceAll('=', '');
}

/** Hash UTF-8 text for the PKCE challenge or the distinct browser transaction state. */
async function digest(text) {
  return encode(new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))));
}

/** Bind one pending action to this host, clearing the verifier when the callback finishes. */
function transaction(value) {
  return `${cookie}=${value}; Path=/; Max-Age=${value ? lifetime : 0}; Secure; HttpOnly; SameSite=Lax`;
}

/** Render only fixed localized copy, never URL parameters, provider errors or credentials. */
function result(status, pt, clear, detail = '') {
  const title = status === 200
    ? (pt ? 'Estrela confirmada' : 'Star confirmed')
    : (pt ? 'Estrela não confirmada' : 'Star unconfirmed');
  const message = status === 200
    ? (pt ? 'O GitHub confirmou sua estrela no DDoS-Detector. Você pode fechar esta aba.' : 'GitHub confirmed your star on DDoS-Detector. You can close this tab.')
    : detail || (pt ? 'Confira o projeto no GitHub ou volte ao site para tentar novamente.' : 'Check the repository on GitHub or return to the site to try again.');
  const html = `<!doctype html><html lang="${pt ? 'pt-BR' : 'en'}"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>${title} · DDoS-Detector</title><link rel="stylesheet" href="/site.css"></head>
    <body><main class="wrap guide"><div class="eyebrow">DDoS-Detector</div>
    <h1>${title}</h1><p>${message}</p><div class="actions">
    <a class="primary" href="${project}">GitHub ↗</a>
    <a href="/${pt ? 'pt-br' : 'en'}/">${pt ? 'Voltar ao site' : 'Back to site'}</a>
    </div></main></body></html>`;
  const response = new Response(html, { status, headers: { ...headers, 'Content-Type': 'text/html; charset=utf-8' } });
  if (clear) response.headers.set('Set-Cookie', transaction(''));
  return response;
}

/** Accept only the local button's URL-encoded language field and redirect without forwarding the POST. */
async function begin(request, env) {
  if (request.headers.get('Origin') !== origin) return new Response(null, { status: 403, headers });
  if (request.url !== callback || !/^application\/x-www-form-urlencoded(?:;|$)/i.test(request.headers.get('Content-Type') || '')
      || Number(request.headers.get('Content-Length')) > 64) return result(400, false, false);
  if (!request.body) return result(400, false, false);
  // Enforce the same limit for streaming requests without a declared length.
  let form = '';
  for await (const chunk of request.body) {
    if (form.length + chunk.byteLength > 64) return result(400, false, false);
    form += String.fromCharCode(...chunk);
  }
  if (form !== 'lang=en' && form !== 'lang=pt-br') return result(400, false, false);
  if (!env.STAR_CLIENT_ID || !env.STAR_CLIENT_SECRET) {
    return new Response(null, { status: 303, headers: { ...headers, Location: project } });
  }
  const verifier = encode(crypto.getRandomValues(new Uint8Array(32)));
  const pending = [verifier, form.slice(5), Date.now() + lifetime * 1000].join('.');
  const query = new URLSearchParams({
    client_id: env.STAR_CLIENT_ID, redirect_uri: callback, state: await digest(pending),
    code_challenge: await digest(verifier), code_challenge_method: 'S256',
  });
  return new Response(null, {
    status: 303,
    headers: { ...headers, 'Set-Cookie': transaction(pending), Location: 'https://github.com/login/oauth/authorize?' + query },
  });
}

/** Exchange one single-use code with GitHub and use the issued token only for the fixed idempotent PUT.
 * Return a fixed outcome. Workers requires manual redirects. Reject them at each status check
 * so neither a client secret nor a bearer token can reach a redirect destination.
 */
async function star(env, send, code, verifier) {
  const common = { Accept: 'application/json', 'User-Agent': 'DDoS-Detector-Website' };
  const exchange = await send('https://github.com/login/oauth/access_token', {
    method: 'POST', redirect: 'manual',
    headers: { ...common, 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      client_id: env.STAR_CLIENT_ID, client_secret: env.STAR_CLIENT_SECRET.trim(),
      // Exchange the visitor's authorization separately from the owner's app installation.
      redirect_uri: callback, code, code_verifier: verifier,
    }).toString(),
  });
  if (exchange.status !== 200) return 'exchange';
  const token = await exchange.json();
  if (token.error === 'incorrect_client_credentials') return 'client';
  if (token.error === 'redirect_uri_mismatch') return 'callback';
  if (token.error === 'bad_verification_code') return 'code';
  if (token.error) return 'rejected';
  // Accept the RFC 6750 bearer alphabet without assuming a GitHub token prefix or length.
  if (typeof token.access_token !== 'string' || !/^[A-Za-z0-9._~+\/-]+=*$/.test(token.access_token)) return 'invalid';
  const response = await send('https://api.github.com/user/starred/' + repository, {
    method: 'PUT', redirect: 'manual', body: '',
    headers: { ...common, Accept: 'application/vnd.github+json', Authorization: 'Bearer ' + token.access_token },
  });
  if (response.status === 403 || response.status === 404) return 'access';
  return response.status === 204 ? 'confirmed' : 'write';
}

/** Validate the unique browser transaction before any provider I/O. GitHub consumes each code once. */
async function finish(request, env, send) {
  const entries = (request.headers.get('Cookie') || '').split(/;\s*/);
  let pending;
  for (const entry of entries) {
    if (!entry.startsWith(cookie + '=')) continue;
    if (pending !== undefined) return result(400, false, false);
    pending = entry.slice(cookie.length + 1);
  }
  if (!pending || !/^[\w-]{43}\.(en|pt-br)\.\d{13}$/.test(pending)) return result(400, false, false);
  const [verifier, lang, expires] = pending.split('.');
  const pt = lang === 'pt-br';
  const params = new URL(request.url).searchParams;
  const remaining = Number(expires) - Date.now();
  if (remaining <= 0 || remaining > lifetime * 1000 || params.getAll('state').length !== 1
      || params.get('state') !== await digest(pending)) return result(400, pt, false);
  const codes = params.getAll('code');
  if (params.has('error') || codes.length !== 1 || !/^[a-zA-Z0-9_-]{1,256}$/.test(codes[0])
      || !env.STAR_CLIENT_ID || !env.STAR_CLIENT_SECRET) return result(400, pt, true);
  try {
    const outcome = await star(env, send, codes[0], verifier);
    if (outcome === 'confirmed') return result(200, pt, true);
    const messages = {
      exchange: ['Authorization failed. Try again later.', 'A autorização falhou. Tente novamente mais tarde.'],
      client: ['The site owner needs to check the app credentials.', 'O responsável pelo site precisa verificar as credenciais do aplicativo.'],
      callback: ['The app callback needs updating.', 'É preciso atualizar o endereço de retorno do aplicativo.'],
      code: ['GitHub rejected the one-time code. Start again from the site.', 'O GitHub recusou o código temporário. Recomece pelo site.'],
      rejected: ['GitHub declined authorization. Check your account settings.', 'O GitHub recusou a autorização. Confira as configurações da conta.'],
      invalid: ['GitHub returned an unusable token.', 'O GitHub retornou um token inválido.'],
      access: ['GitHub denied access to the repository.', 'O GitHub negou acesso ao projeto.'],
      write: ['GitHub did not confirm the star. Check the repository on GitHub.', 'O GitHub não confirmou a estrela. Confira o projeto no GitHub.'],
    };
    return result(502, pt, true, messages[outcome][pt ? 1 : 0]);
  } catch {
    return result(502, pt, true, pt ? 'Falha na comunicação com o GitHub. Confira o projeto antes de tentar novamente.'
      : 'Could not reach GitHub reliably. Check the repository before retrying.');
  }
}

/** Route only the canonical Pages request and credentials. Tests may inject an isolated fetch transport. */
export async function handleStar(request, env, send = fetch) {
  const url = new URL(request.url);
  if (url.origin !== origin || url.pathname !== '/api/star') return new Response(null, { status: 404, headers });
  if (request.method === 'POST') return begin(request, env);
  if (request.method === 'GET') return finish(request, env, send);
  return new Response(null, { status: 405, headers: { ...headers, Allow: 'POST, GET' } });
}

/** Adapt a Cloudflare Pages Functions context without exposing other environment bindings to the client. */
export function onRequest({ request, env }) {
  return handleStar(request, env);
}
