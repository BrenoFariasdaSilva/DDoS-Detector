/** Exercise the visitor OAuth transaction using synthetic bindings and an isolated in-memory transport. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mock, test } from 'node:test';
import { handleStar } from './functions/api/star.js';

const origin = 'https://ddos-detector.pages.dev';
const endpoint = origin + '/api/star';
const repository = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector';
const env = { STAR_CLIENT_ID: 'fixture-client', STAR_CLIENT_SECRET: 'fixture-secret' };
const code = 'synthetic-code-01234';
const token = 'synthetic-visitor-token.~+/==';

/** Construct the same URL-encoded POST as the localized form, optionally overriding its source or host. */
function start(lang, source = origin, host = origin) {
  return new Request(host + '/api/star', {
    method: 'POST', headers: { Origin: source }, body: new URLSearchParams({ lang }),
  });
}

/** Start an isolated transaction and return its challenge, state and browser cookie without following redirects. */
async function authorize(lang) {
  const send = mock.fn();
  const response = await handleStar(start(lang), env, send);
  assert.equal(send.mock.callCount(), 0);
  assert.equal(response.status, 303);
  const url = new URL(response.headers.get('Location'));
  assert.equal(url.origin + url.pathname, 'https://github.com/login/oauth/authorize');
  assert.equal(url.searchParams.get('client_id'), env.STAR_CLIENT_ID);
  assert.equal(url.searchParams.get('redirect_uri'), endpoint);
  assert.equal(url.searchParams.get('code_challenge_method'), 'S256');
  assert.ok(!url.href.includes(env.STAR_CLIENT_SECRET));
  const state = url.searchParams.get('state');
  assert.ok(state && state.length >= 32);
  const header = response.headers.get('Set-Cookie');
  assert.match(header, /^__Host-/);
  for (const attribute of ['HttpOnly', 'Secure', 'SameSite=Lax', 'Path=/', 'Max-Age=600']) {
    assert.ok(header.split('; ').includes(attribute), attribute);
  }
  return { state, challenge: url.searchParams.get('code_challenge'), cookie: header.split(';')[0] };
}

/** Reject unsolicited starts and mismatched, ambiguous or cancelled callbacks before any provider request. */
async function rejectInvalid() {
  const send = mock.fn();
  const preview = 'https://preview.ddos-detector.pages.dev';
  assert.equal((await handleStar(start('en', preview), env, send)).status, 403);
  assert.ok((await handleStar(start('en', preview, preview), env, send)).status >= 400);
  assert.equal((await handleStar(new Request(endpoint, { method: 'PUT' }), env, send)).status, 405);
  const fallback = await handleStar(start('en'), {}, send);
  assert.equal(fallback.status, 303);
  assert.equal(fallback.headers.get('Location'), repository);
  assert.equal(fallback.headers.has('Set-Cookie'), false);

  const { state, cookie } = await authorize('en');
  const other = await authorize('en');
  assert.notEqual(other.state, state);
  const valid = '?code=' + code + '&state=' + state;
  for (const [query, value] of [
    [valid, ''], [valid, other.cookie], [valid, cookie.replace(/\.\d+$/, '.0')],
    [valid + '&state=' + state, cookie],
    [valid + '&code=' + code, cookie], ['?error=access_denied&state=' + state, cookie],
  ]) {
    const request = new Request(endpoint + query, { headers: { Cookie: value } });
    const result = await handleStar(request, env, send);
    assert.equal(result.status, 400);
  }
  assert.equal(send.mock.callCount(), 0);
}
test('star authorization requires a deliberate local start and the matching transaction', rejectInvalid);

/** Record synthetic provider traffic and verify that only a confirmed write can yield a success page. */
async function complete() {
  const failures = [
    ['bad_verification_code', 'one-time code'],
    ['incorrect_client_credentials', 'app credentials'],
    ['redirect_uri_mismatch', 'app callback'],
    ['private provider detail', 'declined authorization'],
    ['', 'unusable token'],
  ];
  for (const outcome of ['en', 'pt-br', 'exchangeRedirect', 'writeRedirect', ...failures, 'forbidden', 'unexpected', 'offline']) {
    const { state, challenge, cookie } = await authorize(outcome === 'pt-br' ? 'pt-br' : 'en');
    const requests = [];

    /** Record each request in order, then return an isolated token or write response, or simulate a failed exchange. */
    async function send(url, init) {
      requests.push(new Request(url, init));
      if ((requests.length === 1 && outcome === 'exchangeRedirect')
          || (requests.length === 2 && outcome === 'writeRedirect')) {
        return Response.redirect('https://example.invalid/private', 307);
      }
      if (outcome === 'offline') throw new Error('private transport detail');
      if (Array.isArray(outcome)) return Response.json({ error: outcome[0], access_token: 'invalid token' });
      if (requests.length === 1) return Response.json({ access_token: token, token_type: 'bearer' });
      const status = outcome === 'forbidden' ? 403 : outcome === 'unexpected' ? 200 : 204;
      return new Response(null, { status });
    }

    const request = new Request(endpoint + '?code=' + code + '&state=' + state, { headers: { Cookie: cookie } });
    const response = await handleStar(request, { ...env, STAR_CLIENT_SECRET: ' ' + env.STAR_CLIENT_SECRET + '\n' }, send);
    const success = outcome === 'en' || outcome === 'pt-br';
    assert.equal(response.status, success ? 200 : 502, outcome);
    assert.match(response.headers.get('Cache-Control'), /no-store/);
    assert.equal(response.headers.get('Referrer-Policy'), 'no-referrer');
    assert.match(response.headers.get('Set-Cookie'), /Max-Age=0/);
    const body = await response.text();
    if (success) assert.match(body, outcome === 'pt-br' ? /lang="pt-BR"/i : /lang="en"/);
    const visible = body + JSON.stringify([...response.headers]);
    for (const value of [token, code, state, env.STAR_CLIENT_SECRET, 'private transport detail']) {
      assert.ok(!visible.includes(value));
    }

    const rejected = Array.isArray(outcome) || outcome === 'exchangeRedirect';
    assert.equal(requests.length, rejected || outcome === 'offline' ? 1 : 2);
    for (const sent of requests) assert.equal(sent.redirect, 'manual');
    assert.ok(!visible.includes('example.invalid'));
    assert.ok(!visible.includes('private provider detail'));
    if (Array.isArray(outcome)) assert.ok(body.includes(outcome[1]));
    if (outcome === 'exchangeRedirect') assert.match(body, /Authorization failed/);
    if (outcome === 'forbidden') assert.match(body, /denied access/);
    if (outcome === 'offline') assert.match(body, /before retrying/);
    if (outcome === 'writeRedirect' || outcome === 'unexpected') assert.match(body, /did not confirm/);
    const [exchange, write] = requests;
    assert.equal(exchange.url, 'https://github.com/login/oauth/access_token');
    assert.equal(exchange.method, 'POST');
    assert.equal(exchange.headers.get('Content-Type'), 'application/x-www-form-urlencoded');
    const fields = Object.fromEntries(await exchange.formData());
    assert.equal(fields.client_secret, env.STAR_CLIENT_SECRET);
    assert.deepEqual(Object.keys(fields).sort(), ['client_id', 'client_secret', 'code', 'code_verifier', 'redirect_uri']);
    assert.equal(fields.code, code);
    assert.equal(fields.redirect_uri, endpoint);
    assert.equal(createHash('sha256').update(fields.code_verifier).digest('base64url'), challenge);
    assert.ok(!visible.includes(fields.code_verifier));
    if (write) {
      assert.equal(write.url, 'https://api.github.com/user/starred/BrenoFariasdaSilva/DDoS-Detector');
      assert.equal(write.method, 'PUT');
      assert.equal(write.headers.get('Authorization'), 'Bearer ' + token);
    }
  }
}
test('star completion binds PKCE, keeps credentials private and requires GitHub 204', complete);
