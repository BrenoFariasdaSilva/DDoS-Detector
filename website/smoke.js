/** Compare anonymous Pages responses with a fresh build, without following redirects or sending credentials. */
import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { build, policy } from './build.js';

const usage = `From website/ with Node 24.22.3, run node smoke.js ORIGIN REVISION
or node smoke.js -h or --help for offline help. Supply both positional strings once, in order.
ORIGIN is a trusted HTTPS project or deployment origin under pages.dev, or http://127.0.0.1:PORT
for a private rehearsal (1–65535). No paths except /, queries, fragments, credentials or redirects.
REVISION is the expected full Git SHA, 40 lowercase hexadecimal characters. Use the matching checkout.
Example for a local server on port 8080: node smoke.js http://127.0.0.1:8080 "$(git rev-parse HEAD)"
No defaults or environment overrides. Builds temporary files, removes them, then checks public routes
with anonymous GETs (15 s per request). Prints the revision on success. Errors exit nonzero.`;

/** Hash a bounded decoded body. Cancel a response exceeding one MiB before comparing its digest. */
async function digest(response) {
  const hash = createHash('sha256');
  let size = 0;
  for await (const bytes of response.body) {
    size += bytes.length;
    if (size > 1024 * 1024) throw new Error('Oversized response');
    hash.update(bytes);
  }
  return hash.digest('hex');
}

/** Compare a trusted origin with the local public subtree at revision. Throw on the first failed route. */
export async function smoke(origin, revision, request = fetch) {
  const remote = /^https:\/\/(?:[a-z0-9-]+\.){1,2}pages\.dev\/?$/;
  const local = /^http:\/\/127\.0\.0\.1:[1-9]\d{0,4}\/?$/;
  if (!remote.test(origin) && !local.test(origin)) throw new Error('Invalid origin');
  const base = new URL(origin);
  if (!/^[0-9a-f]{40}$/.test(revision)) throw new Error('Invalid revision');
  const root = mkdtempSync(join(tmpdir(), 'site-verify-'));
  let hashes;
  try {
    hashes = build('public', join(root, 'output'), revision);
  } finally {
    rmSync(root, { recursive: true });
  }
  const routes = new Map([['/revision.txt', 'revision.txt']]);
  for (const name of Object.keys(hashes)) {
    if (name === '_headers' || name === '_routes.json' || name === '404.html') continue;
    routes.set('/' + name.replace(/(^|\/)index\.html$/, '$1'), name);
  }
  for (const path of ['/missing/nested-page', '/_headers', '/build.js']) routes.set(path, '404.html');
  for (const [path, name] of routes) {
    const response = await request(new URL(path, base), {
      redirect: 'error', credentials: 'omit', signal: AbortSignal.timeout(15000),
    });
    const actualPolicy = response.headers.get('content-security-policy') ?? '';
    const type = response.headers.get('content-type')?.split(';')[0].trim();
    const expected = { html: 'text/html', css: 'text/css', png: 'image/png',
      svg: 'image/svg+xml', xml: 'application/xml', txt: 'text/plain', js: 'application/javascript' }[name.split('.').pop()];
    if (response.status !== (name === '404.html' ? 404 : 200)
        || (type !== expected && !(name.endsWith('.js') && type === 'text/javascript')
          && !(name.endsWith('.xml') && type === 'text/xml'))
        || response.headers.get('x-content-type-options') !== 'nosniff'
        || actualPolicy !== policy
        || await digest(response) !== hashes[name]) throw new Error('Unexpected response at ' + path);
  }
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  if (args.length === 1 && ['--help', '-h'].includes(args[0])) console.log(usage);
  else if (args.length !== 2) {
    console.error(usage);
    process.exitCode = 2;
  } else {
    try {
      await smoke(args[0], args[1]);
      console.log('Verified ' + args[1]);
    } catch (error) {
      console.error(error.message);
      process.exitCode = 1;
    }
  }
}
