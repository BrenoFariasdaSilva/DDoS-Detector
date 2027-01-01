/** Exercise packaging against private disposable directories without starting a server. */
import './star.test.js';
import { gzipSync } from 'node:zlib';
import { checks } from './checks.js';
import { evaluation } from './evaluation.js';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';
import { existsSync, cpSync, mkdtempSync, mkdirSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { view, difference, explanation } from './public/contrast.js';
import { digest, file, observations, revision, score } from './fixture.js';
import { build, inventory } from './build.js';

/** Compare independent builds and check that the emitted smoke document is usable. */
function reproducible() {
  const root = mkdtempSync(join(tmpdir(), 'site-'));
  try {
    const first = join(root, 'first');
    const hashes = build('public', first);
    assert.deepEqual(build('public', join(root, 'second')), hashes);
    assert.deepEqual(inventory(first), Object.keys(hashes));
    discovery(first, Object.keys(hashes));
    const english = readFileSync(join(first, 'en/index.html'), 'utf8');
    assert.equal(readFileSync(join(first, 'index.html'), 'utf8'), english);
    for (const lang of ['en', 'pt-BR']) {
      const html = readFileSync(join(first, lang.toLowerCase(), 'index.html'), 'utf8');
      assert.ok(html.includes(`<html lang="${lang}">`));
      assert.match(html, /DDoS-Detector/);
      const tour = html.split('id="dashboard"')[1].split('</section>')[0];
      assert.ok(tour.includes('item_0012'));
      assert.ok(tour.includes('DASHBOARDS.md#setup'));
      assert.match(tour, /Recovery.*JSON metadata[\s\S]*Ablation Studies → All datasets.*Report.*Pagination\/ablation/);
      assert.match(tour, lang === 'en' ? /101–200/ : /101 a 200/);
      assert.match(tour, lang === 'en' ? /50,001 artificial/ : /50\.001 linhas artificiais/);
      assert.doesNotMatch(tour, /localhost|127\.0\.0\.1|iframe/i);
      const training = html.split('id="training"')[1];
      assert.equal(training.match(/make demo PYTHON_CMD=/g).length, 3);
      assert.ok(training.includes('ARGS="--demo-profile wine"'));
      assert.ok(training.includes('make demo-recovery PYTHON_CMD="$DEMO/bin/python"'));
      assert.match(training, /completed=2, preserved=1, repeated=0/);
      assert.match(training, lang === 'en' ? /16 test rows.*0\.75/ : /16 no teste.*0,75/);
      assert.match(html, /href="#local"/);
      assert.match(html, lang === 'en' ? /First shell · online/ : /Primeiro terminal · online/);
      assert.match(html, /--offline --demo-assets/);
      const sequence = ['make demo-bootstrap PYTHON_CMD=python3.12', 'DEMO="/path/from/environment"',
        'test -x "$DEMO/bin/python" &amp;&amp;', 'export PLAYWRIGHT_BROWSERS_PATH="$DEMO/browsers"',
        'scratch="$(mktemp -d)" &amp;&amp;',
        'HOME="$(cd "$scratch" &amp;&amp; pwd -P)" &amp;&amp;', 'export HOME &amp;&amp;', 'make demo-analysis PYTHON_CMD="$DEMO/bin/python"', 'verified.json'];
      let previous = -1;
      for (const token of sequence) {
        assert.ok(html.indexOf(token) > previous, token);
        previous = html.indexOf(token);
      }
      assert.match(html, lang === 'en'
        ? /SHAP or LIME on test rows for models trained without augmentation/
        : /SHAP ou LIME no teste de modelos treinados sem ampliação/);
      for (const node of ['converter', 'preprocess', 'featurescripts', 'augment', 'train', 'resource', 'xai']) {
        assert.ok(html.includes('https://brenofariasdasilva.github.io/DDoS-Detector/#focus=' + node + '"'));
      }
      assert.match(html, lang === 'en' ? /Augmented runs skip/ : /Execuções ampliadas ficam fora/);
      assert.match(html, lang === 'en' ? /held-out rows/ : /dados reservados/);
      assert.match(html, lang === 'en' ? /separate saved synthetic example/ : /outro exemplo, salvo e sintético/);
      assert.match(html, /class="break" href="#contrast"/);
      assert.equal(html.match(/<li>/g)?.length >= 4, true);
      assert.match(html, lang === 'en' ? /Grade B means matching evidence is incomplete/ : /Grau B indica dados de pareamento incompletos/);
      assert.match(html, lang === 'en' ? /Without a plan, coverage is unknown/ : /Sem plano, a cobertura é desconhecida/);
      assert.equal(revision, '9ccd8334b3443df8429e9b26b20d44ffd8f94d6c');
      const source = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/' + revision;
      for (const line of [2, 3, 4]) {
        const link = source + '/examples/demo-analysis/' + file + '?plain=1#L' + line;
        assert.equal(html.split(`href="${link}">R${line - 1}</a>`).length, 3);
      }
      assert.match(html, /<td>100<\/td><td>40<\/td>/);
      assert.match(html, /<td>137<\/td><td>40<\/td>/);
      assert.ok(html.includes(lang === 'en' ? '0.625' : '0,625'));
      assert.ok(html.includes(lang === 'en' ? '>Missing<' : '>Ausente<'));
      assert.match(html, /href="#overview"/);
      assert.ok(html.includes(lang === 'en' ? 'Run locally' : 'Executar localmente'));
      for (const [, asset] of html.matchAll(/src="\/([^"]+)"/g)) assert.ok(Object.hasOwn(hashes, asset));
    }
    assert.throws(build.bind(null, 'public', first), { code: 'EEXIST' });
  } finally {
    rmSync(root, { recursive: true });
  }
}

/** Reject private material, sourcemaps, links outside the source tree and redirected build destinations. */
function isolated() {
  const root = mkdtempSync(join(tmpdir(), 'site-'));
  try {
    const out = join(root, 'out');
    const external = join(root, 'research');
    writeFileSync(external, 'excluded');
    for (const name of ['.env', 'data.csv', 'index.js.map', '_worker.js', 'functions']) {
      const dir = join(root, 'input-' + name);
      cpSync('public', dir, { recursive: true });
      writeFileSync(join(dir, name), '');
      assert.throws(build.bind(null, dir, out), /Unexpected public inventory/);
    }
    const linked = join(root, 'linked');
    mkdirSync(linked);
    symlinkSync('../research', join(linked, 'index.html'));
    assert.throws(build.bind(null, linked, out), /Unsupported entry/);
    symlinkSync('linked', out);
    assert.throws(build.bind(null, 'public', out), { code: 'EEXIST' });
    assert.equal(readFileSync(external, 'utf8'), 'excluded');
  } finally {
    rmSync(root, { recursive: true });
  }
}

/** Prove both help aliases and rejected arguments leave an otherwise buildable checkout untouched. */
function offlineHelp() {
  const root = mkdtempSync(join(tmpdir(), 'site-help-'));
  const script = fileURLToPath(new URL('./build.js', import.meta.url));
  const usage = 'From website/: node build.js [-h | --help]. Without arguments, build the site. Copy reviewed public files to a new dist/ and print SHA-256 hashes. Existing dist/ or unexpected files fail the build. Optional CF_PAGES_COMMIT_SHA adds revision.txt with the 40 lowercase hexadecimal Git commit. Omit it for an unmarked local build. Invalid values fail before writing.';
  try {
    cpSync('public', join(root, 'public'), { recursive: true });
    const sentinel = join(root, 'public/site.css');
    writeFileSync(sentinel, 'sentinel');
    for (const args of [['-h'], ['--help'], ['--unknown'], ['build', '-h'], ['--help', 'build']]) {
      const help = args.length === 1 && args[0] !== '--unknown';
      const run = spawnSync(process.execPath, [script, ...args], { cwd: root, encoding: 'utf8' });
      assert.equal(run.status, help ? 0 : 2);
      assert.equal(run.stdout.trim(), help ? usage : '');
      assert.equal(run.stderr.trim(), help ? '' : 'Expected no arguments or --help.');
      assert.deepEqual(readdirSync(root), ['public']);
      assert.equal(readFileSync(sentinel, 'utf8'), 'sentinel');
    }
  } finally {
    rmSync(root, { recursive: true });
  }
}

test('help is offline and invalid options fail before packaging', offlineHelp);
test('repeatable public artifact', reproducible);
test('deployment boundary', isolated);

/** Pin the recorded rows and distinguish unreported scores from zero and malformed input. */
function evidence() {
  const pair = observations();
  assert.deepEqual(pair, [
    { id: 'original', ratio: 0, train: 100, test: 40, accuracy: 0.5, f1: 0.5, lines: [2, 4] },
    { id: 'augmented', ratio: 0.37, train: 137, test: 40, accuracy: 0.625, f1: null, lines: [3] },
  ]);
  assert.equal(score('0'), 0);
  assert.equal(score(''), null);
  for (const invalid of ['NaN', '-1', '1.1', ' ']) assert.throws(score.bind(null, invalid), /Invalid/);
  assert.throws(observations.bind(null, 'changed schema'), /drift/);
  // A standalone website copy verifies the embedded snapshot. The full checkout also verifies its source.
  const root = '../examples/demo-analysis';
  if (process.env.GITHUB_ACTIONS === 'true' || existsSync('../examples')) {
    const manifest = JSON.parse(readFileSync(join(root, 'manifest.json'), 'utf8'));
    assert.equal(manifest.schema, 'demo-results-v1');
    assert.equal(manifest.dataset, 'Synthetic');
    assert.deepEqual(manifest.files, { [file]: digest });
    assert.deepEqual(manifest.expected, {
      records: 3, observations: 2, duplicates: 1, effects: 1, missing_weighted_f1: 1,
    });
    const raw = readFileSync(join(root, file), 'utf8');
    assert.deepEqual(observations(raw), pair);
    assert.throws(observations.bind(null, raw.replace('0.625', '0.624')), /drift/);
  }
}

test('verified synthetic fixture and score boundaries', evidence);

/** Check unit conversion, direction, missingness, exclusions and safe restoration of shared state. */
function contrast() {
  const pair = observations();
  const state = view(new URLSearchParams('metric=f1&metric=accuracy&exclude=bad&row=https://invalid.invalid'));
  assert.deepEqual(state, { metric: 'accuracy', exclude: 'none', row: 'augmented' });
  assert.equal(difference(pair, state), 0.125);
  assert.equal(explanation(pair, state, false), '+0.125 · +12.5 percentage points');
  assert.equal(explanation(pair, state, true), '+0,125 · +12,5 pontos percentuais');
  assert.equal(difference([], state), null);
  assert.equal(difference([...pair].reverse(), state), null);
  for (const exclude of ['original', 'augmented']) assert.equal(difference(pair, { ...state, exclude }), null);
  const f1 = { ...state, metric: 'f1' };
  assert.equal(difference(pair, f1), null);
  pair[1].f1 = 0;
  assert.equal(difference(pair, f1), -0.5);
}

test('signed accuracy and unsupported contrasts', contrast);

/** Require a unique entry for each source check, with the corresponding issue, PR, test and scope. */
function matrix() {
  const file = '../docs/reviewer-quickstart.md';
  const lines = existsSync(file) ? readFileSync(file, 'utf8').split('\n') : [];
  assert.equal(checks.length, 27);
  const phases = new Set();
  for (const [i, row] of checks.entries()) {
    const [item, phase, issue, pull, testFile, platform, check, limit, action, boundary] = row;
    assert.equal(item, i + 1);
    phases.add(phase);
    assert.ok(action && boundary);
    if (lines.length) {
      const link = 'https://github.com/BrenoFariasdaSilva/DDoS-Detector';
      const ids = `[#${issue}](${link}/issues/${issue}) | [#${pull}](${link}/pull/${pull})`;
      const test = `[${testFile.slice(5, -3)}](../tests/${testFile})`;
      assert.ok(lines.includes(`| ${item} | ${phase} | ${ids} | ${check} | ${test} | ${platform} | ${limit} |`), String(item));
      assert.ok(existsSync('../tests/' + testFile));
    }
    for (const pt of [true, false]) {
      const html = evaluation(pt);
      assert.equal(html.split(`data-item="${item}"`).length, 2);
      assert.ok(html.includes(pt ? action : check));
      assert.ok(html.includes(pt ? boundary : limit));
      assert.ok(html.includes('tests/test_detached_launch.py#L355-L374'));
      assert.ok(html.includes(pt ? 'segunda execução' : 'second worker launch'));
      assert.match(html, /b44a3b01.*[\s\S]*ff33157b/);
    }
  }
  assert.equal(phases.size, 17);
}
test('project reviewer matrix', matrix);

import { record, provenance } from './record.js';

/** Keep a static citation path while rejecting unaudited fields and mixed snapshot rows. */
function publications() {
  for (const pt of [true, false]) {
    const html = provenance(pt, 'https://unavailable.invalid/');
    assert.match(html, /911670c2[\s\S]*175d3e3c/);
    assert.ok(html.includes('https://unavailable.invalid/'));
    assert.ok(html.includes('10.5281/zenodo.25498106'));
    assert.ok(html.includes('10.5281/zenodo.25498105'));
    assert.doesNotMatch(html, /0[.,](898812|908844|910113|896183)/);
    for (const patch of [
      { version: record.concept }, { dataset: 'Wine' }, { checked: '2026-12-01' },
      { paper: undefined }, { first: record.fileOne }, { url: 'https://example.org' },
      { run: 2, augmentation: 0, weightedF1: 0.898812, accuracy: 0.908844 },
      { run: 1, augmentation: 25, weightedF1: 0.896183, accuracy: 0.910113 },
      { run: 2, augmentation: 0, weightedF1: 0.898812, accuracy: 0.910113 },
      { run: 1, augmentation: 25, weightedF1: 0.910113, accuracy: 0.896183 },
    ]) {
      assert.throws(provenance.bind(null, pt, '', { ...record, ...patch }), /Unreviewed/);
    }
  }
}
test('publication boundaries', publications);

/** Enforce discovery, local link integrity and conservative gzip budgets on each localized build. */
function discovery(root, paths) {
  const headers = readFileSync(join(root, '_headers'), 'utf8');
  assert.ok(headers.includes("default-src 'none'"));
  assert.ok(headers.includes("frame-ancestors 'none'"));
  assert.deepEqual(JSON.parse(readFileSync(join(root, '_routes.json'), 'utf8')), { version: 1, include: ['/api/star'], exclude: [] });
  assert.ok(headers.includes("form-action 'self' https://github.com; connect-src https://api.github.com;"));
  assert.doesNotMatch(headers, /unsafe-|noindex/);
  const missing = readFileSync(join(root, '404.html'), 'utf8');
  assert.match(missing, /noindex/);
  assert.match(missing, /href="\/en\/".*[\s\S]*href="\/pt-br\/"/);
  const image = readFileSync(join(root, 'social.png'));
  assert.equal(image.readUInt32BE(16), 1200);
  assert.equal(image.readUInt32BE(20), 630);
  const styles = readFileSync(join(root, 'site.css'), 'utf8');
  const navigation = readFileSync(join(root, 'navigation.js'), 'utf8');
  for (const property of ['--reading', '--depth', '--entry']) {
    assert.ok(navigation.includes(`setProperty('${property}'`));
    assert.ok(styles.includes(`var(${property}, 0)`));
  }
  assert.ok(styles.includes(':root header::after'));
  assert.doesNotMatch(navigation, /addEventListener\(['"](wheel|touchmove)['"]/);
  let scripts = 0;
  let assets = 0;
  for (const path of paths) {
    const data = readFileSync(join(root, path));
    if (path.endsWith('.js')) scripts += gzipSync(data).length;
    if (!path.endsWith('.html')) assets += path.endsWith('.png') ? data.length : gzipSync(data).length;
  }
  assert.ok(scripts <= 60 * 1024, 'Script budget exceeded');
  const titles = new Set();
  const descriptions = new Set();
  for (const route of ['en', 'pt-br']) {
    const html = readFileSync(join(root, route, 'index.html'), 'utf8');
    assert.ok(assets + gzipSync(html).length <= 500 * 1024, 'Page budget exceeded');
    titles.add(html.match(/<title>([^<]+)<\/title>/)[1]);
    descriptions.add(html.match(/name="description" content="([^"]+)"/)[1]);
    assert.match(html, /rel="icon" href="\/mark.svg"/);
    const header = html.split('<header>')[1].split('</header>')[0];
    assert.match(header, /class="brand"[^>]*><img[^>]*>DDoS-Detector<\/a>/);
    assert.equal(header.split('id="star-count"').length, 2);
    assert.ok(header.includes('action="/api/star"'));
    assert.match(header, /method="post"/i);
    assert.ok(header.includes('name="lang" value="' + route + '"'));
    assert.ok(html.includes('src="/stars.js"'));
    assert.ok(header.includes('class="star" href="https://github.com/BrenoFariasdaSilva/DDoS-Detector" target="_blank" rel="noopener noreferrer"'));
    assert.match(header, route === 'en' ? /Star on GitHub.*Choose Star/ : /Dar estrela no GitHub.*Escolha Star/);
    assert.match(html, /id="theme" aria-label=/);
    assert.match(html, /id="map"/);
    for (const key of ["traffic", "wine", "sensors"]) assert.ok(html.includes(`for="${key}"`));
    assert.equal(html.match(/class="shelf"/g).length, 7);
    for (const method of ["LightGBM", "Nearest Centroid", "PCA", "CTGAN", "xai_agreement"]) assert.ok(html.includes(method));
    const identifiers = [...html.matchAll(/ id="([^"]+)"/g)];
    const names = new Set();
    for (const [, id] of identifiers) names.add(id);
    assert.equal(names.size, identifiers.length, "Every document ID must be unique");
    assert.match(html, /id="route-original" name="path" checked/);
    assert.match(html, /id="route-synthetic" name="path"/);
    assert.match(html, /href="#map"/);
    for (const stage of ["plan", "eval"]) assert.ok(html.includes("#focus=" + stage + "\""));
    assert.match(html, /class="photon"/);
    assert.match(html, /Breno Farias da Silva/);
    assert.doesNotMatch(html, /id="motion"/);
    assert.ok(header.includes('<details class="language" name="header-menu">'));
    const name = route === 'en' ? 'English' : 'Português';
    const code = route === 'en' ? 'EN' : 'PT';
    assert.ok(header.includes(`class="locale-name">${name}</span>`));
    assert.ok(header.includes(`class="locale-code">${code}</span>`));
    assert.ok(header.includes(`aria-label="${code} · ${route === 'en' ? 'Language' : 'Idioma'}, ${name}"`));
    assert.ok(header.includes('<summary aria-label="Menu">'));
    assert.ok(header.includes('id="locale"'));
    assert.ok(html.includes('class="back-top" href="#top"'));
    assert.ok(styles.includes('.back-top {\n  position: fixed'));
    for (const file of ['motion.js', 'navigation.js', 'trace.js']) {
      assert.doesNotMatch(readFileSync(join(root, file), 'utf8'), /#motion|dataset\.reduce|Item\(['"]reduce/);
    }
    const origin = 'https://ddos-detector.pages.dev';
    const url = origin + '/' + route + '/';
    if (existsSync('../.github/workflows/website.yml')) {
      const header = readFileSync('../README.md', 'utf8').split('</div>')[0];
      assert.ok(header.includes(`**[Official website](${origin}/)**`));
      assert.ok(header.includes('.assets/Images/ddos-detector.svg'));
    }
    assert.equal(html.split('rel="canonical"').length, 2);
    assert.ok(html.includes(`rel="canonical" href="${url}"`));
    assert.ok(html.includes(`property="og:url" content="${url}"`));
    const description = route === 'en' ? 'Traces cross three panels' : 'Traços atravessam três painéis';
    for (const key of ['og:image:alt', 'twitter:image:alt']) {
      const entry = html.split(key + '" content="')[1];
      assert.ok(entry && entry.split('"')[0].includes(description));
    }
    assert.ok(html.includes(`property="og:image" content="${origin}/social.png"`));
    assert.ok(html.includes(`hreflang="en" href="${origin}/en/"`));
    assert.ok(html.includes(`hreflang="pt-BR" href="${origin}/pt-br/"`));
    assert.doesNotMatch(html, / style=|src="https?:/);
    const sitemap = readFileSync(join(root, 'sitemap.xml'), 'utf8');
    assert.equal(sitemap.split('<loc>').length, 3);
    assert.ok(sitemap.includes(`<loc>${url}</loc>`));
    for (const [, target] of html.matchAll(/href="([^"]+)"/g)) {
      if (target.startsWith('#')) assert.ok(html.includes('id="' + target.slice(1) + '"'), target);
      else if (target.startsWith('/')) assert.ok(paths.includes(target.slice(1) + (target.endsWith('/') ? 'index.html' : '')), target);
      else assert.ok(target.startsWith('https://'), target);
    }
    assert.match(html, route === 'en' ? /saved synthetic example, compare machine learning metrics/ : /sintético salvo, compare métricas/);
    const markers = [...html.matchAll(/data-accuracy="([\d.]+)"/g)];
    assert.equal(markers.length, 2);
    assert.equal(markers[0][1], '0.5');
    assert.equal(markers[1][1], '0.625');
    for (const [, score] of markers) {
      assert.ok(styles.includes(`[data-accuracy="${score}"] .axis i { left: ${Number(score) * 100}% }`));
    }
  }
  assert.equal(titles.size, 2);
  assert.equal(descriptions.size, 2);
}

import { smoke } from './smoke.js';

/** Supply anonymous static responses without the network, then change one input at a time. */
async function deployment() {
  const revision = 'a'.repeat(40);
  const origin = 'https://example.pages.dev';
  const root = mkdtempSync(join(tmpdir(), 'site-release-'));
  const output = join(root, 'dist');
  let fault;
  const seen = new Set();

  /** Read the requested fixture bytes with the local policy and inject only the selected failure. */
  function serve(url, options) {
    assert.equal(url.origin, origin);
    assert.equal(options.credentials, 'omit');
    assert.equal(options.redirect, 'error');
    seen.add(url.pathname);
    const path = url.pathname + (url.pathname.endsWith('/') ? 'index.html' : '');
    const missing = ['/missing/nested-page', '/_headers', '/build.js'].includes(path) || fault === path;
    const file = missing ? '404.html' : path.slice(1);
    const headers = {
      'Content-Type': { html: 'text/html', js: 'text/javascript', css: 'text/css',
        png: 'image/png', svg: 'image/svg+xml', xml: 'application/xml', txt: 'text/plain' }[file.split('.').pop()],
      'Content-Security-Policy': fault === 'policy'
        ? "default-src 'none'; frame-ancestors 'none'"
        : readFileSync(join(output, '_headers'), 'utf8').match(/Content-Security-Policy: (.+)/)[1],
      'X-Content-Type-Options': 'nosniff',
    };
    return new Response(readFileSync(join(output, file)), { headers, status: missing ? 404 : 200 });
  }
  try {
    assert.throws(build.bind(null, 'public', output, 'invalid'), /Invalid source revision/);
    assert.ok(!existsSync(output));
    build('public', output, revision);
    for (const target of ['http://example.pages.dev', origin + '/path', origin + '.invalid',
      'https://user@example.pages.dev', origin + '?token=x', 'http://127.0.0.1:0']) {
      await assert.rejects(smoke(target, revision, serve), /Invalid origin/);
    }
    await assert.rejects(smoke(origin, 'main', serve), /Invalid revision/);
    assert.equal(seen.size, 0);
    await smoke(origin, revision, serve);
    for (const route of ['/', '/en/', '/pt-br/', '/revision.txt', '/social.png', '/_headers']) assert.ok(seen.has(route));
    await assert.rejects(smoke(origin, 'b'.repeat(40), serve), /revision\.txt/);
    fault = 'policy';
    await assert.rejects(smoke(origin, revision, serve), /Unexpected response/);
    fault = '/pt-br/index.html';
    await assert.rejects(smoke(origin, revision, serve), /pt-br/);
    const script = fileURLToPath(new URL('./smoke.js', import.meta.url));
    const usage = `From website/ with Node 24.22.3, run node smoke.js ORIGIN REVISION
or node smoke.js -h or --help for offline help. Supply both positional strings once, in order.
ORIGIN is a trusted HTTPS project or deployment origin under pages.dev, or http://127.0.0.1:PORT
for a private rehearsal (1–65535). No paths except /, queries, fragments, credentials or redirects.
REVISION is the expected full Git SHA, 40 lowercase hexadecimal characters. Use the matching checkout.
Example for a local server on port 8080: node smoke.js http://127.0.0.1:8080 "$(git rev-parse HEAD)"
No defaults or environment overrides. Builds temporary files, removes them, then checks public routes
with anonymous GETs (15 s per request). Prints the revision on success. Errors exit nonzero.`;
    const sentinel = join(root, 'public');
    writeFileSync(sentinel, 'untouched');
    for (const args of [['--help'], ['-h'], [], [origin], ['--bad'], [origin, revision, '--help'],
      ['-h', origin, revision], [origin, '--help'], ['--help', revision]]) {
      const help = args.length === 1 && ['-h', '--help'].includes(args[0]);
      const run = spawnSync(process.execPath, [script, ...args], { cwd: root, encoding: 'utf8' });
      assert.equal(run.status, help ? 0 : args.length === 2 ? 1 : 2);
      assert.equal(run.stdout, help ? usage + '\n' : '');
      const error = args[0] === origin ? 'Invalid revision' : 'Invalid origin';
      assert.equal(run.stderr, help ? '' : (args.length === 2 ? error : usage) + '\n');
      assert.equal(readFileSync(sentinel, 'utf8'), 'untouched');
      assert.deepEqual(readdirSync(root), ['dist', 'public']);
    }
  } finally {
    rmSync(root, { recursive: true });
  }
}
test('anonymous deployment identity and missing routes', deployment);

import { page } from './page.js';
import { revision as demoRevision } from './replay.js';

/** Check the two reading paths against the pinned actual-by-predicted Wine matrix and synthetic boundaries. */
function researchJourney() {
  for (const pt of [false, true]) {
    const html = page(pt);
    const matrix = html.split('id="wine-run"')[1].split('</section>')[0];
    assert.match(html, /class="primary" href="#wine-run"/);
    assert.ok(html.indexOf('id="wine-run"') < html.indexOf('id="results"'));
    assert.ok(matrix.includes('/' + demoRevision + '/examples/wine/README.md#expected-values-and-limits'));
    assert.ok(matrix.includes('href="#wine-command"'));
    assert.ok(matrix.includes(pt ? '0,977819' : '0.977819'));
    assert.match(matrix, /133 \/ 45/);
    assert.match(matrix, /id="class-2" name="cultivar" checked/);
    const counts = [];
    for (const [, count] of matrix.matchAll(/<strong>(\d+)<\/strong>/g)) counts.push(Number(count));
    assert.deepEqual(counts, [15, 0, 0, 1, 17, 0, 0, 0, 12]);
    const outputs = html.split('class="outcomes">')[1].split('</g>')[0];
    assert.equal(outputs.match(/<circle /g).length, 44);
    assert.equal(outputs.match(/class="error"/g).length, 1);
    assert.match(outputs, /C1 · 16[\s\S]*C2 · 17[\s\S]*C3 · 12/);
    const chapters = html.split('class="chapters"')[1].split('</nav>')[0];
    for (const id of ['top', 'wine-run', 'map', 'trace', 'methods', 'guides', 'training', 'dashboard', 'evaluation']) {
      assert.ok(chapters.includes('href="#' + id + '"'));
    }
    assert.equal(html.match(/<details class="volume">/g).length, 8);
    assert.equal(html.match(/<details class="shelf"/g).length, 7);
    assert.equal(html.match(/name="station"/g).length, 5);
    assert.ok(html.indexOf('id="contrast"') < html.indexOf('class="row-question"'));
    assert.match(html, /item_00129[\s\S]*item_00120/);
    assert.ok(html.includes('/' + demoRevision + '/CITATION.cff'));
  }
}
test('Wine reference, optional guides and independent comparison', researchJourney);
