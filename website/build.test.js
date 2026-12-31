/** Exercise packaging against private disposable directories without starting a server. */
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';
import { cpSync, mkdtempSync, mkdirSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { build, inventory } from './build.js';

/** Compare independent builds and check that the emitted smoke document is usable. */
function reproducible() {
  const root = mkdtempSync(join(tmpdir(), 'site-'));
  try {
    const first = join(root, 'first');
    const hashes = build('public', first);
    assert.deepEqual(build('public', join(root, 'second')), hashes);
    assert.deepEqual(inventory(first), Object.keys(hashes));
    const english = readFileSync(join(first, 'en/index.html'), 'utf8');
    assert.equal(readFileSync(join(first, 'index.html'), 'utf8'), english);
    for (const lang of ['en', 'pt-BR']) {
      const html = readFileSync(join(first, lang.toLowerCase(), 'index.html'), 'utf8');
      assert.ok(html.includes(`<html lang="${lang}">`));
      assert.match(html, /DDoS-Detector/);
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
  const usage = 'From website/: node build.js [-h | --help]. Without arguments, build the site. Copy reviewed public files to a new dist/ and print SHA-256 hashes. Existing dist/ or unexpected files fail the build.';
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
