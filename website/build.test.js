/** Exercise packaging against private disposable directories without starting a server. */
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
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
    assert.match(readFileSync(join(first, 'index.html'), 'utf8'), /DDoS-Detector/);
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
      mkdirSync(dir);
      writeFileSync(join(dir, 'index.html'), 'ok');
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

test('repeatable public artifact', reproducible);
test('deployment boundary', isolated);
