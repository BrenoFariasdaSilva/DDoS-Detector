/** Build a new, explicitly enumerated static tree without reading the research checkout. */
import { createHash } from 'node:crypto';
import { lstatSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

import { missing, origin, page } from './page.js';

export const policy = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; base-uri 'none'; form-action 'self' https://github.com; connect-src https://api.github.com; frame-ancestors 'none'";
const files = ['contrast.js', 'copy.js', 'effect.png', 'evidence.css', 'interaction.css', 'lab.js', 'mark.svg', 'motion.js', 'navigation.js', 'records.png', 'routes.css', 'site.css', 'social.png', 'stars.js', 'studio.css', 'trace.js'];

/** Return sorted relative file names under a real directory. Reject links and special files before reading their contents. */
export function inventory(root, prefix = '') {
  if (!lstatSync(root).isDirectory()) throw new Error('Expected a directory: ' + root);
  const names = [];
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    const name = prefix + entry.name;
    if (entry.isDirectory()) names.push(...inventory(join(root, entry.name), name + '/'));
    else if (entry.isFile()) names.push(name);
    else throw new Error('Unsupported entry: ' + name);
  }
  return names.sort();
}

/** Write reviewed files to a fresh destination and return SHA-256 digests by route. Use an optional lowercase 40-hex Git revision for revision.txt. Reject malformed revisions before writing. */
export function build(source, destination, revision) {
  if (revision !== undefined && !/^[0-9a-f]{40}$/.test(revision)) throw new Error('Invalid source revision');
  const names = inventory(source);
  if (JSON.stringify(names) !== JSON.stringify(files)) throw new Error('Unexpected public inventory: ' + names);
  const documents = new Map([
    ['404.html', missing],
    ['_routes.json', JSON.stringify({ version: 1, include: ['/api/star'], exclude: [] })],
    ['_headers', `/*
  Content-Security-Policy: ${policy}
  X-Content-Type-Options: nosniff
  Referrer-Policy: strict-origin-when-cross-origin
  Permissions-Policy: camera=(), microphone=(), geolocation=()
  Cache-Control: public, max-age=0, must-revalidate
`],
    ['sitemap.xml', `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>${origin}/en/</loc></url>
  <url><loc>${origin}/pt-br/</loc></url>
</urlset>
`],
    ['index.html', page(false)],
    ['en/index.html', page(false)],
    ['pt-br/index.html', page(true)],
  ]);
  if (revision !== undefined) documents.set('revision.txt', revision + '\n');
  const hashes = {};
  mkdirSync(destination);
  for (const name of [...names, ...documents.keys()].sort()) {
    const bytes = documents.has(name) ? Buffer.from(documents.get(name)) : readFileSync(join(source, name));
    if (/(?:sourceMappingURL=|file:\/\/|\/(?:Users|private\/tmp|home)\/)/i.test(bytes.toString())) {
      throw new Error('Private path or source map in ' + name);
    }
    const output = join(destination, name);
    mkdirSync(dirname(output), { recursive: true });
    writeFileSync(output, bytes, { flag: 'wx' });
    hashes[name] = createHash('sha256').update(bytes).digest('hex');
  }
  return hashes;
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  if (args.length === 0) console.log(JSON.stringify(build('public', 'dist', process.env.CF_PAGES_COMMIT_SHA)));
  else if (args.length === 1 && ['-h', '--help'].includes(args[0])) {
    console.log('From website/: node build.js [-h | --help]. Without arguments, build the site. Copy reviewed public files to a new dist/ and print SHA-256 hashes. Existing dist/ or unexpected files fail the build. Optional CF_PAGES_COMMIT_SHA adds revision.txt with the 40 lowercase hexadecimal Git commit. Omit it for an unmarked local build. Invalid values fail before writing.');
  } else {
    console.error('Expected no arguments or --help.');
    process.exitCode = 2;
  }
}
