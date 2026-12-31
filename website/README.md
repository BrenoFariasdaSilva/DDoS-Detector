# Static research website

Work from a clean copy of this directory with Node 24.22.3 and its bundled npm.
No Python environment, credentials, package downloads or research data are needed.

1. `npm ci --offline --ignore-scripts` verifies the lockfile.
2. `npm test` compares independent builds and checks rejection of unwanted inputs.
   Tests own their temporary directories. They take no arguments.
3. `npm run build` writes a new `dist/` and logs the reviewed paths with SHA-256
   digests. An existing destination fails closed. Move a previous build aside
   before rebuilding. Discard output from failed builds.
4. Serve `dist/` as the root with a local static server bound to loopback.
   Check `/`, `/en/` and `/pt-br/` with scripting enabled and disabled. Only the contents of a
   successful build are eligible for later publication.

Use `npm run build -- --help` or `node build.js -h` for offline usage.
The build takes no parameters or configuration variables. Keep the sorted list
in `build.js` in sync with reviewed regular files in `public/`. Do not place
private material, generated source maps, server code or research data there.
The workflow prints the inventory without publishing anything. The architecture
viewer retains its own independent GitHub Pages workflow.

## Reading experience

The paper layout keeps the figure and actions side by side at desktop size.
In a stacked dark alternative the diagram fell below the main reading path.
The line drawing is original. The mark comes from the project’s
`.assets/Images/ddos-detector.svg` under Apache 2.0. System serif, sans-serif
and monospace families use installed fonts without distributing font files.

Keep the shared scaffold in page.js and pair English with Brazilian Portuguese
in each section. Preserve shared fragment identifiers and add only validated
view keys in navigation.js. Check query history, focus return, keyboard order,
narrow text wrapping, and reduced motion when changing either path. Capture
desktop and phone views after fonts settle in a fresh browser context.
Review all changes to site.css before updating its exact inventory digest.
