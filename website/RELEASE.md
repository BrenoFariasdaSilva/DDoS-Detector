# Publish the research site

Breno Farias da Silva owns release and rollback decisions. Ship only a reviewed,
merged revision of the public DDoS-Detector repository. Preserve the separate
[architecture viewer](https://brenofariasdasilva.github.io/DDoS-Detector/) and
its GitHub Pages workflow.

## Check the destination before connecting

1. Confirm the intended account privately. Record the project, repository owner,
   Git mode, settings, current production SHA, deployment URL and prior healthy
   deployment in a private release record. Reuse only a verified match. Stop
   if ownership, free allowance, permissions or deployment mode are unclear.
2. Check the [Pages limits](https://developers.cloudflare.com/pages/platform/limits/)
   and actual usage. Free allows 500 builds per month with one at a time.
   Reserve capacity for a preview, production and repair. Never upgrade.
3. In Workers & Pages choose **Pages**, then
   [import an existing Git repository](https://developers.cloudflare.com/pages/get-started/git-integration/).
   Verify GitHub owner BrenoFariasdaSilva and repository DDoS-Detector. The
   [installed app](https://developers.cloudflare.com/pages/configuration/git-integration/github-integration/)
   must already allow this repository. Stop for owner action if access or
   consent is missing. Preserve other selections. Do not configure a Worker,
   direct upload, DNS, domains, secrets, bindings or analytics.

## Rehearse the exact build

Use a clean checkout at the candidate SHA. Run the command below inside
`website` and again in an empty directory containing only that revision's
tracked website subtree. The [monorepo root](https://developers.cloudflare.com/pages/configuration/monorepos/)
must not depend on files above it.

```sh
test "$(node --version)" = v24.22.3 && npm ci --offline --ignore-scripts && npm test && npm run build
```

Use this command verbatim in the [build configuration](https://developers.cloudflare.com/pages/configuration/build-configuration/).
Set framework preset None, production branch `main`, root `website` and relative
output `dist`. Use the [v3 build image](https://developers.cloudflare.com/pages/configuration/build-image/),
`NODE_VERSION=24.22.3` and `SKIP_DEPENDENCY_INSTALL=1` for both environments.
These public build controls need no secret values. Check the actual build log
for the runtime, working directory and command.

Compare the two fresh output trees byte for byte. Record the SHA-256 of the
final build line including its newline. This line contains the sorted mapping
of paths to file digests. Verify the map against the explicit assets and
generated documents in [build.js](build.js). Reject unknown files, links,
private paths, source maps, logs, raw data, functions or runtime configuration.
In a disposable copy place an unexpected `_worker.js` in `public/` and require
nonzero exit before any output exists. Never publish a failed build.

Serve only `dist` on loopback with Pages routing and [headers](https://developers.cloudflare.com/pages/configuration/headers/).
Check both locale directories, root, redirects, assets and a missing nested
path. Confirm [404 handling](https://developers.cloudflare.com/pages/configuration/serving-pages/),
security policy, MIME types, no unexpected network requests and the
[accessibility and performance checks](README.md#release-checks-for-both-languages).
