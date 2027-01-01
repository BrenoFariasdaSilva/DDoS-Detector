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
   direct upload, DNS, domains or analytics. Limit bindings to the following exception.

### Production star authorization

Register a GitHub App with [account Starring read/write and repository
Metadata read-only](https://docs.github.com/en/rest/activity/starring#star-a-repository-for-the-authenticated-user).
Disable webhooks and leave other optional permissions off. Install the app
on the project owner's account using **Only select repositories** and select
only `BrenoFariasdaSilva/DDoS-Detector`. Verify the saved selection and both
permissions. Visitors authorize the app individually. They do not install it.
Set
`https://ddos-detector.pages.dev/api/star` as the only callback. In Pages
production only set `STAR_CLIENT_ID` and encrypt `STAR_CLIENT_SECRET`.
Use the user authorization flow without an installation repository ID.
Starring is an account permission. Keep the PUT destination fixed in the
handler. Never accept a destination from the browser. If authorization
fails, check the app credential and callback notices before rotating a
secret. Restart expired transactions from the header. Report only the
localized message and never the callback URL.
Never put values in Git, public assets, logs or previews. Review every
production build and function change for access to these credentials.
Redeploy after changing bindings. To disable, revoke the secret on GitHub,
remove both bindings and redeploy. Check the manual redirect.

Only `/api/star` invokes a Pages Function. Check the [shared Free quota](https://developers.cloudflare.com/pages/functions/pricing/)
before rollout. Allow two calls per authorization plus retries. Never enable
paid overages. Test the production POST redirect, rejected invalid callbacks
and preview isolation. Use a consenting test account for a live write.
In signed-in Safari click the header button on each locale, authorize if
prompted and verify the confirmation page. Check the account's starred
status independently on GitHub. An existing star will not increase the
total. Never remove a visitor's star to test a counter.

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

## Connect only ready production input

Check the reviewed head, merge SHA, workflow results and remote main again.
Repeat the rehearsal on drift. The first connection may deploy immediately.
Choose a unique project name dedicated to DDoS-Detector. Confirm the stable
hostname in Pages after deployment. Never infer it from a project name.

Enable automatic main deployments. Under Settings → Build set
[watch paths](https://developers.cloudflare.com/pages/configuration/build-watch-paths/)
to include `website/*` with no exclusions. The wildcard spans directory
separators. Check the actual build for large pushes. For
[branch control](https://developers.cloudflare.com/pages/configuration/branch-build-controls/)
disable previews except for an exact trusted website branch during review.
Exclude unrelated branches and restore the narrow policy afterward. If the
setup form delays these controls, set them immediately after connecting and
inspect any intervening jobs. Stop for unexpected publication. Never make
optional build statuses required on unrelated PRs.

Check one real change in [preview](https://developers.cloudflare.com/pages/configuration/preview-deployments/)
and then production. Require preview noindex and verify production is
indexable. Never advertise a branch alias. Check the dashboard deployment ID,
source SHA, build status and settings against the expected snapshot. Record
the immutable deployment URL and stable HTTPS origin separately. Check TLS,
route behavior, security headers, decoded asset hashes and both languages on
each anonymously with an HTTP client and a fresh browser. Check that the
reserved `/_headers` path does not serve the control file or a server error.
A local emulator may treat this path as a directory. Always check the hosted
response. Recheck the original architecture URL and a saved comparison.

## Recover safely

- Before promotion, retain the last verified production deployment. If the
  candidate fails to build, verify that the previous version remains available.
  Read logs privately, correct the source through review and repeat validation.
- For a bad production update, pause this project's automatic builds if needed.
  Use [Rollback](https://developers.cloudflare.com/pages/configuration/rollbacks/)
  only on the previously verified successful production deployment in this
  project. Previews cannot be rollback targets. Recheck both URLs, fix or
  revert the source through a reviewed PR and resume only after reconciliation.
- For a first publication with no healthy predecessor, withhold public links,
  pause automatic promotion and prepare a reviewed forward repair. A pause
  does not take the current site offline. Escalate any exposed content to the
  owner immediately for containment. Never delete deployments or projects.
  Keep release tracking open until production and both repository links pass.

## Verify a deployment

Pages supplies [CF_PAGES_COMMIT_SHA](https://developers.cloudflare.com/pages/configuration/build-configuration/)
at build time. It adds one public file, `revision.txt`, containing the full
lowercase Git SHA and a newline. Locally the variable is optional. For an
exact comparison export the verified SHA before both rehearsals. Omit it
for an unmarked build. Invalid values stop the build before output.

From the matching checkout inside `website`, use Node 24.22.3. Verify the
deployment SHA independently in Pages and compare it with the intended Git
revision. Copy the trusted origin directly from that deployment. For each of
the pinned and production origins run

```sh
node smoke.js "$ORIGIN" "$REVISION"
```

The shell variables above supply the two positional arguments. No stored
credentials, configuration or defaults are needed. Supply a bare HTTPS Pages
origin without query, user information or path. A trailing slash is optional.
For a local rehearsal use HTTP on 127.0.0.1 with the server's explicit port.
Use `node smoke.js --help` or `node smoke.js -h` for offline usage.

The command builds a temporary copy, removes it and issues anonymous GETs
without following redirects. It compares decoded file digests and checks
content types, security headers and missing routes. Each request has a
15-second timeout and the digest reader accepts at most one MiB per body.
A successful check prints the revision. A nonzero exit blocks promotion.
Investigate stale cache, mismatched revisions, provider transformations and
missing routes before retrying. Check indexing and redirects separately.
