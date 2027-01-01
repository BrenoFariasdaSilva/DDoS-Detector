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
The build takes no arguments. Set the optional `CF_PAGES_COMMIT_SHA` to the
full 40-character lowercase hexadecimal Git commit to emit `revision.txt`.
Omit it for an unmarked local build. Invalid values fail before writing.
Keep the sorted list
in `build.js` in sync with reviewed regular files in `public/`. Do not place
private material, generated source maps, server code or research data there.
The workflow prints the inventory without publishing anything. The architecture
viewer retains its own independent GitHub Pages workflow.

## Reading experience

The opening pairs a three-plane diagram with a replay action. The mark in
`public/mark.svg` uses the same three planes. Both are original vector
drawings. System fonts keep the opening independent of external requests.

Keep the shared scaffold in page.js and pair English with Brazilian Portuguese
in each section. Preserve shared fragment identifiers and add only validated
view keys in navigation.js. Check query history, focus return, keyboard order,
narrow text wrapping, and reduced motion when changing either path. Capture
desktop and phone views after fonts settle in a fresh browser context.
Review each stylesheet before updating its exact inventory digest.

## Refresh the saved comparison

The comparison rows come from the project’s own synthetic example under Apache 2.0.
Read the [manifest](../examples/demo-analysis/manifest.json) and the exact
revision in fixture.js. Compare the schema, row order, metric units and missing
cells before changing the embedded CSV, revision and SHA-256 together. Copy
only the declared CSV as literal text after checking for template syntax.
Verify both languages and the pinned expectations with `npm test` from this
directory in a full checkout. The standalone build checks the same digest
without reading any file outside the site. Withdraw the chapter if the
recording cannot be verified. No inference follows from one pair.

### Refresh the dated comparison

Before release and whenever either source changes, compare the pinned RESULTS.md
with the public Zenodo record and its JSON sidecar. Verify the dataset, task,
version and concept identifiers, dates, file names, license, original paper and
terms. Check the sidecar checksum against the record before comparing full
SHA-256 values for the primary combined-files Run 1 and Run 2 CSVs. Exclude
backups. Never ingest the archive or infer training provenance from packaging.

Withdraw the section if its evidence disappears. For a renewed mismatch, review
both translations and the negative cases before updating the verification date
and the SHA-256 of the UTF-8 JSON.stringify(record) in record.js in one PR.
The digest detects drift, not authenticity. Matching files require a fresh
review of row identities, splits, support, experiment revision and metric
definitions before any score can be considered for display.

### Release checks for both languages

The build tests enforce a 60 KiB gzip budget for all JavaScript and 500 KiB for
one page plus all shared resources, even the social card. They also check the
two descriptions, icons, locale links, error page, header policy and internal
destinations. Use the [verified origin](https://ddos-detector.pages.dev/) on both canonical
links, reciprocal alternates, the social image URL and every sitemap location.
Keep preview pages out of the index. Check the actual HTTP status of a missing
nested URL. An error message with a successful status fails the check.

For each release, serve a clean build with the emitted headers. Test both
languages in Chrome, Firefox and WebKit from 320 to 1920 CSS pixels, including
landscape, native 200% and 400% zoom, blocked external requests, delayed styles,
keyboard and touch. Check the skip target, menu dismissal, state after history
and locale changes, copy failure, system motion preferences and the script-free plot.
Expand all sections. Compare accessible names and announcements with the
visible table. Confirm that optional scrolling stays inside labeled regions.

Use a fresh profile for each of three mobile Lighthouse runs per language.
Record browser and tool versions, transfer, LCP and CLS. Investigate medians
below 90 performance or 95 accessibility, above 2.5 s LCP or above 0.1 CLS.
Block release for serious or critical axe findings or unresolved manual access
problems. These measurements cannot establish field performance or compliance.

Capture lossless views after layout settles at 1440 × 1000 and 390 × 844,
including keyboard focus and a failed route. For the sharing card use the
1200 × 630 English opening at rest without controls. Check for private data
and record the source revision. Keep reference captures outside the build.

See the [Pages release and recovery procedure](RELEASE.md) before connecting hosting.

### Research walkthrough

The first action opens the fixed UCI Wine result. The paths through the glass
are schematic. Each terminal mark represents one held-out prediction grouped
by predicted class. The diamond is the class 2 sample classified as class 1.
The interactive breakdown groups by **actual** class. Check both views against
the [pinned matrix](https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/13b95d8a69b1b70adb6c660d6c6b5628604cc40c/examples/wine/README.md#expected-values-and-limits)
before changing the demo revision, copy, diagram or sharing image.

The domain selector changes the input contract on the schematic architecture.
The optional training path describes Stacking. Neither changes the Wine fixture
or the independent synthetic comparison. To verify navigation, choose a class,
domain, route and station, search for SVM, translate and reload. Confirm Back
restores distinct choices. Search terms can appear in the URL. Use public
method names only. The comparison permalink deliberately shares only that pair.

Test each chapter with a direct fragment and a closed parent disclosure.
Confirm that the arrow returns to the language and theme controls, the guides
remain readable without scripts and the diagram stays still under reduced motion.
Verify both the native size links and the ten local dashboard example rows.

### Persistent header

On production the Star button opens a new tab. GitHub handles login and
consent. Granting Starring write lets the app manage stars across the account.
The handler only adds DDoS-Detector, once per request, and never removes stars.
Revoke access in GitHub Settings → Applications → Authorized GitHub Apps.
A ten-minute secure, HTTP-only first-party cookie binds the PKCE transaction.
The server discards credentials after the request. Only GitHub HTTP 204
confirms success. An existing star stays in place and the total stays unchanged.
The result distinguishes authorization failure, an unconfirmed write and a
communication failure. Check GitHub before retrying an uncertain write.
Never share the callback URL. Both outbound requests use manual redirects
in the Pages runtime and reject redirects without forwarding credentials.
No visit, count request or denied consent triggers a star.

The browser requests the public total directly from GitHub without credentials
on load and every two minutes while visible. Returning after submission can
refresh it sooner. Check for an em dash on failure and for rate-limit backoff.
Verify preserved reading position. Without scripts, on previews or without
configuration, choose **Star** on GitHub. If the function quota is exhausted,
use the repository link instead.

At phone widths check a single row with the product name, star and count,
theme, language and menu. EN and PT expand to full names in the language
list. Confirm both menus fit the viewport and Escape returns focus.
Check the chapter links by swiping horizontally and tabbing past the edge.

Keep the measured header height, chapter offset and current-section threshold
aligned. Verify the opening, a direct guide fragment and the footer after
switching languages, rotating a phone and resizing with the menu expanded.

### Reading motion

Scroll down and back through each language. Check that the line below the
sticky header follows the available scroll range from zero to full width,
including after opening a guide or rotating a phone. The ring around the
return arrow should agree with the line. The prism moves against its grid.
Scroll a heading and a closed guide row through the bottom, middle and top
of the space below the two sticky bars, then reverse twice. Each should enter
from the right, settle at full size in the middle third and leave to the left.
Revisiting the same position should reproduce the same transform. Check that
the domain line and architecture signal replay after leaving and reentering.
Try the chapter links and return arrow with a keyboard. Native smooth scrolling
should settle on the target without interrupting manual input.

Motion starts automatically. Verify that a previously stored site preference
does not disable animation. With reduced motion enabled in the operating system,
check that the line and depth effects disappear and all content remains visible.
Restore the system setting midway through a chapter and check the reading line.

### Language and return navigation

Check that the globe menu names the current language and marks it with a check.
Switch between English and Português at a direct fragment with a selected method.
Verify the translated page keeps supported parameters and the current section.
Escape should close the menu and return focus to its summary. Test outside clicks,
keyboard navigation and script-free language links. Check that the floating
arrow remains reachable at the opening, halfway down and by the footer without
covering the last link. Activate it to return to the top of the same page.
