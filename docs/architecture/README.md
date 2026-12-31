# Interactive architecture diagram

The [Archify source](experimental-path/experimental-path.architecture.json) and
[standalone HTML](experimental-path/index.html) describe the experimental path
through `stacking.py` and its optional and independent companion entry points.
The HTML is deployed to [GitHub Pages](https://brenofariasdasilva.github.io/DDoS-Detector/)
by `.github/workflows/architecture-pages.yml` after a push to `main`. GitHub's
repository file viewer does not execute the interactive HTML; download the file
for local viewing before the Pages deployment runs.

The original delivered version was generated and validated on **2026-12-19 at
16:49 UTC**. This timezone and minute are established by `startedAt:
2026-12-19T16:49:45.208Z` in the original Archify finalization receipt, not by
the temporary directory name. Its source revision was
`8b64920ff0a0183d0de5cfad6ab41d4df0e98d50`. The public HTML may have a
later build time when it is finalized at its stable path.

## Regenerate after source changes

1. Use the [Archify 3.5.0 release](https://github.com/tt-a1i/archify/releases/tag/v3.5.0)
   with Node.js 18 or later and Chrome or Chromium. If needed, download
   `archify.zip` from that release and extract it outside the checkout.
   The extracted `archify/` folder contains both the skill (`SKILL.md`) and
   CLI (`bin/archify.mjs`). Read the skill and set `ARCHIFY_CLI` to the
   absolute path of that CLI. If a prerequisite is unavailable, report the
   affected stages and missing checks. Leave the HTML generation to Archify.

   Run the commands below from the repository root with the source changes
   committed. Use a fresh review directory for each finalization attempt.

2. Retrace the current code and guards, starting with a fresh evidence draft:

   ```sh
   node "$ARCHIFY_CLI" draft architecture --repo-root . --brief "Trace dataset engineering, preprocessing, feature engineering, optional augmentation, training, evaluation, XAI, reporting, configuration, caching, checkpoints, resource management, and independent entry points"
   ```

   Read the generated `EVIDENCE.md` and trace calls, guards, writes and
   failure paths in the current code. Update the nodes, connections,
   conditions and citations in
   `docs/architecture/experimental-path/experimental-path.architecture.json`.
   Set `meta.repository.revision` to the full SHA of the source commit you
   inspected (`git rev-parse HEAD` before committing the artifacts). The
   diagram commit comes later. Recheck the diff and citations after each
   subsequent source change or history rewrite. Retrace and regenerate if
   the behavior, line ranges or reachable source revision changed.

3. Finalize the updated source, which runs Archify validation, artifact and
   provenance checks, and a real-browser check:

   ```sh
   mkdir -p .archify
   review_dir=$(mktemp -d .archify/review.XXXXXXXX)
   node "$ARCHIFY_CLI" finalize architecture docs/architecture/experimental-path/experimental-path.architecture.json docs/architecture/experimental-path/index.html --repo-root . --quality showcase --out-dir "$review_dir" --json
   ```

   Confirm that `validate`, `deliver`, `check` and `browser-check` passed.
   Open the viewer and follow the changed arrows, including optional paths.
   Check that citations open the intended lines. Include the JSON and HTML
   together in the PR. Keep receipts local because they can contain local paths.

4. After merge, check whether the source pin in the merged JSON is still
   reachable from the upstream `main` branch. Replace `origin` below if the
   upstream repository uses another remote name.

   ```sh
   git fetch origin main
   pin=$(git show origin/main:docs/architecture/experimental-path/experimental-path.architecture.json | node -p 'JSON.parse(require("fs").readFileSync(0, "utf8")).meta.repository.revision')
   git merge-base --is-ancestor "$pin" origin/main
   ```

   A squash or rebase can leave the pin outside that history. If so,
   retrace the landed source in a follow-up PR, pin a
   reachable commit on `main`, and regenerate and validate both artifacts.
   After the Pages workflow succeeds, open the
   [deployed diagram](https://brenofariasdasilva.github.io/DDoS-Detector/)
   and verify the viewer and its pinned source links.

## Check the GitDiagram overview

[GitDiagram](https://gitdiagram.com/brenofariasdasilva/ddos-detector) generates
its own overview from the public repository. The Pages deployment above
updates only the reviewed Archify viewer.

After a release workflow change lands on `main`, use **Regenerate** and
**Regenerate now** on GitDiagram. Each refresh uses a generation run.
Reopen the public URL and check for these links before claiming coverage.

- [Offline bundling](../../Scripts/zenodo_bundle.py) reads experiment outputs and creates a local snapshot.
- [Publisher](../../Scripts/zenodo_publish.py) restores and verifies new or existing snapshots.
- [Deposit client](../../Scripts/zenodo_deposit.py) handles drafts, community review and public verification.
- [Citations](../../Scripts/zenodo_citations.py) prepares CAIDA reports and tracks receipts locally.

If the hosted overview omits a component, record the omission in the issue
and link the [reviewed diagram](https://brenofariasdasilva.github.io/DDoS-Detector/).
Keep tokens, local reports and private bundles out of diagram services.

## Follow the results-only path

Use the cache inspector to distinguish the two ways of reusing completed runs.
In the [original cache view](cache-before.png), the outgoing route resumes
compatible work in the experiment planner. In the
[analysis view](analysis-after.png), select **Results-only ablation** to see
the additional route from saved scores. This route never loads fitted models.
The second incoming arrow shows the configuration gate. A successful workflow
can invoke `make ablation ARGS='--after-workflow'` as a separate step. It runs
only if `ablation.after_workflow` is enabled in YAML. Run
`make ablation-dry-run` independently to check discovery.

In the [mobile inspector](analysis-mobile.png), select a source line range
to open the revision used for the diagram. The inspector scrolls separately
from the surrounding page.

### Make shortcuts

Run `make ablation` from the repository root. The target calls the same
analysis entry point using the project interpreter. Use `make ablation-help`
to see available flags. For example, use
`make ablation-dry-run ARGS='--dataset-path "Datasets/My Study"'` to inspect
one location. The launcher parses `ARGS` as quoted words without shell
evaluation. Use forward slashes or quote paths containing backslashes.

Use `make ablation-coverage` for run coverage, `make ablation-missing` for
missing experiments and `make ablation-force` to request a fresh analysis.
`make ablation-test` runs the results-only tests with warnings treated as errors.
None of these targets installs packages or starts a training service.

### Choose storage and reporting

The [integrated diagram](experimental-path/index.html) traces the saved
result inventory through automatic storage selection and publication.
Analysis uses memory for smaller inventories and private SQLite storage
for larger inventories and archives when streaming and spill are enabled.
The [storage guide](../ablation/README.md#select-intermediate-storage)
explains the decision rule, soft memory target and free-space checks.

Shared studies and combined reporting have separate gates. A compact
combined generation links individual reports and contains eligible shared
evidence. Operational measurements have a separate execution identifier
under `ablation/resources/`, including on an incremental hit. Look under
the combined destination when it exists. Otherwise, the individual roots
share an execution identifier. The
[dashboard](../ablation/dashboard.md) can inspect both histories without
changing retention. Oversized tables use a separate temporary read index.

### Locate a complete report

Follow **Results-only ablation** to [**Ablation snapshots**](snapshots-mobile.png). For a directory
input, read `ablation/current.json` at the dataset root and use its
versioned `locator.directory` to open the manifest directly under
`ablation/YYYY-MM-DD-HHh-MMm-SSs-{hash}/`. The UTC publication time
and unchanged snapshot ID are checked against the manifest. Older
pointers select a unique verified `snapshots/<snapshot>/` or `<snapshot>/`
beneath the same root. See [Inspect evidence](../ablation/README.md#inspect-evidence).
The pointer changes only after all files in that snapshot have been written.
A combined report under the configured datasets root links the source
snapshots through its dataset inventory. ZIP inputs and custom output roots
use `ablation/datasets/<dataset-hash>/` to avoid name collisions.

Use `Summary.md` for the evidence overview or include `Summary.tex` in a
document with the `longtable` package. The machine-readable Effects table
retains the reference and candidate identities for every estimate. Resolve
those identities through Observations and Source_Files to check the source
records and digests. Local reports can contain paths and experimental labels.
Review them before distributing any export.

### Refresh during an experiment

The [snapshot inspector](refresh.png) traces publication and reuse. The default
run reads the selected results again and checks the analysis code, settings,
source fingerprints and exported file checksums. A verified hit skips analysis
and publication. Statistics can depend on the whole selection, so changing one
input invalidates that selection. Use `--verbose` for diagnostics. Set
`--workers` to check exports concurrently with up to eight threads.

Writers acquire locks in path order. After five seconds waiting for a lock,
the command exits with status 2. If the inputs change, it retries once. If they
keep changing, rerun after the producers settle. The check detects changes
during the read interval and cannot certify that an experiment is finished.

Publication is atomic per pointer. For a consistent joint view, resolve the
dataset snapshots recorded in the combined report. An interruption between
pointer replacements can leave different generations current. Rerun to repair
them. Retention protects current, pinned and required recovery generations. Use `--force` for a
one-time rebuild or `--no-incremental` to disable reuse for this invocation.

## Trace the classification target

Select **Preprocess and split** in the [viewer](experimental-path/index.html).
The [desktop inspector](target-focus-desktop.png) shows the separate AutoML
route. On [mobile](target-focus-mobile.png), follow the first source link
to see how the resolver handles an explicit name, a conflicting candidate
or the final-column fallback. The earlier [desktop](target-before-desktop.png)
and [mobile](target-before-mobile.png) views show why the previous diagram
could not establish which columns reached AutoML.

Follow **AutoML search** to **Experiment outputs** for the versioned export
directory. The classifier grid has its own resume path. An explicit target
isolates that path because a legacy row cannot establish target identity.

## Follow an experiment attempt

Open **Stacking runner** and follow **Record worker attempt** to **Run manifests**.
The worker records ordered split evidence independently of the result cache.
Select **Evidence verifier** to see how a separate Make invocation reads the
store. [Provenance settings and interpretation](../provenance.md) explain
the difference between an incomplete attempt and a verified replay.

| Inspector | Desktop | Mobile |
| --- | --- | --- |
| Earlier runner without a manifest edge | [Light](provenance-before-desktop.png) | [Dark](provenance-before-mobile.png) |
| Runner with optional capture | [Light](provenance-runner-desktop.png) | [Dark](provenance-runner-mobile.png) |
| Evidence recorded by workers | [Light](provenance-after-desktop.png) | [Dark](provenance-after-mobile.png) |
| Independent verifier | [Light](verify-desktop.png) | [Dark](verify-mobile.png) |

## Trace feature selection

Open **Feature artifacts** to inspect how Stacking checks a training receipt
against the input and its split. Follow **Model training** to see which
transformations are refitted within each fold. A fixed ranking imported from
the outer training population can still depend on inner validation rows.
Strict mode rejects that use for both new and cached ensemble evaluations.

| Inspector | Desktop | Mobile |
| --- | --- | --- |
| Earlier import rules | [Light](selection-before-desktop.png) | [Dark](selection-before-mobile.png) |
| Selection receipts and legacy imports | [Light](selection-after-desktop.png) | [Dark](selection-after-mobile.png) |
| Ensemble folds | [Light](selection-folds-desktop.png) | [Dark](selection-folds-mobile.png) |

## Follow a tuning decision

Open **HPO artifacts** to see how validation scores support the winner.
Follow **Selected parameters** for the destination holdout check. **AutoML
search** has a separate path that freezes model and stack choices before
final evaluation. The [tuning guide](../tuning.md) explains the split roles.

| Inspector | Desktop | Mobile |
| --- | --- | --- |
| Earlier trial storage | [Light](tuning-before-desktop.png) | [Dark](tuning-before-mobile.png) |
| Scores and winner receipt | [Light](tuning-after-desktop.png) | [Dark](tuning-after-mobile.png) |
| AutoML evaluation order | [Light](tuning-automl-desktop.png) | [Dark](tuning-automl-mobile.png) |

## Trace the reviewer exercise

In the [interactive viewer](experimental-path/index.html), open **CPU setup
and packaging**. Follow the CLI and YAML controls into either a clean
interpreter or a fixed reviewer ZIP. The packaging path checks pinned
inputs, constructs the synthetic subset and verifies the complete byte
stream. Extraction writes only trusted copies into a fresh directory and
checks its inventory. No upload follows verification.

From there the reviewer can choose **Verified results replay** directly.
The nested ZIP goes through the same manifest and CSV checks as a local
result. The two analysis reports use separate private roots. The
[parity test](../../tests/test_ablation_reviewer_parity.py) resolves each
pair to file digests and physical rows before comparing observed scores,
metric availability and effect direction. Snapshot IDs can differ.

**CPU classification demo** is a separate optional path. Only that exercise
fits a classifier and creates a reusable prediction cache. The dashboard
browser exercise generates its own fixtures before opening the read-only UI.
See the [reviewer quickstart](../reviewer-quickstart.md) for expected outputs.
