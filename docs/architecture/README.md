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

## PR review

The **Experimental architecture** check compares the PR with its merge base.
It parses Python without importing the application. It looks for changed
entry points, calls between experimental stages, their order and selected
conditions. A large diff alone does not trigger regeneration. For example,
a new data source connected under an unfamiliar function name can escape
static detection. Apply the `architecture-major` label for such changes.

On major PRs the check requires changed diagram content, a source revision
on the branch that covers the code changes and updated HTML. It installs
Archify in temporary storage and compares a fresh validated render with the
committed viewer. The check has read-only access and needs no API key.
Require **Experimental architecture** from GitHub Actions in a branch ruleset
targeting `main`. The workflow alone does not prevent merging. Run policy tests
with `python3 -m unittest discover -s tests -p test_architecture_review.py`.

## Automatic refresh during review

After the workflows reach the default branch, a failed review can trigger
**Refresh experimental architecture**. Only open, same-repository PRs into
`main` authored and triggered by the repository owner qualify. Forks, other
authors, protected permanent branches and minor changes use no AI. The
updater reads the current PR head as Git data and runs scripts from the
default branch. It does not run the PR's code or download PR workflow artifacts.

In **Settings → Secrets and variables → Actions → New repository secret**,
set `ARCHIFY_OPENAI_API_KEY` to an OpenAI project key with Responses API access.
Without it, generation and publication are inactive. The read-only check still
requires manual updates for major changes. Only give trusted people write
access to this repository since writers can propose workflows using secrets.

The updater sends the diagram, selected Python and Makefile changes and
numbered source excerpts to OpenAI. It requests a revision and independently
checks the claims in a second call with no tools. Incomplete evidence, excessive
input, uncertain claims or failed Archify checks stop publication. A separate
job can write only the two specified files in its commit and checks the
expected head SHA. Review the diff and citations yourself. Static detection
and AI review can both miss changes.

Each eligible attempt makes at most two calls to
`gpt-5.4-mini-2026-03-17`, with 300,000 input bytes per call and output caps
of 12,000 and 1,500 tokens. At [standard rates](https://developers.openai.com/api/docs/models/gpt-5.4-mini),
80,000 input and 8,000 output tokens combined cost about USD 0.096.
Retries and new commits can incur additional charges. Check usage in the
generation log and configure project budget alerts.

Before relying on automation, test a real major change on an owner branch.
Confirm the initial check fails, the updater commits exactly the viewer and
JSON, and **Experimental architecture** passes on the new SHA. GitHub may
[require approval for the bot-triggered run](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow).
Approve it from the PR if prompted. If verification fails, use the procedure
below. The existing Pages deployment still runs after merge.

## Regenerate after source changes

1. From the repository root with Node.js 18+ and Chrome or Chromium available,
   install the pinned Archify skill in a temporary directory and read its instructions.

   ```sh
   review_dir=$(mktemp -d)
   bash Scripts/install_archify.sh "$review_dir"
   ARCHIFY_CLI="$review_dir/archify/bin/archify.mjs"
   cat "$review_dir/archify/SKILL.md"
   ```
2. Retrace the current code and guards, starting with a fresh evidence draft:

   ```sh
   node "$ARCHIFY_CLI" draft architecture --repo-root . --brief "Trace dataset engineering, preprocessing, feature engineering, optional augmentation, training, evaluation, XAI, reporting, configuration, caching, checkpoints, resource management, and independent entry points"
   ```

   Read the generated `EVIDENCE.md` and inspect the current source at each
   relevant call, guard, write, and failure path. Update
   `docs/architecture/experimental-path/experimental-path.architecture.json` by revising nodes,
   connections, conditions, citations, and `meta.repository.revision` to the
   inspected 40-character commit. Rendering the old JSON again only redraws
   its old architectural claims.
3. Finalize the updated source, which runs Archify validation, artifact and
   provenance checks, and a real-browser check:

   ```sh
   node "$ARCHIFY_CLI" finalize architecture docs/architecture/experimental-path/experimental-path.architecture.json docs/architecture/experimental-path/index.html --repo-root . --quality showcase --out-dir "$review_dir/check" --json
   ```

   If finalizing a revised candidate after an earlier browser check against
   the same HTML destination, add a fresh `--out-dir` for review receipts.
   Commit only the editable JSON and HTML; Archify receipts can contain local
   filesystem paths.
4. After the change reaches `main`, check that the Pages workflow succeeded and
   open the [deployed diagram](https://brenofariasdasilva.github.io/DDoS-Detector/).
   Verify the viewer responds and a source citation opens the pinned GitHub
   line range. The URL should not be considered live until deployment finishes.
