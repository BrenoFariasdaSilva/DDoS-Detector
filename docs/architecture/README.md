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

1. Install or obtain Archify with its CLI and set `ARCHIFY_CLI` to the absolute
   path of its `bin/archify.mjs`. Run these commands from the repository root.
2. Retrace the current code and guards, starting with a fresh evidence draft:

   ```sh
   node "$ARCHIFY_CLI" draft architecture --repo-root . --brief "Trace dataset engineering, preprocessing, feature engineering, optional augmentation, training, evaluation, XAI, reporting, configuration, caching, checkpoints, resource management, and independent entry points"
   ```

   Read the generated `EVIDENCE.md` and inspect the current source at each
   relevant call, guard, write, and failure path. Update
   `experimental-path/experimental-path.architecture.json`: revise nodes,
   connections, conditions, citations, and `meta.repository.revision` to the
   inspected 40-character commit. Rendering the old JSON again only redraws
   its old architectural claims.
3. Finalize the updated source, which runs Archify validation, artifact and
   provenance checks, and a real-browser check:

   ```sh
   node "$ARCHIFY_CLI" finalize architecture docs/architecture/experimental-path/experimental-path.architecture.json docs/architecture/experimental-path/index.html --repo-root . --quality showcase --json
   ```

   If finalizing a revised candidate after an earlier browser check against
   the same HTML destination, add a fresh `--out-dir` for review receipts.
   Commit only the editable JSON and HTML; Archify receipts can contain local
   filesystem paths.
4. After the change reaches `main`, check that the Pages workflow succeeded and
   open the [deployed diagram](https://brenofariasdasilva.github.io/DDoS-Detector/).
   Verify the viewer responds and a source citation opens the pinned GitHub
   line range. The URL should not be considered live until deployment finishes.
