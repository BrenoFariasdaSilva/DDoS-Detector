# Repository instructions

Do not commit changes without the user's explicit authorization. Ask for clarification before making uncertain changes.

## Experimental architecture in pull requests

When preparing or reviewing a PR, inspect the actual source diff from the merge base to the PR head, including pending work when preparing the PR. Compare the behavior before and after the change with the [interactive diagram](docs/architecture/experimental-path/index.html).

A change is material if it alters how an experiment runs. Check entry points, handoffs between stages, dataset and model data paths, persistence and recovery boundaries, and the conditions that determine whether augmentation, stacking, evaluation or XAI runs. Routine fixes, tuning, tests, formatting and logging that preserve these relationships need no diagram update.

For a material change, verify that the PR includes an accurate update to both files below. If an update is needed, make it as part of the authorized PR work without requesting separate approval for the diagram.

1. Read the locally installed Archify skill's `SKILL.md` and follow the [regeneration guide](docs/architecture/README.md) using the contributor's own agent environment.
2. Retrace the current source from each affected entry point through calls, guards, reads and writes. Verify which paths are required, optional or independently invoked.
3. Update [the editable JSON](docs/architecture/experimental-path/experimental-path.architecture.json) to reflect the changed behavior. Pin the reviewed source commit and check node and connection citations against the actual files and line ranges. Changing only the revision or rendering stale JSON is insufficient.
4. Regenerate [the standalone HTML](docs/architecture/experimental-path/index.html) with Archify. Require validation, finalization, artifact and provenance checks, and the browser check to pass. Inspect the affected paths and source links in the viewer. Include both files in the same PR. Keep local evidence and receipts out of Git.

If reviewing without permission to push, report any missing, stale or unverifiable update as a **blocking review finding**. Identify the changed source locations, explain which diagram claims or paths need correction, and direct the author to update both files and run the linked checks. These instructions grant no branch access.

This guidance depends on agents reading and following it. It does not run automatically or enforce merges.
