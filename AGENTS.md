# Repository instructions

Do not commit changes without the user's explicit authorization. Ask for clarification before making uncertain changes.

## Experimental architecture in pull requests

When preparing or reviewing a PR, inspect the actual source diff from the merge base to the PR head. Include pending edits when preparing a PR. Compare the behavior before and after the change with the [interactive diagram](docs/architecture/experimental-path/index.html).

A change is material if it alters entry points, stage handoffs, dataset or model data paths, persistence or recovery boundaries, or the conditions that control augmentation, stacking, evaluation or XAI. A flag or default that enables or skips a stage counts even if described as tuning. Routine fixes, tuning, tests, formatting and logging that preserve these relationships need no diagram update.

### Preparing a material change

Include the diagram update in the authorized PR work without seeking separate approval to edit the diagram. Commit and push only as authorized by the user.

1. Read the locally installed [Archify 3.4.0](https://github.com/tt-a1i/archify/releases/tag/v3.4.0) skill's `SKILL.md` and follow the [regeneration guide](docs/architecture/README.md). If the skill or its CLI is unavailable, report the missing prerequisite and affected paths as a blocker. Never hand-edit the generated HTML.
2. Retrace each affected entry point through calls, guards, reads and writes. Check which paths are required, optional or independently invoked.
3. Update [the editable JSON](docs/architecture/experimental-path/experimental-path.architecture.json) to reflect the changed behavior. Pin the reviewed source commit and verify node and connection citations against its files and line ranges. Recheck after each later source change, including rebases. Changing only the revision or rendering stale JSON is insufficient.
4. Regenerate [the standalone HTML](docs/architecture/experimental-path/index.html) with the guide's `finalize architecture` command. Require validation, delivery, provenance and browser checks to pass. Inspect the affected paths and source links in the viewer. Include both files in the same PR. Keep local evidence and receipts out of Git.

### Reviewing a PR

For a material change, verify both artifacts against the current PR source. If either is missing, stale or unverifiable, report a **blocking review finding** with the changed source locations, the claims or paths to correct, and the steps to regenerate and verify both files. In a review-only task, do not edit, commit or push, even with branch access. Permission to review does not grant permission to modify the branch.

These instructions guide agents that read them. They do not run automatically or enforce merges.
