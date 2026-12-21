# Repository instructions

The repository owner gives standing authorization for the full workflow below on every requested repository change. Do not ask for routine commit, push, PR, merge or cleanup confirmation. Follow explicit task-specific limits, including requests for read-only work or an open PR without merging. Ask for clarification before making uncertain changes.

## Mandatory task branch workflow

- Never work directly on `main`. Inspect the working tree and worktrees, then reuse the matching task issue or create it if missing. This applies to documentation and configuration changes too.
- Use `<type>/<short-kebab-case-description>` for task branches, such as `fix/bundle-output`, `feat/result-export` or `docs/branch-workflow`. Use Conventional Commits style for commit subjects and issue and PR titles. Never include AI or assistant branding in branch names, commits, issues or PRs.
- Before the first edit, create the dedicated task branch with `gh issue develop <number> --base main --name <branch> --checkout`. For an existing task branch, switch to it and link it in the issue's Development section. Verify the active branch before editing, staging or committing.
- Confirm the issue lists the branch with `gh issue develop <number> --list` before opening the PR. GitHub replaces this entry with the PR in Development once the PR opens.
- Commit and push the task branch. Use that exact branch as the PR head against `main`. Apply the metadata and review rules below to both records.
- Review the diff and run applicable local checks and CI on the final PR head. Once all required checks pass and actionable findings are resolved, merge through the PR and complete the cleanup below. Never commit or push directly to `main` or bypass protections. If blocked, keep the PR open and report the blocker.

### Issue and PR metadata

Check the repository's templates, enabled issue types, labels and applicable project fields. Set metadata directly in GitHub at creation or immediately afterward. Complete missing details on reused issues.

- **Ownership.** Assign both records to `BrenoFariasdaSilva` only. Name `@BrenoFariasdaSilva` as the review owner in both descriptions. Issues have no reviewer field.
- **Branch links.** Link the branch by name in both descriptions and add the PR number to the issue. Verify the issue links to the correct PR and its head matches the pushed branch and commit. Before deleting the branch, point both links to the reviewed commit and retain the branch name.
- **Type and labels.** Set the GitHub issue type to `Bug` for defects, `Feature` for new capabilities or `Task` for other work. Match both title prefixes to the work and apply relevant existing labels to both records. For example, pair `fix` with `bug`, `feat` with `enhancement` and `docs` with `documentation`. Include applicable area and effort labels.
- **Planning.** State the work type, estimated effort with units and priority in both descriptions. Briefly justify the estimate and priority. Use the project's scale when available. Link applicable projects and milestones, and populate their status, effort and priority fields where supported. Report any access limitations.
- **Issue.** Describe the problem, intended outcome, scope, acceptance checklist and validation plan. Include relevant dependencies, risks and rollback steps. For defects, give reproduction steps and expected versus actual behavior.
- **PR.** Link the issue with `Closes #<number>` when the PR completes it or `Refs #<number>` for partial work. Explain the changes, architecture impact, risks and rollback. Record validation commands, results and any skipped checks with reasons. Update the issue checklist as criteria are verified.

### Review and verification

- When the PR is ready, request review from `BrenoFariasdaSilva` if someone else authored it. GitHub disallows requesting review from the author.
- For owner-authored PRs, inspect the diff and submit a `COMMENT` review from the owner's account on the final head SHA. Summarize findings and validation. A self-review cannot satisfy a required approval.
- Read back each record after creation and again before merge. Verify the assignee, titles, type, labels, planning details, issue link and review request or submitted review as applicable. Correct omissions, repeat review and checks after head changes, and leave the PR open if a required check or approval is outstanding.

### Mandatory cleanup after every task PR merge

1. Confirm the PR merged into `main`. Fetch the remote, verify the merge is on `origin/main` and confirm the task branch tips have no changes beyond the reviewed PR head. For squash or rebase merges, check the PR merge record and integrated changes.
2. Return the primary checkout to `main` and fast-forward it to `origin/main`. Inspect `git worktree list` and remove every clean temporary worktree created for the task with `git worktree remove`.
3. Delete the task branch both locally and on the remote. If the remote already deleted it, remove any stale remote-tracking reference for that branch.
4. Verify the task branch is absent with `git branch --list` and `git ls-remote --heads`. Confirm no task worktrees remain and local `main` matches `origin/main`. Report any incomplete cleanup explicitly.

Preserve unrelated branches, worktrees and files, including the `image-data` branch. Never discard unmerged commits or unsaved work to finish cleanup. If cleanup is unsafe, preserve the affected work and report the specific blocker.

## Public citations and dataset reporting

- Before releasing results, inspect the exact snapshot for source datasets and cross-dataset comparisons. Verify redistribution rights, cite the original dataset and required papers in the public Zenodo metadata, and check the preview against [the publication guide](docs/zenodo.md). Keep the bibliography current. Cite the software and exact public version DOI in papers using the results.
- Verify the public community, DOI landing page, files and references before reporting a release. For CAIDA use, including comparisons, check the ignored version-specific report and previous receipts. Prepare the report for manual submission. Never send a form automatically or expose private contact details. Reconcile uncertain submissions before retrying.
- Record only confirmed receipts with `python3 -m Scripts.zenodo_publish --confirm-caida VERSION_DOI`. Preserve the local journals across retries. An unconfirmed report is outstanding even when the Zenodo release is public.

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
