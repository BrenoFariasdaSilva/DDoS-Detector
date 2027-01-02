<!--
================================================================================
Repository Workflow and Engineering Instructions (AGENTS.md)
================================================================================
Author      : Breno Farias
Created     : 2026-12-19
Description :
    Guides contributors through changes to DDoS-Detector.

Core capabilities:
    - Defines task isolation, implementation, review and cleanup responsibilities.
    - Specifies documentation, command help and scientific integrity checks.

Usage:
    - Read before starting a task and consult again before merge and cleanup.

Outputs:
    - This guide produces no files. Contributors record evidence in GitHub.

Notes & conventions:
    - Explicit task limits take precedence over standing authorization.

Execution Modes:
    - None. This is a Markdown guide.

TODOs:
    - No pending tasks are recorded in this guide.

Dependencies:
    - Reading requires no tools. The change workflow uses Git and GitHub CLI.
-->

# Repository instructions

The repository owner gives standing authorization for the full workflow below on every requested repository change. Do not ask for routine commit, push, PR, merge or cleanup confirmation. Follow explicit task-specific limits, including requests for read-only work or an open PR without merging. Ask for clarification before making uncertain changes.

## Mandatory task branch workflow

Use a separate Git worktree for every task, including documentation and configuration changes. Never implement in the original checkout or directly on `main`. Use Git, `gh`, APIs and scripts wherever possible. Use interactive computer control only when no programmatic route exists.

1. Inspect the original clone, status, branches and `git worktree list --porcelain`. Record the original state and track resources created by this task. Use absolute paths, quote every shell path and variable expansion, and pass paths as individual arguments in scripts. Preserve spaces when reading paths, including with `git worktree list --porcelain -z`.
2. Fetch `origin/main`. Create a unique directory outside the clone for the task with `git worktree add --detach "$task_dir" origin/main`. Verify its root and base SHA. Resume an existing worktree only after verifying exclusive ownership for this same task. Run task commands in that worktree, for example with `git -C "$task_dir"`. Isolate temporary files, environments, ports and generated outputs. Never force a branch out of another worktree.
3. Reuse the matching issue or create it. Use Conventional Commits style for issue and PR titles, commit subjects and merge messages. Use matching `<type>/<short-kebab-case-description>` branches such as `fix/bundle-output` or `docs/branch-workflow`. Never include AI or assistant branding.
4. In the task worktree, create and publish the branch with `gh issue develop "$number" --base main --name "$branch" --checkout` before editing. For an existing branch, switch to it there, verify its upstream and reconcile remote changes without rewriting published history. Link it in the issue's Development section. Verify the branch, base and remote tip before work starts. Confirm `gh issue develop "$number" --list` shows the branch before opening the PR. GitHub replaces this entry with the PR.
5. Assign implementation to specialized subagents with explicit file ownership. Serialize writes to each worktree. Verify the worktree and branch before editing, staging or committing. Review staged paths and diffs. Push small, cohesive, independently verifiable commits. Open a PR from that exact branch against `main` and apply the metadata rules below.
6. Have a different specialized subagent independently review the final diff, evidence and all five SOLID principles. Resolve confirmed findings, repeat affected checks and obtain fresh independent review after changes. Recheck the latest base for overlapping changes and validate their integration. Merge through GitHub only after all required checks and approvals pass. Never bypass protections or push directly to `main`. Report blockers and keep blocked PRs open.

### Issue and PR metadata

Check the repository's templates, enabled issue types, labels and applicable project fields. Set metadata directly in GitHub at creation or immediately afterward. Complete missing details on reused issues.

- **Ownership.** Assign both records to `BrenoFariasdaSilva` only. Name `@BrenoFariasdaSilva` as the review owner in both descriptions. Issues have no reviewer field.
- **Branch links.** Link the branch by name in both descriptions and add the PR number to the issue. Verify the issue links to the correct PR and its head matches the pushed branch and commit. Before deleting the branch, point both links to the reviewed commit and retain the branch name.
- **Type and labels.** Set the GitHub issue type to `Bug` for defects, `Feature` for new capabilities or `Task` for other work. Match both title prefixes to the work and apply relevant existing labels to both records. For example, pair `fix` with `bug`, `feat` with `enhancement` and `docs` with `documentation`. Include applicable area and effort labels.
- **Planning.** State the work type, estimated effort with units and priority in both descriptions. Briefly justify the estimate and priority. Use the project's scale when available. Link applicable projects and milestones, and populate their status, effort and priority fields where supported. Report any access limitations.
- **Issue.** Describe the problem, intended outcome, scope, acceptance checklist and validation plan. Include relevant dependencies, risks and rollback steps. For defects, give reproduction steps and expected versus actual behavior.
- **PR.** Link the issue with `Closes #<number>` when the PR completes it or `Refs #<number>` for partial work. Explain the changes, architecture impact, risks and rollback. Record validation commands, results and any skipped checks with reasons. Update the issue checklist as criteria are verified.

### Review and verification

- Choose checks by risk. For prose-only edits check the diff, links, formatting and affected documentation contracts. Run focused tests for isolated behavior changes. Reserve the full suite for broad regression risk, final audits or explicit requirements. Always honor required CI.
- For UI or architecture changes, attach legible high-DPI screenshots of the affected views or diagrams to the PR. For website changes include labeled before and after screenshots from the merge base and final head with the same viewport, fixture and interaction state. Automate capture, check for sensitive data and verify the published images are accessible independently of local files. Keep generated screenshots out of Git.

- When the PR is ready, request review from `BrenoFariasdaSilva` if someone else authored it. GitHub disallows requesting review from the author.
- For owner-authored PRs, inspect the diff and submit a `COMMENT` review from the owner's account on the final head SHA. Summarize findings and validation. A self-review cannot satisfy a required approval.
- Read back each record after creation and again before merge. Verify the assignee, titles, type, labels, planning details, issue link and review request or submitted review as applicable. Correct omissions, repeat review and checks after head changes, and leave the PR open if a required check or approval is outstanding.

### Mandatory cleanup after every task PR merge

1. Confirm the PR merged into `main`. Fetch the remote, verify the merge is on `origin/main` and confirm the task branch tips have no changes beyond the reviewed PR head. For squash or rebase merges, check the PR merge record and integrated changes.
2. Verify issue closure and integrated behavior. Stop only task-owned processes and services. Remove disposable temporary and generated files, caches, environments, patches and local screenshots, including before and after captures once durable PR evidence is verified. Keep required tracked deliverables. On interruption, retain only what safe continuation requires.
3. From outside each task worktree, verify ownership, branch, HEAD, active users, staged, unstaged, untracked and ignored files. Remove only clean, idle task worktrees with `git worktree remove "$task_dir"`. Never force cleanup. Recheck the reviewed branch tips, then delete the task branch locally and remotely. Remove only its stale tracking reference if the remote branch is already gone.
4. Update the original clone after every merge. Fetch and fast-forward local `main` to `origin/main`. If the original checkout is clean, idle and on `main`, use `git merge --ff-only origin/main` there. If another branch is active and `main` is checked out nowhere, use `git fetch origin refs/heads/main:refs/heads/main` without force. Never switch a busy checkout or another user's branch, reset, stash or overwrite local work. Defer unsafe synchronization and report the blocker.
5. Verify branch deletion with `git branch --list` and `git ls-remote --heads`. Confirm no task worktrees or disposable resources remain, local `main` matches `origin/main` and unrelated checkouts are preserved. Report any outstanding cleanup.

Preserve unrelated branches, worktrees and files, including the `image-data` branch. Never discard unmerged commits or unsaved work to finish cleanup. If cleanup is unsafe, preserve the affected work and report the specific blocker.

## SOLID principles for every change and review

Apply all five principles when designing, implementing and reviewing every change, including fixes, tests, scripts and configuration. Start with the affected callers and the behavior they rely on. Keep cohesive code simple. Introduce an abstraction only when it solves a concrete problem such as duplicated policy, an unsafe dependency or a demonstrated need for interchangeable implementations.

- **Single responsibility.** Give each unit one reason to change. Separate parsing, computation, persistence and presentation when they evolve independently. Test each changed boundary and verify the public entry point.
- **Open/closed.** Use existing extension points for new readers, classifiers or strategies. Exercise the extension with a focused fixture and verify that unrelated dispatch and existing defaults still work.
- **Liskov substitution.** Run the same behavioral tests against interchangeable implementations. Substitutes must accept all valid inputs and preserve promised outputs, shapes, ordering, errors, mutation and resource ownership.
- **Interface segregation.** Give each caller only the operations and data it needs. Verify that a narrow consumer can run without importing unrelated dependencies or initializing services it never uses.
- **Dependency inversion.** Keep scientific and business rules independent of concrete storage, clocks, network clients, subprocesses and UI code. Pass narrow functions or interfaces at those boundaries. Test the rules deterministically and verify the real adapter in isolation.

In every PR, account for each principle. Cite the affected code and the checks that support each applicable decision. Briefly explain any that do not apply. A single explanation may cover several principles when the reason is the same, such as a prose-only edit.

The independent reviewer must check all five against the final diff, callers and validation evidence. Resolve confirmed violations before merging, then repeat the affected checks and obtain a fresh independent review of the final commit.

## Required header for every file

Every tracked file must have a complete header. Add it when creating a file and verify or repair it whenever editing, moving or renaming one. Include tests, fixtures, tools, configuration, workflows, documentation and assets. Use [stacking.py](stacking.py) for structure and indentation. Verify each claim against the file and its callers.

- Frame a descriptive title ending in the exact filename in parentheses with two lines of 80 equals signs. Keep the following fields in order, with the spelling and alignment shown above.
- **Author** and **Created** identify the original author and creation date in `YYYY-MM-DD` form. Check original records and follow renames with `git log --follow --diff-filter=A --format='%H %an %as' -- "path to file"`. Verify imported history separately. Preserve attribution across edits. Report unresolved provenance as a gap and never guess or substitute the current editor or modification date.
- **Description** explains the purpose. **Core capabilities** lists concrete responsibilities. **Usage** gives a valid invocation or explains how consumers use the file. **Outputs** covers results, destinations and side effects.
- **Notes & conventions** records assumptions and compatibility constraints. **Execution Modes** lists supported modes, selection and defaults. **TODOs** names only verified outstanding work. **Dependencies** distinguishes required and optional tools, libraries and inputs. Retain every field and explain any that do not apply. Remove stale claims as behavior changes.
- Use native comments or documentation after required preambles. Preserve shebangs, encoding declarations, licenses, directives and front matter. In Python keep a single first-statement module docstring with a meaningful summary. Use adjacent comments for the header if changing `__doc__` would alter help or other behavior. A header never replaces required source contracts.
- Preserve exact bytes for unsafe formats, including strict machine-readable files, generated or vendored content, binaries and data. Map each such path and its content digest to the full header and reason in a tracked, comment-capable manifest. Give the manifest its own inline header. Recheck mappings after changes. Never edit generated output by hand or bypass source identity, checkpoint or reviewer pin checks.
- Before merge, require automated checks against the Git inventory for 100% coverage of added, changed and renamed files. Reject missing, incomplete, duplicate or stale records and remove mappings for deleted paths. Report covered and total files separately for the diff and repository, including inline and mapped counts. Track legacy gaps until repository coverage reaches 100%. Require independent review of accuracy, provenance and relevant parser, help and scientific compatibility evidence. These instructions alone do not establish measured coverage.

## Documentation and safe command help for every change

Apply these rules to new and changed first-party code in the same PR. When behavior changes, update the affected callers, examples, configuration guidance and tests together.

### Source contracts

- Require 100% documentation of eligible modules, classes, functions and methods. Include private and nested definitions, constructors, properties, decorators, overloads, async code, callbacks, CLI entry points, maintenance scripts, tests, fixtures and maintained examples or embedded programs.
- Write a real first-statement Python docstring wherever valid. Follow PEP 257 and local conventions. Start with a concise English summary of observable behavior. For a test, identify the scenario and invariant. For a fixture, explain what it supplies and what it owns or restores.
- For nontrivial code, describe applicable parameters, types, shapes, units, defaults, return or yield values, errors, ordering, mutation, I/O, resource lifetime, concurrency, randomness and scientific assumptions. Follow the module’s field style. Where it uses reStructuredText, write `:param name:`, `:return:` and `:raises ErrorType:` as applicable. Match the signature exactly. Reject placeholders, copied boilerplate and summaries that only repeat the name.
- Use native documentation in other languages. For lambdas, stubs and source-sensitive constructs, document the binding or enclosing call with an unambiguous adjacent contract or a [verified mapping](Scripts/documentation_mappings.py). Identify each occurrence separately. Never substitute a mapping for a required docstring. Inspect changed host bytes and call sites before renewing source evidence.
- Apply SOLID, DRY and KISS. Keep responsibilities cohesive and dependencies explicit. Prefer a small function when it suffices. Reuse behavior only when the semantics match. Preserve public interfaces, numerical precision, data splits, random draw order, historical results, serialized names, cache identities, checkpoints and recovery. Check source-dependent hashes even for prose-only edits.
- For each source-sensitive recovery change, including documentation, [verify the final source bytes and checkpoint reads](docs/provenance.md#reviewing-cross-run-source-identities). Require independent evidence of equivalence for each exact alias. Stop if compatibility is uncertain.
- For every change to a [reviewer package input](Scripts/reviewer.sha256), bundled guide, inventory or builder, follow the [independent pin review procedure](docs/reviewer.md#reviewing-a-new-set-of-pins), including for documentation edits. Preserve historical verification and never approve changed bytes automatically.

### Public commands and arguments

- Document every public Make target and alias, across included files, generated rules, conditions and supported platforms. Group them by purpose in `make help`. Support `make <target> help`, `make help <target>`, `make help TARGET=<target>` and `make <target> ARGS="--help"`. Support `ARGS="-h"` where unambiguous. GNU Make handles bare `-h` and `--help`. Preserve existing help commands and the default goal.
- Derive help from the actual parser or verify generated metadata against it. Cover every exposed script, nested subcommand, positional argument, flag and alias. Explain purpose, type, accepted values, ranges, units, defaults including computed values, required inputs, conflicts, repetition, ordering, quoting and presets. Put script arguments inside `ARGS` and Make assignments outside it.
- Explain related YAML keys, environment and Make variables, actual precedence including explicit false and zero, prerequisites, outputs, logs, background execution, side effects, common errors and practical examples. For parameterless targets, say so and describe the operation. Keep secrets, personal paths and live values out of help.
- Detect help before operational expansion, include remakes, prerequisites or recipes. Route the whole request to offline, read-only help, even under parallel Make. Reject unknown, ambiguous and conflicting requests with nonzero status before any work. Preserve ordinary values containing help-like text. Standalone script help must also be safe.
- Never let help start training, install dependencies, scan datasets, access the network, send notifications, launch services, deploy, clean up, control processes or write files. Require no credentials, data, accelerator or running service.

### Extending Make help

Use the [offline examples](README.md#offline-make-help) as the user contract.
Practice in a disposable fixture. The following names are illustrative.

1. Give a fixture target `inspect-sample` an alias `sample-info`. List both in
   `PUBLIC_COMMANDS` and the index. Keep normal rules below the help branch.
   Give each name its own invocation and examples. Check both names against
   [rule discovery](Scripts/make_rules.py), including platform conditions.
2. Add a `show` subcommand with an integer `--limit` in the fixture parser.
   Let zero mean unlimited. Resolve an explicit value before YAML
   `sample.limit`, then fall back to 10. Preserve absence until resolution.
   Test missing values, zero, a CLI override and rejection of negative values.
3. Capture the reviewed parser snapshot and supply a [Note](Scripts/help_arguments.py)
   keyed by `("show", "--limit")`. Include units, bounds, effective default,
   repetition, YAML and precedence. Cover every action and alias. Test
   `make inspect-sample ARGS="show --limit 0"` with a recording launcher.
4. For a real addition, build one [Operation](Scripts/help_pages.py) per name.
   Register factories in [OPERATIONS](Scripts/help_dispatch.py). Replace only
   the marked Makefile region, including its markers, with `generated_region()`
   bytes. Review the full help path before renewing the [probe pin](Scripts/help_probe.py).
5. Compare each published argument section with the real parser and independently
   reviewed text. Add verified entries to [check_checkout](Scripts/cli_rollout.py)
   and pin reviewed sources and their consumers in the [registry](Scripts/cli_review_data.py).
   Update [expectations](Scripts/help_expectations.py) and [route tests](tests/test_make_help.py).
   Prove that deleting a page or changing an option fails verification.
6. Stage new files for discovery. With development dependencies and full local
   history, run `make check-docstrings` and `make check-help`. Inspect the JSON
   for both names, their routes and verified arguments. The [CI matrix](.github/workflows/help-coverage.yml)
   checks proposed merges against the PR base on Linux and macOS. Record
   untested hosts separately. Rollout blocks regressions. Run
   `make check-help ARGS="--final"` to reject unresolved coverage on this host.

### Verification before merge

- Compare the merge base and final head using the [source inventory](Scripts/language_inventory.py) and [documentation totals](Scripts/documentation_totals.py). Report direct and indirect numerators and denominators separately. Check meaning against behavior. Distinguish missing, flagged, inaccurate, corrected, blocked and excluded items. Explain each exclusion. Include new sites immediately and investigate removed ones.
- Require automated verification of 100% public target help and 100% exposed script argument documentation. Discover targets and options independently of help text. Test all five forms, aliases, standalone help, invalid requests, mixed goals and parallel execution in isolation. Check exact content and use sentinels to prove no operational work ran.
- During rollout, compare against the verified baseline and block new gaps or regressions. Record remaining gaps explicitly. Full enforcement requires 100% coverage across the repository. Never count routing alone as detailed help or text presence alone as correctness.
- With development dependencies available, run `python -m pytest -W error tests/test_documentation_mappings.py tests/test_documentation_totals.py tests/test_make_rules.py tests/test_make_help.py` for focused regression checks. These fixtures alone cannot establish repository-wide coverage.
- Run applicable tests and static checks. Record commands, results, skips and limitations in the PR. Obtain independent technical review of the final diff, resolve confirmed findings and repeat validation and review after changes. Preserve existing tests, warnings and coverage checks.

## Public citations and dataset reporting

- Before releasing results, inspect the exact snapshot for source datasets and cross-dataset comparisons. Verify redistribution rights, cite the original dataset and required papers in the public Zenodo metadata, and check the preview against [the publication guide](docs/zenodo.md). Keep the bibliography current. Cite the software and exact public version DOI in papers using the results.
- Verify the public community, DOI landing page, files and references before reporting a release. For CAIDA use, including comparisons, check the ignored version-specific report and previous receipts. Prepare the report for manual submission. Never send a form automatically or expose private contact details. Reconcile uncertain submissions before retrying.
- Record only confirmed receipts with `python3 -m Scripts.zenodo_publish --confirm-caida VERSION_DOI`. Preserve the local journals across retries. An unconfirmed report is outstanding even when the Zenodo release is public.

## Experimental architecture in pull requests

When preparing or reviewing a PR, inspect the actual source diff from the merge base to the PR head. Include pending edits when preparing a PR. Compare the behavior before and after the change with the [interactive diagram](docs/architecture/experimental-path/index.html).

A change is material if it alters entry points, stage handoffs, dataset or model data paths, persistence or recovery boundaries, or the conditions that control augmentation, stacking, evaluation or XAI. A flag or default that enables or skips a stage counts even if described as tuning. Routine fixes, tuning, tests, formatting and logging that preserve these relationships need no diagram update.

### Preparing a material change

Include the diagram update in the authorized PR work without seeking separate approval to edit the diagram. Commit and push only as authorized by the user.

1. Read the locally installed [Archify 3.5.0](https://github.com/tt-a1i/archify/releases/tag/v3.5.0) skill's `SKILL.md` and follow the [regeneration guide](docs/architecture/README.md). If the skill or its CLI is unavailable, report the missing prerequisite and affected paths as a blocker. Never hand-edit the generated HTML.
2. Retrace each affected entry point through calls, guards, reads and writes. Check which paths are required, optional or independently invoked.
3. Update [the editable JSON](docs/architecture/experimental-path/experimental-path.architecture.json) to reflect the changed behavior. Pin the reviewed source commit and verify node and connection citations against its files and line ranges. Recheck after each later source change, including rebases. Changing only the revision or rendering stale JSON is insufficient.
4. Regenerate [the standalone HTML](docs/architecture/experimental-path/index.html) with the guide's `finalize architecture` command. Require validation, delivery, provenance and browser checks to pass. Inspect the affected paths and source links in the viewer. Include both files in the same PR. Keep local evidence and receipts out of Git.

### Reviewing a PR

For a material change, verify both artifacts against the current PR source. If either is missing, stale or unverifiable, report a **blocking review finding** with the changed source locations, the claims or paths to correct, and the steps to regenerate and verify both files. In a review-only task, do not edit, commit or push, even with branch access. Permission to review does not grant permission to modify the branch.

These instructions guide agents that read them. They do not run automatically or enforce merges.
