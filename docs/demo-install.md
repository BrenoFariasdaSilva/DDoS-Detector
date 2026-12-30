# Clean CPU demo installation

Use a checkout you trust, GNU Make, CPython 3.12 with ensurepip and venv,
and either prepared local assets or internet access to PyPI and the browser download service.
The lock targets macOS on Apple silicon and Linux x86-64 with glibc.
The validation jobs use Ubuntu 24.04 and a Mac with arm64 Python.
Windows, Intel macOS, Linux arm64, musl and other Python versions are
outside this matrix. System libraries such as those required by Chromium
must already be present. Native setup leaves system packages and services alone.

The demo covers synthetic and Wine CPU classification, saved-result analysis with NumPy, pandas, SciPy,
scikit-learn and matplotlib, the Streamlit dashboard and headless
Chromium automation. Keep using the [regular setup](../README.md#setup)
for production experiments, training, CUDA, native estimators and optional
generators. These commands leave the production and dashboard environments
alone. They do not read traffic, provision a dataset or start a server.

## Verify or keep an installation

From the checkout root, choose one action. Both create a new private
directory, even on repeat runs. Neither requires activating a virtualenv.

```sh
make demo-smoke PYTHON_CMD=python3.12
make demo-bootstrap PYTHON_CMD=python3.12
```

The first command removes the environment after checking it. The second
retains a successful environment. Both remove a failed installation during
normal error handling. After power loss or a hard interruption, inspect
the chosen parent and confirm ownership before removing an abandoned
directory. Never reuse an incomplete environment.

The final JSON line gives the interpreter, architecture, lock SHA-256,
elapsed seconds for each stage and total elapsed seconds including parser
setup. The total ends before disposable cleanup. The installer verifies one private lock snapshot throughout setup. It refuses success if the source or copy changes. A retained environment
also reports its absolute path in `environment`. Use that path in place of
the example below. Playwright needs its private browser directory on later
runs.

```sh
DEMO="/path/to/ddos-demo-example"
make ablation-help PYTHON="$DEMO/bin/python"
PLAYWRIGHT_BROWSERS_PATH="$DEMO/browsers" "$DEMO/bin/python" -m Scripts.demo_verify
```

A successful run checks pip dependency consistency and exact installed
versions, imports the analysis and dashboard modules, calls the analysis
CLI help, runs JavaScript in a real offline Chromium page and navigates
the dashboard against generated fixtures. The browser smoke check uses
Playwright's headless shell. It does not certify a full browser installation
for unrelated export tools. Any failed stage returns a nonzero exit code.
Online setup downloads the locked YAML parser before selecting the parent.
For a fresh local install without network access see [disconnected use](#disconnected-use).

## Run the CPU experiment

After bootstrap, select the reported interpreter. With the locked environment
already active, plain `make demo` uses its `python3`. No network, service,
notification, GPU, raw traffic, model loading or installation is involved in
the experiment. Run from the checkout root.

```sh
make demo PYTHON_CMD="$DEMO/bin/python"
make demo PYTHON_CMD="$DEMO/bin/python"
make demo PYTHON_CMD="$DEMO/bin/python" ARGS='--demo-profile small --fresh'
```

Read the final JSON line. The first run in an empty profile fits **one**
depth-two decision tree for synthetic data or Gaussian naive Bayes for Wine. The second verifies the same files and reports
`fits=0` and `pending=0`. A fresh run uses a unique child of the selected
output parent. To replay that run, pass the **parent** of its reported
`directory` as `--demo-output` with the same profile and `--resume`.
Failures return nonzero. Preserve conflicting artifacts and use a fresh
directory. The command never removes an earlier run.

### Experiment options

Pass flags inside `ARGS`, with double quotes around paths containing spaces.
Explicit flags override the selected YAML and then the defaults below.
`--config` selects one YAML file instead of the checkout's config.yaml.
Old profiles and missing default files retain these defaults.

| CLI | YAML | Default and constraints |
| --- | --- | --- |
| `--demo-profile` | `demo.profile` | `tiny` (64 rows), `small` (128 rows) or [`wine`](../examples/wine/README.md) (178 real rows) |
| `--demo-output` | `demo.output` | `~/.local/state/ddos-detector/demo` or a private directory outside the checkout, without symlinks or parent traversal |
| `--fresh`, `--resume` | `demo.fresh` | Boolean, false reuses validated predictions |
| `--enable-provenance`, `--disable-provenance` | `provenance.enabled` | Boolean, true records the current attempt |
| `--provenance-dir` | `provenance.directory` | Null uses `~/.local/state/ddos-detector/provenance`. Keep separate from demo results |
| `--provenance-policy` | `provenance.policy` | Consumer setting only, `compatibility` (default) or `strict` for verification |

### What is measured

Both synthetic controls are generated locally from row numbers and can be
redistributed with the code. The two predictors are modular sequences. The
binary label uses their sum with a deterministic flip every thirteenth row.
The stratified 75/25 split and CPU tree use seed 42. Training sees only the
training partition. No tuning, selection, augmentation or ensembling occurs.

| Profile | Train / test | True normal predicted normal / attack | True attack predicted normal / attack | Accuracy | Weighted F1 |
| --- | --- | --- | --- | --- | --- |
| tiny | 48 / 16 | 6 / 1 | 3 / 6 | 0.75 | 0.75 |
| small | 96 / 32 | 10 / 6 | 1 / 15 | 0.78125 | 0.7757757757757757 |

These are deterministic regression controls. They cannot estimate live
detection performance or support population-level inference. Exact held-out
predictions and counts must match independently measured controls. Stacking
metrics must agree with scores derived from those counts to absolute and
relative tolerance 1e-12 for floating-point rounding. Attack is positive.

Each locked profile directory contains ordered rows and split positions in
`fixture.json`, held-out `predictions.json` in test order, a canonical
40-column `cache.csv`, identical `cache.bak.csv` and a `report.json` summary.
The namespace is reserved for these demo profiles. Keep it separate
from production resume directories. Timings are unmeasured in the CSV.
The prediction file is the recovery point. Missing exports are rebuilt from
verified predictions. Earlier interruption can require one fit. Conflicting
files, missing predictions beside existing results, and concurrent writers
fail closed. Changing only provenance never changes cache reuse. A new
manifest on replay describes the lookup and leaves historical authorship
unknown. Disabled capture requires no manifest directory.

## Replay verified results

With the locked environment active, run `make demo-analysis`. You can also
select the retained interpreter with `PYTHON_CMD="$DEMO/bin/python"`.
This independent action runs offline without training, deserializing models,
reading raw traffic or launching the CPU experiment. The
[synthetic manifest](../examples/demo-analysis/manifest.json) identifies a
redistributable, hand-authored CSV control. It contains no traffic or measured
claims about an actual detector.

Three records reconcile into two observations and one duplicate. The single
grade B augmentation comparison has one pair. Accuracy rises from 0.500 to
0.625 in the constructed example. One weighted F1 score is missing.
No experiment plan or split proof is supplied. Completion is unknown and
there is no basis for causal inference or an uncertainty estimate.

The final JSON line identifies the verified report and snapshot. Every run
uses a new private directory. Keep it private since the directory includes
the selected CSV copies, inventory, local paths and report. A run is complete
only with a successful exit and `verified.json`. Preserve older runs. An
interrupted directory without this receipt is incomplete.

### Replay options

Use `ARGS` for explicit settings, which override the selected YAML.
`--config` selects a profile instead of config.yaml. Relative paths start
at the working directory.

| CLI | YAML | Default and constraints |
| --- | --- | --- |
| `--results-manifest` | `demo_analysis.manifest` | Null selects the synthetic manifest. Otherwise give a trusted JSON path |
| `--results-archive` | `demo_analysis.archive` | Null selects files next to the manifest. Otherwise give the ZIP path |
| `--analysis-output` | `demo_analysis.output` | `~/.local/state/ddos-detector/analysis` or a private parent outside the checkout |
| `--enable-provenance`, `--disable-provenance` | `provenance.enabled` | Boolean, true reads available local run evidence |
| `--provenance-dir` | `provenance.directory` | Null selects `~/.local/state/ddos-detector/provenance`, separate from output |
| `--provenance-policy` | `provenance.policy` | `compatibility` retains unknowns. `strict` requires enabled, verified evidence |

Run evidence is optional in compatibility mode. A results-only replay cannot
supply historical training provenance. The input inventory and snapshot
checks always apply. Analysis uses the standard unfiltered study defaults
with plots off, independent of local training or ablation filters.

### Supply a private subset

```sh
make demo-analysis ARGS='--results-manifest "/private/subset manifest.json" --results-archive "/private/subset.zip"'
```

Use the example JSON schema and independently known counts and SHA-256
digests for the original bytes. Trust the manifest separately. A matching
digest establishes byte equality, not authenticity. Use one exact dataset
identity per replay. Copy its CSV field literally, including any path or
trailing slash. This identity is never used to open a file. Declare only
`Stacking/<name>_Results.csv` or `Stacking/Cache_Results/<name>_Results_Run_N.csv`
members, where N is a positive run number. Use letters, digits, spaces,
underscores and hyphens in the name. Keep the original result schema,
identity fields, source, run, augmentation ratio and accuracy. Versioned
caches require the exact Stacking header and version. Historical CSVs need
no retroactive provenance.

The optional ZIP must contain exactly the declared files at those relative
paths, stored or deflated. Omit directory entries, links, encrypted members,
unrelated files and duplicate names. The reader limits the archive and total
decoded input to 8 MiB each, individual CSVs to 4 MiB and 100,000 cells,
the inventory to 32 members and the replay to 2,000 records. Replay fails
on mismatched counts, conflicting observations, missing identities,
unsupported schemas, unsafe names, invalid pair values or damaged exports.
Use the full ablation workflow for larger or mixed datasets.

The demonstration makes no claim to reproduce a historical subset without
its original inventory, files and analysis settings.

## Demonstrate checkpoint recovery

With the retained environment active, run `make demo-recovery`. Alternatively
use `make demo-recovery PYTHON_CMD="$DEMO/bin/python"`. Each invocation
creates its own private exercise directory. The command uses no user jobs,
services, real memory exhaustion, reboots, external notifications or traffic.
It never scans for processes to stop. Each supervised worker starts a new
session with a separate home, one CPU thread per numerical library and no
inherited boot registry. Both profiles use the same scientific settings as
[the CPU experiment](#run-the-cpu-experiment).

The exercise first runs both configurations without interruption. A second
worker finishes the first profile, checks the cache and backup and durably
publishes its receipt. It then exits with a **simulated** allocation failure.
The production supervisor checks the marker and schedules one immediate retry.
The adapter verifies the released lock and checkpoint before permitting this
retry. A separate control cancels the scheduled retry by invoking the
isolated supervisor's own interrupt handler after the worker has exited.
No signal is sent to another process.

| Scenario | Worker launches | Actual fits | Pending at end |
| --- | --- | --- | --- |
| Uninterrupted | 1 | 2 | 0 |
| Managed restart | 2 | 1 before restart and 1 after it | 0 |
| Deliberate cancellation | 1 | 1 | 1 |

The final JSON reports two completed profiles, one preserved result, zero
repeated fits, one pending profile at restart and zero cancellation retries.
The verifier checks individual estimator calls, logical execution IDs,
physical attempts and session ownership. Exact file digests must agree for
the fixture, predictions, both cache copies and report. Enabled provenance
adds six distinct records, including a lookup for the preserved profile.
Operational timestamps and attempt identifiers are excluded from scientific
equality. A failed run exits nonzero. Preserve incomplete directories for
diagnosis. Only a successful exit with `verified.json` establishes completion.

### Recovery options

Pass flags through `ARGS`. Explicit flags override the YAML selected with
`--config`, which defaults to config.yaml. For example, use
`make demo-recovery ARGS='--first-profile small --worker-seconds 90'`.

| CLI | YAML | Default and constraints |
| --- | --- | --- |
| `--recovery-output` | `demo_recovery.output` | `~/.local/state/ddos-detector/recovery-demo` or a private parent outside the checkout |
| `--first-profile` | `demo_recovery.first_profile` | `tiny` or `small`. The other profile follows |
| `--worker-seconds` | `demo_recovery.worker_seconds` | Integer 5–120 seconds per worker, default 60 |
| `--enable-provenance`, `--disable-provenance` | `provenance.enabled` | Boolean, true captures each attempt |
| `--provenance-dir` | `provenance.directory` | Null selects `~/.local/state/ddos-detector/provenance`, separate from the exercise |
| `--provenance-policy` | `provenance.policy` | Consumer setting only, `compatibility` or `strict` |

The cooperative deadline includes scientific imports. Disposable workers
also have a local exit timer with two seconds of grace. A separate local
supervisor timer allows two such budgets plus 15 seconds for coordination.
The caller requests a cooperative stop on interruption and waits for the
owned process. This exercise substitutes local evidence for kernel probes
and reaps known leaf workers directly. It does not test kernel victim
selection, process-group termination, service installation or a real boot.

## Verify dashboard downloads

After `make demo-bootstrap`, set `DEMO` to the printed environment directory.
Run the integration test from the repository root on a supported platform.

```bash
PLAYWRIGHT_BROWSERS_PATH="$DEMO/browsers" make demo-dashboard-test PYTHON_CMD="$DEMO/bin/python"
```

The test generates fresh synthetic CPU, replay and recovery results under
a temporary home. It also fits and replays the Wine profile and checks the
downloaded model, feature count, holdout size and scores. Both configurations
keep provenance enabled. It copies the CPU caches and recovery summary into the dashboard's
Stacking layout and the published replay into an ablation directory. It
launches a private loopback Streamlit server and verifies read-only access
with Chromium. It also checks an invalid pointer and an empty selection.
The dashboard never starts training. The test prepares the fixtures first.

A separate 50,001-row inventory tests the paging boundary. Its numbered
rows are test data with no scientific meaning. The test compares these
three downloads independently.

| Download | Contents |
| --- | --- |
| Filtered visible columns CSV | All matches in the loaded table in server sort order, including rows on other grid pages. Grid header clicks are local. |
| Publication ZIP | CSV and escaped LaTeX for the study selection before table controls. Oversized reports use only the selected report page of up to 100 matching source rows. |
| Original snapshot file | Complete unfiltered file when within the download budget. Larger files show verification instructions and the digest. |

The ZIP manifest records the snapshot, table, scope, report page and
published source count. Indexed tables also record the match count before
paging. A source row can expand into several metric rows, so compare
`analytical_rows` to the export and use one-based `Source row` values to
trace records. For example, page 2 of the unfiltered test inventory contains
rows 101–200 even with a 50-row grid. The test checks both file formats,
verifies the original bytes, finds the last record by search, then removes
its own temporary data.

## Settings

| CLI via Make ARGS | YAML | Default and constraints |
| --- | --- | --- |
| `--config PATH` | Selects one configuration file | Repository `config.yaml` if present. An explicit file must exist. |
| `--demo-parent PATH` | `demo_setup.parent` | Existing private directory outside the checkout. Defaults to the system temporary directory for smoke and the home directory for bootstrap. |

An explicit path overrides YAML. Use a local directory with adequate
space for wheels and Chromium. Avoid traversal, symlinks and the filesystem
root. A parent can contain spaces. Quote the argument inside `ARGS`.
Conflicting repeated flags and unknown keys inside `demo_setup` fail.
The setting stays out of scientific configuration hashes.

```yaml
demo_setup:
  parent: "/existing/private/demo area"
```

```sh
make demo-smoke PYTHON_CMD=python3.12 ARGS='--config "local demo.yaml" --demo-parent "/existing/private/test area"'
```

## Disconnected use

Prepare assets once while connected on the same platform and architecture.
The destination must be new, outside the checkout and free of symlinks.
Transfer the whole directory to the offline machine together with the
matching public checkout. Keep the browser ZIP intact. Check redistribution
terms before sharing third-party wheels or Chromium.

```sh
make demo-assets PYTHON_CMD=python3.12 ARGS='--online --demo-assets "/private/path/assets"'
make demo-smoke PYTHON_CMD=python3.12 ARGS='--offline --demo-assets "/private/path/assets"'
make demo-bootstrap PYTHON_CMD=python3.12 ARGS='--offline --demo-assets "/private/path/assets"'
```

Both installation targets use pip with local wheels only in offline mode.
The copied lock must match exactly. pip verifies wheel hashes and setup
checks the browser SHA-256 before extraction. A missing wheel, changed lock
or damaged archive fails the install. Prepare a new directory online.
The host still needs Python, venv and Chromium system libraries. For strict
isolation deny outbound traffic at the OS boundary as well. The switch
controls demo setup only. Run the installed demo locally with the retained
interpreter. Use this check again after moving assets or changing machines.

```sh
PLAYWRIGHT_BROWSERS_PATH="$DEMO/browsers" make demo-verify PYTHON_CMD="$DEMO/bin/python"
```

Explicit CLI settings take precedence over the selected YAML. The default
is online preparation. `--offline` and `--online` select `demo_setup.offline`.
`--demo-assets` selects `demo_setup.assets`, defaulting to
`~/.local/share/ddos-detector/assets-<sys.platform>-<platform.machine>`.
Without host PyYAML, a possible offline setting requires local parser
wheels at the default or CLI location before YAML can be read. Supply
`--online` only when downloads are intended. Installation always uses
the pinned parser to read the final settings.

```yaml
demo_setup:
  offline: true
  assets: "/private/path/assets"
demo_container:
  volume: ddos-demo-review
  task: demo
demo:
  profile: tiny
provenance:
  enabled: true
```

### Local CPU container

Use a local Docker Unix socket, Buildx and Linux amd64 support (emulation
can be slow on ARM). The host wrapper needs Python 3.12 with PyYAML.
Substitute a suitable interpreter for `$DEMO/bin/python`. Online preparation
uses a digest-pinned Python base, dated signed Debian indexes and the
locked wheels and browser. Only the public paths in the Dockerfile
allowlist enter the build. Review those files for local edits first.
Use Make from the same checkout for both actions. No registry push is needed.

```sh
make demo-container-build PYTHON_CMD="$DEMO/bin/python" ARGS='--online'
make demo-container-run PYTHON_CMD="$DEMO/bin/python" ARGS='--offline --container-task demo-verify'
make demo-container-run PYTHON_CMD="$DEMO/bin/python" ARGS='--container-task demo --demo-profile tiny'
make demo-container-run PYTHON_CMD="$DEMO/bin/python" ARGS='--container-task demo-analysis'
make demo-container-run PYTHON_CMD="$DEMO/bin/python" ARGS='--container-task demo-recovery'
```

Run always disables networking and pulling. A changed context needs a new
online build. The image runs as UID and GID 10001 with dropped capabilities,
a read-only root, temporary scratch space and a named volume at `/results`.
`--container-volume` selects `demo_container.volume` (default `ddos-demo-results`).
Use the prefix `ddos-demo-` and 1 to 48 lowercase letters, digits or hyphens.
Only local demo-labelled volumes with no driver options can be reused.
Repeat training on the same volume to check cache reuse. A fresh name
isolates new results. Retain volumes containing results you need.

`--container-task` selects `demo_container.task` (default `demo`).
Only the four targets shown above run. The training profile accepts
`tiny`, `small` or `wine` through `demo.profile` or `--demo-profile`.
Experiment tasks honor `provenance.enabled` and its CLI switches.
The wrapper forwards only these controls. Host configuration files,
credentials, private datasets and arbitrary output paths stay outside the image.
The image includes the verified public Wine data and attribution.
Review the base digest, archive date and both browser hashes when upgrading.

## Regenerate the lock

```sh
make demo-lock-check PYTHON_CMD=python3.12
make demo-lock PYTHON_CMD=python3.12
```

The check compares bytes without updating tracked files. The second
command replaces only [the generated lock](../requirements-demo.lock).
Use a task branch and inspect the resulting diff. The resolver runs in a
temporary environment, with [pinned resolver wheels](../requirements-demo-tools.in).
It reads [direct inputs](../requirements-demo.in) including the dashboard
requirements, applies the production versions as constraints, and resolves
both wheel targets at the UTC cutoff in [the generator](../Scripts/demo_lock.py).
Identical requirements are shared. Differences carry platform markers.
Each package pin includes acceptable SHA-256 digests. Installation allows
only binary wheels and does not resolve unlisted dependencies.

When updating dependencies, review the input files, resolver version,
cutoff and platform-specific packages. Refresh any browser version
assertions with the Playwright pin. Rerun both Make checks and inspect
the Linux dashboard integration result. The lock depends on the continued
availability of indexed wheels. The Playwright wheel pins Chromium and
FFmpeg revisions. Playwright downloads these separately over HTTPS.
The Python wheel hashes do not cover browser binaries or system libraries.
