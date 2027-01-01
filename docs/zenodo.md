# Local Zenodo result bundles

For an offline check of two prepared JSON inventories, see
[Compare supplied inventories](ablation/README.md#compare-supplied-inventories).

Run at the checkout root with Git, Make, Python 3.12, lsof and the free
Zstandard CLI (1.5.x or later 1.x). On macOS install with `brew install zstd`
(lsof ships with macOS). On Ubuntu 24.04 use `sudo apt install zstd lsof`.
Check `zstd --version`. Install the project color dependency with
`python3 -m pip install -c requirements.txt colorama`. Terminal output uses
cyan for progress, green for success, yellow for warnings and red for errors.
Redirected output stays plain. Set `NO_COLOR=1` to disable terminal colors.

```sh
make zenodo-bundle-dataset DATASET="CICDDoS2019" MODE=results-only
make zenodo-bundle-dataset DATASET="LATAM DDoS IoT" MODE=full
make zenodo-bundle-all MODE=results-only
make zenodo-bundle-all MODE=full
```

## Which directories count as datasets?

Both modes and the publisher's combined and separate generation paths skip
the following names **only directly under `Datasets/`**. Matching ignores
case and requires the whole name. For example, `logs` and `Logs` are skipped,
while `Logs-2026` remains eligible. Explicit `DATASET` selection requires the
exact name of an eligible directory. If none remain, generation stops.

| Producer or discovery rule | Reserved directory names |
| --- | --- |
| [Cross-dataset ablation](../utils/ablation/discovery.py) | `ablation` |
| [Baseline evaluation](../main.py) and shared logging | `Results`, `Logs` |
| [Conversion](../dataset_converter.py) and [augmentation](../wgangp.py) | `Converted`, `Output`, `outputs`, `Data_Augmentation` |
| [Descriptor](../dataset_descriptor.py) and [group comparisons](../utils/descriptor_groups.py) | `Dataset_Description`, `Preprocessing_Summary`, `Data_Separability` |
| [Feature selection](../genetic_algorithm.py), PCA, RFE and Extra Trees | `Feature_Analysis`, `ga_progress` |
| [Optimization](../hyperparameters_optimization.py) and [legacy trial cache](../utils/hpo_trial_cache.py) | `Hyperparameter_Optimization`, `Classifiers_Hyperparameters` |
| [Stacking and explainability](../utils/stacking/defaults.py) | `Stacking`, `Cache_Results`, `Explainability` |
| [Generated directories excluded from descriptor inputs](../utils/descriptor_inputs.py) | `Cache`, `Classifiers`, `__pycache__` |

Discovery never applies this list inside a dataset. For example,
`Datasets/Example/Stacking/Cache_Results/` still follows the selected content
policy. Custom output names outside the [reserved list](../Scripts/zenodo_roots.py)
are not inferred from local configuration.

## Choose the content

Both targets default to `MODE=results-only` and reject unknown modes. Add
`DASHBOARD=1` or `ZSTD_LEVEL=3` to either command. Check the console and
the manifest's `mode` field to identify the selected policy.

| Content | `results-only` | `full` |
| --- | --- | --- |
| Reports, figures, verified Statistics sets and stable GA fitness results | Yes | Yes |
| Stacking run CSVs, numbered CSV backups and Run_Metrics.csv | Yes | Yes |
| Feature and parameter report JSONs and training metric histories | Yes | Yes |
| Models, scalers, serialized checkpoints, split caches and worker arrays | No | Yes |
| Raw, converted and generated traffic, including augmented sample CSVs | No | Yes |
| System metadata, links, locks, logs, unrelated backups and suspected private files | No | No |

**Full mode is for private local storage.** It includes other regular files
even when their format is unfamiliar. Check redistribution rights for traffic
and review opaque files and the manifest before sharing. An archive that
passes integrity checks still needs publication review.

Each invocation prepares one private local snapshot in the Git-ignored repository directory
`Bundle/<UTC date and time>-<mode>-<first 16 archive SHA-256 digits>/`.
For example, `Bundle/2026-12-20T174035.123456Z-results-only-b8374a73153e668e/` sorts by
the manifest's `prepared_utc` time, including microseconds. Repeated builds
keep the same hash for identical archive bytes. Existing folders keep their
names and remain restorable. An exact name collision stops the build.

Sizes use decimal units (1 GB = 1,000 MB). Space saved compares the full sizes of included files with the compressed archive across all parts. It excludes the manifest and optional dashboard copy.

The two targets select one exact name or all visible, ordinary immediate
subdirectories of Datasets, including incomplete and empty ones. Names must
be portable POSIX paths without backslashes or colons. Make variables are
trusted command input. Use one DATASET assignment. No training, upload,
deployment or record creation takes place.

## What to review

An individual bundle includes the exact dataset name after `DDoS-Detector-`.
This applies to both modes, whether you select one dataset or choose
**One bundle per dataset**. For example, a CAIDA 2007 download contains

```text
DDoS-Detector-CAIDA 2007-2026-12-20T174035.123456Z-results-only-b8374a73153e668e.json
DDoS-Detector-CAIDA 2007-2026-12-20T174035.123456Z-results-only-b8374a73153e668e.tar.zst
```

The snapshot directory stays unchanged. Existing downloads still restore
without renaming. Combined bundles keep the original filenames, even when
only one dataset is available.

```text
DDoS-Detector-2026-12-20T174035.123456Z-results-only-b8374a73153e668e.json
DDoS-Detector-2026-12-20T174035.123456Z-results-only-b8374a73153e668e.tar.zst
```

* The JSON manifest is the single index. Inspect selected scopes, paths, sizes,
  hashes, exclusions and reasons before sharing anything. The Git revision
  identifies the checkout used to package results. It cannot establish which
  revision produced them. The hash prefix identifies identical archive bytes
  across reruns even when preparation times differ.
* Split archives append `.part001`, `.part002` and so on to the `.tar.zst` filename.
  The archive contains complete eligible files relative to Datasets.
  Both modes keep Stacking run identities and paths, including
  `Stacking/Cache_Results/*_Run_1.csv` and its `.csv.bak` copy when present.
  A backup without a primary retains its original name. No run is combined,
  deduplicated or promoted from a backup.
  Statistics/Manifest.csv requires complete, matching snapshot IDs, all
  referenced files, hashes and CSV row counts. A broken dependency fails the build.
* Results-only excludes model artifacts such as PT, PKL, PLK, pickle, joblib
  and ONNX. Full mode copies them as opaque bytes. Never load untrusted models.
  Stable GA fitness SQLite files
  are copied without opening a database. Journal, WAL or SHM files block the
  snapshot. Other databases require review.
* Both modes exclude hidden files and suspected private configuration.
  The Stacking exporter writes a chart named
  `Stacking/Statistics/Across_Runs/Configuration_Means.png`. Both modes
  accept this exact path under a dataset only when the chart has a PNG
  signature and its own `Statistics/Manifest.csv` verifies the hash.
  Private parent directories and unlisted copies remain excluded.
  A text scan flags common credential and machine
  path markers. **Everything remains private pending human review**, including
  names in the index, images, opaque binaries, metadata and classifier matches.
  Heuristics cannot prove absence of sensitive data or establish licenses.
  Resolve flagged omissions and verify permissions before publication.
* With DASHBOARD=1, `dashboard/` holds additional byte-for-byte copies of
  eligible results-only dashboard sources and Statistics dependencies.
  If a Statistics report requires full-only content, the companion request
  fails with the member path. Use full mode without `DASHBOARD=1` to keep
  that report intact. Companion hashes are
  checked against the full inventory. Point `make dashboards DASHBOARD_RESULTS_ROOT="/absolute/path/to/dashboard"`
  at this tree. Existing [reader limits](../DASHBOARDS.md#files-and-limits)
  still apply. Converted traffic inventory and private diagnostics are absent.
  A future app can ship this directory separately without fetching the archive.

## Snapshot and compression

Use a quiet local filesystem with reliable inode and nanosecond change metadata.
The packer checks visible writers with lsof before and after, compares sorted
inventories (mode, device, inode, size, modification and change times), and
verifies every archived byte against preflight SHA-256. The manifest lists
exclusions as observed at preflight. The archive and dashboard omit known
operating system metadata, including Finder `.DS_Store`, `Icon` (with or
without a trailing carriage return), AppleDouble `._*`, Windows `Thumbs.db`
and `desktop.ini`, and Linux `.directory` files. System directories such as
`__MACOSX`, `$RECYCLE.BIN`, `System Volume Information`, `.Trash-1000` and
`.thumbnails` are excluded from dataset discovery and result selection.

Metadata can appear, change or disappear between scans. The comparison
ignores its changes and associated parent directory size and timestamps.
Parent mode, device and inode remain checked. Only writable descriptors
matched by device and inode to single-link metadata files are exempt.
Other writers still block packaging. On an inventory mismatch the error
identifies a changed relative path. This detects concurrent
changes within the observed scope. It cannot establish experiment completion
or detect invisible writers reliably on remote filesystems. Wait for a quiet
interval if it fails. It never stops or locks a producer. Temporary directories
are private and removed on handled failure. A hard interruption can leave
a hidden .preparing- directory. Only a verified snapshot gets a final name.

Python streams normalized PAX TAR to one zstd thread with fixed level 3
(allowed 1–9). No intermediate TAR. Budget for input bytes plus 2%, 32 KiB
per entry, 16 MiB reserve and the optional companion. A macOS zstd 1.6.0
sample of 56,006,599 bytes used up to 512 KiB from each of the 32 largest
non-traffic files per format (CSV, JSON, PT, PKL, joblib, PNG). Wall time
includes pipe I/O. RSS is the compressor peak from /usr/bin/time -l.

| Level | Input / output | Seconds | RSS MiB |
| --- | ---: | ---: | ---: |
| 1 | 2.73 | 0.37 | 3.52 |
| 3 | 3.40 | 0.41 | 5.72 |
| 6 | 3.65 | 0.59 | 7.52 |

Level 3 captured most of the measured savings at lower cost than 6.
Actual archive size depends on the full inputs.

## Restore and quota

Keep one manifest and its archive or parts together. The enclosing directory
can be renamed. Restore checks that both filenames match the manifest metadata.
Older bundles with `manifest.json` and either `results.tar.zst` or an unprefixed
dated archive remain supported, including split files.

Authenticate the index independently
before trusting its hashes. Choose a new destination outside Datasets with
space for the uncompressed results. Its parent must exist.

```sh
python3 -m Scripts.zenodo_bundle restore "Bundle/<snapshot>" "$HOME/restored-results"
```

Above 50,000,000,000 compressed bytes the archive is split at that byte
boundary into .part001, .part002 and so on. Restore checks each ordered
part first, streams their concatenation through SHA-256 and zstd, rejects
unexpected members, unsafe paths and links, then checks sizes and file
hashes before exposing the restored tree. The same checks run during packaging.

[Zenodo file rules](https://help.zenodo.org/docs/deposit/manage-files/)
allow 50 GB uploads and 100 files, with 50 GB total by default. Count the
index too. The printed overage is for the index plus archive only. Check
[available quota](https://help.zenodo.org/docs/deposit/manage-quota/) and
allocate any extra bytes before attempting a deposit. Up to 150 GB extra
can be shared across records. Splitting does not increase the record quota.
If insufficient, resolve capacity with Zenodo before proceeding.

Run fixtures with `python3 -W error -m unittest discover -s tests -p test_zenodo_bundle.py`.

## Publish a reviewed snapshot

The required destination for individual and combined results is the
[Breno Farias da Silva Zenodo community](https://zenodo.org/communities/brenofariasdasilva/).
The publisher checks both the slug and permanent community ID
(`08c25108-6909-4473-b376-682eb5f7d70d`). There is no standalone release option.
Use an account allowed to submit under the community’s
[submission policy](https://help.zenodo.org/docs/communities/manage-community-settings/review-policy/).

* **Save draft** selects the community on a new or unassigned draft and
  reads the selection back. It never submits the draft for review.
  A conflicting destination blocks the run. Inspect the existing draft
  before retrying.
* **Publish verified draft** checks local approval, remote files and metadata,
  then verifies the receiver again and submits through Zenodo’s community
  review workflow. A later version can publish directly only when Zenodo
  shows the required community on its parent and no review is attached.
* If review is pending, wait for Zenodo’s decision and rerun with the same
  `--bundle` path. Keep the journal. The publisher checks the existing record
  without resubmitting. Both `PUBLISHED` and `NO CHANGE` require anonymous
  verification of community membership, open access, DOI, version and files.

Run `make zenodo-publish` from the checkout root to open the same interactive
menu as `python3 -m Scripts.zenodo_publish`. Pass trusted CLI options through
`ARGS` on the Make command line. Keep credentials out of `ARGS`.

```sh
make zenodo-publish ARGS="--help"
make zenodo-publish ARGS="--bundle 'Bundle/<snapshot>' --dry-run"
```

The standalone publisher uses Python 3.12 on macOS or Linux, the local
bundle tools above and the [Zenodo deposition API](https://developers.zenodo.org/).
The bundler and restore command stay offline. No account or environment file
is needed for those commands or the publisher's dry run.

```sh
python3 -m Scripts.zenodo_publish
python3 -m Scripts.zenodo_publish --dataset 'LATAM DDoS IoT' --dry-run
python3 -m Scripts.zenodo_publish --all --dry-run
python3 -m Scripts.zenodo_publish --separate --dry-run
python3 -m Scripts.zenodo_publish --bundle 'Bundle/<snapshot>' --dry-run
python3 -m Scripts.zenodo_publish --bundle 'Bundle/<snapshot>' --draft-only
python3 -m Scripts.zenodo_publish --bundle 'Bundle/<snapshot>' --publish
```

When generating, choose **All datasets** to see the layout menu before
choosing the content mode. **One combined bundle** (`--all`) invokes
`zenodo-bundle-all` once. **One bundle per dataset** (`--separate`) runs
`zenodo-bundle-dataset` for each discovered name in order. The selected
mode applies to every bundle. Cancel at the layout menu to generate nothing.

Choose the action **before generation**. Save a draft, request publication
after verification, generate locally only, or cancel without creating any
files. For separate bundles, choose once for the whole batch or assign each
dataset an action up front. Cancel during planning to stop the entire run.
Once generation starts there are no more prompts. Full mode only offers
local generation or cancellation.

If generation fails before the batch is complete, the publisher has not
started uploading it. The publisher reports known Statistics, disk space
and active writer problems without printing raw subprocess output. For
the exact failing path, run the corresponding local bundle target, e.g.
`make zenodo-bundle-dataset DATASET="LATAM DDoS IoT" MODE=results-only`.
If a Statistics report is inconsistent, regenerate the complete report.
Keep the original manifest and its checksums intact. You can select the
verified snapshots with repeated `--bundle` options and one action.

The publisher verifies each snapshot and shows its local preview. You can
save a private draft for a first upload or a new version before approving
the manifest. For a new version, the publisher checks the journaled parent
record and reuses descriptive metadata from that version when preparing
the draft. The offline preview does not fetch the parent. The publisher
replaces files only in the new draft and keeps the published version intact.
Zenodo may clear the version field. The publisher checks the inherited
description and other metadata against the parent in that case. If creation
was interrupted, retry with the same bundle. Recovery requires one matching
unsubmitted draft in that series and checks its files against the parent.
If the draft is missing or ambiguous, inspect the account and journal before
retrying.
When resuming an unapproved version draft, the publisher keeps edits
already made on Zenodo. Before publishing, include the final metadata in
the local review file. Publication writes that reviewed proposal to Zenodo.
Select the same snapshot after review to publish it without rebuilding.
Existing snapshots retain the action menu after preview unless you specify
an action flag. Each dataset series shares a journal across its snapshots.
The publisher retries interrupted reads and transient HTTP errors such as 504
up to twice, with a fresh connection each time. It never automatically retries
a write in the HTTP client. After an uncertain write, check Zenodo and keep
the journal. An ambiguous draft creation requires manual reconciliation.

A blocking error stops the batch. The printed resume command starts with the
failed snapshot and includes consecutive remaining snapshots with the same
action. Resume later groups separately. Repeat `--bundle` with an explicit
action to reuse snapshots in order without generating new manifests.

```sh
python3 -m Scripts.zenodo_publish --draft-only --bundle 'Bundle/<first>' --bundle 'Bundle/<second>'
```
Existing selection never rebuilds. Terminal colors follow the bundler and
are disabled by redirection or `NO_COLOR=1`.

Noninteractive runs require one source and one
action. Generation flags create new results-only files even on a dry run.
Use the exact same directory for review, retry and release. Full archives
can only be generated or checked locally. Allow temporary disk space for
the expanded results during verification and the largest compressed part
during upload. Each part is privately staged and hashed again before PUT.

### Private setup

Create a personal token with `deposit:write` and `deposit:actions`.
In the checkout containing the Makefile, privately edit the Git-ignored
`.env` file. Keep other entries intact and set `ZENODO_ACCESS_TOKEN` once
on its own line. The publisher reads this file directly. No shell export,
`source` command or dotenv installation is needed.

```dotenv
ZENODO_ACCESS_TOKEN=replace-with-your-private-token
```

Single or double quotes, spaces around `=`, an optional `export` prefix
and trailing comments are supported. Use a literal token. The publisher
does not expand variables, execute shell code or export file contents.
An existing process variable takes precedence. If it is empty or stale,
run `unset ZENODO_ACCESS_TOKEN` in your shell to use the file.

The publisher discovers your numeric Zenodo owner ID automatically.
Check local settings offline or verify the authenticated account with a
read-only request before launching the menu.

```sh
make zenodo-publish ARGS="--check-config"
make zenodo-publish ARGS="--check-account"
```

The online check verifies the community identity and reads your [authenticated deposit list](https://developers.zenodo.org/#list-all-depositions).
When all deposits have the same owner, it saves that ID in the ignored
`.zenodo-local/owner` file. The publisher never replaces an existing ID.
You can set that file yourself before first use to require a specific account.
A conflicting ID stops the run. Check the selected token and account before
changing any local settings.

Neither check creates a draft or uploads files. If you have no deposits,
the first requested draft supplies the owner ID. The publisher fetches
that draft again and checks its owner before saving the ID or uploading
any files. Access to the list alone cannot confirm publish permissions.

Upload plans check the account before generating bundles. Local generation
and dry runs need no credentials. Never put the token in command arguments,
examples, reviews, issues, dashboards or CI.

### Attribution for individual results

The seven individual results snapshots prepared on 21 December 2026 use
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
(`cc-by-4.0`) for Breno Farias da Silva’s original research outputs.
When sharing covered material or adaptations, credit Breno Farias da Silva,
link to the source record and license where practicable, retain applicable
notices, and indicate changes. Follow the terms of the source datasets
separately. This choice does not set a license for the combined bundle,
future snapshots or the [Apache-licensed software](../LICENSE).

Please cite the specific published results in papers. Include Breno Farias
da Silva, the publication year, the record title, the version, Zenodo and
the version DOI. Use the published record to obtain these details. A draft
or reserved DOI does not establish publication. If you used the software,
please [cite it separately](../CITATION.cff).

### Review and release

Check the complete manifest including excluded names, all content,
attribution requirements and applicable licenses. Automatic screening
cannot establish ownership or rule out private data. For each reviewed
snapshot create the private JSON file named in the preview under
`.zenodo-local/<manifest SHA-256>.review.json`. Use this incomplete
template. Never approve placeholders. Supply the exact Zenodo license ID,
creators in Zenodo name format, any contributors with their role types,
and a source citation and redistribution basis for **each** selected
dataset. Attribution text becomes part of the public description.

```json
{
  "description": "",
  "creators": [],
  "contributors": [],
  "license": "",
  "attribution": {},
  "references": [],
  "approved_manifest": ""
}
```

For a version draft, check the inherited description for outdated counts,
results and links. Supply current values in the new manifest's review file
before saving the draft. You can override the title with a nonempty
`title`, set `language` to a lowercase three-letter code such as `eng` and
add `keywords` as a list of nonempty strings. The publisher reserves the
`ddos-series-` and `ddos-snapshot-` prefixes. To replace the draft's related
links, set `related_identifiers` to a list of objects with `identifier` and
`relation`, optionally including `scheme` and `resource_type`. Each value
must be a nonempty string. Use the packaging revision from the new manifest
for software links. Leave `approved_manifest` empty until review is complete.

Include **every source used in comparisons** in `attribution`, even if the
bundle name mentions only one dataset. For example, add `CAIDA 2007` when
an ISCX analysis compares against CAIDA. Check the actual files each time.
All attribution entries are public. The publisher looks up each selected
and attributed dataset in the [source bibliography](../Scripts/zenodo_references.json)
and sends deduplicated citations in Zenodo’s public `references` field.
Include additional papers as nonempty strings in `references`. Supply
citations there for any dataset absent from the bibliography. Verify the
preview against the provider’s terms, including all five UNSW references.
A citation alone grants no redistribution rights.

Set `approved_manifest` to the full manifest SHA-256 only after verifying
the displayed title, authors and contributors, description, open access,
rights, attribution, privacy and ownership. The publisher relies on this
signed-off review for legal and factual judgments. The software license
alone cannot establish rights to distribute dataset-derived content.
Inspect the preview again before using `--publish`. Approval from a previous
version never carries forward. Publication requires a complete review for
the exact new manifest, including current rights and attribution evidence.
The publisher enforces the default 50 GB cap including the index and
never requests storage or uses pooled capacity.

Back up the ignored `.zenodo-local/` journal. One series tracks each dataset
and another tracks multi-dataset snapshots. Identical archive SHA-256 values
reuse a verified public record, even when generated at different times.
A changed archive uses the latest journaled record and Zenodo's new-version
action. Preserve original bundles for retries. Rerun the same command
after interruptions. Remote checksums determine which parts remain.
If creation or publication is ambiguous, inspect the account's uploads
and journal before intervening. The publisher stops on unidentified drafts,
conflicting files or an unconfirmed publish to prevent duplicates. Never
delete the journal to force a retry. An anonymous record lookup must verify
the DOI, concept, open access, version and complete file list before success.

### Report CAIDA use after publication

After a verified publication or a verified unchanged record, the publisher
checks submitted references against the public record. For the catalogued
CAIDA citation it prepares a manual report in the ignored
`.zenodo-local/caida-reports.json` keyed by **version DOI**. A null
`confirmed_at` means confirmation is outstanding. A matching successful
receipt from `.zenodo-local/publication-verification.json` counts as
confirmation. Keep both files with your journals.

1. Check the DOI landing page, title, author names, date and prior reports.
   If submission is uncertain, reconcile with CAIDA before trying again.
2. For an unreported version, use the [CAIDA reporting form](https://www.caida.org/catalog/datasets/publications/report-publication/)
   with the prepared fields and an authorized contact address. The publisher
   neither submits the form nor stores your contact address.
3. Only after CAIDA confirms receipt, run
   `python3 -m Scripts.zenodo_publish --confirm-caida VERSION_DOI` with
   the bare DOI from the report. This offline command records your
   acknowledgement. Repeating it preserves the original timestamp.
   Check each later version separately.

If public citation verification fails, inspect that existing record.
Preserve the journal and correct the metadata before retrying.

Run offline tests with
`python3 -W error -m unittest discover -s tests -p 'test_zenodo_*.py'`.

### Read-only deployment preparation

After public verification, stage a small reviewed subset of dashboard
sources from that exact snapshot and verify their hashes against the
manifest. Keep any required Statistics dependencies together. Record the
dataset, snapshot, version DOI and record URL alongside the companion
before deployment. Do not mount a checkout containing credentials,
private diagnostics, experiments or the full archive. Use an isolated
app environment with `requirements-dashboard.txt` and the tracked
`.streamlit/config.toml`. Mount only the reviewed companion read-only.
Run `COMPANION_ROOT=/mount/results deploy/streamlit.sh` from the repository
root. The launcher accepts `PORT` and `BIND_ADDRESS` and defaults to
loopback. It does no archive downloads. This prepares a launch configuration
only. A hosted site and verified record links require separate validation.
