# Local Zenodo result bundles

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

The two files share the project prefix, folder name and archive SHA-256 prefix.
For example, a results-only bundle contains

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
