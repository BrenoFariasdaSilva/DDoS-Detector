# Shared runtime refactoring — iteration 02

This is a behavior-preserving extraction from the supplied December 2, 2026
source snapshot, following iteration 01. It deliberately retains the public
entry-point functions, signatures, fallback policies, and scientific pipeline.

## Shared modules and ownership

| Module | Responsibility | Caller-owned decisions |
| --- | --- | --- |
| `utils/configuration.py` | YAML reading, mapping validation, recursive merging, worker-count validation | File discovery, encoding, fallback, CLI precedence, strictness, errors |
| `utils/runtime_logging.py` | Verbose selection, stream attachment, log paths | Logger factory and ownership, timezone, clean/append, monitor activation |
| `utils/dataframe_reporting.py` | Stripes, Styler properties, output directory checks, optional PNG rendering | CSV quoting/encoding, atomic writes, row/column orientation, renderer, warnings |
| `utils/resource_reporting.py` | Host/worker/GPU formatting, JSONL snapshots, training RAM sampler lifecycle | Sampling interval, watcher location, GPU acquisition, worker admission |
| `utils/feature_names.py` | Historical feature-name sanitization | Single-string handling, collision policy |
| `utils/file_discovery.py` | Sorted nonrecursive file discovery | Matching filters, exclusions, logging |
| `utils/run_metadata.py` | Host metadata, including optional psutil | GPU/device-specific metadata |
| `utils/dataset_paths.py` | Existing path helpers and .env existence | Telegram enablement and exception notification |

## Compatibility constraints

- Configuration loaders intentionally differ on missing files, falsey YAML
  values, top-level non-mappings, `.env` fallback, and errors. The shared
  primitives do not impose one schema on unrelated pipelines. Existing
  stacking CLI/default merge order and validators remain at their original
  entry points, except the extracted worker-count primitive.
- Stacking/main stripe columns; the other migrated exporters stripe rows.
  All existing CSV writer calls and WGAN-GP's temporary-file/fsync/replace
  transaction remain in place. Descriptor export retains its distinct
  text sanitation, rendering timeout, upscaling and cleanup policy.
- Logger construction and global ownership remain at entry points. Stacking's
  coordinator timestamp and workers' append-only behavior are unchanged.
  WGAN-GP retains its existing logger-driven monitor start/stop logic.
- Resource telemetry labels and units are intentionally different for stacking
  and WGAN-GP. Existing CUDA probes, process ownership, and worker-admission
  calculations are not changed. RAM sampling preserves the initial and
  terminal readings, wait bounds, thread name, daemon status and join timeout.
- Stacking accepts a bare feature-name string as one column; the other
  migrated callers retain their original iterable behavior. Name collisions
  and empty names are not corrected in this iteration.
- File discovery retains caller-specific exclusions, case handling, ignore
  ordering and sorted outputs; HPO cache/partial-result exclusions remain.
- `.env` verification checks existence only; it does not load credentials or
  add any Telegram side effects.

## Validation

Each change has focused regression tests. The table-rendering cold-import probe
imports the new shared module while retaining the previous assertions. The
package additionally compares actual baseline and candidate definitions using
isolated dependencies, including CSV bytes and normalized Styler HTML.

Before production use, replay the patches in an isolated worktree, verify
source hashes, syntax, structural and differential checks, Ruff diagnostics
and the full repository pytest suite with `-rs`. Run hardware-specific skipped
checks separately on appropriate Linux/CUDA machines. No classifier algorithm,
model artifact format, hyperparameter, split, seed, training or inference
routine is intentionally altered.

## Next iterations

1. Extract stacking-specific configuration schema/defaults and CLI overlay
   processing in independently verified slices; retain existing AST-sensitive
   tests and precedence semantics.
2. Consolidate hardware text/column assembly and descriptor table export only
   after capturing its separate text/cleanup contract.
3. Extract Telegram initialization/notification policies and exception handling
   without changing delivery, ownership or error boundaries.
4. Characterize ARFF/CSV/Parquet/TXT readers, label detection and preprocessing
   before sharing implementations; compare row order, dtypes and labels.
5. Reduce stacking orchestration, cache migration/recovery, and worker scheduling
   in later higher-risk phases with end-to-end reproducibility checks.
