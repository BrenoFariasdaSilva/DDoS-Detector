# Runtime refactoring: cross-framework domain boundaries

This iteration targets the uploaded 2026-12-03 source snapshot. It changes
structure, not the experimental protocol. No new performance policy, dependency,
configuration option, classifier, metric, seed, data representation, or cache
schema is introduced.

## Boundaries and compatibility

| Entry point | Domain modules | Responsibility |
| --- | --- | --- |
| `stacking.py` | `utils/stacking/run_storage.py`, `path_orchestration.py` | Run discovery, legacy migration, cache rerun planning, and path/mode dispatch |
| `wgangp.py` | `utils/wgangp_checkpoints.py`, `wgangp_training_steps.py`, `wgangp_sampling.py`, `wgangp_monitoring.py` | Checkpoint restoration/publication, training steps, quota planning, epoch progress and notifications |
| `hyperparameters_optimization.py` | `utils/hpo_trial_cache.py`, `hpo_evaluation.py`, `hpo_orchestration.py` | Legacy CSV cache, metric calculation, active dataset/representation search dispatch |

Entry-point adapters preserve their names, signatures, defaults, annotations and
late-bound calls. The domain functions accept the runtime explicitly, consistent
with the existing stacking modularization. This deliberately avoids importing an
entry point back into a utility or moving checkpoint-pickled classes and spawn
targets. Full implementation docstrings remain in the domain modules; adapters
carry short summaries. Traceback frames and function introspection inside the
new modules necessarily differ. This is an incremental dependency-inversion
boundary, not a claim that the full framework is now free of global dependencies.

Two independently tested reuse changes remove compatible duplicated mechanisms:

- `utils.dataset_preprocessing.drop_nonfinite_rows`: HPO (active and legacy), PCA,
  and RFE use the historical pandas replace/dropna expression. Index gaps,
  dtype behavior, all-column missingness policy and input non-mutation remain.
  Stacking and Extra Trees in-place paths, WGAN-GP numeric-specific preprocessing,
  and GA are intentionally not changed.
- `utils.dataframe_reporting.write_csv_with_optional_image`: HPO, PCA and RFE
  share the direct CSV write and optional small-table rendering policy. RFE's
  explicit UTF-8 and `QUOTE_ALL` options are retained. WGAN-GP's atomic CSV
  publication and other return/path policies remain separate.

## Audit of priorities

- **GA:** `ga_software_identity()` hashes `genetic_algorithm.py`,
  `utils/ga_execution.py` and `utils/ga_performance.py`. An extraction would alter
  its recovery namespace even if calculations were unchanged. All three files
  remain byte-identical. A subsequent iteration needs a verified migration or
  a deliberately versioned identity change with snapshot and recovery tests.
- **Classifiers:** the repository already has per-model modules, `catalog.py`,
  `hpo_catalog.py`, and `execution.py`. Remaining integration differences need
  a per-estimator semantic audit before consolidation. Do not merge fold-local
  HPO and stacking fitting policies merely because they invoke the same model.
- **Configuration:** `utils/configuration.py` already shares YAML and merge
  primitives. Defaults, validation, and error policies remain caller-specific.
- **Resources:** existing GA hybrid-budget, stacking worker-resource, and
  WGAN-GP benchmark policies are not equivalent; leave their allocations intact.
- **Cache/locking:** `utils/filesystem_sync.py` already provides durability
  primitives. HPO's blocking lock, WGAN-GP's nonblocking generation lock, and
  stacking's thread/process lock have different semantics. Do not collapse them.
- **Progress/notifications:** WGAN-GP epoch reporting is extracted; existing
  `runtime_progress`, `runtime_timing`, `notification_context`, and HPO progress
  utilities remain in use. No notification cadence or ETA algorithm is changed.
- **Feature selection and visualization:** compatible preprocessing/reporting
  is shared, while feature ranking, fit/split boundaries and atomic publication
  are left alone pending dedicated equivalence tests.

## Validation and deployment

The patch bundle's structural checker compares all 71 extracted executable
function bodies against the exact pre-patch Git tree after undoing only runtime
qualification and docstring trailing-space changes. It separately checks public
signatures and exact argument forwarding, as well as the three GA identity
inputs. The regression tests cover run discovery and migration, dispatch,
checkpoint RNG payloads, quota totals, metric order, milestones, HPO trial cache
keys and active search ordering, pandas index/dtype behavior and CSV bytes.

Focused sandbox validation: 253 tests passed. Full collection was blocked by
missing `arff` and `colorama`; Ruff was unavailable and package installation
failed because external package resolution was unavailable. Full pytest and
Ruff are required by the installer before any local main advancement or push.
GPU throughput, full-size datasets, and exact resumed training are not measured
in the sandbox. Do not deploy to a live worker while it is importing code from
its checkout; schedule a controlled restart and keep existing artifact backups.

## Next iteration

1. Design and test a versioned GA migration with verified old and new source
   identities, cached masks, completed runs, generation RNG state, and SQLite
   journals before touching the identity-bearing files.
2. Extract stacking historical recovery and feature-process planning in small
   patches, with memory-ownership, lock and spawn regression tests.
3. Separate WGAN-GP generation quality selection/recovery and data loading;
   keep checkpoint classes at their existing import paths and compare CPU/GPU
   deterministic benchmark outputs and elapsed time.
4. Continue separating HPO search scheduling, trial recovery and model
   publication; inventory legacy public helpers before deleting anything.
5. Audit classifier parity and resource/notification policies with explicit
   interfaces and independent exactness tests. Introduce optimizations only
   as separate benchmarked commits.
