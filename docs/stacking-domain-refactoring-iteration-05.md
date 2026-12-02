# Stacking domain refactoring — iteration 05

This iteration follows the production-safe extraction strategy in iteration 04.
The entry point remains the runtime owner. Existing classifier algorithms,
configuration defaults, split and scaler policy, cache/retirement eligibility,
worker task order, cancellation boundaries and persisted metric formats remain
unchanged intentionally.

## Domain boundaries

| Module in `utils/stacking/` | Responsibility |
| --- | --- |
| `individual_evaluation.py` | Individual fit, prediction, metrics and cleanup |
| `feature_artifact_loading.py` | GA, PCA, RFE and Extra Trees artifact discovery and loading |
| `automl_pipeline.py` | Optuna suggestions, search, evaluation and publication |
| `memory_lifecycle.py` | Watcher process, phase events, tracemalloc and spill lifetime |
| `model_retention.py` | Offline fail-closed pruning and retention policy |
| `notification_coordinator.py` | Best-result state and coordinator-owned notifications |
| `runtime_recovery.py` | Skip command resolution, failure diagnostics and OOM restart planning |
| `experiment_transaction.py` | Task reservation, cache recheck, execution and result publication |

The eight domain protocols document required collaborators. Most callbacks
remain late-bound through the entry point to preserve monkeypatching,
coordinator ownership, and global writes. This is a transitional interface,
not a fully isolated dependency-injection container. The skip-target resolver
uses a smaller typed read-only registry contract. Four pure policies are
reexported directly under their existing stacking names; their implementation
module is now the domain module. No process entry points were renamed.

`utils/artifact_integrity.py` centralizes bounded SHA-256 stream hashing.
GA still uses `hashlib.file_digest` when available. HPO, stacking and WGAN-GP
retain their existing digest identities and error propagation.
`utils/feature_payloads.py` shares two-layer decoding while explicitly
preserving strict HPO failure policy and permissive stacking legacy decoding.
HPO retains its initial whitespace stripping for feature-name sanitization.
AutoML uses a single ordered row builder for individual and ensemble results.

## Compatibility contracts

- Public adapters retain their arguments, defaults, annotations and return
  shape. Reexports retain their original signatures and implementation bodies.
- The individual evaluator transfers its model reference out of the adapter
  before evaluation, so the error path can release it as before.
- Memory watcher metadata is forwarded as a mapping, allowing arbitrary keys
  (including `_runtime`) without collision with dependency parameters.
- Memory counters, best-result registries, cancellation flags and the metric
  comparison state remain owned by the active runtime, not copied.
- Model pruning remains fail-closed and offline, with its original locking,
  validation, primary/backup checks and retirement receipt ordering.
- The KNN, Gradient Boosting and Random Forest source-based tests inspect the
  actual relocated inference dispatch with the original assertions.
- Source locations and tracebacks change. The four direct reexports also
  have the new module identity. Existing spawn targets remain unchanged.

## Verification

Run `python -m pytest -q -rs tests` in the pinned environment, plus Ruff and
baseline/candidate structural and differential checks from the patch bundle.
Focused characterization tests cover actual adapter definitions, exact
memmap content, watcher publication, classifier and cache failure cleanup,
model ownership, pruning locks, strict notification improvements, skip flags,
ordered AutoML rows and artifact decode/hash policies.

Full production runs, multi-GPU workloads, peak-RAM and performance benchmarks
remain required for production-scale scientific equivalence. This iteration
intentionally does not suppress runtime warnings or relax lint checks to
publish changes. The existing pandas upsert warning needs a separate
byte-compatible persistence fix; an empty-frame shortcut can change CSV bytes.
Existing legacy line-length/style debt is not fully reformatted.

## Next iteration

1. Decompose AutoML search, result exports and artifact loading into smaller
   cohesive phases with typed estimator and artifact interfaces.
2. Extract final cache migration and historical recovery transactions,
   separating pure validation from filesystem side effects.
3. Extract remaining combined-data sampling, runtime estimates and
   resource-capacity control.
4. Reduce live runtime injection to narrow typed collaborators, especially
   persistence, metrics, notification transport and resource ownership.
5. Migrate known internal callers and retire remaining safe wrappers only
   after import and multiprocessing compatibility checks.
6. Address existing lint and warning debt in isolated patches with baseline
   comparisons; run full scientific and memory regression benchmarks.
