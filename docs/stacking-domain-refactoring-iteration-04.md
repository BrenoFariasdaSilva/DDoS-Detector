# Stacking domain extraction — iteration 04

## Purpose and compatibility boundary

The original `stacking.py` remains the public entry point, including all 545
public/private top-level function names, signatures, defaults, process targets,
configuration ownership, mutable registries, and the original entry-point
initialization. Ninety-five implementations moved into nine domain modules.
No algorithm, split seed, classifier hyperparameter, cache format, start method,
notification policy, or scientific metric was intentionally changed.

| Module (`utils/stacking/`) | Responsibility |
| --- | --- |
| `preprocessing_pipeline.py` | Cleaning, original-only split/scaling, PCA |
| `cache_storage.py` | File/thread locks, cache validation, staging, atomic publication |
| `model_artifacts.py` | Artifact export/load, transactions, recovery, confusion matrices |
| `explainability_pipeline.py` | SHAP/LIME/permutation, reports, asynchronous job lifecycle |
| `reporting_pipeline.py` | Metric and t-SNE plots, export, configuration reporting |
| `classifier_execution.py` | Fit dispatch, sequential classifier/ensemble evaluation, process task inference |
| `worker_lifecycle.py` | Persistent feature workers, admission, shared resources and cleanup |
| `dataset_evaluation.py` | Dataset and feature-set evaluation, split/augmentation dispatch |
| `combined_orchestration.py` | Combined/separate pipeline orchestration and run expansion |

The adapter passes the active module namespace as an explicit `_runtime`
argument. The implementation does not import `stacking`, copy its globals, or
initialize a second registry. Collaborators resolve at the original point of use,
including replacements made by tests or worker initialization. Spawn targets
remain top-level `stacking.py` functions, not closures or bound runtime objects;
only the existing task payloads cross process boundaries. This is a transitional
composition boundary, not a final narrow dependency interface: subsequent
iterations should replace broad runtime namespace access with typed, smaller
interfaces and move state ownership deliberately. Legacy traceback locations and
adapter docstrings necessarily change. Do not import private implementation
functions as a new supported API.

Large parameters that the original implementation deletes/rebinds are transferred
in one-element ownership cells. The public adapter deletes its reference and the
implementation immediately consumes the cell. This prevents the wrapper frame from
retaining the original DataFrame during downstream fitting. The caller remains
responsible for its own external references. The focused weak-reference tests
exercise this contract during original split preparation and combined-session
recursion. For generator adapters, `yield from` forwards close/throw and preserves
the outer context-manager decorator.

## Shared filesystem primitives

`utils/filesystem_sync.py` provides flush/fsync and directory descriptor syncing
for stacking, GA, HPO, WGAN-GP and cross-run metrics. The caller continues to own
path spelling, temporary-file naming, lock type, publish order and platform gate.
Stacking's optional fsync and best-effort open/fsync policy are retained; strict
GA/HPO/WGAN-GP/metrics errors still propagate. Close errors remain observable.
No lock ordering, backup publication sequence or pickle/CSV encoding changes.

## Verification and future work

The patch bundle contains an external structural audit that checks all 95
relocated bodies against the original AST after normalizing runtime qualification
and ownership prologues, plus public signature/decorator equality and unchanged
entry-point definitions. The two cache fsync functions are compared at the
extraction boundary and then covered by explicit filesystem regression tests.
The augmented gradient prediction AST test follows the actual relocated branch.
Existing behavioral tests remain in place. Run the full repository suite with
`pytest -q -rs tests`, not just the characterization tests, before publishing.
Run Ruff with the existing legacy diagnostic baseline; enforce strict E/W/F on
new handwritten utilities and tests. Existing long migrated statements are not
claimed to meet complete PEP 8 formatting.

Next: narrow runtime ports per domain; move `evaluate_individual_classifier`
with dedicated dispatch tests; isolate remaining task transaction and coordinator
state transitions; split long extracted functions into smaller phases; establish
full-scale CPU/CUDA and peak-memory equivalence; audit legacy lint diagnostics and
warnings separately. Never change scientific behavior to simplify the refactor.
