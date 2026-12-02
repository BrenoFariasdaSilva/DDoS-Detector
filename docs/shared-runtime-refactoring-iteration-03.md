# Iteration 03: stacking domain boundaries

This migration treats roadmap items 03–12 as areas to audit, not completed
milestones. The entry point continues to own CLI, global configuration,
exception reporting and process lifecycle.

| Module | Responsibility |
| --- | --- |
| `utils/stacking/defaults.py` | Configuration dictionaries and AutoML search spaces |
| `utils/stacking/cli_config.py` | Option registration, ordered overrides and validation |
| `utils/stacking/dataset_metadata.py` | Dataset format and path metadata |
| `utils/stacking/notifications.py` | Notification text and pipeline summaries |
| `utils/stacking/feature_sets.py` | Feature assembly and validation |
| `utils/stacking/augmentation_selection.py` | Synthetic label mapping and class quotas |
| `utils/stacking/evaluation_metrics.py` | Stacking-specific metric computation |
| `utils/stacking/result_serialization.py` | Result payloads and historical cache row normalization |
| `utils/stacking/artifact_context.py` | Artifact context and compatibility checks |
| `utils/stacking/worker_status.py` | Worker status transitions and process names |
| `utils/stacking/runtime_planning.py` | Cache-aware plans, partitions and elapsed-time estimates |
| `utils/dataset_readers.py` | ARFF conversion and column validation |
| `utils/label_detection.py` | Shared label matching with caller-specific defaults |
| `utils/dataset_preprocessing.py` | Column sanitation and constant numeric feature removal |
| `utils/notification_context.py` | Telegram device context and exception reporting |

## Compatibility contracts

- Existing public entry-point signatures and exception handlers remain.
- Explicit collaborators retain configuration ownership and monkeypatch seams.
  No new singleton or process-owned state is introduced.
- CLI registration and overrides retain statement order; no strict schema or
  new configuration defaults are introduced.
- Preserve label priority, reader-specific decoding, column mutation and
  constant-feature removal policy. Do not combine inequivalent metric formulas.
- Preserve cache identities, serialized representations, artifact comparison and
  worker status rules. File writes, locks and process startup stay in place.
- No intentional changes to algorithms, random seeds, data splits, scaler
  fitting, recovery loading or augmentation training.

## Validation and follow-up

Run `python -m pytest -q -rs tests` in the existing project environment. The
installer compares extracted bodies against the baseline AST and runs Ruff.
AST equality does not establish scientific equivalence across every backend.
Validate representative CPU/GPU experiments before production rollout; do not
replace code under live workers. Next prioritize orchestration seams, scaler/split
characterization, persistence and lock ownership, worker launch/join contracts,
and remaining wrappers in small independently validated changes.
