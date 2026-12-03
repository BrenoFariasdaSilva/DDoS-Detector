# Runtime logging and progress

The production experiment entry points use the existing `Logger` timestamp
contract (`DD/MM/YYYY - HHhMMmSSs`, America/Sao_Paulo). File names, clean/append
settings, stream ownership, Makefile targets, and CLI flags remain unchanged.
Warnings emitted before logger initialization can still be untimestamped.

`utils.runtime_progress.DurableTqdm` delegates iteration and counts to the
existing pinned tqdm dependency. It renders native cursor-based progress only
on a raw interactive stream. A mirrored `Logger` or noninteractive stream
instead receives newline-separated `[PROGRESS]` snapshots. Recurring redraws
are limited to one per 30 seconds per bar; initialization and final snapshots
are additional. `leave=False` still keeps the final durable record. Failed or
interrupted work reports its last observed count, not an invented success.
Short-lived nested bars may still emit a start and final record each.

PCA and RFE emit CV-fold start/completion records using completed folds and
monotonic elapsed time; the shared count formatter estimates remaining fold
work from observed durations. Extra Trees retains its existing CV completion
messages and ETA. The HPO search records validated, persisted trials only;
recovered trials do not count as newly timed work. Trial completion is distinct
from winning-model refit or verified export reuse. Progress estimates are not
promises of overall program finish times. A long opaque fit can remain silent
between observed units; no artificial iteration count is introduced.

The new worker progress records can write a São Paulo timestamp even when a
spawned worker has not inherited a timestamped logger. Existing unstructured
third-party output and pre-initialization diagnostics are not rewritten. All
runtime Logger constructors in the root scripts and Scripts/ opt in to the
existing timezone; standalone classifiers continue to use their owning pipeline.
Dashboard, benchmark and machine-readable CLI output contracts are unchanged.

No changes to datasets, training parameters, random seeds, model implementations,
CV split selection, cache keys, Telegram payloads, or result artifact schemas are
intended. Log timing itself naturally changes slightly with emission overhead.
The existing CLI invocation examples work without additional flags. Use
`tail -F` on the same named Makefile log as before.

Focused regression tests:

```sh
python -m pytest -q tests/test_runtime_progress.py \
  tests/test_shared_runtime_logging.py tests/test_hpo_telegram_progress.py \
  tests/test_hpo_feature_sets.py tests/test_stacking_log_timestamps.py \
  tests/test_wgangp_training_timing.py
```

Run the full repository suite and Ruff checks in the project's installed
runtime before deployment. Do not interrupt active experiments merely to
replace their log format; new processes load the updated code on startup.
