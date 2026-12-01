# Stacking ETA reporting

ETA is informational; it does not authorize model/result reuse, alter training,
modify estimator settings, or change experiment scheduling.

- **ETA**: when completed public boosting stages or neural epochs are available,
  the training heartbeat extrapolates `elapsed / completed * remaining`. Before
  that, or for estimators without public units, a historical fit-to-metrics
  duration minus elapsed time is an approximate fallback. It is unavailable if
  no positive finite estimate exists or the historical estimate has expired.
  Heartbeats identify which source was used. Stage durations may vary.
- **Previous Run Duration**: remains the longest strictly compatible persisted
  duration from an earlier numbered run. It can correctly be unavailable in
  Run 1, even when a resumed Run 1 contains usable historical timing records.
- **ETA Pending Run Experiments**: estimated serial work at the task-start
  snapshot, including the full estimated duration of the active task and the
  remaining pending tasks. It excludes completed/recovered work as terminal
  results are processed, is not a live countdown, and is not a wall-clock
  prediction for parallel feature-set workers. Missing estimates are explicitly
  counted; an empty queue reports `0s`.

Pending estimates prefer the strictly compatible earlier-run duration, then
historical exact-shape median, same experiment-group median, and classifier
arithmetic mean. The cache estimator is shared with runtime sorting, but ETA
annotation itself does not reorder tasks. Current-run and earlier-run timing
rows are display-only evidence. Metadata-only augmented tasks may be counted as
pending until concrete matrix-level recovery occurs; cache eligibility rules
are unchanged. Historical timings can overestimate or underestimate after
hardware, data size, or optimization changes.

Existing running Python processes must be restarted to load the new code. Do
not interrupt a costly ongoing fit solely to change its log output.

Regression checks (from repository root, with project dependencies installed):

```sh
python -m pytest -q tests/test_stacking_eta_regression.py \
  tests/test_gradient_worker_resources.py tests/test_gradient_fit_equivalence.py \
  tests/test_stacking_training_progress.py \
  tests/test_stacking_feature_set_processes.py \
  tests/test_stacking_sequential_schedule.py
```
