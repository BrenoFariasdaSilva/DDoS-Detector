# Exact KNN inference tuning (experimental, disabled by default)

This changes only the native OpenMP thread budget of an eligible individual KNN prediction. The fitted `KNeighborsClassifier`, `algorithm=auto`, metric, k, weights, fitted arrays, feature ordering, query rows, dtype, validation, and public prediction/voting methods remain unchanged. Neither the estimator's `n_jobs` nor its learned state is changed. The default calls the existing estimator exactly as before. No new result cache, persisted model schema, dataset mutation, worker process, or cross-run result reuse is introduced.

## Scope and safeguards

- Explicit opt-in is required. The runtime accepts scikit-learn 1.7.0 or 1.8.0 (reviewed native kernel implementations), fitted exact native brute-force Euclidean routes, one-output labels, uniform/distance weights, and contiguous same-precision NumPy arrays or memmaps. It rejects tree routes, sparse, custom metrics, unsupported versions/layouts, named data, concurrent configured feature workers, estimator `n_jobs != 1`, and non-main-thread calls. All rejected calls take the original path. No conversion or reblocking is done by this helper.
- For native `kneighbors`, the reviewed auto strategy chooses query-parallel work when queries exceed fitted rows or exceed `4 * chunk_size * threads`. Both old and proposed thread counts must meet that rule. This avoids altering training-side reduction/merge order at boundary ties. No chunk size change is made; only sizes 20–256 are admitted. This guard is not a universal proof of floating-point equivalence on every BLAS build. Full target validation is required.
- Native thread limits are scoped to the call and restored even when the estimator raises. If sklearn does not honor the requested budget, call the original method outside the scope. CPU affinity, joblib CPU count, Linux cgroup-v2 limits and available host/cgroup memory must permit the candidate. Reserve is deliberately conservative but not a measured upper bound for every workload; use only on a quiescent machine. No auto-increase on macOS or unknown resource accounting. Do not use this opt-in with concurrent numerical work in the same process or concurrent heavy workloads on the server.
- `evaluate_individual_classifier` is the integration point for original-only, augmented-training and legacy original-trained/augmented-test calls. Persistent worker configurations fall back. Precomputed bounded augmented predictions, historical metrics recovery, AutoML, base/meta-estimator stacking internals and all other estimators retain their existing routes. The existing cancellation checks before/after prediction are unchanged: no new mid-native-call cancellation is promised. The existing fit/prediction timing and metrics/export paths are unchanged. No existing cache is rewritten. Existing cached tasks remain cached rather than being artificially rerun.
- Tree parallelism was investigated and rejected: matching prediction outputs alone did not preserve the serialized tree query-statistics counters. Do not substitute an approximate index or change the algorithm to force the brute path.

## Configuration

Default `stacking.knn_performance.native_threads: 0` and `profile: false`. Optional YAML entries may be added to the existing `stacking` section; do not replace your whole config. `DDOS_KNN_NATIVE_THREADS` takes precedence over YAML; `0` disables tuning. `DDOS_KNN_PROFILE=1` emits one JSON stderr line per individual KNN prediction containing shape, fitted route, effective metric, thread pools, requested/actual threads, fallback reason, and elapsed time. This is coarse per-call telemetry, not a kernel profiler. Do not benchmark with profiling enabled. Invalid thread values disable tuning. A thread count is a requested budget, not a guarantee of a speedup.

## Validate before enabling on the server

Use an isolated checkout/environment with the same installed dependency versions, hardware, affinity, existing baseline OpenMP/BLAS environment, and exact prepared inputs. Do not use a live running checkout or stop any active job. The benchmark is standalone; it never touches a dataset cache. It fits a real estimator using the supplied arrays, uses one warmup and three paired measured prediction repeats (alternating order), and checks full ordered neighbor distances/indices, probabilities, prediction hashes, fitted state hashes, global RNG state and optional confusion/macro F1. It checks baseline repeatability. It samples RSS/PSS/USS and uses a pre-registered acceptance gate: exact hashes and metrics, all candidate calls applied, median candidate time at least 5% below baseline, peak RSS increase no greater than max(64 MiB, 10%). PSS/USS and resource observations are recorded for manual review; the RSS rule is a conservative screening rule, not a full production resource proof. Missing samples fail the RSS gate. No output path is overwritten.

Synthetic smoke test (use the target venv and existing baseline environment; do not set OMP/BLAS thread values only for the candidate):

```bash
python Scripts/benchmark_knn_exact.py --threads 2 --dtype float32 --output /tmp/knn-smoke-2.json
python Scripts/benchmark_knn_exact.py --threads 4 --dtype float64 --output /tmp/knn-smoke-4.json
```

For target validation, export separate, read-only `.npy` arrays of the **exact** feature-selected/scaled ordered training/test data and encoded targets from an isolated diagnostic run. Repeat for each feature set, default/optimized hyperparameters, run and augmentation mode to be enabled. Do not reuse a different run's matrices or cache. The benchmark's built-in variants match the historical k=5/uniform and k=11/distance configurations; inspect effective target hyperparameters, and if they differ do not treat this benchmark as validation. Original tree routes will be rejected by design. Benchmarking full production-size matrices can take many hours and requires sufficient available memory; run only after reviewing the isolated workload's capacity.

```bash
python Scripts/benchmark_knn_exact.py --threads 4 --variant default \
  --train /isolated/knn/X_train.npy --labels /isolated/knn/y_train.npy \
  --query /isolated/knn/X_test.npy --truth /isolated/knn/y_test.npy \
  --output /isolated/knn/knn-default-4.json
```

Use a fresh output path for every run. Test one budget at a time (2, 4, then other admitted values) under equal baseline conditions. A successful synthetic run does not authorize production use. Validate exact inputs and output artifacts using the real evaluator before enabling any workload. A failure, fallback, slower candidate, insufficient memory, mismatch, or inconsistent baseline means leave the original path enabled. Resource samples are best effort; review PSS/USS, swap, I/O, page faults, CPU quota and concurrent workloads manually. Benchmark CLI returns nonzero on rejected cases. No target workload was available in the development sandbox.

After successful validation, for an eligible sequential run only, add `DDOS_KNN_NATIVE_THREADS=<validated-budget>` before the **unchanged** existing command (with all current experiment flags and original baseline thread environment). For example, if four threads are validated, `export DDOS_KNN_NATIVE_THREADS=4`. This environment setting applies to all eligible KNN tasks in that process; use it only if all relevant tasks have been validated, otherwise keep it disabled. A value of 0 restores the original prediction path immediately for a new process. Do not restart or alter running jobs to change it.

## Rollback

Disable with `export DDOS_KNN_NATIVE_THREADS=0` and `export DDOS_KNN_PROFILE=0` (or remove those environment settings and keep YAML defaults at zero/false), start a new process only after normal quiescence, and preserve existing caches/results. Code rollback, if required, is a normal Git revert of the upgrade commits in reverse order; review newer changes first. Do not reset, delete generated data, or force-push. Deploy only from a clean compatible checkout, and preserve server-local ignored configuration, model artifacts, locks and logs. No production deployment is performed by the patch installer.
