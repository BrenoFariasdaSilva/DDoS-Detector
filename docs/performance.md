# Where experimental time goes

This audit uses source `697996c75dfad36259c4bc13a4b1fe38c7d17322`.
The timing below covers **building summary rows in memory**. No training, plotting,
disk cache validation or publication is included.

## Trace a run

Use the [interactive map](architecture/README.md) with this command inventory.
Make targets generally forward `ARGS` to the corresponding Python file after dependency setup.

1. `make dataset_converter` and `make dataset_descriptor` are separate producers.
   Stacking reads selected files through `utils/stacking/input_formats.py`.
   `genetic_algorithm`, `extratrees`, `rfe`, `pca`, `hyperparameters_optimization` and
   `wgangp` are independent Make targets. Check the source partition and provenance
   of selected columns, components, parameters and synthetic files before reuse.
2. `make stacking` enters `stacking.py`. Cache recovery can exit before normal parsing.
   CLI and configuration merge before statistics-only or model maintenance exits.
   `stacking-full` explicitly disables stacking and AutoML despite its name.
   `make main` runs a separate baseline with its own model registry and split policy.
3. Follow separate or combined orchestration in `utils/stacking/`. The preprocessing
   helper sanitizes names, removes nonfinite rows and can filter constant columns.
   In `preprocessing_pipeline.scale_and_split`, stratified indices precede encoder
   and scaler fitting on original training rows. This guarantee alone cannot establish
   fold-local selection or leakage-free upstream generation. `split_storage` can
   gather columns into mapped partitions and tile wide scaler fits.
4. Planning combines available feature sets, model settings and run identities.
   Combined augmentation testing requires the test switch and available input.
   Selected synthetic rows supplement training. Keep the original test partition fixed.
   `feature_matrix_preparation.build_evaluation_stacking_model` excludes SVM and
   requests ten shuffled stratified folds for meta-training. Independent runs
   and folds are distinct. Inspect actual seeds before comparing them.
5. `run_scheduler.execute_runs` coordinates worker processes and phase requests.
   Read `run_demand`, `run_budget` and `worker_admission` before changing worker counts.
   Fit, inference and metric computation precede publication of completed results.
   Explainability is conditional and targets original-only results.
6. `cache_storage` locks and reconciles primary and backup snapshots, stages replacements
   and verifies persistence. Model artifacts and checkpoints have separate recovery
   identities. A present filename cannot prove completion. Statistics read cached
   observations, group comparable runs and export tables and plots. `make dashboards`
   reads artifacts separately. Bundling and publication are independent operations.

## Unmodified baseline

Apple M1 Pro, 10 logical CPUs, 16 GiB, macOS 27.2.1 arm64, no shell CPU or virtual
memory cap. Python 3.12.16, NumPy 2.2.6 and SciPy 1.15.3. Use the pinned requirements.
With the environment activated, run this from the root once per fresh interpreter.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
python - <<'PY'
import hashlib, json, resource, time
from utils.stacking.statistics_summary import AGGREGATED_METRICS, build_summary_rows
from scipy import stats

def digest(x):
    return hashlib.sha256(json.dumps(x, allow_nan=False, separators=(',', ':')).encode()).hexdigest()

groups = {}
for i in range(128):
    runs = {r: {k: ((i+r+j)%101)/100 for j, (k, *_) in enumerate(AGGREGATED_METRICS)} for r in range(1, 11)}
    groups[str(i)] = dict(representative={'dataset': str(i)}, runs=list(runs), run_rows=runs)
print(digest(groups))
for mode in ('cold', 'warm'):
    a = resource.getrusage(0)
    start = time.perf_counter()
    result = build_summary_rows(groups)
    elapsed = time.perf_counter() - start
    b = resource.getrusage(0)
    print(mode, elapsed, 100*((b.ru_utime-a.ru_utime)+(b.ru_stime-a.ru_stime))/elapsed,
          b.ru_maxrss, b.ru_inblock-a.ru_inblock, b.ru_oublock-a.ru_oublock, digest(result))
PY
```

No RNG. Input SHA-256 `84816dcda23661292d5623129e9b67cf33c0df961349734015a321e5a533d053`.
All ten outputs matched `170169a9d177b9997a90727e980f3bbbf3308e9c7a818273baae793bbb23d4b6`.
Each process timed the first call after imports and one repeat using the same fixture.
Cold and warm describe function calls. No OS pages were evicted or persisted result caches read.

| Call | n | Median ms (range) | Groups/s | Median CPU, one core | Peak process RSS MiB |
|---|---:|---:|---:|---:|---:|
| First | 5 | 63.27 (63.08–63.89) | 2,023 | 99.71% | 90.92 |
| Repeat | 5 | 62.36 (60.57–62.60) | 2,053 | 99.85% | 93.20 |

macOS reports RSS in bytes, cumulative across the process. Both block counters
had zero deltas. GPU and device memory were unmeasured. A separate cProfile trace
of two calls attributed 0.177 of 0.274 cumulative summary seconds to 3,328 calls
to `student_t_critical`. Each used probability 0.975 and nine degrees of freedom.

## Priorities and rejection rules

| Priority and path | Evidence or cost to measure | Decision and risk |
|---|---|---|
| 1. Statistics | 128 groups × 13 metrics repeat one quantile | Try bounded reuse by probability and **finite** count. Cheap scalar storage. Never share observations. Incorrect keys change intervals. |
| 2. Loading and conversion | File reads, parsing and reserialization in converter and input readers | Trace bytes and peak memory before considering reuse. Schema, dtype, order and missing-value changes invalidate comparisons. |
| 2. Cleaning, selection and PCA | Replacement, row filters, indexed gathers and projection allocate arrays | Measure live copies against existing mapped gathers. Require identical fit inputs, feature order and floating point results. |
| 2. Scheduling and learning | Outer workers, inner estimator threads and ten ensemble folds can overlap | Use memory watcher phase events and device samples. More workers risk memory exhaustion. No accelerator or throughput recommendation. |
| 2. Generation and tuning | Independent training, validation and search budgets | Profile checkpoints and trial cache hits. Never pool generators, fitted selectors or trials across incompatible splits or seeds. |
| 3. Inference, explanations and reports | Prediction batches, explanation jobs, synchronized writes and figure rendering | Measure separately. Preserve all examples, methods, atomic replacement and verification. |
| 3. Dashboards | Catalog traversal and CSV screening repeat filesystem work | Compare incremental index against fresh discovery. Stale headers or missed replacements outweigh unmeasured savings. |

Use `Scripts/profile_ga_primitives.py`, `Scripts/benchmark_ga_execution.py`,
the gradient training and inference, KNN, random forest, ResNet18 and WGAN-GP
benchmarks under `Scripts/`, and `Scripts/memory_watcher.py` for targeted follow-up.
Only priority 1 has measured evidence here. For a candidate require exact ordered
outputs including sparse runs and ties, unchanged sample and experiment identities,
no change to fitting, search, recovery or defaults, lower first and repeat medians
outside the baseline range under matched conditions, and no material increase in
memory. Reject unexplained numerical differences. Never infer whole-run gains.
