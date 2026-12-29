# Performance and compatibility report

The initial audit used source `697996c75dfad36259c4bc13a4b1fe38c7d17322`.
The timing below covers **building summary rows in memory**. No training, plotting,
disk cache validation or publication is included.

[Jump to the integrated findings](#what-the-integrated-changes-establish) for validation and limitations.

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

## Repeatable summary benchmark

From the root on Linux or macOS, run both export lines above.
Run each case in a fresh process for every pair. Each invocation writes two JSON
records to standard output. Save the records outside the checkout.

```sh
for trial in 1 2 3 4 5; do
    python -m Scripts.benchmark_summary complete
    python -m Scripts.benchmark_summary sparse
done
```

The complete case reproduces the audit fixture. The sparse case keeps all ten run
identities but supplies zero through ten values per metric, cycling by group and
metric position. Group keys are simplified strings for hashing, with family output
disabled. Both cases start after cache grouping and use the CPU. The first call
warms any process-local report cache for the second. RSS includes imports, previous
outputs and digest work. Block counters measure OS operations during each call.
Null GPU fields mean unavailable. Keep the exact input and output hashes together.

| Case | Call | Median ms [min, max] | Groups/s | Median CPU | Max RSS MiB |
|---|---|---:|---:|---:|---:|
| Complete | Cold | 63.61 [61.60, 64.75] | 2,012 | 99.61% | 91.34 |
| Complete | Warm | 62.21 [60.96, 63.57] | 2,058 | 99.65% | 93.63 |
| Sparse | Cold | 50.29 [50.22, 53.49] | 2,545 | 99.69% | 89.95 |
| Sparse | Warm | 50.31 [49.69, 51.75] | 2,544 | 99.81% | 92.53 |

These baseline samples use the same host and dependencies as above and source
`ce6c9076078729f0d4c422599a57d3f3330e0ae8` plus the benchmark file.
Five observations per cell, no recorded block transfers. Complete hashes matched
the original audit. Sparse input SHA-256 was
`1b67aa360d9de9ba1aa8eb90000ce29b9608db348eeb9e691631a887e247c1d6`
and output was `d57459f7d56f0adaffee2631b9ec375b372ff0faeedb8731005483701ef86fdc`.

For a comparison use the same script in both revisions. Alternate revision order
each trial, compare only like cases and calls, and divide base median time by
candidate median time. Require identical digests for every pair and at most 5%
growth in maximum process RSS per cell. Apply the timing and scientific gates above.
No timing threshold belongs in the regression suite.

## Matched comparison of quantile reuse

Base `a85d8098b437ccf66e9ef948ee6a48a469696cd0` versus the same tree with
a 128-entry process-local LRU in `statistics_summary.py`. The cache holds only
Student t quantiles keyed by degrees of freedom and probability. Each metric
still builds its own finite observation list and computes its own statistics.
The public helper and all persistent artifacts retain their existing contracts.

Use the benchmark above on the same environment, with six trials. In each trial
run complete then sparse, starting separate interpreters for each revision and
case. For each case run base then candidate in odd trials and reverse in even
trials. Each cell below contains six observations per revision. Paired columns
show base → candidate. Throughput and CPU are medians. Memory is the maximum.

| Case and call | Base ms [range] | Candidate ms [range] | Speedup | Groups/s | CPU % | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| Complete cold | 63.16 [61.80–64.58] | 11.90 [11.77–12.31] | 5.31× | 2,027 → 10,756 | 99.75 → 99.61 | 90.88 → 90.97 |
| Complete warm | 65.51 [63.22–66.91] | 11.97 [11.68–12.41] | 5.47× | 1,954 → 10,694 | 99.79 → 99.87 | 93.17 → 93.25 |
| Sparse cold | 53.40 [50.58–57.39] | 9.80 [9.50–10.22] | 5.45× | 2,397 → 13,063 | 99.70 → 99.96 | 90.14 → 90.61 |
| Sparse warm | 50.16 [49.87–51.77] | 9.59 [9.46–10.02] | 5.23× | 2,552 → 13,341 | 99.81 → 99.80 | 92.95 → 92.48 |

All 48 records matched the case-specific hashes above, with zero block counter
deltas and no GPU measurements. Every candidate median beat the fastest
corresponding base observation and peak RSS grew by less than 1% in each case
where it increased. These timings support reuse **only for summary computation**.
A real report also validates caches, constructs comparisons and writes plots.
No training or complete report speedup was measured.

## What the integrated changes establish

The [quantile change](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/126)
reduced median elapsed time for CPU summary construction by about **41–54 ms per 128 groups** in the
four measured cases. Its scope begins after observations have been read and
grouped. The measured improvement justifies caching that scalar. It provides
no estimate for total runtime on the [historical grid](../RESULTS.md).

| Question | Evidence and limits |
|---|---|
| Did the calculation change? | [Exact comparisons](../tests/test_summary_quantiles.py) cover finite counts, eviction and concurrent calls. A [controlled mutation](../tests/test_experimental_equivalence.py) of one cell causes the report comparison to fail. No tolerance or precision change was needed. |
| Is the holdout isolated? | The fold test in the same module traces 150 row identities, a stratified 120/30 split, training-fitted scaling and labels, ten out-of-fold base fits and predictions, then exact held-out probabilities and predictions. It verifies the outer boundary and base-estimator folds. The outer scaler uses the training partition. [Inner fits](../tests/test_selection_folds.py) restandardize within each fold and fit their own PCA bases. Upstream selectors and generators need separate evidence. |
| Can a result be resumed? | The [worked example](reproduce.md) checks the fixed 40-column row, backup and recovery totals. [Recovery tests](../tests/test_stacking_cache_recovery.py) exercise the existing matcher. The quantile cache stores no model, observation or run state. No cache migration is needed. Keep enrolled jobs on their original source and dependency versions. |
| Which data paths transfer? | The [compatibility matrix](dataset-compatibility.md) distinguishes six converter inputs from four outputs and four Stacking formats. A synthetic, numeric, last-column CSV completed one held-out logistic regression run. Packet extraction still needs domain-specific features and labels. Check ARFF field types, null handling and Parquet stream lifetime. |
| Which results are comparable? | The December 14, 2026 snapshot reports 484 individual observations across five incomplete runs. Only Run 1 contains the 79 augmented-training rows. The best weighted F1 (0.898812) and best accuracy (0.910113) come from different runs and training conditions. Their difference cannot estimate the effect of augmentation. |

Record the commit used to run an experiment separately from the commit that
documents it. For example, the [December snapshot](https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/82fabf92bf419af9ff6b432b599c278436e55dae/RESULTS.md)
reports the 484 observations. The [v3.35.0 release](https://github.com/BrenoFariasdaSilva/DDoS-Detector/releases/tag/v3.35.0)
was published on December 18, 2026, but its tag resolved to
[an earlier results file](https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/c024f230c924f6ef902ae60d3de3e9a16a73927d/RESULTS.md)
at the time of this check. Neither reference identifies the training revision
for an individual row. Preserve run manifests with the primary observations.

The [setup and verification commands](../README.md#dependenciesrequirements)
cover the build and tests. Run the [dashboard checks](../DASHBOARDS.md#validation) in
their own environment. Inspect skipped tests by platform and available device.
A CPU run leaves accelerator utilization, device memory and multi-device
behavior unresolved. Keep those cases separate from CPU results.

For the next measurement, time parsing, preparation, fitting, prediction and
report export separately on an authorized representative copy. Count live
array bytes and disk operations alongside wall time. For dashboards compare
a cold scan and refresh after replacing a file, checking inventory contents
as well as latency. Preserve the exact trial budget, feature order, class
quotas, split identities and result coverage. Any change to target selection,
pre-split filtering or validation policy needs its own scientific comparison.
