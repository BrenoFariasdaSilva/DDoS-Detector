# Ablation performance and scientific equivalence

These measurements describe one macOS checkout and its saved results at
`eddf07c3`. Use them for sizing. Dataset counts are discovered on each run. Active
experiments, hardware, evidence completeness and the selected studies can
change all of them.

## Findings

On 120,493,478 bytes of candidate input, streaming reduced median peak
resident memory by **41.3%** at a cost of 21.87 extra seconds per run.
It used 834,163,864 observed bytes of intermediate storage. Reserve
additional space for SQLite journals and publication staging. A 512 MiB
soft target still produced a median peak of 552.61 MiB. It is unsafe to
treat a batch target as a process memory limit.

Compact reporting saved **97.6%** of combined snapshot bytes relative to
standard. Individual reports were kept in both cases. The median elapsed
overhead for monitoring was **2.7%**. The engineering targets were 30%
less peak memory, 50% less combined storage and at most 5% monitoring
overhead. These are observations on one workload, with no claim of
statistical significance or general performance guarantee.

## Reproduce the comparison

Use the same read-only evidence for each configuration. Record an input
digest inventory before and after each run. Use a new output parent outside
the selected datasets for each fresh run. For example, after setting
`RESULTS` to a new private output directory, run the following from the
repository root.

```bash
/usr/bin/time -l make ablation ARGS="--output-dir \"$RESULTS\" --execution-strategy memory --no-plots --quiet"
make ablation-verify ARGS="--output-dir \"$RESULTS\""
make ablation-benchmark ARGS="--execution-strategy streaming --no-plots --benchmark-repetitions 3"
```

The first command uses macOS time. Use the appropriate external process
measurement tool for other platforms. The benchmark target instead reports
in-process times and sampled RSS for isolated repetitions. Avoid comparing
its values directly to the fresh-process measurements below.

## Three-trial medians

The table reports wall seconds around Make, user plus system CPU seconds,
peak RSS from the operating system in MiB and logical combined snapshot bytes.
The baseline uses in-memory execution with individual reports, compact
combined reporting and monitoring enabled. Except for B01, plots are off.
All fresh trials use separate processes and empty output parents. OS caches
were left intact. The second round reversed the fresh-run order. Identical
configurations share measurements as marked below.

| Scenario | Wall s | CPU s | Peak MiB | Combined bytes |
| --- | ---: | ---: | ---: | ---: |
| B01 Memory with plots | 74.86 | 73.80 | 1,137.17 | 4,856,268 |
| B02 Memory without plots | 40.27 | 39.60 | 886.62 | 4,647,893 |
| B03 No combined report | 39.15 | 38.77 | 884.97 | 0 |
| B04 Compact, same as B02 | 40.27 | 39.60 | 886.62 | 4,647,893 |
| B05 Standard | 47.57 | 47.06 | 867.47 | 193,973,534 |
| B06 Full | 53.66 | 52.64 | 882.81 | 430,194,824 |
| B07 Streaming | 62.14 | 59.62 | 520.16 | 4,647,896 |
| B08 Disk | 61.61 | 58.74 | 527.73 | 4,647,891 |
| B09 Streaming, 512 MiB | 62.77 | 59.94 | 552.61 | 4,647,895 |
| B10 Streaming, 1,024 MiB, same as B07 | 62.14 | 59.62 | 520.16 | 4,647,896 |
| B11 Warm incremental reuse of B02 | 8.39 | 8.23 | 612.64 | 4,647,893 |
| B15 Monitoring on, same as B02 | 40.27 | 39.60 | 886.62 | 4,647,893 |
| B16 Monitoring off | 39.19 | 38.74 | 887.45 | 4,647,894 |
| B17 All available roots, same as B02 | 40.27 | 39.60 | 886.62 | 4,647,893 |

The automatic decision uses a conservative estimate of ten times inventory
bytes based on the observed in-memory expansion and headroom. It would
select streaming for this inventory at 1,024 MiB. Archive selection
avoids estimating decoded size from compressed bytes. Explicit mode and
capacity controls are in the [execution guide](README.md).

## Integrity and operational checks

- All 5,024 candidate hashes remained unchanged. Eight roots yielded 1,327
  observations, 69,662 effects and 138,155 metric differences. CICDDoS2019
  and LATAM contributed the matched results. Six roots lacked matched
  component pairs. Missing task definitions prevented exact cross-dataset
  inference. No experiment or model was needed.
- Compare checksummed CSV and JSON tables and table schemas. Compare the
  combined dataset index after excluding regenerated publication references.
  Memory, streaming and disk matched 984 files byte for byte and one
  normalized JSON dataset index per compact trial. The trial counter
  included that JSON comparison twice. The separate equivalence tests
  check CSV and JSON indexes independently. The 928 individual files were also compared for other
  report modes. Intentional combined layout changes are excluded from this
  equality check. B11 kept all nine pointer identities.
- B12 changed one of two isolated result files. The median was 1.19 s.
  One local study was reused and the other recomputed. The resulting
  scientific tables matched a forced refresh.
- B13 and B14 used only disposable publications. Dry-run took 1.07 s and
  retained all 15 generations. Cleanup took 1.73 s and removed the six
  previously identified eligible generations. Nine remained verified in
  each repetition. No protected generation was removed.
- B18 built fresh dashboard indexes and checked page two and a filtered
  query for both oversized Effects files, taking 3.75 s together. The
  33,305-row and 36,357-row indexes took 1.65 s and 1.93 s respectively
  to build. Median indexed query times were 3.63 ms and 5.06 ms. This
  measures the reader, excluding browser rendering.
- Run `make ablation-test` to exercise the directory and ZIP comparisons,
  historical rows, interrupted publications, capacity errors and concurrent
  source changes. CI also compares repeated benchmark digests across modes.
