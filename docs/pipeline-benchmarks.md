# Reproducible pipeline benchmarks

Use GNU Make, CPython 3.12 and the [locked demo environment](demo-install.md)
on macOS arm64 or Linux x86-64. Choose a quiet CPU allocation with adequate
private disk space. Keep active experiments undisturbed. These commands run
only local fixtures. Nothing provisions services, connects to a server or
uses a GPU. Use the interpreter printed by bootstrap for `DEMO`.

```sh
make benchmark-pipeline PYTHON_CMD="$DEMO/bin/python" ARGS='--help'
make benchmark-pipeline PYTHON_CMD="$DEMO/bin/python" ARGS='--benchmark-warmups 1 --benchmark-repetitions 3'
make benchmark-pipeline PYTHON_CMD="$DEMO/bin/python" ARGS='--benchmark-profile scaling --benchmark-sizes 512,4096 --benchmark-workers 1,2'
```

Prepare [local assets](demo-install.md#disconnected-use) once before measuring
installation. The installation and complete profiles always use offline
bootstrap. Network transfer and preparing the wheelhouse are separate costs.
The default profile skips installation. The complete profile creates a fresh
environment for each round, uses that interpreter throughout the round and
removes only its temporary installation after the round. Select an output
volume that permits executable files and has space for a browser and wheels.

```sh
make benchmark-pipeline PYTHON_CMD="$DEMO/bin/python" ARGS='--benchmark-profile complete --demo-assets "/private/path/demo assets"'
```

## Controls

CLI wins over the selected YAML, then built-in defaults. Use `--config PATH`
for a single YAML file in place of `config.yaml`. The following options are
under `benchmark`. Lists take comma-separated integers on the CLI and YAML
integer sequences in a file. Each accepts one to six distinct values.

| CLI | Key | Default | Meaning |
| --- | --- | --- | --- |
| `--benchmark-profile` | `profile` | local | pipeline, scaling, installation, local (pipeline and scaling), complete (all three) |
| `--benchmark-output` | `output` | ~/.local/state/ddos-detector/benchmarks | Private parent outside the checkout, separate from assets and manifests |
| `--benchmark-sizes` | `sizes` | [512, 2048] | 128 to 50000 rows per scaling input |
| `--benchmark-workers` | `workers` | [1] | 1 to 8 requested forest jobs within the local CPU budget. Include 1 for a reference |
| `--benchmark-trees` | `trees` | 16 | 1 to 128 estimators per scaling fit |
| `--benchmark-warmups` | `warmups` | 0 | 0 to 3 preliminary rounds, retained and excluded from statistics |
| `--benchmark-repetitions` | `repetitions` | 3 | 1 to 10 measured rounds |
| `--benchmark-seconds` | `seconds` | 900 | 1 to 7200 wall seconds across rounds, checked between stages |
| `--benchmark-sample-ms` | `sample_ms` | 50 | 10 to 1000 milliseconds between memory probes |

`--demo-assets` selects `demo_setup.assets` using the platform-specific
[default path](demo-install.md#disconnected-use). The usual
[provenance options](demo-install.md#experiment-options) apply, including
`provenance.enabled` (true), `directory` and `policy`. The configured directory
holds coordinator evidence. Each round gets its own child provenance directory
under its private output, so analysis never scans unrelated manifests. Capture
and policy propagate to each child. The saved analysis fixture has no original
manifests. Profiles containing analysis reject strict policy before execution.
The coordinator binds the effective plan and worker source as inputs and
the measured cases and summary as outputs. The separate child store retains
an intentionally interrupted attempt. Its compatibility status remains unknown
and strict verification of that child store is expected to fail.
Operational benchmark controls stay outside historical scientific identities.

```yaml
benchmark:
  profile: local
  workers: [1, 2]
  sizes: [512, 4096]
  trees: 16
  warmups: 1
  repetitions: 5
  seconds: 600
  sample_ms: 50
provenance:
  enabled: true
```

## Measurements and checks

Each invocation creates a unique private directory and prints its path.
Keep the raw files private. Logs and fixture receipts can contain local paths.
`environment.json` records the controller and plan. Each `round-*` directory
has the actual interpreter versions, standard streams, timing JSON, verified
case JSON and scientific fixtures. Nonpositive rounds are warmups. The time
budget is cooperative. An in-flight child runs to completion, so elapsed
time can exceed the limit. An overrun returns nonzero and keeps partial
evidence. Never pool partial rounds with complete runs.

| Case | Timed work | Required evidence |
| --- | --- | --- |
| install | Offline bootstrap, import, dependency and browser checks | Same lock digest and successful validation in a new environment |
| first | Start a fresh CPU demo process, fit and publish | Empty application cache, one fit, 0.75 weighted F1 |
| warm | Start another process with that complete cache | Identical scientific files and modification times, zero fits |
| interrupt | Run a separate control and raise a local test exception after durable predictions | Only the exact fixture and prediction checkpoint remain |
| resume | Resume that interrupted directory in a new process | No refit or rewritten prediction, full byte equality to first |
| analysis | Replay the saved synthetic ablation fixture | Two observations and a verified single paired effect. The replay validates the signed mean 0.125 |
| export | Generate and reopen the dashboard CSV and LaTeX publication ZIP | Selected columns match the original row and both member hashes match |
| scale | Generate 12 numeric predictors, split, fit a depth-limited random forest and predict | Identical generated arrays, split order and discrete predictions across worker counts for each size |

The resume measurement isolates restoration after a controlled interruption.
Use [the recovery exercise](demo-install.md#demonstrate-checkpoint-recovery)
for supervisor restart and cancellation. Analysis consumes its own immutable
fixture, independent of the classification score. No comparison here estimates
real traffic performance or classifier quality.

Scaling fixes generation, stratification and forest seeds at 42, the holdout
fraction at 0.25 and maximum tree depth at 8. A single worker runs first for
each size. Subsequent rounds alternate worker order. Native thread pools are
limited to one thread where supported. Requested jobs can exceed actual
parallelism. `fit_s` includes selecting training rows. `predict_s` includes
selecting test rows. Training throughput uses training rows divided by fit
seconds. Controlled comparisons require the same budget, input hashes, versions,
affinity, storage, power mode and provenance settings.

`wall_s` spans child launch to observed exit including interpreter startup.
`cpu_s` uses the change in kernel child user and system time for sequentially
waited children. It excludes the monitor and can miss unreaped descendants.
CPU seconds can exceed elapsed seconds. Memory is the maximum sampled sum of
resident bytes for the child and accessible descendants. Shared pages may
be counted repeatedly. Short processes, transient peaks, inaccessible children
and scheduling delays can lower the estimate. Polling adds overhead. The
summary omits memory for a case with any sparse (under three probes) or
partial measured round. Inspect sample counts and misses in the raw records.
Fresh application state leaves filesystem caches and CPU temperature uncontrolled.

Storage reports logical file lengths under the workload home before and after
a child runs, excluding external provenance, controller logs and shared assets.
It measures retained files at exit, including the installation before cleanup.
`archive_fraction` divides ZIP bytes including headers by original member
bytes. Small archives can grow. `publish_s` includes serialization, hashing
and compression. `summary.json` lists count, minimum, median, maximum and
sample standard deviation (null with one measurement). These describe variation
within a run. They provide no causal estimate or speed guarantee.

## Portable deployment measurements

On a separately authorized server, start from the same reviewed revision,
verify the lock and use a fresh output parent on the selected filesystem.
Record the scheduler allocation, CPU topology, limits, storage class and
load conditions privately. Run the single-worker case first, then increase
jobs within the allocation and repeat on identical inputs. Compare the case
identities and raw distributions before interpreting any timing difference.

For a separate GPU evaluation use the existing
[ResNet18 harness](../Scripts/benchmark_resnet18_exact.py) in an isolated
production-dependency environment with a reviewed baseline. Record device
model, driver, framework and CUDA versions, precision, seed, batch size and
synchronization boundaries. Use matching inputs and budgets, verify output
parity, warm up each device and retain separate raw repetitions. Measure device
allocator peaks separately from host RSS and include transfer time in any
end-to-end comparison. This CPU benchmark provides no GPU or server timing.
