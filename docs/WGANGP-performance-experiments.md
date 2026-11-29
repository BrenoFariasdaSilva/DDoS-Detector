# WGAN-GP performance experiments

The scientific production implementation and its V6.5.51 identity remain the
reference. Experimental paths are opt-in, benchmark-local, and unapproved for
production artifact publication or migration. No change to configured training
or inference batch size, precision, architecture, optimizer, quality thresholds,
or execution topology is intended. Do not activate experiments in active jobs.

## Comparison

Use an isolated checkout of the baseline and candidate with matching dependencies.
The following runs a small synthetic CPU comparison; it is not a production
performance or recovery guarantee.

```bash
python Scripts/benchmark_wgangp_exact.py train --baseline /path/to/baseline/wgangp.py --candidates all --repetitions 3 --cpu-budget 1
python Scripts/benchmark_wgangp_exact.py generation --baseline /path/to/baseline/wgangp.py --candidates all --repetitions 3 --cpu-budget 2
```

For a baseline repeatability control, pass the same baseline file to both
`--baseline` and `--candidate` and use `--candidates none`. For individual tests,
use `host_labels`, `critic_metrics`, `finite_singleton`, `reference_cache`,
`batch_indices` (training), or `inference_transfers`, `decode_support`,
`canonical_hash`, `journal_selection`, `audit_parallel`, `audit_reference`
(generation). `--profile-dir` enables separate instrumented traces; profiled
measurements must not be treated as uninstrumented throughput. `--deterministic`
is a separate comparison condition, not a production configuration change.
The existing synthetic training benchmark is also retained.

For LATAM use `--target-latam --device cuda --source /path/to/balanced_dataset_ddos.csv
--config /path/to/config.latam.yaml`, and a trusted compatible trained generator
checkpoint via `--checkpoint` for generation. Derive the encoded width from the
loader; do not assume 16. The harness compares bounded epoch prefixes, not full
60-epoch runs. Its generation workload covers decoding, hashing, a private
journal and audit, not every end-to-end quality recovery/publication path.

CPU budgets apply to the isolated benchmark process (affinity/cgroup-aware
native thread controls and bounded audit workers), not to every OS thread.
Do not change native thread settings in a running production job. Keep the GA
scheduler and active environment untouched. Preserve original artifacts.

## Release gates

Before considering production activation: demonstrate baseline repeatability,
exact candidate equivalence on the actual two-GPU stack, representative full
training and generation/recovery equivalence, unchanged artifact compatibility,
and a repeatable wall-clock benefit with the same GA co-load. A successful short
benchmark or matching quality thresholds does not authorize activation. Keep
unverified paths disabled. Do not rewrite provenance or migrate checkpoints or
journals to an unapproved experimental path. No migration is supplied.
