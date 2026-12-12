# Dataset-scoped HPO selection and completed historical recovery

The combined-files planner previously rejected all file-specific HPO artifacts,
including explicitly configured paths. The normal execution path and recovery-only
planner now share the same resolver and feature-scoped estimator maps.

## Selection policy

1. Prefer a scientifically compatible combined-dataset artifact.
2. Otherwise prefer a compatible dataset-level artifact.
3. Otherwise transfer valid parameters from a constituent file of the same dataset.

Within a scope, prefer the matching ordered feature representation. PCA also
requires the ordered input basis and compatible transformer policy. Transfer
rejects feature-position-specific constraints and oversized integer max_features.
Distinct equally ranked parameter configurations are reported as ambiguous; CV
scores from different files are never compared. Equivalent parameter candidates
are resolved by source filename, artifact path and canonical row digest, in that
order. Filesystem and CSV ordering cannot change the selection.

By default both Hyperparameter_Optimization/Hyperparameter_Optimization_Results.csv
and Classifiers_Hyperparameters/Hyperparameter_Optimization_Results.csv are
inspected. An explicit stacking.hpo_results_path is exclusive. The exact policy
requires verified combined identity and matching ordered representation; the
default exact_or_single policy allows the documented same-dataset transfer.
Configured hpo_experiment_ids remain authoritative.

Dataset paths use complete normalized components below Datasets, supporting
relocation across machines while distinguishing dataset partitions. Conflicting
path/file metadata is rejected. Old exports have incomplete scientific evidence:
their parameters are transferred, and are never described as independently
optimized on the combined population. Modern file artifacts retain the existing
source-byte, split, selector, ordered-feature, software, CV and sequence checks.
There is currently no native combined HPO producer; a combined artifact must carry
explicit compatible scientific context and population/representation evidence.
A scope label alone does not establish compatibility.

HPO artifact source validation remains part of parameter selection. It does not
supply a second result cache or authorize completed results. Result CSVs retain
actual effective parameters and the default/optimized mode.

## Completed variants

A completed optimized row can supply its saved effective parameters for recovery.
It still passes the ordinary run, dataset, feature, sample-count and evaluation
matcher. It cannot supply parameters to future tasks or satisfy a current task
with different parameters. Normal combined execution retains completed
configurations for final export. Defaults remain independent.

Diagnostics distinguish `planned_recovered` from additional `historical_variants`;
`recovered` includes both. Additional completed variants do not reduce pending
current tasks. Recovery-only performs no fitting, prediction, metric recomputation,
cache writes or output-directory creation.

See [legacy result caching and production delivery](stacking-legacy-cache.md) for
explicit conversion, permanent backups, rollback, the exact exclusion expression,
and supported execution ownership management.
