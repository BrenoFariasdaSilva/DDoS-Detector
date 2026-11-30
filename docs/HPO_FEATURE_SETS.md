# Feature-set-aware hyperparameter optimization (v1)

The default is `full`, even when selector artifacts exist. Each requested strategy
and classifier has its own search; no feature-set winner is chosen on test data.
The current implementation processes **separate CSV files**, not a combined
population. Combined stacking never imports per-file v1 HPO results.

## Run

```bash
python3 hyperparameters_optimization.py --dataset-path './Datasets/CICDDoS2019/01-12/'
python3 hyperparameters_optimization.py --dataset-path './Datasets/CICDDoS2019/01-12/' --feature-sets full
python3 hyperparameters_optimization.py --dataset-path './Datasets/CICDDoS2019/01-12/' --feature-sets ga
python3 hyperparameters_optimization.py --dataset-path './Datasets/CICDDoS2019/01-12/' --feature-sets ga,rfe,pca,extra_trees
python3 hyperparameters_optimization.py --dataset-path './Datasets/CICDDoS2019/01-12/' --feature-sets full,pca,rfe,ga,extra_trees
make hyperparameters_optimization ARGS='--feature-sets full,ga,rfe,pca,extra_trees'
python3 hyperparameters_optimization.py --config config.yaml --feature-sets full
python3 hyperparameters_optimization.py --csv './Datasets/LATAM DDoS IoT/Converted/balanced_dataset_ddos.csv' --feature-sets full
python3 hyperparameters_optimization.py --dataset-path './Datasets/LATAM DDoS IoT/Converted/' --feature-sets full,ga
python3 hyperparameters_optimization.py --csv './Datasets/LATAM DDoS IoT/Converted/balanced_dataset_ddos.csv' --feature-sets explicit --explicit-features '["Flow Duration","Packet Length"]'
```

Explicit column names above are illustrative: substitute actual valid column names.
`--feature-sets` is comma-delimited; whitespace/case are normalized, duplicate
strategies removed in first-occurrence order. `extra-trees` and `extratrees` are
aliases; `explicit_features` aliases `explicit`. Empty/unknown tokens fail.
The optional `all` alias is not implemented. Explicit columns are an ordered JSON
array (CLI), not a comma-separated string, and must be valid unique predictors.
CLI overrides only settings explicitly supplied. YAML defaults:

```yaml
hyperparameters_optimization:
  feature_sets: [full]
  explicit_features: []
  missing_feature_policy: error
  artifact_paths: {}
  execution:
    sample_fraction: null
  export:
    results_dir: Hyperparameter_Optimization
    results_filename: Hyperparameter_Optimization_Results.csv
    model_export_base_dir: Hyperparameter_Optimization/Models
    cache_prefix: Cache_
stacking:
  hpo_artifact_policy: exact
  hpo_experiment_ids: []
  hpo_results_path: null
```

Merge into existing configuration; do not replace unrelated settings. A config
without new keys defaults to full. Explicit features require requesting `explicit`.
`--models` overrides the existing enabled classifier list with comma-separated exact
classifier names. Original CLI flags and aliases are retained. `--help` bypasses
runtime initialization. No new dependencies were introduced.

## Selector provenance: fail closed

Full and explicit need no selector CSV. Other strategies require the repository's
existing artifact and an adjacent `.hpo-provenance.json` sidecar, e.g.
`Genetic_Algorithm_Results.csv.hpo-provenance.json`. Defaults are relative to the
input CSV directory:

| Strategy | Artifact under Feature_Analysis |
|---|---|
| ga | Genetic_Algorithm/Genetic_Algorithm_Results.csv |
| rfe | RFE/RFE_Run_Results.csv |
| pca | PCA/PCA_Results.csv |
| extra_trees | Extra_Trees/Extra_Trees_Results.csv |

Override with `artifact_paths: {ga: /absolute/path/to/result.csv}`. GA requires a
unique explicit `best` row; RFE uses the first row; Extra Trees uses selected
features sorted by importance rank; PCA uses an independently chosen audited
component count, not the maximum test score in the artifact. Multiple source
files can share a directory but must not share a mismatching proof. Configure
one CSV at a time if it needs a distinct artifact path.

Use `python3 Scripts/inspect_hpo_provenance.py --csv '<actual.csv>' --strategy ga`
to inspect the required fingerprints. It emits facts and **not** a usable
attestation. An independently verified historical training population and
selection protocol are necessary to create a sidecar. Do not set
`held_out_test_used: false` merely because the tool reports the current split.
Existing selector outputs do not in themselves establish that provenance.
In particular, the baseline PCA selection may be ranked on held-out metrics.
If selection used held-out test rows, regenerate via an approved train-only
procedure; the upgrade intentionally does not change the selection algorithms.

Required sidecar keys (values must reflect actual verified provenance):
`version` (1), `strategy`, `artifact_sha256`, `dataset_sha256`, `scope`
(`separate_files`), `logical_source`, `train_rows_sha256`, `predictors` (ordered),
`classes` (ordered), `protocol` (`hpo-fold-train-v1`), `held_out_test_used`
(false), `method_parameters` (object), `selection_description` (nonempty),
plus `selected_features` (ordered list) or for PCA `n_components` (integer).
The validator confirms matching fingerprints, not the truth of a human claim.
Missing/stale/ambiguous artifacts fail before trials for that CSV. There is no
silent skip/fallback-to-full policy. Preflight is per CSV, not global across
all directories.

## Scientific protocol

The 80/20 stratified outer split uses seed 42; label encoding is fitted on the
outer train, and only training rows are eligible for optional CV subsampling.
Ten shuffled stratified folds use seed 42; their indices are reused across
strategies. Full predictors exclude recognized target/identifier/leakage metadata
(e.g. Flow ID, Inbound and SimillarHTTP) and zero variance columns on the outer
train. The exclusion list is intentionally conservative; it cannot identify
arbitrary domain-specific leakage. The last CSV column must have a recognized
label name. Unlike legacy HPO, scaler and PCA are fitted inside every CV training
fold. PCA is a full-SVD projection with no whitening. The final exported pipeline
is fitted on the full outer train (even when CV sampling is enabled). Externally
selected fixed columns and the outer-train variance schema can still introduce
CV selection bias if validation rows participated in their selection. This is not
nested CV; the held-out test is never scored for parameter selection. Old scores
are not directly comparable. Estimator grids and filtering remain unchanged;
failed combinations are reported and never mark an experiment complete. Some
legacy parameter combinations may not be supported in newer sklearn versions.

## Results, recovery and migration

For each CSV directory the configured export path is authoritative. Default:

- `Hyperparameter_Optimization/Hyperparameter_Optimization_Results.csv`
- `Hyperparameter_Optimization/Cache_HPO_v1/<experiment SHA-256>/identity.json`
  and one atomic JSON per successful trial.
- `Hyperparameter_Optimization/Models/HPO_v1/<experiment SHA-256>/pipeline.joblib`
  and `manifest.json` with bundle digest, identity and winning trial index.

The identity includes data content and logical source, cleaned rows, outer split,
actual CV sample/folds, label mapping, ordered input/output names, strategy,
selector provenance and content, transformer protocol, estimator class/defaults,
grid order, scoring, software versions and substitution configuration. A run with
another grid or subset is another experiment. Operational job count is excluded.
Completed trials are merged before best selection; ties favor the first grid
entry. `elapsed_time_s` and `best_trial_elapsed_s` represent the winning trial;
`total_trial_elapsed_s` sums trial times (not parallel wall-clock time). The
existing results columns remain and v1 fields are appended. `experiment_id` is
the upsert key. Atomic writes and advisory locks protect cooperating local
processes. The lock contract assumes a POSIX filesystem with working flock and
atomic rename, not arbitrary network/object storage. Never edit active caches.
Legacy cache files are not imported automatically. Existing result rows lacking
identity are retained if located in the configured result CSV. The previous
`Classifiers_Hyperparameters` directory remains untouched. Inspect legacy rows
using pandas or a CSV reader; recompute when provenance cannot be proven.
Do not copy or rename legacy rows as v1 results. No automatic legacy model reuse.

```python
import joblib
import pandas as pd
from utils.hpo_search import predict_raw
bundle = joblib.load('.../pipeline.joblib')  # trusted local artifact only
predicted_labels = predict_raw(bundle, pd.read_csv('input.csv'))
```

The bundle includes fitted scaler, optional PCA, model, class labels, ordered
inputs/outputs and identity. Consumers expecting a standalone old model/scaler
must use this adapter or unpack the fitted steps. Never load untrusted joblib.

## Stacking

Exact is the default. Configure `stacking.hpo_results_path` if the result CSV
was copied or its location overridden with CLI. Null resolves the HPO export
configuration. A matching source, cleaned rows, split, labels, ordered schema,
selector fingerprint and estimator/software contract is required. Multiple valid
searches for the same feature/classifier require `hpo_experiment_ids` allowlist.
If there is no compatible row, the optimized branch is skipped; defaults remain
available and are never described as optimized. LinearSVC-substituted SVM trials
are not applied to the ordinary SVC stacking estimator. Original-data optimized
parameters may be used on augmented training following stacking's existing
policy; this is not tuning on augmented data. Per-feature parameter/timing maps
are isolated. New HPO-aware separate-file runs use `Stacking/HPO-v1-<context>`;
legacy result/model stores are retained. The namespace includes default branches
when v1 rows are present, so those may be rerun; default-only runs without v1
rows retain the existing path. Existing stacking duplicate-subset suppression
remains, so some identical method subsets may be absent from its grid. HPO still
tunes them independently. Cache-driven historical reruns in the v1 namespace
are not supported; ordinary resume is supported. Combined tuning and its
persistent feature-worker consumption of v1 are not implemented. `legacy_single`
is explicit opt-in for unambiguous single-method legacy inputs; it is not exact
provenance. Do not enable it for reproducibility-sensitive comparisons.

## Validation

```bash
python3 hyperparameters_optimization.py --help
python3 -m pytest -q tests/test_hpo_feature_sets.py tests/test_process_name_cli_coverage.py
python3 -m pytest -q tests/test_stacking_feature_set_processes.py tests/test_stacking_sequential_schedule.py tests/test_stacking_combined_data_reuse.py tests/test_stacking_only_mode.py
```

Use the existing project venv and representative real CSVs before production
runs. Small synthetic CPU tests do not establish full-dataset throughput, GPU
compatibility or all estimator-grid combinations. Existing production selectors
require independently verified attestations before use.
