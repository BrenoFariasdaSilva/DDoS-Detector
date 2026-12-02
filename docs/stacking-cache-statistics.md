# Cache-wide stacking statistics

## Operation

Normal stacking execution refreshes derived reports when the existing cache-preservation
completion hook is reached. The default is `stacking.cache_statistics.enabled: true`.
Set it to `false` to avoid the extra reporting work during training. The explicit
maintenance command refreshes reports regardless of that setting:

```sh
venv/bin/python3 stacking.py --dataset-path ./Datasets/CICDDoS2019/01-12/ --cache-statistics-only
```

Use the same configuration file and output-directory settings as the experiment.
The explicit path must exist. A file path selects its dataset directory; a directory
path selects that directory. All validated cache families in its configured
`Cache_Results` directory are read, not just the current run, CLI-selected classifiers,
feature sets, or augmentation ratios. The command does not read dataset matrices,
fit models, run AutoML, initialize the main logger, or start a memory watcher.
It can read snapshots during active experiments using the existing shared cache
locks. Do not update the source files underneath a live experiment: use a separately
checked-out updated revision/environment or run the command after the job finishes.

## Output layout

Under the configured stacking results directory (default `Stacking/`), the report
root is `Statistics/`, never inside `Cache_Results/`:

| Directory | Files |
| --- | --- |
| `Within_Runs/` | `Observations.csv`, `Classifier_Rankings.csv`, `Observed_Metrics.png` |
| `Across_Runs/` | `Run_Metrics.csv`, `Configuration_Means.png`, `Run_Deltas.csv`, `Run_Deltas.png` |
| `Augmentation/` | Matched original versus augmented training |
| `Augmentation_Ratios/` | Matched nonzero augmentation ratios |
| `Hyperparameters/` | Matched default versus optimized parameters |
| `Feature_Selection/` | Matched feature-set comparisons |
| `Classifiers/` | Matched classifier comparisons |
| `Coverage/` | `Sources.csv`, `Run_Coverage.csv` |

Each of the five comparison directories contains `Matched_Pairs.csv`,
`Matched_Run_Summary.csv`, `Contrasts.csv`, `Matched_Deltas_By_Run.png`, and
`Matched_Contrasts.png`. The report set contains 22 CSVs (including the manifest)
and 13 PNGs. Empty reports still have headers and explicitly empty plots.
`Manifest.csv` identifies complete exports and records each file's SHA-256 digest.
The old `Cache_Results/Run_Metrics.csv`, if present, is left untouched and is not
updated. The new authoritative derived summary is `Statistics/Across_Runs/Run_Metrics.csv`.
The public `write_run_metrics_summary` entry point delegates to the same publisher.

## Evidence and statistical interpretation

The production reader validates each logical cache run, including backup and legacy
unsuffixed run 1 sources. The canonical current primary wins duplicate identities;
backup-only and legacy-only rows are retained. No cache CSV is migrated, rewritten,
or deleted by reporting. The lock protocol can create ordinary `.lock` files.
Sources that are missing or invalid are listed in `Coverage/Sources.csv`. The report
includes completed observations only, including singletons and partially completed runs;
it does not invent missing experiments. Raw exports use the production-normalized
cache schema, not an exact byte copy of source rows. Some legacy metadata may be
filled by the existing normalization policy; do not treat it as verified provenance.

Within-run contrasts hold cache family, dataset, execution mode, attack scope,
evaluation-method label, test count and the non-target design factors constant.
Augmentation contrasts accept only original-only and original-plus-synthetic
training on the original test population; historical synthetic-test modes are not
mixed into them. Classifier rankings are within comparable run/design cohorts,
ordered by weighted F1, accuracy, and canonical identity. Missing F1 receives no rank.
For each contrast the baseline and candidate values and signed delta
(candidate minus baseline) are exported. Higher is better for quality scores;
lower is better for error rates and elapsed/phase times. Positive elapsed-time
or error-rate deltas therefore do not mean improvements. All 13 aggregate quality
and runtime metrics are included in CSV; plots emphasize F1, accuracy and elapsed time.
The raw observation table retains per-class F1 and other available metadata.

Cross-run aggregation groups the same resume identity, cache family and persisted
evaluation context (including test count, evaluation-method label and estimator type).
Unknown context is isolated to its own run. Counts, means, sample standard deviation,
Student-t 95% intervals and direction-aware best/worst values are available per metric.
Singletons have no sample deviation or interval. Cross-run deltas compare earlier
and later runs descriptively, not as paired independent samples. Matched contrast
summaries aggregate only runs in which both sides have an observation, and missing
metrics are not imputed. Quality metrics outside [0, 1] and negative timings are
excluded from the calculations. Effective parameters, feature lists, training
counts and hardware metadata are preserved per side, with textual equality flags.
Different settings, splits, hardware, provenance, or effective parameters can still
confound comparisons. Matching metadata does not prove identical test sample IDs;
no causal claims, significance tests, or multiplicity-adjusted inference are made.
The t intervals are descriptive and depend on the independence assumption, which
repeated runs on the same dataset may violate. Plots show actual points, not
imputed values; repeated x-coordinates can overlap. CSV files retain all rows.
Import untrusted text columns as text in spreadsheet tools.

## Concurrency and failure behavior

Each logical source is read under its existing shared cache lock; the complete
collection is not a global transaction across all run files. The report writer is
serialized with an exclusive manifest lock and publishes each file atomically.
A manifest is marked incomplete before file publication and complete only after all
outputs have been written and hashed. Readers needing consistency should verify
manifest status and hashes. A refresh failure at automatic run completion is logged
without invalidating a completed experiment. An explicit maintenance refresh
propagates failures. Reports are rebuilt from available cache rows, not filtered by
current scheduling settings. No automatic refresh happens after every classifier;
use the maintenance command for an interim snapshot.
