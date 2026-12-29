# Tuning and independent evaluation

Start with an isolated CSV and a profile that names the classifiers and limits
their resources. The [small HPO example](../README.md#sharing-cpu-and-memory-across-hpo-classifiers)
shows the required dataset layout. To select a nonfinal target, use the exact
CSV header. For example, with a column named Sensor State, run

```sh
make hyperparameters_optimization ARGS='--config hpo.yaml --csv tiny.csv --target-column "Sensor State"'
```

| Entry point | Explicit argument | YAML setting | Default and interpretation |
| --- | --- | --- | --- |
| Manual HPO, Stacking and AutoML | `--target-column NAME` | `dataset.target_column` | Automatic. A supplied name must be nonempty and present. Conflicting repeated names fail. |
| Manual HPO | `--sample-fraction F` | `hyperparameters_optimization.execution.sample_fraction` | All outer training rows. A fraction in (0, 1] selects training rows for search. Keep at least ten per class. |
| Stacking imports | `--provenance-policy POLICY` | `provenance.policy` | `compatibility` allows qualified historical evidence. `strict` requires evidence for the proposed use. |
| AutoML | `--automl-trials N` | `automl.n_trials` | 50 model trials. Allow at least one. |
| AutoML | `--automl-stacking-trials N` | `automl.stacking_trials` | 20 stack trials. Zero skips stack search. |
| AutoML | `--automl-timeout SECONDS` | `automl.timeout` | 3,600 seconds per study. Elapsed time can affect how many trials finish. |

An explicit argument overrides the selected YAML. The default applies when
both omit the option. Automatic target resolution checks for conflicting
labels before selecting numeric features. A coordinate named `y` can be a
predictor. The historical last column is the fallback when detection finds
no reliable match. HPO logs the choice and preserves predictor order.

## What a score measures

| Stage | Rows used to fit or choose | What to report |
| --- | --- | --- |
| Manual search | Stratified 80% training split, seed 42. Optionally subsample this partition. Each candidate uses ten shuffled stratified folds with seed 42. | Mean validation weighted F1. Grid order breaks ties. |
| Winning manual pipeline | Original outer training partition, including training rows omitted by subsampling | A fitted export. Manual HPO reserves 20% and does not produce a final test estimate. |
| AutoML | Model search and any stack search use the outer training rows. Each study has its own trial and time budget. Failed and pruned trials cannot win. | Validation scores select candidates. The best individual and any selected stack are fixed before holdout evaluation. |
| Final evaluation | A fixed model trained on the outer training rows predicts the original holdout. | Report each prespecified configuration. Choosing among configurations on these scores would reuse the holdout. |

Manual HPO fits standardization and any PCA basis inside each fold. The
outer-training variance mask and any externally chosen representation are
fixed across those folds. Interpret the scores as conditional on those choices.
Each estimator sees only the fitting partition for its internal stopping rule.
For LSTM, split optimizer and stopping rows before fitting preprocessing and
building windows. Windows respect source and row order within each partition.
Neither stratified row splits nor repeated seeds establish independence across
hosts, recording sessions or time periods. No group-held-out or prospective
estimate is implied.

AutoML uses fresh studies. The stack sampler uses the next seed after the
model sampler, wrapping at 32 bits. Inner out-of-fold predictions use
fold-fitted transforms. The search summary records the effective run, budgets,
seed choices and outcomes. The stored stack is the one scored. Its base
pipelines own their scalers, so the companion scaler is an identity transform.
Each export gets its own `attempt-*` directory under
`AutoML/Predictors-v4-training-search-<digest>`. Earlier attempts can be
incomplete. Inspect the files from the same attempt together.

## Reuse and evidence

Manual search reconstructs ordered training, holdout, sampled and fold
membership before accepting trials. The experiment key still binds the
source, ordered grid, representation, estimator, software and split settings.
Valid trials can resume under another worker count. A complete replay also
checks the winning model export. Optional [run provenance](provenance.md)
records the parameter digest, budget, recovered trial count and refit decision.

Keep `<results.csv>.selection/<experiment-id>.json` with the table. This
selection record contains the ordered validation scores, zero-based winner,
fold membership digests and split roles. It contains no raw rows. The writer
checks for contradictory evidence and publishes atomically. A successful
selection alone does not prove that refitting and export completed. Verified
cached trials can reconstruct the selection without repeating the fits.
These checks are independent of optional run manifests.

When importing, Stacking reconstructs the source split and checks the
selection against the grid. An older table without a selection record can
still supply compatible parameters with an unverified winner warning.
Strict mode refuses that inference. A contradictory score, role or membership
cannot qualify as missing evidence. A results-only forecast leaves checks
that need the original population unresolved.

A per-file tuning run can include rows that later enter a combined holdout.
The combined evaluator compares original file and row coordinates and
rejects observed overlap. Byte-identical copies count as the same population.
Different files can still contain duplicate flows. Unknown transfers require
compatibility mode. Imported parameters are fixed before ensemble folds,
so strict mode rejects tuned ensemble reuse and fitting. For an independent
individual evaluation, disable stacking with `--disable-stacking`.
Repeated runs use their own derived seeds. Describe them as repeated
holdouts, never as nested cross-validation.
