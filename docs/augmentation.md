# Synthetic training data and independent evaluation

Reserve the original holdout first. Give WGAN-GP **only the training partition**
for that destination split. It fits the supplied population and does not split
the file again. Keep validation rows for candidate selection separate from
both training and the final test. Never point batch discovery at a directory
containing validation or test files.

For example, with an isolated training file, its matching evaluation dataset
and a new sample destination, use the following Make targets.

```sh
make wgangp ARGS='--config profile.yaml --mode both --csv_path "data/fit/flows.csv" --label_col Label --out_file "data/Data_Augmentation/Samples/flows_data_augmented.csv"'
make stacking ARGS='--config profile.yaml --dataset-path "data/flows.csv" --enable-augmentation --test-augmentation --disable-stacking --provenance-policy strict'
```

The example assumes that the profile selects the same split used to prepare
the training file. For combined datasets, reserve rows using the combined
split. Each repetition needs a matching training population. An independent
per-file split can still overlap a combined or differently seeded holdout.
Keep the training file under the dataset directory for source verification
and select only the intended evaluation files. Keep each sample CSV with
its matching `.quality.json` and `.provenance.json`.

## Exploratory reuse of an existing generator

Use this only when the legacy `.provenance.json` names the original evaluation
CSV as `identity.source_path` and has neither `population` nor
`training_input_population`. The generator had access to test data. Scores may
be optimistic and cannot establish performance on an independent holdout.

```sh
make stacking-full ARGS='--dataset-path "Datasets/Example" --allow-generator-holdout'
```

Spell the switch in full. It takes no value, defaults to off and has no YAML or environment
equivalent. Repeating it has the same effect. Pass it again on every resume.
Use compatibility provenance. Strict provenance rejects this option.
The switch leaves augmentation settings unchanged. With `make stacking` or
`stacking.py`, include `--enable-augmentation --test-augmentation` to run
the augmented grid. Existing samples and metadata stay in place.
The option does not run WGAN-GP, change the split, relax HPO checks or waive
checks on sample integrity, adaptive validation or selected rows.

The invocation writes results and caches under `GeneratorHoldout/` inside the
configured Stacking results directory. Its augmentation comparison filename
starts with `GeneratorHoldout-`. Augmented cache rows record
`effective_training_configuration.generator_holdout_allowed` in their
hyperparameters. A warning goes to stderr. Ordinary ablation discovery skips these outputs. Omit the flag to use the
ordinary output tree and restore the default rejection.

## Options

Explicit CLI arguments override the selected YAML. Omitted arguments retain
profile settings. Integrity checks still apply to exploratory runs.

| Make target | CLI | YAML | Default and meaning |
| --- | --- | --- | --- |
| wgangp | `--csv_path FILE` | `wgangp.csv_path` | Null selects batch discovery. Use an isolated training CSV. |
| wgangp | `--mode MODE` | `wgangp.mode` | `both`, or `train` or `gen` alone |
| wgangp | `--label_col NAME` | `wgangp.label_col` | Label. Use the training class header. |
| wgangp | `--feature_cols NAME ...` | `wgangp.feature_cols` | All usable numeric predictors. An explicit list must be unique and available after cleaning. |
| wgangp | `--seed N` | `wgangp.seed` | 42. Use a nonnegative integer. |
| wgangp | `--n_samples N` | `generation.n_samples` | 1.0. Positive ratios through 1 select a fraction per class. Greater values request a total row count. |
| wgangp | `--resume-unique-generation` or `--no-resume-unique-generation` | `generation.resume_unique_generation` | True. Resume compatible candidate blocks and RNG state. |
| wgangp | `--force-regenerate-samples` or `--no-force-regenerate-samples` | `generation.force_regenerate_samples` | False. Explicit regeneration can replace a successful output. Prefer a fresh path for a changed study. |
| stacking | `--enable-augmentation` or `--disable-augmentation` | `stacking.methods.augmentation` | Enabled in the example profile. |
| stacking | `--test-augmentation` or `--no-test-augmentation` | `execution.test_data_augmentation` | Enabled in the example profile. Compare training strategies on the original test set. |
| stacking | `--provenance-policy POLICY` | `provenance.policy` | `compatibility` or `strict` |
| Both | `--enable-provenance` or `--disable-provenance` | `provenance.enabled` | True, including older configurations. |

## Evidence and recovery

The mandatory generator record identifies the source bytes, ordered
training coordinates after cleaning, encoded population, predictors,
class counts and settings. Current generator and critic checkpoints
must agree. A compatible earlier checkpoint can resume without a
retroactive membership record. Its unknown history remains unknown.
Use only trusted checkpoints. A checksum cannot authenticate a model.

Publication checks the requested allocation and exact feature order.
The quality audit covers domain limits, nonfinite values, class fidelity
and uniqueness. A failed regeneration preserves the prior published
population. The CSV replacement commits the new pair of receipts.
After interruption the producer uses a local journal to reconcile them
before reuse. Keep any pending journal and its receipts together.
An explicit missing-only skip does not attest to existing contents.

For pending fits Stacking checks source and quality bindings before using
the samples. CSV screening uses an on-disk exact index of generated
predictors and class labels across chunks. Keep temporary disk space
available proportional to the generated data. Destination checks compare
predictor vectors separately from labels. Natural duplicates already
shared by original training and test rows are reported separately.
A matching vector alone cannot establish the origin of a flow. Reject
a generator source containing holdout-only vectors or a byte copy of
the complete evaluation source. Partial synthetic coincidences remain
unresolved. Different representations can hide equivalent traffic.

Compatibility permits qualified historical reuse. Strict evaluation requires
verified source history and rejects unresolved overlap, including fixed
augmentation before inner ensemble folds. A new lookup cannot establish
how an earlier model was fitted. Missing optional [run evidence](provenance.md)
alone never requests a new fit.

When assessing utility, compare original-only training and random oversampling
against the same class budget, estimator, seed and independent real validation
rows. The [control helpers](../utils/augmentation_baselines.py) accept a fixed
synthetic population. The validation selector reports distinct validation
vectors shared with training and refuses a validation sample wholly represented
in training. Candidate selection is adaptive. Reserve the final holdout for
evaluation after all choices have been frozen.

An old unbound input can have missing predictor cells. Compatibility reports
their count and keeps the original row positions through the established
cleaning step. Strict mode and receipt-backed inputs reject incomplete rows.
Generated duplicates are checked within a class. The same predictor vector
in two classes is a separate label-consistency question.

Cache admission compares available receipt fields even in a results-only
lookup. It does not open model files or train a generator. A strict lookup
needs a strict fit with matching source evidence. A force request and the
missing-only filter have different effects. The latter takes precedence,
skipping any existing output by presence alone.
