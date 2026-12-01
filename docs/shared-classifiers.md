# Shared classifier implementations

`classifiers/` owns classifier construction, workflow-specific parameter defaults,
and reusable exact execution. `stacking.py` and `hyperparameters_optimization.py`
retain their own dataset preparation, validation, progress, cancellation and cache
ownership. Existing sklearn and standalone PyTorch estimator types are unchanged.
The old `utils.stacking` prediction/training module names are compatibility aliases;
root neural modules remain canonical for existing pickle/joblib artifacts.

## Configuration and compatibility

The existing nine-classifier default HPO schedule and existing ordered grids are
unchanged. Explicitly select additional models with `--models` or
`hyperparameters_optimization.enabled_models`. Supported additional names are
`FT-Transformer`, `Tabular ResNet`, `ResNet18`, `AutoEncoder`, `LSTM`, `Extra Trees` and
`Decision Tree`. The last two may also be selected in `stacking.enabled_classifiers`;
they were already available in AutoML. In skip/only combination expressions,
`extra_trees` retains its historical feature-set meaning; select the Extra Trees
classifier with `classifier=Extra Trees` or `extra_trees_classifier`. Example:

```sh
python hyperparameters_optimization.py --models ResNet18 --n-jobs 1
```

The existing `models.resnet18` (and equivalent neural sections) supplies the base
estimator configuration. The optional neural grid defaults to two learning rates
(0.0001, 0.001); explicit grids can replace them. This is a new search policy,
not a claim that those rates are optimal. Set all model-specific options with
existing `models` settings and use `search_grids` for trial parameters.

```yaml
hyperparameters_optimization:
  enabled_models: [ResNet18]
  search_grids:
    ResNet18:
      learning_rate: [0.0001, 0.001]
  classifier_performance:
    knn_performance:
      native_threads: 0
    random_forest_performance:
      prediction_workers: auto
    gradient_boosting_performance:
      training_workers: auto
      prediction_block_rows: auto
      prefer_stage_parallelism: true
```

`classifier_performance` inherits the corresponding `stacking` performance
sections unless overridden. The existing KNN opt-in is preserved (`0` = native).
RF/KNN fast paths require the existing eligibility checks, including estimator
`n_jobs=1`; other settings use native sklearn prediction. GB multiclass stage
parallelism is admitted by the existing resource/version/RNG guard and only
when HPO owns execution. By default, when safely admitted, HPO may choose one
trial at a time to enable within-stage parallelism. Set `prefer_stage_parallelism:
false` to preserve the legacy outer trial scheduling. Benchmark end-to-end on
the production workload; more stage workers do not guarantee faster total HPO.
Neural trials run serially to avoid shared PyTorch RNG/thread settings. Neural
artifacts additionally record implementation and backend identity. No automatic
migration or invalidation of existing classical artifacts is introduced.

RF disk-backed tree storage remains owned by stacking's large augmented fit lifecycle. HPO keeps
native forest training and reuses guarded inference. All fallbacks retain the
original model and algorithm, rather than approximating predictions.

## Sequence-aware LSTM HPO

All 16 base classifier families are now selectable in both entry points. AutoML
and `StackingClassifier` remain orchestration/ensemble strategies, not new base
classifier families. The default 9-model HPO schedule and 14-model stacking
schedule are unchanged; select LSTM explicitly, for example:

```sh
python hyperparameters_optimization.py --models LSTM --feature-sets full --csv /path/to/flows.csv --n-jobs 1
```

Or set `hyperparameters_optimization.enabled_models: [LSTM]` in the active YAML.
The shared `classifiers/lstm.py` factory uses the same `models.lstm` settings as
stacking; the root `lstm.LSTMClassifier` remains the canonical serialized type.
The default grid tests learning rates 0.0001 and 0.001. Override model parameters
through `search_grids.LSTM` (for example `hidden_size: [64, 128]`); fixed execution,
provenance, window-definition and validation-fraction settings belong in
`models.lstm`, not in trial grids. This keeps scoring targets fixed across trials.

The sequence protocol `hpo-lstm-partition-windows-v1` retains the existing 80/20
outer split and ten stratified row folds, then independently creates source-local
windows from each fold's optimizer, internal early-stopping and scoring rows.
Scaler/PCA fit on optimizer rows only. No raw row is shared between those
partitions within a fold; outer-test rows are never used for selection or final
refit. This follows stacking's partition-local ordering convention: gaps in the
original row order may occur; this is **not** a temporal holdout, contiguous-flow
forecast or group-disjoint CV. It assumes CSV physical order is meaningful unless
both reserved `__stacking_lstm_source_file` and `__stacking_lstm_row_order`
columns are supplied. Malformed or duplicate provenance and missing classes in
any window partition fail closed rather than silently discarding classes.

The final exported estimator reserves internal early-stopping rows from the
outer train (no held-out test rows). Trials run serially and are recovered using
the existing atomic cache protocol plus an LSTM-specific implementation identity.
A conservative RAM admission estimate refuses oversized window materializations;
it never silently changes precision, sample fraction, stride or sequence length.
Sampling CV does not shrink the full outer-train final refit. Validate on the
actual production data and accelerator before starting expensive runs.

Use `utils.hpo_search.predict_raw(bundle, frame)` on a trusted exported LSTM
bundle. It returns one prediction per generated window, ordered by source
appearance then row order, not per input row. For `drop`/`reject` mixed-label
policies provide aligned raw `labels=`. Explicit provenance mode requires the
reserved columns at inference. Do not call the exported sklearn pipeline's
ordinary 2D `.predict()` for sequence bundles. Stacking accepts compatible LSTM
HPO parameters under its existing exact/sole-transfer policy, not the fitted
HPO pipeline; combined-file transfer remains unsupported. The old stacking fit
path and serialized class identities remain intact.

## Validation

Run `python -m pytest -q tests` and `python -m ruff check classifiers
 tests/test_shared_classifiers.py` (one shell line). Exact kernel tests include
native-vs-optimized comparisons, fallback, RNG restoration and serialization.
New tests cover factory cloning, legacy imports, pipeline training, probability
inference and durable HPO recovery. Before deploying to running experiments,
validate the pinned dependencies, CPU/RAM guards and accelerator-specific
behavior on the target machine. Restart running jobs only at a safe boundary;
Python processes already loaded do not acquire new modules automatically.
