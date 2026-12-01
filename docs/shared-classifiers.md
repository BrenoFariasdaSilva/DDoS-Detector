# Shared classifier implementations

`classifiers/` owns classifier construction, workflow-specific parameter defaults,
and reusable exact execution. `stacking.py` and `hyperparameters_optimization.py`
retain their own dataset preparation, validation, progress, cancellation and cache
ownership. Existing sklearn and standalone PyTorch estimator types are unchanged.
The old `utils.stacking` prediction/training module names are compatibility aliases;
root neural modules remain canonical for existing pickle/joblib artifacts.

## Configuration and compatibility

The existing nine-classifier default HPO schedule and existing ordered grids are
unchanged. Explicitly select additional tabular models with `--models` or
`hyperparameters_optimization.enabled_models`. Supported additional names are
`FT-Transformer`, `Tabular ResNet`, `ResNet18`, `AutoEncoder`, `Extra Trees` and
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

LSTM is intentionally unsupported by the row-based HPO protocol: its verified
sequence partitions must not be replaced with row folds. RF disk-backed tree
storage remains owned by stacking's large augmented fit lifecycle. HPO keeps
native forest training and reuses guarded inference. All fallbacks retain the
original model and algorithm, rather than approximating predictions.

## Validation

Run `python -m pytest -q tests` and `python -m ruff check classifiers
 tests/test_shared_classifiers.py` (one shell line). Exact kernel tests include
native-vs-optimized comparisons, fallback, RNG restoration and serialization.
New tests cover factory cloning, legacy imports, pipeline training, probability
inference and durable HPO recovery. Before deploying to running experiments,
validate the pinned dependencies, CPU/RAM guards and accelerator-specific
behavior on the target machine. Restart running jobs only at a safe boundary;
Python processes already loaded do not acquire new modules automatically.
