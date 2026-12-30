# Wine dataset attribution

Aeberhard, S. & Forina, M. (1992). Wine [Dataset]. UCI Machine Learning
Repository. [DOI 10.24432/C5PC7J](https://doi.org/10.24432/C5PC7J).

UCI distributes [Wine, dataset 109](https://archive.ics.uci.edu/dataset/109/wine)
under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The dataset retains that license independently of the software license.
`wine.data` is the unmodified member of the [UCI archive](https://archive.ics.uci.edu/static/public/109/wine.zip).
The adapter names the columns and recodes cultivar IDs 1–3 to 0–2 in memory.
No endorsement is implied.

The archive lists a 2023-05-22 member timestamp. Use these SHA-256 digests
to identify this snapshot in the absence of a numbered upstream release.

| File | SHA-256 |
| --- | --- |
| wine.zip | `2bae62c4481220623579d4c4fb36b55652b6b75e06e49fa1981b8198362dfdab` |
| wine.data | `6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659` |

## Run and replay

From the repository root, use [the locked demo interpreter](../../docs/demo-install.md).
No download, server account or production environment is needed for the experiment.

```sh
make demo PYTHON_CMD="$DEMO/bin/python" ARGS='--demo-profile wine'
make demo PYTHON_CMD="$DEMO/bin/python" ARGS='--demo-profile wine --resume'
PLAYWRIGHT_BROWSERS_PATH="$DEMO/browsers" make demo-dashboard-test PYTHON_CMD="$DEMO/bin/python"
```

Alternatively set `demo.profile` to `wine` in YAML. An explicit CLI profile wins.
The default remains `tiny`. Choose an empty private `--demo-output` for an
independent pair of runs. The first run fits once. A repeat uses the same
`v1-wine` directory and returns zero fits and zero pending tasks.
`--fresh` creates separate results. Preserve conflicting outputs for inspection.
The [container](../../docs/demo-install.md#local-cpu-container) accepts
`--container-task demo --demo-profile wine` after a matching build.

The dashboard check creates its own results, reads the Wine cache in Data
Explorer and compares a real browser download with the producer's JSON.
The dashboard itself never trains. The test removes its temporary catalog.

## Data and estimator contract

The file has no header. Each row represents a chemical analysis of wine from
one region in Italy. The first field is a cultivar code, with class counts
59, 71 and 48 in code order. The 13 remaining numeric fields are alcohol,
malic acid, ash, alcalinity of ash, magnesium, total phenols, flavanoids,
nonflavanoid phenols, proanthocyanins, color intensity, hue, OD280/OD315 of
diluted wines and proline. Names follow the archive's `wine.names`.
The [adapter](../../utils/demo_wine.py) checks the regular file, exact digest,
shape, finite values and class counts. It separates the first column before
constructing the predictor matrix. No target or row ID enters the predictors.

The [demo entry point](../../demo.py) selects the profile.
[Control](../../utils/demo_control.py) supplies a fixture, ordered split
memberships, discrete predictions, canonical scores and a one-row cache.
To add another profile, give it a separate name and reference predictions,
declare ordered features and classes, and bind its source, target encoding,
model and parameters to its fixture. Adapt the reader and implement
`fit_predict` with the [shared execution functions](../../classifiers/execution.py).
An estimator needs `fit(X, y)` and `predict(X)` returning one encoded class per
row. Fit any learned transformations on training rows only. No scaler or
hyperparameter search is used here. GaussianNB uses empirical training priors
and variance smoothing of 1e-9. It remains outside production defaults,
Stacking model selection, HPO and AutoML. No dependency changes were needed.

The [regression tests](../../tests/test_demo_wine.py) compare all measurements
and predictions with a separate scikit-learn reference and exercise failure
and replay. For an extension, update the Make help and YAML examples,
[dashboard checks](../../Scripts/demo_dashboard_check.py), [container
controls](../../Scripts/demo_container.py) and its [file allowlist](../../containers/demo.Dockerfile.dockerignore).
Include dataset attribution in every copy.

## Expected values and limits

A stratified split with seed 42 assigns 133 rows to training and 45 to
evaluation. Rows below are actual cultivars and columns are predictions.

| Cultivar | 1 | 2 | 3 |
| --- | ---: | ---: | ---: |
| 1 | 15 | 0 | 0 |
| 2 | 1 | 17 | 0 |
| 3 | 0 | 0 | 12 |

Accuracy is 44/45 and weighted F1 is 0.9778187403993854. These are
regression checks on one fixed split. They establish neither generalization
to other regions or vintages nor effectiveness on network traffic.

On an arm64 Mac with CPython 3.12.16 and scikit-learn 1.7.0, one
network-denied Make run took 1.35 seconds and replay took 1.32 seconds,
including interpreter startup. These single observations do not establish
a speedup. The first browser integration check took 43.30 seconds including
the other demo workloads.

The initial integration took about five minutes of elapsed development
time from branch publication through the adapter, browser and first
container build. This excludes review, CI, diagram work and later checks.
The adapter and estimator occupy 74 lines together. Dedicated regression
coverage adds 114 lines. The shared digest check adds 18 lines. These measurements describe this implementation
only and do not predict the work needed for another dataset.
