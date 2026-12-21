# Classify synthetic machine conditions

This small example runs the framework's CSV reader, cleaning, stratified split,
scaling, label encoding, shared logistic regression estimator and classification
metrics. The [executable example](../tests/test_sensor_example.py) creates a
temporary CSV. It adds nothing to the default dataset map, run grid or saved caches.

Use Python 3.12 with the project and development dependencies installed. From the
repository root run the following command.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m pytest -q -s -W error tests/test_sensor_example.py
```

Each of 200 independent simulated observations contains two integer readings,
`temperature` and `vibration`, in arbitrary units from 0 to 99. NumPy's
`default_rng(37)` generates those two vectors and a third, unobserved noise vector
in one (3, 200) draw. The last CSV field, `condition`, is `inspect` when temperature
plus twice vibration plus noise is at least 200, otherwise `normal`. Noise is
excluded from the predictors. The CSV uses LF line endings and no index.

## Expected result

On Python 3.12.16, NumPy 2.2.6, pandas 2.3.0 and scikit-learn 1.7.0, two clean
runs produced input SHA-256
`6a02c29b02a528f211fc6eae944066d1a4deef2e2766b8f7eca954c704eabddd`.
The split used seed 42, 160 training rows and 40 held-out rows. The model used
one job, seed 42 and a 1,000-iteration ceiling. The test reconstructs the split,
fits a separate training scaler and estimator with string labels, then compares
held-out labels in order, decoded predictions and scores.

| Actual condition | Predicted inspect | Predicted normal |
|---|---:|---:|
| inspect | 14 | 3 |
| normal | 1 | 22 |

Accuracy was 0.900000, weighted F1 was 0.898958 and macro F1 was 0.895833.
This is a software check with an artificial target and one split. The example
does not test sensor reliability, real-world fault prediction, temporal or
machine-group isolation, augmentation, tuning, ensembles or the full scheduler.
For other tables review [dataset compatibility](dataset-compatibility.md) first.
