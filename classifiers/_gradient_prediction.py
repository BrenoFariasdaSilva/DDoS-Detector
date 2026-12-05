"""Bounded dense Gradient Boosting prediction using public APIs.

No change to the fitted model, tree accumulation order or input precision.
Only row-independent sklearn default/zero initializers are supported. The
production candidate is serial; no additional worker or native thread pools.
"""

import os

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier

_AUTO_WORKING_BYTES = 16 * 1024**2
_AUTO_MAX_ROWS = 32768
_AUTO_MIN_ROWS = 1024
_AUTO_SUPPORTED_VERSIONS = {"1.7.0", "1.8.0"}
# Only the full CICDDoS2019 width passed both local latency trials.
_AUTO_VALIDATED_WIDTH = 68
_AUTO_MIN_CLASSES = 13
_AUTO_MIN_STAGES = 100
_AUTO_MIN_QUERY_ROWS = 65536


def validate_gradient_prediction_rows(value):
    """Accept an explicit row count, zero (native), or the default auto mode."""
    if type(value) is str and value == 'auto':
        return value
    if type(value) is str and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is int and value >= 0:
        return value
    raise ValueError('gradient_boosting_performance.prediction_block_rows must be auto or a nonnegative integer')


def automatic_gradient_prediction_rows(model, X):
    """Bound the serial working set without changing the prediction kernel.

    This is a cache-locality heuristic, not a RAM reservation or a promise of
    speedup. Other feature widths keep native inference after a reduced-width
    trial failed the latency gate. Small or shallow ensembles also stay native.
    Account for source rows, float32 conversion and temporary float64 class
    scores/probabilities. Small queries keep the native whole-array call.
    """
    if (
        sklearn.__version__ not in _AUTO_SUPPORTED_VERSIONS
        or type(model) is not GradientBoostingClassifier
        or type(X) not in (np.ndarray, np.memmap)
        or X.ndim != 2
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or X.shape[1] != _AUTO_VALIDATED_WIDTH
        or len(X) < _AUTO_MIN_QUERY_ROWS
        or getattr(model, 'n_classes_', 0) < _AUTO_MIN_CLASSES
        or getattr(model, 'n_estimators_', 0) < _AUTO_MIN_STAGES
        or not hasattr(model, 'estimators_')
        or not (
            type(getattr(model, 'init_', None)) is DummyClassifier
            or isinstance(getattr(model, 'init_', None), str)
            and model.init_ == 'zero'
        )
    ):
        return 0
    if type(model.init_) is DummyClassifier and getattr(model.init_, "strategy") != 'prior':
        return 0
    per_row = X.shape[1] * (X.dtype.itemsize + 4) + 32 * model.n_classes_ + 32
    limit = min(_AUTO_MAX_ROWS, _AUTO_WORKING_BYTES // max(1, per_row))
    if limit < _AUTO_MIN_ROWS:
        return 0
    rows = 1 << (limit.bit_length() - 1)
    return rows if len(X) >= 2 * rows else 0


def predict_gradient_bounded(model, X, block_rows='auto', method='predict', *, cancellation_check=None):
    """Call the original method per bounded row block on supported inputs.

    Unsupported inputs (including dataframes, sparse, custom init, unfitted or
    named-feature estimators) use the unchanged estimator API. A zero block size
    disables the candidate. No output concatenation or whole-matrix dtype copy.
    """
    original = getattr(model, method)
    if block_rows == 'auto':
        block_rows = automatic_gradient_prediction_rows(model, X)
    if (
        type(model) is not GradientBoostingClassifier
        or method not in ('predict', 'predict_proba', 'decision_function')
        or type(block_rows) is not int
        or block_rows <= 0
        or type(X) not in (np.ndarray, np.memmap)
        or X.ndim != 2
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or len(X) <= block_rows
        or hasattr(model, 'feature_names_in_')
        or not hasattr(model, 'estimators_')
        or X.shape[1] != getattr(model, 'n_features_in_', None)
        or not (
            getattr(model, "init") is None
            or (isinstance(getattr(model, "init"), str) and getattr(model, "init") == 'zero')
        )
    ):
        return original(X)
    # Each public call validates its own input and preserves the exact tree order.
    # If validation fails, call the original whole-input API to preserve its error.
    result = None
    for start in range(0, len(X), block_rows):
        if cancellation_check is not None:
            cancellation_check()
        stop = min(start + block_rows, len(X))
        try:
            block = original(X[start:stop])
        except ValueError:
            result = None  # Do not retain the partial output during native validation.
            return original(X)
        if result is None:
            result = np.empty((len(X), *block.shape[1:]), dtype=block.dtype)
        result[start:stop] = block
    return result


def gradient_prediction_rows(config):
    """Resolve the legacy environment override and explicit operational setting."""
    env = os.environ.get('DDOS_GB_PREDICTION_BLOCK_ROWS')
    value = (
        (config or {}).get('stacking', {}).get('gradient_boosting_performance', {}).get('prediction_block_rows', 'auto')
    )
    try:
        if env is not None and env != 'auto':
            return max(0, int(env))  # Preserve legacy integer environment parsing.
        return validate_gradient_prediction_rows(env if env is not None else value)
    except ValueError:
        return 0
