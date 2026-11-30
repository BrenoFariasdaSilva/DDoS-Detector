"""Experimental bounded dense Gradient Boosting prediction using public APIs.

No change to the fitted model, tree accumulation order or input precision.
Only row-independent sklearn default/zero initializers are supported. The
production candidate is serial; no additional worker or native thread pools.
"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier


def predict_gradient_bounded(model, X, block_rows=0, method='predict'):
    """Call the original method per bounded row block on supported inputs.

    Unsupported inputs (including dataframes, sparse, custom init, unfitted or
    named-feature estimators) use the unchanged estimator API. A zero block size
    disables the candidate. No output concatenation or whole-matrix dtype copy.
    """
    original = getattr(model, method)
    if (type(model) is not GradientBoostingClassifier or method not in
            ('predict', 'predict_proba', 'decision_function') or
            type(block_rows) is not int or block_rows <= 0 or
            type(X) not in (np.ndarray, np.memmap) or X.ndim != 2 or
            X.dtype not in (np.dtype('float32'), np.dtype('float64')) or
            len(X) <= block_rows or hasattr(model, 'feature_names_in_') or
            not hasattr(model, 'estimators_') or
            X.shape[1] != getattr(model, 'n_features_in_', None) or
            not (model.init is None or (isinstance(model.init, str) and model.init == 'zero'))):
        return original(X)
    # Each public call validates its own input and preserves the exact tree order.
    # If validation fails, call the original whole-input API to preserve its error.
    try:
        result = None
        for start in range(0, len(X), block_rows):
            stop = min(start + block_rows, len(X))
            block = original(X[start:stop])
            if result is None:
                result = np.empty((len(X), *block.shape[1:]), dtype=block.dtype)
            result[start:stop] = block
        return result
    except ValueError:
        return original(X)


def gradient_prediction_rows(config):
    """Read an explicitly configured positive integer; otherwise unchanged."""
    import os
    env = os.environ.get('DDOS_GB_PREDICTION_BLOCK_ROWS')
    value = (config or {}).get('stacking', {}).get('gradient_boosting_performance', {}).get('prediction_block_rows', 0)
    if env is not None:
        try:
            value = int(env)
        except ValueError:
            return 0
    return value if type(value) is int and value > 0 else 0
