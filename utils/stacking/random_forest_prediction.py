"""Compatibility alias for the shared classifier kernel; keep old imports valid."""

import sys
from typing import TYPE_CHECKING

from classifiers import _random_forest_prediction as _implementation

# Expose the runtime alias contract to static analyzers without changing module identity.
if TYPE_CHECKING:
    _resources = _implementation._resources
    predict_random_forest = _implementation.predict_random_forest
    resolve_rf_prediction_settings = _implementation.resolve_rf_prediction_settings
    validate_rf_prediction_workers = _implementation.validate_rf_prediction_workers

sys.modules[__name__] = _implementation
