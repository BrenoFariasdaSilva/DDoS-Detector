"""Compatibility alias for the shared classifier kernel; keep old imports valid."""

import sys
from typing import TYPE_CHECKING

from classifiers import _knn_prediction as _implementation

# Expose the runtime alias contract to static analyzers without changing module identity.
if TYPE_CHECKING:
    predict_knn = _implementation.predict_knn
    _resources = _implementation._resources

sys.modules[__name__] = _implementation
