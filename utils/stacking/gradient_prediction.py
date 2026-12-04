"""Compatibility alias for the shared classifier kernel; keep old imports valid."""

import sys
from typing import TYPE_CHECKING

from classifiers import _gradient_prediction as _implementation

# Expose the runtime alias contract to static analyzers without changing module identity.
if TYPE_CHECKING:
    validate_gradient_prediction_rows = _implementation.validate_gradient_prediction_rows
    automatic_gradient_prediction_rows = _implementation.automatic_gradient_prediction_rows
    predict_gradient_bounded = _implementation.predict_gradient_bounded
    gradient_prediction_rows = _implementation.gradient_prediction_rows

sys.modules[__name__] = _implementation
