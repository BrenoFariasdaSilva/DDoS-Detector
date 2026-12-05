"""Compatibility alias for the shared classifier kernel; keep old imports valid."""

import sys
from typing import TYPE_CHECKING

from classifiers import _gradient_training as _implementation

# Expose the runtime alias contract to static analyzers without changing module identity.
if TYPE_CHECKING:
    _supported = _implementation._supported
    _worker_budget = _implementation._worker_budget
    fit_gradient_training = _implementation.fit_gradient_training
    validate_gradient_training_workers = _implementation.validate_gradient_training_workers

sys.modules[__name__] = _implementation
