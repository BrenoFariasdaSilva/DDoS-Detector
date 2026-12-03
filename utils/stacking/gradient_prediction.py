"""Compatibility alias for the shared classifier kernel; keep old imports valid."""

import sys

from classifiers import _gradient_prediction as _implementation

sys.modules[__name__] = _implementation
