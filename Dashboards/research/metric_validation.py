"""Scientific domains shared by classification analytics."""

import pandas as pd
import numpy as np


def valid_metric(values, *, counts=False):
    """Return numeric values and a mask for finite bounded metrics or counts."""
    data = pd.to_numeric(values, errors="coerce")
    valid = (
        np.isfinite(data)
        & (data >= 0)
        & ~values.map(lambda value: isinstance(value, (bool, np.bool_)))
    )
    valid &= (data % 1 == 0) if counts else (data <= 1)
    return data, valid
