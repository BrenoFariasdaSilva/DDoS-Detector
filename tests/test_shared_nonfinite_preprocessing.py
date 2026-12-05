"""Verify preservation of the historical pandas missing-row contract."""

import numpy as np
import pandas as pd
import pytest

from utils.dataset_preprocessing import drop_nonfinite_rows


@pytest.mark.parametrize(
    'frame',
    [
        pd.DataFrame(
            {'a': [1.0, np.inf, -np.inf, np.nan, 2.0], 'label': ['a', 'b', 'a', 'b', 'c']}, index=[7, 8, 9, 10, 11]
        ),
        pd.DataFrame({'a': pd.Series([1, None, 2], dtype='Int64'), 'label': ['x', 'y', 'z']}),
        pd.DataFrame({'a': [1, 2, 3], 'label': ['x', None, 'z']}),
        pd.DataFrame({'a': pd.Series([], dtype='float32'), 'label': pd.Series([], dtype='str')}),
    ],
)
def test_nonfinite_row_filter_matches_original(frame):
    original = frame.copy(deep=True)
    expected = frame.replace([np.inf, -np.inf], np.nan).dropna()
    result = drop_nonfinite_rows(frame, infinity=np.inf, nan=np.nan)
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(frame, original)
