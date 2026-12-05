import numpy as np
import pandas as pd
import wgangp as wg
from utils.wgangp_experimental import experiments


def test_canonical_hash_and_first_unique_order():
    df = pd.DataFrame(
        {
            'x': np.array([-0.0, 0.0, 2.0, 2.0, np.nan, np.inf, 2.0], dtype=np.float32),
            'y': np.array([1, 1, 2, 2, 3, 4, 2], dtype=np.int64),
            'label': ['A', 'A', 'B', 'A', 'B', 'B', 'B'],
        },
        index=[6, 5, 4, 3, 2, 1, 0],
    )
    snapshot = df.copy(deep=True)
    columns = ['y', 'x', 'label']
    expected = wg.hash_canonical_decoded_rows(df, columns)
    expected_seen = {int(expected[3])}
    expected_unique = wg.take_unique_decoded_batch(df, columns, expected_seen, 3)
    actual_seen = {int(expected[3])}
    with experiments(['canonical_hash']):
        actual = wg.hash_canonical_decoded_rows(df, columns)
        actual_unique = wg.take_unique_decoded_batch(df, columns, actual_seen, 3)
    assert expected.tobytes() == actual.tobytes()
    assert expected_seen == actual_seen
    pd.testing.assert_frame_equal(expected_unique, actual_unique, check_exact=True)
    pd.testing.assert_frame_equal(df, snapshot, check_exact=True)
    assert np.signbit(df.iloc[:, 0].to_numpy(dtype=np.float64)[0])
