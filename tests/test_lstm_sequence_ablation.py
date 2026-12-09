"""Test paired history-order ablations on partition-local LSTM windows."""

import numpy as np
import pandas as pd

from utils.lstm_sequences import build_lstm_sequence_windows


def test_shuffled_history_preserves_window_rows_sources_endpoints_and_labels():
    features = np.arange(12).reshape(-1, 1)
    labels = np.repeat(['a', 'b'], 6)
    metadata = pd.DataFrame({'source_file': labels, 'row_order': np.tile(np.arange(6), 2)})
    original_X, original_y, base = build_lstm_sequence_windows(features, labels, metadata, 5)
    shuffled_X, shuffled_y, shuffled = build_lstm_sequence_windows(
        features, labels, metadata, 5, shuffle_history_seed=13
    )
    repeated_X, _, _ = build_lstm_sequence_windows(features, labels, metadata, 5, shuffle_history_seed=13)
    np.testing.assert_array_equal(repeated_X, shuffled_X)
    np.testing.assert_array_equal(original_y, shuffled_y)
    np.testing.assert_array_equal(original_X[:, -1, :], shuffled_X[:, -1, :])
    np.testing.assert_array_equal(np.sort(original_X, axis=1), np.sort(shuffled_X, axis=1))
    assert not np.array_equal(original_X, shuffled_X)
    assert shuffled == {**base, 'shuffle_history_seed': 13}
