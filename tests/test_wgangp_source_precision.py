"""Exercise a large discrete value through the fitted scaler and journal recovery."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import wgangp as wg
from utils.wgangp_generation_resume import GenerationJournal


def test_float64_source_precision_preserves_discrete_categories_and_journal_rows(tmp_path):
    source = tmp_path / 'flows.csv'
    counts = np.array([2**24, 2**24 + 1] * 16, dtype=np.int64)
    pd.DataFrame(
        {'Total Fwd Packets': counts, 'Flow Duration': np.arange(1, len(counts) + 1), 'Label': ['A'] * len(counts)}
    ).to_csv(source, index=False)
    legacy = wg.CSVFlowDataset(str(source), 'Label', preserve_source_precision=False)
    accurate = wg.CSVFlowDataset(str(source), 'Label', preserve_source_precision=True)
    assert accurate.X.dtype == legacy.X.dtype == torch.float32
    accurate_values = accurate.scaler.inverse_transform(accurate.X.numpy(), accurate.labels)
    legacy_values = legacy.scaler.inverse_transform(legacy.X.numpy(), legacy.labels)
    assert legacy_values.dtype == np.float32
    assert accurate_values.dtype == np.float64
    np.testing.assert_array_equal(accurate_values[:, 0], counts)

    args = SimpleNamespace(
        _generation_checkpoint_digest='checkpoint', csv_path=str(source), label_col='Label', seed=42, gen_batch_size=8
    )
    identity = wg.generation_journal_identity(
        args, torch.nn.Identity(), accurate.scaler, accurate.labels, accurate.feature_cols, torch.device('cpu')
    )
    assert identity['decoded_dtype'] == 'float64'
    output = tmp_path / 'synthetic.csv'
    journal = GenerationJournal(output, identity)
    frame = pd.DataFrame(accurate_values, columns=pd.Index(accurate.feature_cols)).assign(Label='A')
    unique, hashes = journal.select(frame, wg.hash_canonical_decoded_rows(frame, frame.columns.tolist()))
    journal.commit(unique, hashes, {'counts': {0: len(unique)}})
    recovered = GenerationJournal(output, identity).materialize(frame.columns.tolist())
    pd.testing.assert_frame_equal(recovered, unique.reset_index(drop=True))
