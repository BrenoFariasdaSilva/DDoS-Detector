import numpy as np
import pandas as pd
from utils.wgangp_generation_resume import GenerationJournal
from utils.wgangp_experimental import experiments


def test_selection_order_and_reopened_journal(tmp_path):
    values = np.arange(65539, dtype=np.float32)
    signatures = np.arange(len(values), dtype=np.uint64)
    signatures[-3:] = [0, 2**64 - 1, 3]
    frame = pd.DataFrame({'x': values, 'label': ['a'] * len(values)})
    results = []
    for index, flags in enumerate(([], ['journal_selection'])):
        output = tmp_path / f'{index}.csv'
        j = GenerationJournal(output, {'a': 1}, True)
        with experiments(flags):
            selected, selected_signatures = j.select(frame, signatures)
        j.commit(selected, selected_signatures, {'counts': {'a': len(selected)}})
        j = GenerationJournal(output, {'a': 1}, True)
        with experiments(flags):
            rest, rest_sigs = j.select(frame, signatures)
        assert rest.empty and len(rest_sigs) == 0
        results.append((j.materialize(['x', 'label']), selected_signatures, j.seen))
    pd.testing.assert_frame_equal(results[0][0], results[1][0], check_exact=True)
    assert results[0][1].tobytes() == results[1][1].tobytes()
    assert results[0][2] == results[1][2]
