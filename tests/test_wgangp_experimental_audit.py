from types import SimpleNamespace
import numpy as np
import pandas as pd
import wgangp as wg
from utils.wgangp_experimental import experiments


def test_ordered_parallel_audit_matches_report(tmp_path):
    rng = np.random.default_rng(127)
    frame = pd.DataFrame(
        {
            'Total Fwd Packets': rng.integers(0, 4, 400),
            'Total Backward Packets': rng.integers(0, 4, 400),
            'x': rng.random(400),
            'Label': np.repeat(['A', 'B'], 200),
        }
    )
    path = tmp_path / 'source.csv'
    frame.to_csv(path, index=False)
    args = SimpleNamespace(csv_path=str(path), label_col='Label', seed=42, out_file=str(tmp_path / 'out.csv'))
    config = wg.get_default_config()
    baseline = wg.assess_generated_flow_quality(args, config, frame, persist_report=False, enforce=False)
    with experiments(['audit_parallel'], cpu_workers=2):
        candidate = wg.assess_generated_flow_quality(args, config, frame, persist_report=False, enforce=False)
    assert baseline == candidate
