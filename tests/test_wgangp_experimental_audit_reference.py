from typing import Any
from types import SimpleNamespace
import numpy as np
import pandas as pd
import wgangp as wg
from utils.wgangp_experimental import experiments


def test_source_cache_invalidation_and_audit_equivalence(tmp_path):
    rng = np.random.default_rng(2)
    source = pd.DataFrame({'x': rng.random(400), 'y': rng.random(400), 'Label': ['A'] * 200 + ['B'] * 200})
    generated = source.copy()
    generated['x'] += 0.1
    path = tmp_path / 'source.csv'
    source.to_csv(path, index=False)
    args = SimpleNamespace(csv_path=str(path), label_col='Label', seed=42, out_file=str(tmp_path / 'out.csv'))
    config = wg.get_default_config()
    expected = wg.assess_generated_flow_quality(args, config, generated, persist_report=False, enforce=False)
    with experiments(['audit_reference']):
        actual = wg.assess_generated_flow_quality(args, config, generated, persist_report=False, enforce=False)
        repeated = wg.assess_generated_flow_quality(args, config, generated, persist_report=False, enforce=False)
    assert expected == actual == repeated
    cache: dict[Any, Any] = {}
    ref = np.arange(48, dtype=np.float64).reshape(16, 3)
    old = wg.get_cached_audit_reference(cache, 'A', ref)
    assert old is wg.get_cached_audit_reference(cache, 'A', ref)
    ref[0, 0] += 10
    new = wg.get_cached_audit_reference(cache, 'A', ref)
    assert new is not old
    assert np.array_equal(new[0], np.mean(ref, axis=0))
    assert all(not array.flags.writeable for array in new)
