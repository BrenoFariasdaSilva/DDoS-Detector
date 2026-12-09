"""Exercise bounded candidate ranking and experimental output isolation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import wgangp as wg
from utils.wgangp_candidate_validation import choose_validation_candidate, resolve_validation_policy


def _population(seed, flip=False):
    rng = np.random.default_rng(seed)
    values = np.concatenate((rng.normal(-3, 0.1, 32), rng.normal(3, 0.1, 32)))
    labels = np.repeat(['a', 'b'], 32)
    return pd.DataFrame({'v': values, 'Label': labels[::-1] if flip else labels})


@pytest.mark.parametrize("kind", ("utility_v1", "distribution_v1", "diversity_v1", "class_consistency_v1", "hybrid_v2"))
def test_validation_ranking_rejects_confidently_wrong_labels(tmp_path, kind):
    real_training = tmp_path / 'train.csv'
    real_validation = tmp_path / 'validation.csv'
    _population(11).to_csv(real_training, index=False)
    _population(12).to_csv(real_validation, index=False)
    policy = resolve_validation_policy(
        {
            'policy': kind,
            'real_training': real_training,
            'real_validation': real_validation,
            'rows_per_class': 32,
        }
    )
    assert policy is not None
    correct, wrong = tmp_path / 'correct.pkl', tmp_path / 'wrong.pkl'
    _population(13).to_pickle(correct)
    _population(14, flip=True).to_pickle(wrong)
    ranking: list[tuple] = [((0, 1), 1, wrong, {}), ((0, 2), 2, correct, {})]
    selected, report = choose_validation_candidate(ranking, policy, ['v'], 'Label', 'Label', seed=34)
    assert selected[2] == correct
    assert [item['eligible'] for item in report['shortlist']] == [False, True]
    assert report['real_training']['csv_sha256'] != report['real_validation']['csv_sha256']
    with pytest.raises(ValueError, match='No shortlisted candidate'):
        choose_validation_candidate(ranking[:1], policy, ['v'], 'Label', 'Label', seed=34)


def test_candidate_policy_requires_separate_population_output(tmp_path):
    real_training = tmp_path / 'train.csv'
    real_validation = tmp_path / 'validation.csv'
    _population(1).to_csv(real_training, index=False)
    _population(2).to_csv(real_validation, index=False)
    config = {
        'generation': {
            'selection_validation': {
                'policy': 'utility_v1',
                'real_training': real_training,
                'real_validation': real_validation,
            }
        }
    }
    output = tmp_path / 'existing.csv'
    output.write_text('historical', encoding='utf-8')
    with pytest.raises(ValueError, match='separate --out_file'):
        wg.require_compatible_validation_output(SimpleNamespace(out_file=output), config)
    wg.require_compatible_validation_output(SimpleNamespace(out_file=tmp_path / 'new.csv'), config)
