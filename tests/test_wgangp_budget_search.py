"""Test equal-update selection, deterministic sampling and study restart."""

import json
import sys
from types import ModuleType

import pytest

from utils.wgangp_budget_search import main, run_budgeted_study, sample_training_configs


def test_sampling_is_bounded_deterministic_and_independent_of_dimension_mapping_order():
    first = {'latent_dim': (32, 64, 128), 'batch_size': (64, 128, 256)}
    second = dict(reversed(list(first.items())))
    sample = sample_training_configs(first, seed=12, max_trials=6)
    assert sample == sample_training_configs(second, seed=12, max_trials=6)
    assert len({tuple(config.items()) for config in sample}) == 6


def test_budgeted_study_resumes_without_repeating_pruned_trials(tmp_path):
    calls = []

    def evaluator(config, budget, workspace, deadline):
        calls.append((config['id'], budget))
        return {
            'evaluation_population': 'real_validation',
            'real_validation_sha256': 'same',
            'scoring_policy': 'utility',
            'optimizer_updates': budget,
            'observations_processed': budget * 128,
            'eligible': True,
            'score': config['id'] / 4,
        }

    settings = dict(workspace=tmp_path, real_validation_sha256='same', scoring_policy='utility', max_seconds=10)
    trials = [{'id': n} for n in range(4)]
    first = run_budgeted_study(trials, [20, 40], evaluator, **settings)
    second = run_budgeted_study(list(reversed(trials)), [20, 40], evaluator, **settings)
    assert first == second
    assert first['study']['trials'][first['winning_trial']] == {'id': 3}
    assert sorted(calls) == [(0, 20), (1, 20), (2, 20), (2, 40), (3, 20), (3, 40)]


def test_search_rejects_metrics_from_a_final_test_and_an_unequal_update_budget(tmp_path):
    with pytest.raises(ValueError, match='actual cumulative update budget'):
        run_budgeted_study(
            [{'id': 1}],
            [20],
            lambda *args: {'evaluation_population': 'final_test', 'optimizer_updates': 30},
            workspace=tmp_path,
            real_validation_sha256='same',
            scoring_policy='utility',
            max_seconds=1,
        )


def test_cli_bridges_an_explicit_local_evaluator(tmp_path, monkeypatch, capsys):
    module = ModuleType("validation_adapter")
    setattr(
        module,
        "evaluate",
        lambda config, budget, folder, deadline: {
            "evaluation_population": "real_validation",
            "real_validation_sha256": "data",
            "scoring_policy": "policy-v1",
            "optimizer_updates": budget,
            "observations_processed": budget * 16,
            "eligible": True,
            "score": 0.85,
        },
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    spec = tmp_path / "study.json"
    spec.write_text(
        json.dumps(
            {
                "search_space": {"batch_size": [16]},
                "seed": 42,
                "max_trials": 1,
                "update_budgets": [8],
                "real_validation_sha256": "data",
                "scoring_policy": "policy-v1",
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "--spec",
                str(spec),
                "--workspace",
                str(tmp_path / "studies"),
                "--evaluator",
                "validation_adapter:evaluate",
                "--time-limit",
                "10",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "complete"
