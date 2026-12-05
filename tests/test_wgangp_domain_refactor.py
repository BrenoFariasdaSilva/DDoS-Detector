"""Characterize checkpoint, sampling, monitoring and tensor-metric contracts."""

import json
import math
import random
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from utils import wgangp_checkpoints as checkpoint
from utils import wgangp_monitoring as monitoring
from utils import wgangp_sampling as sampling
from utils import wgangp_training_steps as training


@pytest.fixture
def runtime():
    return SimpleNamespace(
        torch=torch,
        np=np,
        random=random,
        math=math,
        json=json,
        Any=Any,
        cast=cast,
        unwrap_flow_model=lambda model: model,
        build_wgangp_provenance=lambda _args: {'sha256': 'example'},
        BackgroundColors=SimpleNamespace(GREEN='', YELLOW='', CYAN=''),
        Style=SimpleNamespace(RESET_ALL=''),
        safe_float=lambda value, default: float(value),
    )


def test_checkpoint_payload_preserves_rng_and_feature_metadata(runtime):
    generator = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(generator.parameters())
    scaler = SimpleNamespace(model_feature_dim=2, categorical_groups=[], categorical_class_masks={})
    dataset = SimpleNamespace(
        labels=np.array([0, 1, 1]), scaler=scaler, label_encoder=object(), feature_cols=['a', 'b'], label_col='Category'
    )
    args = SimpleNamespace(_training_step=12)
    history = {'steps': [10]}
    py_state = random.getstate()
    np_state = np.random.get_state()
    assert isinstance(np_state, tuple)
    torch_state = torch.get_rng_state().clone()
    payload = checkpoint.build_generator_checkpoint_payload(
        generator,
        optimizer,
        None,
        dataset,
        2,
        history,
        args,
        _runtime=runtime,
    )
    assert payload['epoch'] == 3
    assert payload['training_step'] == 12
    assert payload['class_distribution'] == {0: 1, 1: 2}
    assert payload['source_label_col'] == 'Category'
    assert payload['metrics_history'] is history
    assert payload['scaler'] is scaler
    assert payload['rng_state']['python'] == py_state == random.getstate()
    np.testing.assert_array_equal(payload['rng_state']['numpy'][1], np_state[1])
    np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
    assert torch.equal(payload['rng_state']['torch'], torch_state)
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_checkpoint_history_priority(tmp_path, runtime):
    path = tmp_path / 'data_metrics_history.json'
    path.write_text('{"steps":[4,9]}', encoding='utf-8')
    original = {'steps': [2]}
    assert checkpoint.restore_metrics_from_checkpoint_or_json(
        {'metrics_history': original},
        tmp_path,
        'data',
        {},
        0,
        _runtime=runtime,
    ) == (original, 2, True)
    assert checkpoint.restore_metrics_from_checkpoint_or_json(
        {},
        tmp_path,
        'data',
        {},
        0,
        _runtime=runtime,
    ) == ({'steps': [4, 9]}, 9, True)


@pytest.mark.parametrize('total, expected', [(0, []), (1, [1]), (3, [1, 2, 3]), (10, [1, 3, 5, 8, 10])])
def test_milestones(total, expected, runtime):
    assert monitoring.compute_epoch_milestones(total, _runtime=runtime) == expected


@pytest.mark.parametrize('target', [0, 1, 2, 10, 19, 100])
def test_quota_total_and_determinism(target, runtime):
    distribution = {'a': 100, 'b': 10, 'c': 2}
    first = sampling.distribute_generated_counts_by_ratio(
        distribution,
        112,
        target,
        15,
        3,
        _runtime=runtime,
    )
    assert sum(first.values()) == target
    assert all(value >= 0 for value in first.values())
    assert first == sampling.distribute_generated_counts_by_ratio(
        distribution,
        112,
        target,
        15,
        3,
        _runtime=runtime,
    )


@pytest.mark.parametrize('mixed', [False, True])
def test_training_metric_exact_scalar_order(mixed, runtime):
    values = [torch.tensor(i / 4, dtype=torch.float32) for i in range(5)]
    if mixed:
        values[-1] = values[-1].double()
    history: dict[Any, Any] = {
        key: [] for key in ('steps', 'loss_D', 'loss_G', 'gp', 'D_real', 'D_fake', 'wasserstein')
    }
    actual = training.record_training_step_metrics(
        7,
        SimpleNamespace(log_interval=1),
        history,
        *values,
        _runtime=runtime,
    )
    expected = tuple(value.item() for value in values)
    assert actual == expected
    assert history['steps'] == [7]
    assert history['wasserstein'] == [expected[-2] - expected[-1]]


def test_production_guard_precedes_checkpoint_io(runtime):
    runtime.require_production_path = Mock(side_effect=RuntimeError('guard'))
    runtime.resolve_checkpoint_dir_and_prefix = Mock()
    with pytest.raises(RuntimeError, match='guard'):
        checkpoint.save_training_checkpoint(
            None,
            {},
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            {},
            _runtime=runtime,
        )
    runtime.resolve_checkpoint_dir_and_prefix.assert_not_called()
