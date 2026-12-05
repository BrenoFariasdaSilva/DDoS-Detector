import pytest
import torch
import wgangp as wg
from utils.wgangp_experimental import experiments
from types import SimpleNamespace


@pytest.mark.parametrize(
    'device',
    ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required'))],
)
@pytest.mark.parametrize('bad', [None, float('nan'), float('inf'), -float('inf')])
def test_exact_finite_group(device, bad):
    x = torch.ones((3, 4), device=device)
    if bad is not None:
        x[0, 1] = bad
    groups = [[x], [x.T], [x, torch.ones(1, dtype=torch.int64, device=device)], [x, torch.ones_like(x)], []]
    for group in groups:
        expected = wg.all_finite_tensor_values(group, max_pack_elements=8)
        with experiments(['finite_singleton']):
            assert wg.all_finite_tensor_values(group, max_pack_elements=8) == expected
        assert expected == (bad is None or not group)


def test_failure_boundary_and_diagnostic_match():
    args = SimpleNamespace(csv_path='test.csv')
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    opt.step()
    gradient = next(model.parameters()).grad
    assert gradient is not None
    gradient.fill_(float('nan'))
    next(model.parameters()).data.fill_(float('inf'))
    opt.state[next(model.parameters())]['exp_avg'].fill_(-float('inf'))
    for call in (
        lambda: wg.require_finite_model_state(model, 'gradients', args, 1, 2, 'critic', gradients=True),
        lambda: wg.require_finite_model_state(model, 'parameters', args, 1, 2, 'critic'),
        lambda: wg.require_finite_optimizer_state(opt, 'critic_optimizer', args, 1, 2),
    ):
        errors = []
        for flags in ([], ['finite_singleton']):
            with experiments(flags), pytest.raises(Exception) as error:
                call()
            errors.append((type(error.value), str(error.value)))
        assert errors[0] == errors[1]
