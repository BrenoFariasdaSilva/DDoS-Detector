import torch
import wgangp as wg
from utils.wgangp_experimental import experiments


def test_quantile_reference_values_gradients_and_invalidation():
    rng = torch.Generator().manual_seed(7)
    fake = torch.randn(40, 3, generator=rng)
    labels = torch.zeros(40, dtype=torch.long)
    quantiles = torch.randn(4, 3, generator=rng)
    excess = torch.rand(3, generator=rng)
    bandwidth = torch.tensor([0.01, 0.3, 0.9])
    targets = {0: (quantiles, excess, bandwidth)}
    cache = wg.prepare_fidelity_reference_cache(3, torch.device('cpu'), [], {}, {})
    for i in range(4):
        if i == 2:
            bandwidth.add_(0.5)
        if i == 3:
            targets[0] = (quantiles, excess, bandwidth.clone().mul_(2))
        results = []
        for flags in ([], ['reference_cache']):
            x = fake.clone().requires_grad_()
            with experiments(flags):
                loss = wg.class_reference_numeric_quantile_loss(x, labels, targets, 3, reference_cache=cache)
                loss.backward()
            results.append((loss.detach(), x.grad))
        assert all(torch.equal(a, b) for a, b in zip(*results))
