import copy
from types import SimpleNamespace
import torch
import wgangp as wg
from utils.wgangp_experimental import experiments


def test_last_critic_metrics_and_updates_match():
    torch.manual_seed(42)
    g = wg.Generator(8, 4, 2, [12, 16], 4, 1)
    d = wg.Discriminator(4, 2, [12, 8], 4)
    real = torch.randn(16, 4)
    labels = torch.arange(16) % 2
    args = SimpleNamespace(
        csv_path='test.csv', batch_size=16, latent_dim=8, critic_steps=5, lambda_gp=10.0, use_amp=False
    )
    config = wg.get_default_config()
    results = []
    for flags in ([], ['critic_metrics']):
        G, D = copy.deepcopy(g), copy.deepcopy(d)
        opt = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.9))
        torch.manual_seed(123)
        with experiments(flags):
            metrics = wg.execute_discriminator_training_steps(
                G, D, opt, None, real, labels, torch.device('cpu'), args, config, 2, 0, 0
            )
        results.append((metrics, G.state_dict(), D.state_dict(), opt.state_dict(), torch.get_rng_state()))

    def compare(a, b):
        if torch.is_tensor(a):
            assert a.dtype == b.dtype and torch.equal(a, b)
        elif isinstance(a, dict):
            assert a.keys() == b.keys()
            for k in a:
                compare(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                compare(x, y)
        else:
            assert a == b

    compare(*results)
