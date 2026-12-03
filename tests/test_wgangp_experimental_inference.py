from types import SimpleNamespace
import numpy as np
import pytest
import torch
import wgangp as wg
from utils.wgangp_experimental import experiments


@pytest.mark.parametrize(
    'device',
    ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required'))],
)
def test_inference_outputs_and_rng(device):
    device = torch.device(device)
    G = wg.Generator(8, 4, 3, [12, 16], 4, 1).to(device)
    G.train()
    labels = np.arange(83, dtype=np.int64) % 3
    args = SimpleNamespace(gen_batch_size=7, latent_dim=8, csv_path='test.csv')
    results = []
    for flags in ([], ['inference_transfers']):
        wg.set_seed(12)
        with experiments(flags):
            rows, y, _ = wg.generate_batches_and_collect_results(args, G, device, labels, len(labels))
        results.append(
            (
                rows.tobytes(),
                y.tobytes(),
                torch.get_rng_state(),
                torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
            )
        )
        assert G.training
    assert results[0][:2] == results[1][:2]
    assert torch.equal(results[0][2], results[1][2])
    assert all(torch.equal(a, b) for a, b in zip(results[0][3], results[1][3]))
