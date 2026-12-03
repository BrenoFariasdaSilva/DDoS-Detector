import pytest
import torch
import wgangp as wg
from utils.wgangp_experimental import experiments


@pytest.mark.parametrize(
    'device',
    ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required'))],
)
@pytest.mark.parametrize('indices', [[2, 0, 2, 1, 3], [1, 1], []])
def test_exact_host_class_rows(device, indices):
    ds = wg.CSVFlowDataset.__new__(wg.CSVFlowDataset)
    ds.X = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    ds._labels_tensor = torch.tensor([2, 0, 1, 2])
    ds._fast_in_memory_batches = True
    ds._gpu_cached_features = ds.X.to(device)
    ds._gpu_cached_labels = ds._labels_tensor.to(device)
    a, b = ds.__getitems__(indices)
    expected = wg.prepare_fidelity_class_rows(b)
    with experiments(['host_labels']):
        x, y, host = wg.collate_prebatched_flow(ds.__getitems__(indices))
        actual = wg.prepare_fidelity_class_rows(y, host)
    assert torch.equal(x, a) and torch.equal(y, b)
    assert list(expected) == list(actual)
    for k in expected:
        assert torch.equal(expected[k], actual[k])
        assert expected[k].dtype == actual[k].dtype
