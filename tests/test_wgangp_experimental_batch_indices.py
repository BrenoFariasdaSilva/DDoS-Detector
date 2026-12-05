import numpy as np
import pytest
import torch
import wgangp as wg


@pytest.mark.parametrize('classes', [1, 2, 5])
@pytest.mark.parametrize('batch', [4, 8, 17])
def test_balanced_batch_indices_multiple_epochs(classes, batch):
    labels = np.arange(53) % classes
    base = wg.ClassAwareFlowSampler(labels, seed=127, batch_size=batch)
    fast = wg.ClassAwareFlowSampler(labels, seed=127, batch_size=batch)
    fast._batch_delivery = True
    for epoch in [0, 1, 7, 8]:
        base.epoch = fast.epoch = epoch
        expected = list(base)[: len(labels) // batch * batch]
        actual = list(fast)
        assert len(actual) == len(fast) == len(expected) // batch
        assert all(x.dtype == np.int64 and len(x) == batch for x in actual)
        assert np.array_equal(np.concatenate(actual), expected)
        assert base.epoch == fast.epoch == epoch + 1


def test_dataloader_rng_and_values():
    ds = wg.CSVFlowDataset.__new__(wg.CSVFlowDataset)
    ds.X = torch.arange(123, dtype=torch.float32).reshape(41, 3)
    ds._labels_tensor = torch.arange(41) % 3
    ds._fast_in_memory_batches = True
    base = wg.ClassAwareFlowSampler(ds._labels_tensor.numpy(), batch_size=8)
    fast = wg.ClassAwareFlowSampler(ds._labels_tensor.numpy(), batch_size=8)
    fast._batch_delivery = True
    ds._experimental_batch_delivery = True
    loaders = [
        torch.utils.data.DataLoader(
            ds, batch_size=8, sampler=base, drop_last=True, collate_fn=wg.collate_prebatched_flow
        ),
        torch.utils.data.DataLoader(ds, batch_size=None, sampler=fast, collate_fn=wg.collate_prebatched_flow),
    ]
    results = []
    for loader in loaders:
        torch.manual_seed(321)
        results.append((list(loader), torch.get_rng_state()))
    assert torch.equal(results[0][1], results[1][1])
    for a, b in zip(results[0][0], results[1][0]):
        assert all(torch.equal(x, y) for x, y in zip(a, b))
