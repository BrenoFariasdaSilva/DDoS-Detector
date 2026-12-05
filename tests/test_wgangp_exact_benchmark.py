import importlib.util
from pathlib import Path
import numpy as np
import torch


def test_fingerprint_distinguishes_signed_zero_and_dtypes():
    path = Path(__file__).resolve().parents[1] / 'Scripts' / 'benchmark_wgangp_exact.py'
    spec = importlib.util.spec_from_file_location('wgangp_exact_test', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    setattr(module, "torch", torch)
    setattr(module, "np", np)
    assert module.fingerprint(torch.tensor([-0.0])) != module.fingerprint(torch.tensor([0.0]))
    assert module.fingerprint(torch.tensor([1.0])) != module.fingerprint(torch.tensor([1.0], dtype=torch.float64))
    assert module.fingerprint(np.array([-0.0])) != module.fingerprint(np.array([0.0]))
    assert module.fingerprint(torch.tensor([1.0])) == module.fingerprint(torch.tensor([1.0]).clone())
