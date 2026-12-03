import pytest
from utils.wgangp_benchmark_resources import bounded_cpu_budget, available_cpu_budget
from utils.wgangp_experimental import experiments, audit_workers


def test_budget_and_scoped_executor():
    assert 1 <= bounded_cpu_budget(2) <= min(2, available_cpu_budget())
    assert audit_workers() == 1
    with experiments([], cpu_workers=2):
        assert 1 <= audit_workers() <= 2
    assert audit_workers() == 1
    with pytest.raises(ValueError):
        bounded_cpu_budget(0)
