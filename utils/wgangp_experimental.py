"""Opt-in, in-process research switches. Never enable them on production artifacts."""

from contextlib import contextmanager
from contextvars import ContextVar
from utils.wgangp_benchmark_resources import bounded_cpu_budget

_ACTIVE: ContextVar[frozenset[str]] = ContextVar('wgangp_experiments', default=frozenset())
_CPU_BUDGET = ContextVar('wgangp_experiment_cpu_budget', default=1)
CANDIDATES = frozenset(
    {
        'host_labels',
        'critic_metrics',
        'reference_cache',
        'batch_indices',
        'inference_transfers',
        'decode_support',
        'canonical_hash',
        'finite_singleton',
        'journal_selection',
        'audit_parallel',
        'audit_reference',
    }
)


def enabled(name):
    return name in _ACTIVE.get()


@contextmanager
def experiments(names, cpu_workers=1):
    names = frozenset(names)
    if not names <= CANDIDATES:
        raise ValueError(f'Unknown WGAN-GP experiments: {sorted(names - CANDIDATES)}')
    budget = bounded_cpu_budget(cpu_workers)
    budget_token = _CPU_BUDGET.set(budget)
    token = _ACTIVE.set(names)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
        _CPU_BUDGET.reset(budget_token)


def audit_workers():
    return min(2, _CPU_BUDGET.get())


def require_production_path():
    if _ACTIVE.get():
        raise RuntimeError(
            'Experimental WGAN-GP paths are benchmark-only; artifact reuse and publication are prohibited'
        )
