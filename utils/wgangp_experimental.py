"""Opt-in, in-process research switches. Never enable them on production artifacts."""
from contextlib import contextmanager
from contextvars import ContextVar

_ACTIVE = ContextVar('wgangp_experiments', default=frozenset())
CANDIDATES = frozenset({'host_labels', 'critic_metrics', 'reference_cache', 'batch_indices',
                        'inference_transfers', 'decode_support', 'canonical_hash', 'finite_singleton', 'journal_selection'})


def enabled(name):
    return name in _ACTIVE.get()


@contextmanager
def experiments(names):
    names = frozenset(names)
    if not names <= CANDIDATES:
        raise ValueError(f'Unknown WGAN-GP experiments: {sorted(names - CANDIDATES)}')
    token = _ACTIVE.set(names)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def require_production_path():
    if _ACTIVE.get():
        raise RuntimeError('Experimental WGAN-GP paths are benchmark-only; artifact reuse and publication are prohibited')
