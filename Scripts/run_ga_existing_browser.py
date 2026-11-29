#!/usr/bin/env python3
"""Launch GA without ever invoking dependency/browser installation routines."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def select_backend():
    from utils import table_images
    for backend in ('managed', *table_images._system_backends()):
        try:
            table_images._probe(backend)
        except (OSError, RuntimeError, ValueError):
            continue
        table_images._backend = (os.getpid(), backend)
        return backend
    # Same existing browser-free export fallback, without modifying the venv.
    table_images._probe_native()
    table_images._backend = (os.getpid(), 'native')
    return 'native'


if __name__ == '__main__':
    import genetic_algorithm as ga
    backend = select_backend()
    print(f'[GA] Existing table image backend: {backend}; no installation', flush=True)
    ga.main()
