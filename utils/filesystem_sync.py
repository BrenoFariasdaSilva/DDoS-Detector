"""Shared filesystem durability primitives with caller-owned failure policies."""

import os


def flush_and_sync(stream, *, os_module=os, optional=False):
    """Flush Python buffers and synchronize bytes, optionally allowing absent fsync."""
    stream.flush()
    if optional:
        sync = getattr(os_module, "fsync", None)
        if sync is None:
            return
        sync(stream.fileno())
    else:
        os_module.fsync(stream.fileno())


def sync_directory(path, *, os_module=os, sync=None, ignore_open_sync_errors=False):
    """Sync a directory entry, always closing a successfully opened descriptor.

    Only open/sync errors may be suppressed; close errors remain observable.
    Platform checks and the path's spelling belong to the caller.
    """
    descriptor = None
    try:
        descriptor = os_module.open(path, os_module.O_RDONLY)
        if sync is None:
            os_module.fsync(descriptor)
        else:
            sync(descriptor)
    except OSError:
        if not ignore_open_sync_errors:
            raise
    finally:
        if descriptor is not None:
            os_module.close(descriptor)
