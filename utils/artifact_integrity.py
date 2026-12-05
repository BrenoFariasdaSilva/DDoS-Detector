"""Bounded artifact integrity hashing without changing caller storage policies."""

import hashlib
from typing import Protocol


class BinaryReader(Protocol):
    """Read binary blocks from a caller-owned stream."""

    def read(self, size: int = -1, /) -> bytes: ...


class Digest(Protocol):
    """Minimal interface of a streaming hexadecimal digest."""

    def update(self, data: bytes, /) -> None: ...

    def hexdigest(self) -> str: ...


def sha256_stream(stream: BinaryReader, *, digest: Digest | None = None) -> str:
    """Hash from the current stream position using the established one-MiB blocks.

    The stream is owned by the caller. An optional pre-created digest preserves
    the caller's hash-construction order. I/O errors propagate unchanged.
    """
    if digest is None:
        digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()
