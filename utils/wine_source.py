"""Read only the licensed Wine snapshot, before training or building a container."""

from hashlib import sha256
from pathlib import Path
import stat

DIGEST = "6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659"


def verified_bytes(source: Path) -> bytes:
    """Return the same bounded bytes that passed the source check."""
    if source.resolve() != source or not stat.S_ISREG(source.lstat().st_mode):
        raise ValueError("Expected a regular Wine dataset")
    with source.open("rb") as stream:
        data = stream.read(10783)
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Wine dataset checksum mismatch")
    return data
