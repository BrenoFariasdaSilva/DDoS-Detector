"""Validate archive inventories before reading any result member, without extraction."""

from collections.abc import Iterator
from pathlib import Path, PureWindowsPath
import stat
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile
from zlib import error as CompressionError

from .discovery import STAGES, artifact_root
from .readers import Artifact, Limits, decode
from .storage import CURRENT
from .streaming import decode_stream


def read_archive(archive: Path, limits: Limits = Limits(), stages: frozenset[str] = STAGES) -> Iterator[Artifact]:
    """Reject unsafe containers and report corrupt members without losing unrelated evidence."""
    if not archive.is_file() or archive.stat().st_size > limits.archive_bytes:
        raise ValueError("Archive exceeds container limit or is not a regular file")
    with ZipFile(archive) as handle:
        members = handle.infolist()
        if len(members) > limits.members:
            raise ValueError("Archive exceeds member count limit")
        seen: set[str] = set()
        total = 0
        candidates = []
        for member in members:
            name = member.orig_filename
            path = Path(name)
            key = path.as_posix().casefold()
            if (
                not path.parts
                or name != member.filename
                or "\\" in name
                or PureWindowsPath(name).anchor
                or ".." in path.parts
                or key in seen
                or stat.S_ISLNK(member.external_attr >> 16)
                or member.flag_bits & 1
            ):
                raise ValueError("Unsafe or ambiguous archive member")
            seen.add(key)
            if member.is_dir():
                continue
            root = artifact_root(path, stages)
            if root is None:
                continue
            total += member.file_size
            if total > limits.archive_bytes or member.file_size > limits.member_bytes:
                raise ValueError("Archive exceeds decoded byte limits")
            if member.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
                raise ValueError("Unsupported compression method")
            candidates.append((root, path, member))
        for root, path, member in candidates:
            dataset = f"{archive.resolve()}!/{root}"
            source = path.relative_to(root)
            try:
                with handle.open(member) as stream:
                    store = CURRENT.get()
                    if store is not None:
                        result = decode_stream(store, dataset, source, stream, limits, member.file_size)
                    else:
                        data = stream.read(limits.member_bytes + 1)
                        if len(data) != member.file_size:
                            raise ValueError("Unexpected member length")
                        result = decode(dataset, source, data, limits)
            except (BadZipFile, CompressionError, EOFError, OSError, ValueError, RuntimeError) as error:
                yield Artifact(dataset, str(source), "invalid", errors=(str(error),))
                continue
            yield result
