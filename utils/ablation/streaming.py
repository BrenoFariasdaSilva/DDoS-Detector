"""Incremental member decoding with ordered, re-readable SQLite record views."""

from collections.abc import Iterator, Sequence
from hashlib import sha256
import codecs
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, IO, overload

from .readers import Artifact, Limits, _documents, _kind, _table
from .resources.monitor import stage
from .storage import CapacityError, Store

Row = tuple[int, dict[str, Any]]


class Records(Sequence[Row]):
    """Replay an immutable member in input order without materializing other members."""

    def __init__(self, store: Store, source: int, count: int):
        self.store = store
        self.source = source
        self.length = count

    def __len__(self) -> int:
        return self.length

    def __iter__(self) -> Iterator[Row]:
        cursor = self.store.db.execute(
            "SELECT number,payload FROM records WHERE source=? ORDER BY position", (self.source,)
        )
        while batch := cursor.fetchmany(self.store.fetch):
            for number, payload in batch:
                yield number, json.loads(payload)

    @overload
    def __getitem__(self, index: int) -> Row: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[Row]: ...

    def __getitem__(self, index: int | slice) -> Row | Sequence[Row]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(self.length)))
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        number, payload = self.store.db.execute(
            "SELECT number,payload FROM records WHERE source=? AND position=?", (self.source, index)
        ).fetchone()
        return number, json.loads(payload)


def _ingest(
    store: Store,
    dataset: str,
    path: Path,
    text: io.TextIOWrapper,
    digest: str,
    errors: list[str],
    limits: Limits,
    length: int,
) -> Artifact:
    """Release incomplete members on schema failure while retaining valid prefix diagnostics."""
    actual = path.with_suffix("") if path.suffix == ".bak" else path
    suffix = actual.suffix.lower()
    if suffix == ".csv":
        rows = _table(text, limits, errors)
    elif suffix in (".json", ".jsonl"):
        lines = suffix == ".jsonl"
        rows = _documents(text if lines else text.read(), lines, limits, actual.name.endswith("-features.json"), errors)
    else:
        raise ValueError("Unsupported member type")
    source = store.batch()
    count = 0
    kind = ""
    mismatch = None
    with store.db:
        for position, (number, row) in enumerate(rows):
            if position == 0:
                kind = _kind(actual, set(row))
            elif mismatch is None and suffix != ".csv" and _kind(actual, set(row)) != kind:
                mismatch = number
            if mismatch is not None:
                continue
            if not store.scan_only and kind != "unsupported":
                store.db.execute(
                    "INSERT INTO records VALUES(?,?,?,?)", (source, position, number, json.dumps(row, allow_nan=False))
                )
                if (position + 1) % store.chunk == 0:
                    store.check(length)
            count += 1
        if mismatch is not None:
            raise ValueError(f"Mixed evidence roles at record {mismatch}")
        if not count:
            if errors or suffix != ".csv":
                raise ValueError("No complete records")
            kind = "empty"
        if kind == "unsupported":
            errors.append("Unrecognized schema")
            count = 0
        if path.suffix == ".bak" and kind != "empty":
            kind = "backup_" + kind
        if not store.scan_only:
            store.db.execute(
                "INSERT INTO sources VALUES(?,?,?,?,?,?)",
                (source, dataset, str(path), digest, kind, json.dumps(errors)),
            )
    return Artifact(
        dataset,
        str(path),
        kind,
        digest,
        Records(store, source, count) if count and not store.scan_only else (),
        tuple(errors),
    )


def decode_stream(
    store: Store, dataset: str, path: Path, stream: IO[bytes], limits: Limits, expected: int | None = None
) -> Artifact:
    """Hash one bounded input, then replay it without extracting untrusted member paths."""
    digest = sha256()
    length = 0
    binary = False
    decoder = codecs.getincrementaldecoder("utf-8-sig")()
    prefix = b""
    invalid = None
    try:
        temp = TemporaryFile(dir=store.root, buffering=0)
    except OSError as error:
        raise CapacityError("Cannot create private member buffer") from error
    with temp:
        with stage("hashing", dataset):
            while True:
                chunk = stream.read(min(65536, limits.member_bytes + 1 - length))
                if invalid is None:
                    offset = length - len(decoder.getstate()[0])
                    prefix += chunk[: 3 - len(prefix)]
                    if prefix == codecs.BOM_UTF8 and offset:
                        offset -= len(prefix)
                    try:
                        if not chunk and length < 3:
                            # The incremental codec silently buffers a truncated BOM at EOF.
                            offset = 0
                            prefix.decode("utf-8-sig")
                        else:
                            decoder.decode(chunk, final=not chunk)
                    except UnicodeDecodeError as exc:
                        # Keep the exact absolute byte positions used by the bounded memory reader.
                        invalid = str(exc)
                        if offset:
                            if exc.end == exc.start + 1:
                                invalid = invalid.replace(f"position {exc.start}:", f"position {offset+exc.start}:")
                            else:
                                invalid = invalid.replace(
                                    f"position {exc.start}-{exc.end-1}:",
                                    f"position {offset+exc.start}-{offset+exc.end-1}:",
                                )
                if not chunk:
                    break
                length += len(chunk)
                if length > limits.member_bytes:
                    raise ValueError("Member exceeds byte limit")
                binary = binary or b"\x00" in chunk
                digest.update(chunk)
                try:
                    store.check(length, pending=len(chunk))
                    if temp.write(chunk) != len(chunk):
                        raise CapacityError("Incomplete private member write")
                except OSError as error:
                    raise CapacityError("Cannot spool bounded member") from error
        if expected is not None and length != expected:
            raise ValueError("Unexpected member length")
        if invalid:
            return Artifact(dataset, str(path), "invalid", digest.hexdigest(), errors=(invalid,))
        errors: list[str] = []
        with stage("parsing", dataset):
            try:
                temp.seek(0)
                actual = path.with_suffix("") if path.suffix == ".bak" else path
                newline = "" if actual.suffix.lower() == ".csv" else "\n"
                with io.TextIOWrapper(temp, encoding="utf-8-sig", newline=newline) as text:
                    if binary:
                        raise ValueError("Binary input")
                    result = _ingest(store, dataset, path, text, digest.hexdigest(), errors, limits, length)
                    while text.read(65536):
                        pass
                    return result
            except (csv.Error, ValueError, RecursionError) as error:
                return Artifact(dataset, str(path), "invalid", digest.hexdigest(), errors=(*errors, str(error)))
            except OSError as error:
                raise CapacityError("Cannot decode private member buffer") from error
