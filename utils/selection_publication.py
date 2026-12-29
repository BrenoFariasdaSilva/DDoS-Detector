"""Recover interrupted selector writes without inferring trust from an unpaired file."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

from utils.atomic_file import atomic_write
from utils.oom_artifact import output_lock
from utils.provenance_store import file_digest, stable_digest

_active: ContextVar[tuple[Path, ...]] = ContextVar("publishing_selectors", default=())


def _copy(source, destination):
    """Keep the last committed version intact even for writers that truncate in place."""
    atomic_write(destination, lambda temp: copyfile(source, temp))


def _recover(path, record, marker):
    from utils.selection_evidence import SelectionConflict, read, receipt

    if not marker.exists() and not marker.is_symlink():
        return
    if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 4096:
        raise SelectionConflict("Unsafe selector publication journal")
    journal = json.loads(marker.read_text(encoding="utf8"))
    checksum = journal.pop("checksum")
    if journal.get("identity") != stable_digest(record) or checksum != stable_digest(journal):
        raise SelectionConflict("Incompatible or damaged selector publication journal")
    backup = marker.with_suffix(".previous")
    sidecar = receipt(path)
    for item in (path, sidecar, backup, receipt(backup)):
        if item.is_symlink() or (item.exists() and not item.is_file()):
            raise SelectionConflict("Unsafe selector publication path")
    try:
        complete = read(path) == record
    except SelectionConflict:
        complete = False
    if not complete:
        if journal["previous"] is not None and (read(backup) != record or file_digest(backup) != journal["previous"]):
            raise SelectionConflict("Invalid selector rollback copy")
        # A process may have exited after opening an output but before sealing it.
        # Preserve both bytes and metadata for diagnosis. Never read this as a selector.
        orphan = path.with_name(f".{path.name}.{uuid4().hex}.interrupted")
        for current, target in ((path, orphan), (sidecar, receipt(orphan))):
            if current.exists():
                current.rename(target)
        if journal["previous"] is not None:
            _copy(backup, path)
            _copy(receipt(backup), sidecar)
        print("[WARNING] Recovered interrupted selector publication")
    marker.unlink()
    backup.unlink(missing_ok=True)
    receipt(backup).unlink(missing_ok=True)


def recover_publication(path, record):
    """Roll back only a producer's interrupted transaction under its own lock."""
    from utils.selection_evidence import receipt

    path = Path(path).absolute()
    marker = receipt(path).with_suffix(".pending")
    if path in _active.get() or not (marker.exists() or marker.is_symlink()):
        return
    with output_lock(marker):
        _recover(path, record, marker)


@contextmanager
def publication(path, record):
    """Journal intent before the first write. Commit only a validated artifact and receipt."""
    from utils.selection_evidence import SelectionConflict, read, receipt

    path = Path(path).absolute()
    marker = receipt(path).with_suffix(".pending")
    backup = marker.with_suffix(".previous")
    if path in _active.get():
        raise SelectionConflict("Duplicate selector publication")
    with output_lock(marker):
        _recover(path, record, marker)
        previous = None
        if path.exists() or receipt(path).exists() or path.is_symlink() or receipt(path).is_symlink():
            if read(path) != record:
                raise SelectionConflict("Refusing to overwrite a different selector")
            previous = file_digest(path)
            _copy(path, backup)
            _copy(receipt(path), receipt(backup))
            if read(backup) != record:
                raise SelectionConflict("Selector changed while preparing recovery")
        journal = dict(identity=stable_digest(record), previous=previous)
        payload = json.dumps(dict(journal, checksum=stable_digest(journal)))
        atomic_write(marker, lambda temp: Path(temp).write_text(payload, encoding="utf8"))
        token = _active.set((*_active.get(), path))
        try:
            yield
            if read(path) != record:
                raise SelectionConflict("Selector evidence does not match the published output")
            marker.unlink()
            backup.unlink(missing_ok=True)
            receipt(backup).unlink(missing_ok=True)
        finally:
            _active.reset(token)
