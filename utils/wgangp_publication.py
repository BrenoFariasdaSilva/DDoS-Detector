"""Publish WGAN receipts with the CSV as final commit point, under a per-output lock."""

import base64
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path

from utils.atomic_file import atomic_write
from utils.filesystem_sync import flush_and_sync, sync_directory
from utils.oom_artifact import output_lock
from utils.wgangp_training_identity import source_revision, stable_source_digest


def _receipts(path):
    return path.with_suffix(".quality.json"), path.with_suffix(".provenance.json")


def _marker(path):
    return path.with_suffix(".publication.pending")


def check_paths(path, references):
    """Reject links, non-files and source aliases before any diagnostic or publication writes."""
    marker = _marker(path)
    outputs = [path, *_receipts(path), marker, marker.with_suffix(".pending.oom.lock")]
    outputs.extend(
        path.with_suffix(s)
        for s in (".png", ".rejected.csv", ".rejected.quality.json", ".audit.quality.json", ".recovery.json")
    )
    names = {item.resolve() for item in outputs}
    if len(names) != len(outputs) or names.intersection(Path(ref).resolve() for ref in references if ref):
        raise ValueError("Generation outputs must be distinct from each other and real sources")
    for item in outputs:
        if item.is_symlink() or (item.exists() and (not item.is_file() or item.stat().st_nlink > 1)):
            raise ValueError(f"Unsafe generator output path: {item.name}")


def _sync(path):
    if os.name != "nt":
        sync_directory(path.parent)


def _write(path, data):
    def write(temp):
        with open(temp, "wb") as stream:
            stream.write(data)
            flush_and_sync(stream)

    atomic_write(path, write)
    _sync(path)


def write_report(path, report):
    """Atomically replace a standalone diagnostic without following an existing symlink."""
    _write(path, json.dumps(report, indent=2, allow_nan=False).encode())


def _revision(path):
    # rename changes ctime. Device and inode distinguish a new CSV with identical bytes.
    return list(source_revision(path)[:4])


def _restore(path, *, published=False):
    marker = _marker(path)
    if not marker.exists():
        return
    journal = json.loads(marker.read_bytes())
    checksum = journal.pop("checksum")
    if journal.get("name") != path.name or sha256(json.dumps(journal, sort_keys=True).encode()).hexdigest() != checksum:
        raise ValueError("Damaged or mismatched WGAN publication journal")
    receipts = _receipts(path)
    if _revision(path) == journal["next"]:
        if (not published and stable_source_digest(path, source_revision(path)) != journal["csv"]) or any(
            sha256(item.read_bytes()).hexdigest() != expected
            for item, expected in zip(receipts, journal["digests"], strict=True)
        ):
            raise ValueError("Interrupted WGAN publication has conflicting committed bytes")
    elif _revision(path) == journal["previous"]:
        for item, old, expected in zip(receipts, journal["copies"], journal["digests"], strict=True):
            original = base64.b64decode(old, validate=True) if old is not None else None
            current = item.read_bytes() if item.exists() else None
            if current == original:
                continue
            if current is None or sha256(current).hexdigest() != expected:
                raise ValueError("WGAN receipt changed outside the interrupted transaction")
            if original is None:
                item.unlink()
                _sync(item)
            else:
                _write(item, original)
    else:
        raise ValueError("WGAN CSV changed outside the interrupted transaction")
    marker.unlink()
    _sync(path)


def recover(path, references):
    """Run before checking any existing population, even for a forced regeneration."""
    check_paths(path, references)
    marker = _marker(path)
    if marker.exists():
        with output_lock(marker):
            check_paths(path, references)
            _restore(path)


@contextmanager
def publication(path, references):
    """Stage both receipts, then let the caller atomically publish the fully written CSV last."""
    check_paths(path, references)
    marker = _marker(path)
    with output_lock(marker):
        check_paths(path, references)
        _restore(path)

        def prepare(staged, report, manifest):
            check_paths(path, references)
            quality = json.dumps(report, indent=2, allow_nan=False).encode()
            manifest["population"]["quality_report_sha256"] = sha256(quality).hexdigest()
            payload = (quality, json.dumps(manifest, indent=2).encode())
            receipts = _receipts(path)
            if path.exists():
                journal = {
                    "name": path.name,
                    "previous": _revision(path),
                    "next": _revision(staged),
                    "csv": manifest["population"]["sha256"],
                    "copies": [base64.b64encode(p.read_bytes()).decode() if p.exists() else None for p in receipts],
                    "digests": [sha256(data).hexdigest() for data in payload],
                }
                journal["checksum"] = sha256(json.dumps(journal, sort_keys=True).encode()).hexdigest()
                write_report(marker, journal)
            for item, data in zip(receipts, payload, strict=True):
                _write(item, data)

        published = False
        try:
            yield prepare
            _sync(path)
            published = True
        finally:
            if marker.exists():
                check_paths(path, references)
                _restore(path, published=published)
