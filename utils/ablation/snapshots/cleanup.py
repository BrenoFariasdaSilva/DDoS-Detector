"""Coordinate policy decisions, journaled quarantine and recovery under refresh locks."""

from argparse import Namespace
from hashlib import file_digest
import json
import os
import stat
from pathlib import Path
import re
import sys
from time import time

from utils.stacking.statistics_identity import token

from ..resources.monitor import disk
from .inventory import Checks, Generation, directory, inventory, regular
from .registry import Record, export, folder, pins, read, register, registrations, write
from .retention import Decision, Retention, plan


def _verified(roots: list[Path], checks: Checks) -> list[Generation]:
    rows = inventory(roots, checks=checks)
    if any(row.errors for row in rows):
        raise ValueError("Cleanup blocked by incomplete or invalid generations")
    return rows


def _plan(roots: list[Path], rows: list[Generation], policy: Retention) -> dict[str, Decision]:
    enrolled = registrations(roots)
    for row in rows:
        entry = enrolled.get(row.version)
        if entry and (
            entry.digest != row.digest
            or str(row.root.resolve()) != entry.owner
            or row.folder != entry.path(row.root, row.version)
        ):
            raise ValueError("Changed or relocated managed generation")
    return plan(rows, enrolled, set().union(*(pins(root) for root in roots)), policy, time())


def _history(root: Path, entry: Record, *, preview: bool = False) -> None:
    """Rebuild both history views idempotently after an interrupted replacement."""
    path = folder(root) / "Cleanup_History.jsonl"
    records = []
    if path.exists() or path.is_symlink():
        regular(path)
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if not isinstance(item, dict) or set(item) != set(entry):
                    raise ValueError("Invalid cleanup history")
                if item["snapshot_id"] != entry["snapshot_id"]:
                    records.append(item)
    if not preview:
        export(root, "Cleanup_History", [*records, entry], history=True)


def _receipt(state: Record) -> Record:
    """Report logical bytes removed separately from the allocation estimate."""
    fields = ("version", "started", "bytes", "allocated", "reason")
    if not all(key in state for key in fields):
        raise ValueError("Incomplete cleanup receipt")
    return dict(
        snapshot_id=state["version"],
        removed_at=state["started"],
        reclaimed_bytes=state["bytes"],
        allocated_bytes=state["allocated"],
        reason=state["reason"],
    )


def _unlink_verified(target: Path, files: list[Path], identity: os.stat_result) -> None:
    """Pin the directory on POSIX and reject substitutions before each unlink."""
    directory(target)
    if not os.path.samestat(target.stat(), identity):
        raise ValueError("Replaced quarantine directory")
    fd = None
    if os.unlink in os.supports_dir_fd and os.stat in os.supports_dir_fd:
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        if fd is not None and not os.path.samestat(os.fstat(fd), identity):
            raise ValueError("Changed quarantine directory")
        for path in files:
            directory(target)
            if not os.path.samestat(target.stat(), identity):
                raise ValueError("Changed quarantine directory")
            regular(path)
            storage = disk()
            if fd is None:
                size = None
                if storage is not None:
                    try:
                        size = path.lstat().st_size
                    except OSError:
                        storage["reclaimed_incomplete"] = True
                path.unlink()
            else:
                info = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Unsafe removal target")
                size = info.st_size
                os.unlink(path.name, dir_fd=fd)
            if storage is not None and size is not None:
                storage["reclaimed_bytes"] += size
    finally:
        if fd is not None:
            os.close(fd)


def _recover(root: Path, roots: list[Path], checks: Checks) -> None:
    """Undo an interrupted move or finish only previously committed file removals."""
    state = read(root, "quarantine.json")
    if not state:
        return
    version = state.get("version")
    if not isinstance(version, str) or not re.fullmatch("[0-9a-f]{32}", version):
        raise ValueError("Invalid quarantine identifier")
    entry = registrations([root]).get(version)
    if not entry or entry.digest != state.get("digest") or not set(entry.roots) <= {str(p.resolve()) for p in roots}:
        raise ValueError("Quarantine requires the full original publication scope")
    source = entry.path(root, version)
    directory(source.parent)
    target = folder(root) / ("quarantine-" + version)
    if target.is_symlink() or source.is_symlink():
        raise ValueError("Unsafe quarantine path")
    if state.get("status") == "moving":
        if target.exists():
            directory(target)
            if source.exists():
                raise ValueError("Ambiguous quarantine")
            restored = Generation(root, version, False)
            restored.folder = source
            restored.inspect(target)
            if restored.digest != entry.digest:
                raise ValueError("Quarantine manifest changed")
            target.rename(source)
        directory(source)
        write(root, "quarantine.json", {})
        return
    if state.get("status") != "committed" or source.exists() or entry.pinned or version in pins(root):
        raise ValueError("Inconsistent cleanup journal")
    rows = _verified(roots, checks)
    if any(row.version == version or any(ref == version for _, ref, _ in row.references) for row in rows):
        raise ValueError("Reference changed during cleanup")
    receipt = _receipt(state)
    _history(root, receipt, preview=True)
    if target.exists():
        directory(target)
        identity = target.stat()
        files = sorted(target.iterdir(), key=lambda path: path.name == "manifest.json")
        if files:
            manifest = target / "manifest.json"
            regular(manifest)
            data = json.loads(manifest.read_bytes())
            if token(data) != entry.digest or data.get("snapshot") != version:
                raise ValueError("Quarantined evidence changed")
            for path in files:
                regular(path)
                if path != manifest:
                    with path.open("rb") as stream:
                        if file_digest(stream, "sha256").hexdigest() != data["files"].get(path.name):
                            raise ValueError("Unexpected quarantine contents")
            _unlink_verified(target, files, identity)
        directory(target)
        if not os.path.samestat(target.stat(), identity):
            raise ValueError("Changed quarantine directory")
        target.rmdir()
    _history(root, receipt)
    write(root, "quarantine.json", {})
    registered = read(root, "retention.json")
    registered.pop(version, None)
    write(root, "retention.json", registered)


def _remove(row: Generation, roots: list[Path], policy: Retention, checks: Checks) -> None:
    """Recompute eligibility and verify all retained generations before committing."""
    rows = _verified(roots, checks)
    choices = _plan(roots, rows, policy)
    choice = choices.get(row.version)
    if (
        not choice
        or choice.retention_status != "eligible"
        or not any(other.folder == row.folder and other.digest == row.digest for other in rows)
        or any(ref == row.version for other in rows for _, ref, _ in other.references)
    ):
        raise ValueError("Retention dependencies changed")
    root = row.root
    target = folder(root) / ("quarantine-" + row.version)
    if target.is_symlink() or target.exists() or read(root, "quarantine.json"):
        raise ValueError("Quarantine already occupied")
    source = row.folder
    state = dict(
        version=row.version,
        digest=row.digest,
        status="moving",
        started=time(),
        bytes=row.size_bytes,
        allocated=row.allocated_bytes,
        reason=choice.retention_reason,
    )
    _history(root, _receipt(state), preview=True)
    write(root, "quarantine.json", state)
    directory(source)
    source.rename(target)
    _verified(roots, checks)
    write(root, "quarantine.json", dict(state, status="committed"))
    _recover(root, roots, checks)


def maintain(roots: list[Path], options: Namespace, *, automatic: bool = False, checks: Checks | None = None) -> None:
    """Operate only inside leases acquired by the caller."""
    if checks is None:
        checks = {}
    dry = options.mode == "cleanup-dry-run"
    for root in roots:
        if read(root, "quarantine.json"):
            if dry or options.mode in ("pin", "unpin"):
                raise ValueError("Interrupted cleanup requires recovery")
            _recover(root, roots, checks)
    rows = _verified(roots, checks)
    if options.mode in ("pin", "unpin"):
        selected = [row for row in rows if row.version == options.snapshot_id]
        if len(selected) != 1:
            raise ValueError("Select one unambiguous snapshot with --report-root")
        root = selected[0].root
        saved = pins(root)
        if options.mode == "pin":
            saved.add(options.snapshot_id)
        else:
            saved.discard(options.snapshot_id)
        state = read(root, "retention.json")
        if options.snapshot_id in state:
            state[options.snapshot_id]["pinned"] = options.mode == "pin"
            write(root, "retention.json", state)
        write(root, "pinned_snapshots.json", dict.fromkeys(sorted(saved), True))
        return
    decisions = _plan(roots, rows, options.retention)
    for root in roots:
        records = [decisions[row.version].record() for row in rows if row.root == root]
        if not automatic and not options.quiet:
            for record in records:
                print(json.dumps(dict(record, root=str(root))))
        if not dry:
            export(root, "Snapshot_Retention", records)
    if dry:
        return
    for row in sorted(
        rows, key=lambda item: (not item.references, decisions[item.version].created_at or 0, item.version)
    ):
        if decisions[row.version].retention_status == "eligible":
            _remove(row, roots, options.retention, checks)
    retained = _verified(roots, checks)
    if (storage := disk()) is not None:
        storage["retained_snapshot_bytes"] = sum(row.size_bytes for row in retained)


def after_publish(roots: list[Path], options: Namespace, generation: str) -> None:
    """Preserve publication success and surface independent maintenance failures."""
    checks: Checks = {}
    try:
        rows = inventory(roots, checks=checks)
        if (storage := disk()) is not None and not any(row.errors for row in rows):
            storage["retained_snapshot_bytes"] = sum(row.size_bytes for row in rows)
        register(rows, generation)
        if options.retention.automatic():
            # Previously combined publications can refer to roots outside today's leases.
            # Leave the entire selection intact until the full graph is available.
            failures = [row for row in rows if row.errors]
            if failures:
                scope = {str(root.resolve()) for root in roots}
                enrolled = registrations(roots)
                if all(
                    not row.current
                    and row.version in enrolled
                    and not set(enrolled[row.version].roots) <= scope
                    and all(error.startswith("Unresolved dependency ") for error in row.errors)
                    for row in failures
                ):
                    if options.verbose:
                        print("ablation: retention deferred for external dependencies", file=sys.stderr)
                    return
            maintain(roots, options, automatic=True, checks=checks)
    except (OSError, ValueError, RecursionError) as exc:
        if (storage := disk()) is not None:
            storage["retained_snapshot_bytes"] = None
        print(f"ablation: maintenance failed after publication: {exc}", file=sys.stderr)
