"""Inspect published snapshots with the same ordered leases used by refresh."""

from argparse import Namespace
from contextlib import ExitStack, contextmanager
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

from filelock import FileLock

from utils.ablation.publication import cell
from utils.ablation.reporting import destination

from .inventory import Generation, directory, inventory, regular


def roots(options: Namespace) -> list[Path]:
    """Discover report roots independently of raw results, even after archival."""
    if options.report_roots:
        return sorted({Path(root).absolute() for root in options.report_roots})
    if options.archives:
        raise ValueError("Use --report-root to inspect archived publications")
    if options.directory != "ablation" and options.dataset_paths:
        selected = {Path(p).resolve() for p in options.dataset_paths}
        selected.difference_update(Path(p).resolve() for p in options.exclude_datasets)
        return sorted(destination(str(path), options).absolute() for path in selected)
    if options.directory != "ablation" and options.exclude_datasets:
        raise ValueError("Specify selected dataset paths for custom output exclusions")
    if options.directory != "ablation":
        start = [Path(options.directory) / "ablation"]
    else:
        start = list(map(Path, options.dataset_paths)) or [options.dataset_root]
    excluded = {Path(path).absolute() for path in options.exclude_datasets}
    found = set()

    def fail(error: OSError) -> None:
        raise error

    for base in start:
        directory(base)
        for here, dirs, _ in os.walk(base.absolute(), onerror=fail):
            path = Path(here)
            if path in excluded:
                dirs.clear()
                continue
            if path.name == "ablation" or path.parent.name == "datasets" and path.parent.parent.name == "ablation":
                if any((path / name).exists() or (path / name).is_symlink() for name in ("current.json", "snapshots")):
                    found.add(path)
                dirs[:] = [name for name in dirs if name == "datasets"]
            elif not options.recursive and path.name != "datasets":
                dirs[:] = [name for name in dirs if name == "ablation"]
            for name in dirs:
                if name in ("ablation", "datasets") and (path / name).is_symlink():
                    raise ValueError("Unsafe publication redirect")
    return sorted(found)


@contextmanager
def leases(selected: list[Path]) -> Iterator[None]:
    """Hold refresh locks for the complete read, refusing unsafe lock files."""
    with ExitStack() as stack:
        for root in selected:
            directory(root)
        if len({root.resolve() for root in selected}) != len(selected):
            raise ValueError("Duplicate report root")
        for root in sorted(selected, key=lambda path: path.resolve()):
            directory(root)
            regular(root / "current.json")
            directory(root / "snapshots")
            lock = root / ".refresh.lock"
            if lock.exists() or lock.is_symlink():
                regular(lock)
                if lock.stat().st_size:
                    raise ValueError("Unsafe refresh lock")
            stack.enter_context(FileLock(str(lock), timeout=5))
        yield


def _export(root: Path, rows: list[Generation]) -> None:
    folder = root / "maintenance"
    folder.mkdir(exist_ok=True)
    directory(folder)
    records = [asdict(row) for row in rows if row.root == root]
    with TemporaryDirectory(dir=folder) as temp:
        base = Path(temp) / "Storage_Inventory"
        base.with_suffix(".json").write_text(json.dumps(records, default=str) + "\n", encoding="utf-8")
        with base.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            for record in records:
                writer.writerow({k: cell(v) for k, v in record.items()})
        for file in Path(temp).iterdir():
            os.replace(file, folder / file.name)


def inspect(options: Namespace) -> int:
    """Report scoped dependency and integrity diagnostics without scientific processing."""
    selected = roots(options)
    if not selected:
        raise ValueError("No ablation publications found")
    with leases(selected):
        rows = inventory(selected)
        valid = all(not row.errors for row in rows)
        if not options.quiet:
            for row in rows:
                print(json.dumps(asdict(row), default=str))
        if valid and options.mode == "storage":
            for root in selected:
                _export(root, rows)
        return 0 if valid else 2
