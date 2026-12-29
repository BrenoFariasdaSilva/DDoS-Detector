"""Publish independent measurements under a validated, owner-scoped history index."""

from argparse import Namespace
from contextlib import contextmanager
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from typing import Iterator
from uuid import uuid4

from filelock import FileLock

from utils.stacking.statistics_identity import token

from ..publication import encode, write_table
from ..reporting import destination, destinations
from ..snapshots.commands import roots
from ..snapshots.inventory import directory, regular
from .exports import CSV, Record, export, summary

SCHEMA = "ablation-resources-v1"
HISTORY = "Execution_History"
SUPPORTED = {
    "Resource_Summary.json",
    "Resource_Summary.csv",
    "Resource_By_Stage.csv",
    "Resource_By_Dataset.csv",
    "Storage_Summary.csv",
    "Resource_Samples.csv",
    "plots/Resource_Usage.png",
}
LIMIT = 16 * 1024**2


@contextmanager
def _lease(root: Path) -> Iterator[Path]:
    """Require a real scientific root before creating a resource namespace."""
    directory(root)
    regular(root / "current.json")
    folder = root / "resources"
    folder.mkdir(exist_ok=True)
    directory(folder)
    lock = folder / ".history.lock"
    if lock.exists() or lock.is_symlink():
        regular(lock)
        if lock.stat().st_size:
            raise ValueError("Invalid resource lock")
    with FileLock(str(lock), timeout=5):
        directory(folder)
        yield folder


def _records(folder: Path) -> list[Record]:
    pointer = folder / "current.json"
    if not pointer.exists() and not pointer.is_symlink():
        return []
    regular(pointer)
    if pointer.stat().st_size > LIMIT:
        raise ValueError("Resource index too large")
    try:
        return _validated(folder, json.loads(pointer.read_bytes()))
    except (KeyError, TypeError, IndexError, AttributeError, RecursionError) as exc:
        raise ValueError("Invalid resource index") from exc


def _validated(folder: Path, data: Record) -> list[Record]:
    entries = data["entries"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Missing resource entries")
    if (
        data["schema"] != SCHEMA
        or data["owner"] != token(str(folder.resolve()))
        or data["digest"] != token(entries)
        or data["execution_id"] != entries[0]["id"]
    ):
        raise ValueError("Invalid resource index")
    seen = set()
    for entry in entries:
        key = entry["id"]
        if not re.fullmatch("[0-9a-f]{32}", key) or key in seen or not set(entry["files"]) <= SUPPORTED:
            raise ValueError("Invalid execution reference")
        if (
            entry["summary"]["execution_id"] != key
            or type(entry["history"]) is not bool
            or not isinstance(entry["time"], (int, float))
            or not isinstance(entry["files"], dict)
        ):
            raise ValueError("Invalid execution metadata")
        seen.add(key)
    return entries


def _files(folder: Path) -> dict[str, str]:
    """Hash only known regular files. Never follow links during expiration."""
    directory(folder)
    result = {}
    for path in folder.iterdir():
        if path.name == "plots":
            directory(path)
            paths = list(path.iterdir())
        else:
            paths = [path]
        for item in paths:
            name = item.relative_to(folder).as_posix()
            if name not in SUPPORTED:
                raise ValueError("Unmanaged execution content")
            regular(item)
            with item.open("rb") as stream:
                result[name] = file_digest(stream, "sha256").hexdigest()
    return result


def _expire(folder: Path, entry: Record) -> None:
    target = folder / "executions" / entry["id"]
    if not target.exists() and not target.is_symlink():
        return
    remaining = _files(target)
    if not remaining.items() <= entry["files"].items():
        raise ValueError("Changed execution evidence")
    for name in remaining:
        path = target / name
        directory(path.parent)
        regular(path)
        path.unlink()
    if (target / "plots").exists():
        (target / "plots").rmdir()
    target.rmdir()


def _journal(folder: Path, stage: Path, records: list[Record], entries: list[Record], expired: list[Record]) -> None:
    """Record both possible commits before moving any directory out of staging."""
    data = dict(
        schema=SCHEMA,
        owner=token(str(folder.resolve())),
        before=token(records),
        after=token(entries),
        new=entries[0],
        expired=expired,
    )
    encoded = encode(dict(data=data, digest=token(data)))
    if len(encoded.encode()) > LIMIT * 2:
        raise ValueError("Resource journal capacity exceeded")
    pending = stage / "pending.json"
    with pending.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, folder / "pending.json")


def _recover(folder: Path, records: list[Record]) -> None:
    """Resume only the verified inactive side of an interrupted transaction."""
    pending = folder / "pending.json"
    if not pending.exists() and not pending.is_symlink():
        return
    regular(pending)
    if pending.stat().st_size > LIMIT * 2:
        raise ValueError("Resource journal too large")
    journal = json.loads(pending.read_bytes())
    data = journal["data"]
    if token(data) != journal["digest"] or data["schema"] != SCHEMA or data["owner"] != token(str(folder.resolve())):
        raise ValueError("Invalid resource journal")
    candidates = [data["new"], *data["expired"]]
    _validated(folder, dict(data, entries=candidates, digest=token(candidates), execution_id=data["new"]["id"]))
    if token(records) == data["before"]:
        discarded = [data["new"]]
    elif token(records) == data["after"]:
        discarded = data["expired"]
    else:
        raise ValueError("Resource index changed during recovery")
    if {e["id"] for e in discarded} & {e["id"] for e in records}:
        raise ValueError("Active execution in cleanup")
    for entry in discarded:
        _expire(folder, entry)
    pending.unlink()


def _publish(folder: Path, report: Record, settings: Record, row: Record) -> None:
    records = _records(folder)
    _recover(folder, records)
    for suffix in (".csv", ".jsonl"):
        view = folder / (HISTORY + suffix)
        if view.exists() or view.is_symlink():
            regular(view)
            if not records:
                raise ValueError("Unmanaged resource history")
    runs = folder / "executions"
    runs.mkdir(exist_ok=True)
    directory(runs)
    policy = settings["history_retention"]
    now = time.time()
    cutoff = now - policy["max_age_days"] * 86400
    kept = [e for e in records if e["time"] >= cutoff and e["history"]][: policy["keep_last"] - 1]
    expired = [e for e in records if e not in kept]
    for e in expired:
        if _files(runs / e["id"]) != e["files"]:
            raise ValueError("Cannot expire modified evidence")
    key = row["execution_id"]
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        run = stage / key
        run.mkdir()
        export(run, report, settings, row)
        current = dict(id=key, time=now, history=settings["export_history"], summary=row, files=_files(run))
        entries = [current, *kept]
        index = dict(
            schema=SCHEMA, owner=token(str(folder.resolve())), execution_id=key, entries=entries, digest=token(entries)
        )
        data = encode(index) + "\n"
        if len(data.encode()) > LIMIT:
            raise ValueError("Resource index capacity exceeded")
        (stage / "current.json").write_text(data, encoding="utf-8")
        history = [e["summary"] for e in entries if e["history"]]
        if history or any(e["history"] for e in records):
            write_table(stage, HISTORY, history, CSV)
            (stage / f"{HISTORY}.jsonl").write_text("".join(encode(r) + "\n" for r in history), encoding="utf-8")
        for path in stage.iterdir():
            target = folder / path.name
            if target.exists() or target.is_symlink():
                regular(target)
                if not records:
                    raise ValueError("Unmanaged resource file")
        if (runs / key).exists() or (runs / key).is_symlink():
            raise ValueError("Resource execution collision")
        _journal(folder, stage, records, entries, expired)
        run.rename(runs / key)
        try:
            os.replace(stage / "current.json", folder / "current.json")
        except OSError:
            _recover(folder, _records(folder))
            raise
        _recover(folder, _records(folder))
        for suffix in (".csv", ".jsonl"):
            path = stage / (HISTORY + suffix)
            if path.exists():
                os.replace(path, folder / path.name)


def _selection(options: Namespace) -> str:
    """Match repeated CLI selectors without storing path names."""
    return token(
        [
            sorted({str(Path(p).resolve()) for p in paths})
            for paths in (options.dataset_paths, options.exclude_datasets, options.archives)
        ]
    )


def publish(options: Namespace, summaries: list[Record]) -> None:
    """Write once at a joint destination or replicate a shared ID across local roots."""
    settings = options.resources
    report = options.resource_report
    if (
        not summaries
        or report is None
        or not any(settings[k] for k in ("export_history", "export_summary", "generate_plots", "export_samples"))
    ):
        return
    selected = destinations([s["dataset"] for s in summaries], options)
    if not options.individual_reports or len(selected) > len(summaries):
        selected = selected[-1:]
    row = summary(report, settings, uuid4().hex)
    row["selection_id"] = _selection(options)
    row["dataset_set_id"] = token(sorted(s["dataset"] for s in summaries))
    failures = []
    for root in selected:
        try:
            with _lease(root) as folder:
                _publish(folder, report, settings, row)
        except (ValueError, OSError) as error:
            failures.append(error)
    if failures:
        raise ValueError("Resource destination unavailable") from failures[0]


def inspect(options: Namespace) -> int:
    """Read the authoritative resource index without opening source artifacts."""
    found = {}
    selected = set(roots(options))
    filters = None
    if not options.report_roots and (options.dataset_paths or options.exclude_datasets):
        selected.add(destination(None, options).absolute())
        sites = {str(Path(path).resolve()) for path in options.dataset_paths}
        sites.difference_update(str(Path(path).resolve()) for path in options.exclude_datasets)
        filters = (_selection(options), token(sorted(sites)))
    for root in sorted(selected):
        folder = root / "resources"
        if not folder.exists() and not folder.is_symlink():
            continue
        directory(folder)
        for entry in _records(folder):
            row = entry["summary"]
            if filters and row.get("selection_id") != filters[0] and row.get("dataset_set_id") != filters[1]:
                continue
            if options.mode == "resources" or entry["history"]:
                found[entry["id"]] = entry
            if options.mode == "resources":
                break
    if not found:
        raise ValueError("No resource measurements available")
    for entry in sorted(found.values(), key=lambda e: e["time"], reverse=True):
        print(encode(entry["summary"]))
        if options.mode == "resources":
            break
    return 0
