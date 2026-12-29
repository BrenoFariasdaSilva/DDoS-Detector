"""Coordinate stable reads, dependency checks and atomic report publication."""

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
import sys
from uuid import uuid4
from zipfile import BadZipFile

from filelock import FileLock

from utils.stacking.statistics_identity import token

from . import runner
from .effects import Record
from .readers import Artifact
from .reporting import SCHEMA, destinations, publish
from .resources.monitor import disk, measure, published, stage, start_attempt
from .runner import combine, inputs, process
from .storage import CURRENT, workspace


class Changed(OSError):
    """Signal a changing source inventory that must not be published."""


def _stamp(options: Namespace) -> dict[Path, tuple[int, ...]]:
    files = [root / path for root, paths in inputs(options).datasets.items() for path in paths]
    files.extend(Path(path).resolve() for path in options.archives)
    result: dict[Path, tuple[int, ...]] = {}
    for path in files:
        stat = path.stat()
        result[path] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return result


def _digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Invalid report dependency")
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _analysis() -> str:
    here = Path(__file__).parent
    repo = here.parents[1]
    stacking = here.parent / "stacking"
    dashboard = repo / "Dashboards"
    files = [
        *here.glob("*.py"),
        *(here / "cross_dataset").glob("*.py"),
        *stacking.glob("statistics*.py"),
        stacking / "cache_schema.py",
        stacking / "cache_identity.py",
        stacking / "planning.py",
        dashboard / "analytics.py",
        dashboard / "research" / "identity.py",
        dashboard / "research" / "coverage.py",
        here.parent / "augmentation_ablation.py",
        repo / "ablation.py",
    ]
    libraries: dict[str, str | None] = {}
    for name in ("numpy", "scipy", "pandas", "matplotlib"):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            libraries[name] = None
    return token([sys.version, libraries, [(p.relative_to(repo).as_posix(), _digest(p)) for p in sorted(files)]])


def _cached(root: Path, key: Record, pool: ThreadPoolExecutor) -> Record:
    pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
    snapshot = pointer["snapshot"]
    if not re.fullmatch("[0-9a-f]{32}", snapshot):
        raise ValueError("Invalid snapshot")
    folder = root / "snapshots" / snapshot
    path = folder / "manifest.json"
    if folder.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 4 * 1024**2:
        raise ValueError("Invalid manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["schema"] != SCHEMA or manifest["snapshot"] != snapshot or token(manifest) != pointer["digest"]:
        raise ValueError("Manifest integrity check failed")
    refresh = manifest["refresh"]
    for field, value in key.items():
        if refresh[field] != value:
            raise ValueError(f"Changed {field}")
    files = manifest["files"]
    if not isinstance(files, dict) or any(not re.fullmatch(r"[\w.-]+", name) for name in files):
        raise ValueError("Invalid file inventory")
    if list(pool.map(_digest, (folder / name for name in files))) != list(files.values()):
        raise ValueError("Export checksum mismatch")
    if (storage := disk()) is not None:
        try:
            size = sum((folder / name).stat().st_size for name in [*files, "manifest.json"])
        except OSError:
            storage["reuse_incomplete"] = True
        else:
            storage["verified_bytes"] = storage.get("verified_bytes", 0) + size
    return refresh


def _note(options: Namespace, message: str) -> None:
    if options.verbose or (options.progress and not options.quiet and sys.stderr.isatty()):
        print(f"ablation: {message}", file=sys.stderr)


def _signature(artifacts: list[Artifact]) -> str:
    return token([(a.source, a.kind, a.digest, a.errors) for a in artifacts])


def _refresh(options: Namespace) -> list[Record]:
    start_attempt()
    if not options.individual_reports and options.combined_report is False:
        raise ValueError("Enable individual reports or a combined publication")
    with stage("file_scan"):
        before = _stamp(options)
    if (storage := disk()) is not None:
        storage.update(input_files=len(before), input_bytes=sum(info[2] for info in before.values()))

    def verify() -> None:
        with stage("file_scan"):
            if _stamp(options) != before:
                raise Changed("Source inventory changed during refresh")

    store = CURRENT.get()
    if store is not None:
        store.scan_only = True
    dependencies = {}
    for dataset, artifacts in runner.sources(options):
        dependencies[dataset] = _signature(artifacts)
        del artifacts
    verify()
    if store is not None:
        store.scan_only = False
    if not dependencies:
        return []
    roots = destinations(list(dependencies), options)
    key = dict(
        sources=token(list(dependencies.items())),
        analysis=_analysis(),
        settings=token([options.config, options.stage_names, str(Path.cwd())]),
    )
    with ExitStack() as stack:
        for root in sorted(roots, key=lambda p: p.resolve()):
            root.mkdir(parents=True, exist_ok=True)
            lock = root / ".refresh.lock"
            if lock.is_symlink() or (
                lock.exists() and (not lock.is_file() or lock.stat().st_nlink != 1 or lock.stat().st_size != 0)
            ):
                raise ValueError("Unsafe refresh lock")
            stack.enter_context(FileLock(str(lock), timeout=5))
        verify()
        if options.incremental and not options.force:
            try:
                with stage("incremental_verification"):
                    with ThreadPoolExecutor(max_workers=min(8, options.workers)) as pool:
                        entries = [_cached(root, key, pool) for root in roots]
                if len({entry["generation"] for entry in entries}) != 1:
                    raise ValueError("Interrupted publication")
                summaries = (
                    [entry["summary"] for entry in entries[: len(dependencies)]]
                    if options.individual_reports
                    else entries[0]["summaries"]
                )
                if any(
                    not isinstance(row, dict)
                    or not isinstance(row.get("availability"), dict)
                    or not isinstance(row.get("studies"), dict)
                    for row in summaries
                ):
                    raise ValueError("Incomplete cached summaries")
                if [row["dataset"] for row in summaries] != list(dependencies):
                    raise ValueError("Inconsistent dataset inventory")
            except FileNotFoundError:
                _note(options, "Rebuilding reports (missing snapshot or export)")
            except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
                _note(options, f"Rebuilding reports ({error})")
            else:
                verify()
                _note(options, "Reusing verified reports")
                if (storage := disk()) is not None:
                    storage["snapshots_reused"] = len(roots)
                    if not storage.get("reuse_incomplete"):
                        storage["reused_snapshot_bytes"] = storage.get("verified_bytes")
                return summaries
        else:
            _note(options, "Rebuilding reports by request")
        reports = []
        for dataset, artifacts in runner.sources(options):
            if dependencies.get(dataset) != _signature(artifacts):
                raise Changed("Source content changed between reads")
            _note(options, f"Analyzing {dataset}")
            with stage("dataset", dataset):
                reports.append(process(dataset, artifacts, options))
        verify()
        if [r.dataset for r in reports] != list(dependencies):
            raise Changed("Dataset selection changed between reads")
        with stage("cross_dataset"):
            shared = combine(reports, options) if options.config["studies"]["cross_dataset"] else []
        summaries = [
            dict(
                dataset=r.dataset,
                observations=len(r.results),
                studies={k: len(v) for k, v in r.analysis.tables.items()},
                availability=r.analysis.availability,
            )
            for r in reports
        ]

        generation = uuid4().hex
        publish(
            reports, shared, options, refresh=dict(**key, generation=generation), summaries=summaries, verify=verify
        )
        published()
        from .snapshots.cleanup import after_publish

        with stage("cleanup"):
            after_publish(roots, options, generation)
        return summaries


def refresh(options: Namespace) -> list[Record]:
    """Retry unstable reads once and retain the last publication on repeated failure."""
    with measure(options):
        summaries = _retry(options)
    if options.resource_report is not None:
        from .resources.history import publish as publish_resources

        try:
            publish_resources(options, summaries)
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            IndexError,
            RuntimeError,
            RecursionError,
            ImportError,
        ) as error:
            print(f"ablation: resource export failed ({type(error).__name__})", file=sys.stderr)
        if not options.quiet and (options.verbose or sys.stderr.isatty()):
            metrics = options.resource_report["summary"]
            fields = [f"{len(summaries)} datasets"]
            for key, unit in (
                ("wall_s", "s"),
                ("average_process_cpu_percent", "% CPU"),
                ("peak_sampled_rss_mib", "MiB sampled peak"),
            ):
                if metrics.get(key) is not None:
                    fields.append(f"{metrics[key]:.2f} {unit}")
            print("Ablation completed · " + " · ".join(fields), file=sys.stderr)
    if options.verbose and options.resource_report is not None:
        _note(options, "resources " + json.dumps(options.resource_report))
    return summaries


def _retry(options: Namespace) -> list[Record]:
    try:
        with workspace(options):
            return _refresh(options)
    except (Changed, FileNotFoundError, BadZipFile):
        _note(options, "Retrying source inventory once")
        with workspace(options):
            return _refresh(options)
