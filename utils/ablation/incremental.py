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

from . import manifest_index, runner
from .dependencies import Snapshot, fingerprints
from .effects import Record
from .readers import Artifact
from .reporting import SCHEMA, destination, destinations, publish, transform
from .resources.monitor import disk, measure, published, stage, start_attempt
from .resources.terminal import Progress
from .runner import combine, inputs, process
from .snapshots import layout
from .snapshots.compatibility import equivalent_digest
from .storage import CURRENT, workspace


class Changed(OSError):
    """Signal a changing source inventory that must not be published."""


def _stamp(options: Namespace) -> dict[Path, tuple[int, ...]]:
    files = [root / path for root, paths in inputs(options).datasets.items() for path in paths]
    files.extend(Path(path).resolve() for path in options.archives)
    files.extend(manifest_index.paths(options.provenance, options.bounds))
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
        here.parent / "provenance_store.py",
        here.parent / "provenance_options.py",
        here.parent / "provenance.py",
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
    revisions = [(p.relative_to(repo).as_posix(), equivalent_digest(p.name, _digest(p))) for p in sorted(files)]
    return token([sys.version, libraries, revisions])


def _snapshot(root: Path, pool: ThreadPoolExecutor) -> Snapshot:
    pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
    snapshot = pointer["snapshot"]
    if not re.fullmatch("[0-9a-f]{32}", snapshot):
        raise ValueError("Invalid snapshot")
    folder = layout.resolve(root, pointer)
    path = folder / "manifest.json"
    if folder.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 4 * 1024**2:
        raise ValueError("Invalid manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    layout.validate(folder, manifest)
    if manifest["schema"] != SCHEMA or manifest["snapshot"] != snapshot or token(manifest) != pointer["digest"]:
        raise ValueError("Manifest integrity check failed")
    from .snapshots.inventory import _exports

    if not isinstance(manifest.get("tables"), dict) or "Datasets" not in manifest["tables"]:
        raise ValueError("Invalid cached table inventory")
    _exports(manifest)
    if not isinstance(manifest.get("refresh"), dict):
        raise ValueError("Missing refresh evidence")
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
    return Snapshot(folder, manifest)


def _complete(roots: list[Path], options: Namespace, generation: str) -> None:
    from .snapshots.cleanup import after_publish

    published()
    with stage("cleanup"):
        after_publish(roots, options, generation)


def _note(options: Namespace, message: str) -> None:
    if options.verbose or (options.progress and not options.quiet and sys.stderr.isatty()):
        if options.progress and sys.stderr.isatty():
            from tqdm import tqdm

            tqdm.write(f"ablation: {message}", file=sys.stderr)
        else:
            print(f"ablation: {message}", file=sys.stderr)


def _signature(artifacts: list[Artifact]) -> str:
    return token([(a.source, a.kind, a.digest, a.errors, a.run_evidence) for a in artifacts])


def _refresh(options: Namespace) -> list[Record]:
    start_attempt()
    if not options.individual_reports and options.combined_report is False:
        raise ValueError("Enable individual reports or a combined publication")
    with stage("file_scan"):
        before = _stamp(options)
    size = sum(info[2] for info in before.values())
    if (storage := disk()) is not None:
        storage.update(input_files=len(before), input_bytes=size)
    with workspace(options, input_bytes=size), Progress(options) as progress:
        return _publish_inventory(options, before, progress)


def _publish_inventory(options: Namespace, before: dict[Path, tuple[int, ...]], progress: Progress) -> list[Record]:
    """Use the same inventory for strategy selection and concurrent-write checks."""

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
    key = fingerprints(options, dependencies, _analysis())
    generation = uuid4().hex
    prior: dict[Path, Snapshot] = {}
    decisions: dict[str, str] = {}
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
            progress.phase("Checking saved reports")
            try:
                with stage("incremental_verification"):
                    with ThreadPoolExecutor(max_workers=min(8, options.workers)) as pool:
                        for root in roots:
                            try:
                                prior[root] = _snapshot(root, pool)
                            except FileNotFoundError:
                                continue
                            except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
                                _note(options, f"Cannot verify saved report in {root} ({error})")
                if len(prior) != len(roots):
                    raise FileNotFoundError
                if options.individual_reports and len(roots) > len(dependencies):
                    sites = prior[roots[-1]].manifest["datasets"]
                    if len(sites) != len(dependencies):
                        raise ValueError("Incomplete combined references")
                    for site, dataset, root in zip(sites, dependencies, roots[:-1], strict=True):
                        reference = site["publication"]
                        if (
                            site["dataset"] != dataset
                            or reference != json.loads((root / "current.json").read_bytes())
                            or layout.resolve(root, reference) != prior[root].folder
                            or reference["digest"] != token(prior[root].manifest)
                        ):
                            raise ValueError("Inconsistent combined reference")
                entries = [prior[root].refresh for root in roots]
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
                hit = all(all(entry.get(k) == key[k] for k in ("sources", "analysis", "settings")) for entry in entries)
                if not hit and not all(s.transformable(options, key) for s in prior.values()):
                    raise ValueError("changed dependencies or unavailable intermediate tables")
                if not hit:
                    for previous in prior.values():
                        files = previous.manifest["files"]
                        required = [
                            previous.folder / (name + ".json")
                            for name in previous.manifest["tables"]
                            if re.fullmatch(r"[A-Za-z0-9_]+", name)
                        ]
                        if len(required) != len(previous.manifest["tables"]) or not all(
                            p.name in files for p in required
                        ):
                            raise ValueError("missing JSON evidence")
                        if store and sum(p.stat().st_size for p in required) > store.memory // 4:
                            raise ValueError("format replay exceeds the memory target")
            except FileNotFoundError:
                pass  # A first run or partial cache needs analysis without a diagnostic.
            except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
                _note(options, f"Rebuilding reports ({error})")
            else:
                verify()
                if not hit:
                    _note(options, "Reusing verified scientific tables for new export formats")
                    progress.phase("Publishing reports")
                    transform(
                        roots, list(prior.values()), options, dict(key, generation=generation, reuse="formats"), verify
                    )
                    _complete(roots, options, generation)
                    return summaries
                _note(options, "Reusing verified reports")
                if (storage := disk()) is not None:
                    storage["snapshots_reused"] = len(roots)
                    if not storage.get("reuse_incomplete"):
                        storage["reused_snapshot_bytes"] = storage.get("verified_bytes")
                return summaries
        elif options.verbose:
            _note(options, "Rebuilding reports by request")
        reports: list[runner.DatasetReport] = []
        # Reading the next source may take longer than analyzing it.
        names = iter(dependencies)

        def show_next() -> None:
            if name := next(names, None):
                progress.dataset(name, len(reports), len(dependencies))

        show_next()
        for dataset, artifacts in runner.sources(options):
            if dependencies.get(dataset) != _signature(artifacts):
                raise Changed("Source content changed between reads")
            snapshot = prior.get(destination(dataset, options))
            with stage("dataset", dataset):
                reason = (
                    "no verified local snapshot" if options.incremental and not options.force else "requested rebuild"
                )
                if snapshot:
                    try:
                        if not snapshot.supports(dataset, key):
                            raise ValueError("source, scientific controls or JSON availability changed")
                        reports.append(runner.restore(dataset, artifacts, options, snapshot))
                    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
                        reason = f"unavailable intermediate evidence ({error})"
                    else:
                        decisions[token(dataset)] = "verified local studies"
                        if options.verbose:
                            _note(options, f"Reusing verified local studies for {dataset}")
                        show_next()
                        continue
                if options.verbose:
                    _note(options, f"Analyzing {dataset} ({reason})")
                decisions[token(dataset)] = "recomputed"
                reports.append(process(dataset, artifacts, options))
            show_next()
        verify()
        if [r.dataset for r in reports] != list(dependencies):
            raise Changed("Dataset selection changed between reads")
        progress.dataset("", len(reports), len(dependencies))
        progress.phase("Combining results")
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

        progress.phase("Publishing reports")
        key["reuse"] = decisions
        publish(
            reports, shared, options, refresh=dict(**key, generation=generation), summaries=summaries, verify=verify
        )
        _complete(roots, options, generation)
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
    if options.verbose and options.resource_report is not None:
        _note(options, "resources " + json.dumps(options.resource_report))
    return summaries


def _retry(options: Namespace) -> list[Record]:
    try:
        return _refresh(options)
    except (Changed, FileNotFoundError, BadZipFile):
        _note(options, "Retrying source inventory once")
        return _refresh(options)
