"""Benchmark fresh results-only publications without touching production snapshots."""

from argparse import Namespace
from copy import deepcopy
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter, process_time

from utils.stacking.statistics_identity import token

from .effects import Record
from .incremental import refresh
from .publication import encode
from .reporting import destinations
from .snapshots.layout import resolve, validate


def _verify(options: Namespace, summaries: list[Record]) -> tuple[str, int]:
    """Verify each staged file and compare deterministic tables across repetitions."""
    if not summaries:
        raise ValueError("No result artifacts available for benchmarking")
    evidence = []
    size = 0
    for root in destinations([row["dataset"] for row in summaries], options):
        pointer = json.loads((root / "current.json").read_bytes())
        folder = resolve(root, pointer)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        validate(folder, manifest)
        if token(manifest) != pointer["digest"]:
            raise ValueError("Benchmark manifest changed")
        stable = {}
        for name, digest in manifest["files"].items():
            path = folder / name
            if path.parent != folder or path.is_symlink() or not path.is_file():
                raise ValueError("Unexpected benchmark file")
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError("Benchmark export changed")
            size += path.stat().st_size
            if path.suffix in {".csv", ".json"} and path.stem != "Datasets":
                stable[name] = digest
        sites = [{k: v for k, v in row.items() if k != "publication"} for row in manifest["datasets"]]
        evidence.append([manifest["refresh"]["sources"], sites, manifest["tables"], stable])
    return token(evidence), size


def run(options: Namespace) -> int:
    """Force fresh reports under private temporary parents and return compact JSON."""
    if not (options.export_json or options.export_csv):
        raise ValueError("Enable CSV or JSON to compare benchmark evidence")
    base = Path(gettempdir()).resolve()
    roots = options.dataset_paths or ([] if options.archives else [options.dataset_root])
    if any(base.is_relative_to(Path(root).resolve()) for root in roots):
        raise ValueError("Benchmark scratch directory cannot be inside the selected inputs")
    expected = None
    runs: list[Record] = []
    for repetition in range(options.benchmark_repetitions):
        with TemporaryDirectory(prefix="ablation-benchmark-", dir=base) as scratch:
            current = deepcopy(options)
            current.mode = "analyze"
            current.force = True
            current.directory = scratch
            current.config["output"]["directory"] = scratch
            current.config["execution"]["streaming"]["cleanup_temporary_files"] = True
            current.quiet = True
            current.verbose = False
            if options.directory != "ablation":
                current.excluded_output = Path(options.directory)
            start, cpu = perf_counter(), process_time()
            summaries = refresh(current)
            elapsed, seconds = perf_counter() - start, process_time() - cpu
            digest, size = _verify(current, summaries)
            if expected is not None and digest != expected:
                raise ValueError("Benchmark source or deterministic table mismatch")
            expected = digest
            report = current.resource_report or {}
            runs.append(
                dict(
                    repetition=repetition + 1,
                    wall_s=elapsed,
                    cpu_s=seconds,
                    peak_sampled_rss_mib=report.get("summary", {}).get("peak_sampled_rss_mib"),
                    export_bytes=size,
                    datasets=len(summaries),
                    observations=sum(row["observations"] for row in summaries),
                )
            )
    if not options.quiet:
        print(
            encode(
                dict(
                    strategy=options.execution_strategy,
                    runs=runs,
                    median_wall_s=median(row["wall_s"] for row in runs),
                    evidence=expected,
                )
            )
        )
    return 0
