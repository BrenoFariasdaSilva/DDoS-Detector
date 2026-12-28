"""Compose read-only discovery, analysis and coverage independently of training."""

from argparse import Namespace
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from .archives import read_archive
from .configuration import FILTERS, SOURCES
from .coverage import inventory
from .discovery import STAGES, discover
from .effects import Record
from .matrices import enrich
from .observations import Result, SCORES, reconcile
from .readers import Artifact, read_directory
from .studies import Analysis, analyze


@dataclass
class DatasetReport:
    """Hold a single dataset snapshot for downstream report consumers."""

    dataset: str
    results: list[Result]
    analysis: Analysis
    coverage: dict[str, list[Record]]


def sources(options: Namespace) -> Iterator[tuple[str, list[Artifact]]]:
    """Load one directory at a time and retain dataset boundaries inside archives."""
    roots = list(map(Path, options.dataset_paths))
    if not roots and not options.archives:
        roots = [options.dataset_root]
    excluded = [Path(p) for p in options.exclude_datasets]
    if options.directory != "ablation":
        excluded.append(Path(options.directory))
    found = discover(roots, exclude=excluded, recursive=options.recursive, stage_names=options.stage_names)
    if found.errors:
        raise ValueError(" | ".join(found.errors))
    stages = STAGES.union(name.casefold() for name in options.stage_names)
    preview = options.mode in ("dry-run", "list-datasets")
    for root, paths in found.datasets.items():
        yield str(root), (
            [Artifact(str(root), str(p), "candidate") for p in paths]
            if preview
            else list(read_directory(root, paths, options.bounds, stages))
        )
    for archive in sorted({Path(p).resolve() for p in options.archives}):
        grouped: dict[str, list[Artifact]] = defaultdict(list)
        for artifact in read_archive(archive, options.bounds, stages):
            if artifact.dataset.split("!/")[-1] not in options.exclude_datasets:
                grouped[artifact.dataset].append(artifact)
        yield from sorted(grouped.items())


def _selected(result: Result, options: Namespace) -> bool:
    return all(
        not getattr(options, key) or result.row.get(field) in getattr(options, key)
        for key, field in FILTERS.items()
        if key != "metrics"
    )


def process(dataset: str, artifacts: list[Artifact], options: Namespace) -> DatasetReport:
    """Analyze eligible evidence and keep plan coverage based on the unfiltered snapshot."""
    config = options.config
    disabled = {kind for key, kinds in SOURCES.items() if not config["sources"][key] for kind in kinds}
    active = [a for a in artifacts if a.kind not in disabled]
    if not options.include_legacy_results:
        active = [
            a
            for a in active
            if a.kind not in {"cache", "consolidated"} or all(row.get("cache_schema_version") for _, row in a.records)
        ]
    results, audit = reconcile(active, prefer_cache=options.prefer_cache_results)
    results, matrix_issues = enrich(results, active)
    audit.extend(matrix_issues)
    coverage = inventory(dataset, results, artifacts, audit, Analysis({}, []))
    complete = {(item["family"], item["run"]) for item in coverage["Run_Coverage"] if item["status"] == "complete"}
    selected = []
    for result in results:
        row = result.row
        if not _selected(result, options):
            continue
        if not options.include_partial_runs and (row["cache_family"], row["experiment_run"]) not in complete:
            continue
        if options.metrics:
            row = dict(row)
            for name in set(SCORES) - set(options.metrics):
                row[name] = None
            result = replace(result, row=row)
        selected.append(result)
    studies = [name for name, enabled in config["studies"].items() if enabled]
    references = {}
    for key, factor, default in (
        ("feature_set", "feature", "Full Features"),
        ("augmentation_ratio", "augmentation", 0.0),
        ("hyperparameter_mode", "hp", "default"),
        ("classifier", "classifier", None),
    ):
        value = config["references"][key]
        if value is not None and value != default:
            references[factor] = str(float(value)) if factor == "augmentation" else str(value)
    if options.mode in ("list-classifiers", "list-metrics", "coverage-only"):
        return DatasetReport(dataset, selected, Analysis({}, []), coverage)
    analysis = analyze(
        selected, active, selected=studies, references=references, strict=options.strict, limit=options.comparison_limit
    )
    coverage = inventory(dataset, results, artifacts, audit, analysis)
    return DatasetReport(dataset, selected, analysis, coverage)
