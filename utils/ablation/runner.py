"""Compose read-only discovery, analysis and coverage independently of training."""

from argparse import Namespace
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import manifest_index, run_evidence
from .archives import read_archive
from .configuration import FILTERS, SOURCES
from .coverage import inventory
from .cross_dataset.associations import descriptors
from .dependencies import Snapshot
from .discovery import Inventory, STAGES, discover
from .effects import Record
from .matching import level
from .matrices import enrich
from .observations import Audit, Result, SCORES, reconcile
from .readers import Artifact, read_directory
from .resources.monitor import stage
from .studies import Analysis, analyze


@dataclass
class DatasetReport:
    """Hold a single dataset snapshot for downstream report consumers."""

    dataset: str
    results: list[Result]
    analysis: Analysis
    coverage: dict[str, list[Record]]
    components: list[Record]
    descriptors: dict[str, Record] = field(default_factory=dict)


def inputs(options: Namespace) -> Inventory:
    """Resolve the selected result inventory without opening source files."""
    roots = list(map(Path, options.dataset_paths))
    if not roots and not options.archives:
        roots = [options.dataset_root]
    excluded = [Path(p) for p in options.exclude_datasets]
    if getattr(options, "excluded_output", None) is not None:
        excluded.append(options.excluded_output)
    if options.directory != "ablation":
        excluded.append(Path(options.directory))
    with stage("discovery"):
        found = discover(roots, exclude=excluded, recursive=options.recursive, stage_names=options.stage_names)
    if found.errors:
        raise ValueError(" | ".join(found.errors))
    return found


def sources(options: Namespace) -> Iterator[tuple[str, list[Artifact]]]:
    """Load one directory at a time and retain dataset boundaries inside archives."""
    found = inputs(options)
    stages = STAGES.union(name.casefold() for name in options.stage_names)
    preview = options.mode in ("dry-run", "list-datasets")
    index = None if preview else manifest_index.load(options.provenance, options.bounds)

    def attach(items: list[Artifact]) -> list[Artifact]:
        if index is None:
            return items
        return run_evidence.attach(items, index, options.provenance)

    for root, paths in found.datasets.items():
        yield str(root), (
            [Artifact(str(root), str(p), "candidate") for p in paths]
            if preview
            else attach(list(read_directory(root, paths, options.bounds, stages)))
        )
    for archive in sorted({Path(p).resolve() for p in options.archives}):
        grouped: dict[str, list[Artifact]] = defaultdict(list)
        for artifact in read_archive(archive, options.bounds, stages):
            if artifact.dataset.split("!/")[-1] not in options.exclude_datasets:
                grouped[artifact.dataset].append(artifact)
        for site, items in sorted(grouped.items()):
            yield site, attach(items)


def _selected(result: Result, options: Namespace) -> bool:
    return all(
        not getattr(options, key) or result.row.get(field) in getattr(options, key)
        for key, field in FILTERS.items()
        if key != "metrics"
    )


def _prepare(
    dataset: str, artifacts: list[Artifact], options: Namespace
) -> tuple[list[Artifact], list[Result], list[Audit], dict[str, list[Record]], list[Result]]:
    """Normalize source-specific context that is intentionally absent from public exports."""
    config = options.config
    disabled = {kind for key, kinds in SOURCES.items() if not config["sources"][key] for kind in kinds}
    active = [a for a in artifacts if a.kind not in disabled]
    if not options.include_legacy_results:
        active = [
            a
            for a in active
            if a.kind not in {"cache", "consolidated"} or all(row.get("cache_schema_version") for _, row in a.records)
        ]
    with stage("normalization", dataset):
        results, audit = reconcile(active, prefer_cache=options.prefer_cache_results)
        if config["sources"]["confusion_matrices"] and config["sources"]["experiment_metadata"]:
            results, matrix_issues = enrich(results, active)
            audit.extend(matrix_issues)
        audit.extend(run_evidence.validate(results, active))
    coverage = inventory(
        dataset, results, artifacts, audit, Analysis({}, []), plans=config["sources"]["dashboard_events"]
    )
    complete = {(item["family"], item["run"]) for item in coverage["Run_Coverage"] if item["status"] == "complete"}
    covered = {
        identity
        for item in coverage["Experiment_Coverage"]
        if item["category"] == "completed" and (item["family"], item["run"]) in complete
        for identity in item["observations"]
    }
    selected = []
    for result in results:
        row = result.row
        if not _selected(result, options):
            continue
        if not options.include_partial_runs and result.identity not in covered:
            continue
        if options.metrics:
            row = dict(row)
            for name in set(SCORES) - set(options.metrics):
                row[name] = None
            row["per_class_f1_scores"] = None
            result = replace(result, row=row)
        selected.append(result)
    return active, results, audit, coverage, selected


def restore(dataset: str, artifacts: list[Artifact], options: Namespace, snapshot: Snapshot) -> DatasetReport:
    """Reuse complete local study tables and rebuild shared context from verified inputs."""
    studies = options.config["studies"]
    if studies["cross_dataset"] and not studies["pipeline_components"]:
        raise ValueError("Missing intermediate pipeline components")
    from .storage import CURRENT

    store = CURRENT.get()
    if store:
        needed = sum(
            (snapshot.folder / name).stat().st_size
            for name in snapshot.manifest["files"]
            if name.endswith(".json") and name != "Effects.json"
        )
        if needed > store.memory // 4:
            raise ValueError("local table replay exceeds the memory target")
    tables = {
        name: snapshot.table(name) if name != "cross_dataset" else [] for name, enabled in studies.items() if enabled
    }
    # Strict JSON sorts keys alphabetically. Shared designs must retain the
    # original matching order, including the assignment of seeded draws.
    for edge in tables.get("pipeline_components", []):
        deltas = edge["deltas"]
        if not isinstance(deltas, dict) or set(deltas).difference(SCORES):
            raise ValueError("Unsupported component metrics")
        edge["deltas"] = {name: deltas[name] for name in SCORES if name in deltas}
    coverage = {
        name: snapshot.table(name)
        for name in (
            "Run_Coverage",
            "Source_Files",
            "Experimental_Dimensions",
            "Metric_Availability",
            "Metric_Audit",
            "Study_Availability",
            "Experiment_Coverage",
            "Missing_Experiments",
            "Excluded_Comparisons",
            "Plan_Errors",
            "Observation_Audit",
        )
    }
    if not snapshot.manifest["settings"]["reporting"]["conflicting_observations"]:
        raise ValueError("Incomplete conflict evidence")
    if studies["cross_dataset"] and not any(row["study"] == "cross_dataset" for row in coverage["Study_Availability"]):
        raise ValueError("Missing shared availability")
    active, _, _, _, selected = _prepare(dataset, artifacts, options)
    if [row["identity"] for row in snapshot.table("Observations")] != [r.identity for r in selected]:
        raise ValueError("Changed observation identities")
    return DatasetReport(
        dataset, selected, Analysis(tables, []), coverage, tables.get("pipeline_components", []), descriptors(active)
    )


def process(dataset: str, artifacts: list[Artifact], options: Namespace) -> DatasetReport:
    """Analyze eligible evidence and keep plan coverage based on the unfiltered snapshot."""
    config = options.config
    active, results, audit, coverage, selected = _prepare(dataset, artifacts, options)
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
            if factor == "classifier":
                levels = {level(item.row, factor) for item in selected if item.row["model_name"] == value}
                if len(levels) > 1:
                    raise ValueError("Ambiguous classifier reference. Specify its complete level.")
                value = next(iter(levels), value)
            references[factor] = str(float(value)) if factor == "augmentation" else str(value)
    if options.mode in ("list-classifiers", "list-metrics", "coverage-only"):
        return DatasetReport(dataset, selected, Analysis({}, []), coverage, [])
    if "cross_dataset" in studies and "pipeline_components" not in studies:
        studies.append("pipeline_components")
    with stage("matching", dataset):
        analysis = analyze(
            selected,
            active,
            selected=studies,
            references=references,
            strict=options.strict,
            limit=options.comparison_limit,
        )
    components = analysis.tables.get("pipeline_components", [])
    if not config["studies"]["pipeline_components"]:
        analysis.tables.pop("pipeline_components", None)
    if options.metrics:
        for key in ("optimization_convergence", "generator_convergence"):
            if key in analysis.tables:
                analysis.tables[key] = [point for point in analysis.tables[key] if point["metric"] in options.metrics]
    coverage = inventory(dataset, results, artifacts, audit, analysis, plans=config["sources"]["dashboard_events"])
    return DatasetReport(dataset, selected, analysis, coverage, components, descriptors(active))


def combine(reports: list[DatasetReport], options: Namespace | None = None) -> list[Record]:
    """Summarize shared designs once, exposing only relevant contrasts per dataset."""
    eligible = [report for report in reports if "cross_dataset" in report.analysis.tables]
    from .cross_dataset.groups import COVERAGE, compare

    config = options.config["cross_dataset"] if options else None
    shared, diagnostics = compare(
        (edge for report in eligible for edge in report.components),
        {item.identity: item for report in eligible for item in report.results},
        [report.dataset for report in eligible],
        config,
    )
    for report in eligible:
        if config and config["studies"]["coverage_compatibility"]:
            report.coverage[COVERAGE] = diagnostics[report.dataset]
        report.analysis.tables["cross_dataset"] = [entry for entry in shared if report.dataset in entry["means"]]
        for row in report.coverage["Study_Availability"]:
            if row["study"] == "cross_dataset":
                row["status"] = report.analysis.availability["cross_dataset"]
    return shared
