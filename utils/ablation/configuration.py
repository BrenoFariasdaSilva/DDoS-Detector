"""Validated results-only CLI settings with explicit overrides of shared YAML."""

import argparse
import math
from pathlib import Path
from typing import Any

import yaml

from utils import provenance_options

from .cross_dataset import compatibility, options as cross_options
from .observations import SCORES
from .readers import Limits
from .snapshots import retention
from .statistics import Policy
from .studies import STUDIES

FILTERS = {
    "classifiers": "model_name",
    "classifier_types": "classifier_type",
    "feature_sets": "feature_set",
    "augmentation_ratios": "augmentation_ratio",
    "hyperparameter_modes": "hyperparameter_mode",
    "execution_modes": "execution_mode",
    "runs": "experiment_run",
    "metrics": "metrics",
}
SOURCES = {
    "stacking_cache": ("cache",),
    "stacking_results": ("consolidated",),
    "feature_analysis": ("evaluation", "feature_summary", "selection_history"),
    "hyperparameter_optimization": ("optimization", "trial"),
    "data_augmentation": ("generation", "generator_history"),
    "confusion_matrices": ("matrix", "normalized_matrix", "classification_report"),
    "experiment_metadata": ("metadata", "context"),
    "dashboard_events": ("plan", "event"),
    "existing_statistics": ("derived",),
    "xai": ("importance",),
}
DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "after_workflow": False,
    "resources": dict(
        enabled=True,
        sampling_interval_seconds=1.0,
        monitor_cpu=True,
        monitor_memory=True,
        monitor_disk=True,
        monitor_execution_time=True,
        monitor_process_tree=True,
        per_dataset=True,
        per_stage=True,
        include_system_context=True,
        include_hardware_details=False,
        export_summary=True,
        export_history=True,
        export_samples=False,
        generate_plots=False,
        history_retention=dict(keep_last=100, max_age_days=90),
    ),
    "retention": vars(retention.Retention()),
    "inventory": dict(report_roots=[], local_inventory=None, publication_inventory=None, inventory_output=None),
    "discovery": dict(
        dataset_paths=[],
        exclude_datasets=[],
        archives=[],
        recursive=True,
        stage_names=[],
        include_partial_runs=True,
        include_legacy_results=True,
        prefer_cache_results=True,
    ),
    "filters": {k: [] for k in FILTERS},
    "sources": dict.fromkeys(SOURCES, True),
    "studies": dict.fromkeys(STUDIES, True),
    "references": dict(
        feature_set="Full Features", augmentation_ratio=0.0, hyperparameter_mode="default", classifier=None
    ),
    "statistics": dict(
        confidence_level=0.95,
        bootstrap_iterations=2000,
        random_seed=42,
        minimum_independent_sources=5,
        multiple_testing_correction="holm",
        symmetric=False,
    ),
    "source_units": {},
    "matching": dict(strict=False, comparison_limit=500000),
    "execution": dict(
        benchmark_repetitions=3,
        mode="auto",
        incremental=True,
        workers=1,
        progress=True,
        verbose=False,
        streaming=dict(
            enabled=True,
            chunk_size=1000,
            fetch_size=1000,
            memory_budget_mb=1024,
            temporary_storage_budget_mb=4096,
            minimum_free_disk_mb=2048,
            temporary_directory=None,
            spill_to_disk=True,
            cleanup_temporary_files=True,
        ),
    ),
    "cross_dataset": dict(
        inference_enabled=True,
        publish_individual_subsets=True,
        compatibility=compatibility.DEFAULTS,
        studies=dict.fromkeys((*cross_options.STUDIES, "coverage_compatibility"), True),
        meta_analysis=dict(
            enabled=True,
            minimum_independent_sources=5,
            require_sampling_variance=True,
            require_verified_matching=True,
            model="random_effects",
            estimator="reml",
            confidence_level=0.95,
            prediction_interval=True,
        ),
        sensitivity=dict(enabled=True, leave_one_dataset_out=True, leave_one_source_out=True),
        associations=dict(enabled=True, minimum_independent_sources=10),
        sampling_variances={},
        practical_equivalence=dict(enabled=False, thresholds={}),
        mappings={key: {} for key in compatibility.DOMAINS},
    ),
    "reporting": dict(
        individual_reports=True,
        combined_report="auto",
        combined_report_mode="standard",
        coverage=True,
        missing_experiments=True,
        excluded_comparisons=True,
        conflicting_observations=True,
        export_csv=True,
        export_json=True,
        export_latex=True,
        export_markdown=True,
        generate_plots=True,
        plot_formats=["png", "svg"],
    ),
    "output": dict(directory="ablation"),
    "limits": vars(Limits()),
}


def parser() -> argparse.ArgumentParser:
    """Expose repeated paths, comma-separated numeric lists and literal classifier names."""
    p = argparse.ArgumentParser(
        prog="ablation.py",
        description="Analyze persisted experimental results without training. Use make ablation with ARGS.",
        argument_default=argparse.SUPPRESS,
        allow_abbrev=False,
    )
    p.add_argument("--version", action="version", version="ablation 1")
    p.add_argument("--resource-monitoring", action=argparse.BooleanOptionalAction)
    p.add_argument("--resource-sampling-interval", type=float, metavar="SECONDS")
    for key in (
        "monitor_cpu",
        "monitor_memory",
        "monitor_disk",
        "monitor_execution_time",
        "monitor_process_tree",
        "per_dataset",
        "per_stage",
        "include_system_context",
        "include_hardware_details",
        "summary",
        "history-export",
        "samples",
        "plots",
    ):
        p.add_argument("--resource-" + key.replace("_", "-"), action=argparse.BooleanOptionalAction)
    p.add_argument("--resource-keep-last", type=int)
    p.add_argument("--resource-max-age-days", type=int)
    provenance_options.add_arguments(p)
    p.add_argument("--config", type=Path)
    p.add_argument("--after-workflow", action="store_true", help="Run only when the YAML post-processing flag is set")
    p.add_argument("--dataset-root", type=Path)
    for option, dest in (
        ("dataset-path", "dataset_paths"),
        ("exclude-dataset", "exclude_datasets"),
        ("archive", "archives"),
        ("classifier", "classifiers"),
        ("feature-set", "feature_sets"),
        ("classifier-type", "classifier_types"),
        ("execution-mode", "execution_modes"),
        ("hyperparameter-mode", "hyperparameter_modes"),
    ):
        p.add_argument("--" + option, dest=dest, action="append")
    for option in ("runs", "metrics", "studies", "augmentation-ratios"):
        p.add_argument("--" + option, action="append", metavar="VALUES", help="Comma-separated values")
    for option in ("bootstrap-iterations", "random-seed", "workers", "comparison-limit"):
        p.add_argument("--" + option, type=int)
    p.add_argument("--confidence-level", type=float)
    p.add_argument("--output-dir", dest="directory")
    p.add_argument("--benchmark-repetitions", type=int, help="Fresh benchmark publications (1 to 100)")
    p.add_argument("--plot-format", dest="plot_formats", action="append", choices=("svg", "png"))
    p.add_argument("--execution-strategy", choices=("memory", "streaming", "disk", "auto"))
    for option in (
        "chunk-size",
        "fetch-size",
        "memory-budget-mb",
        "temporary-storage-budget-mb",
        "minimum-free-disk-mb",
    ):
        p.add_argument("--" + option, type=int)
    for option in ("streaming-enabled", "spill-to-disk", "cleanup-temporary-files"):
        p.add_argument("--" + option, action=argparse.BooleanOptionalAction)
    p.add_argument("--temporary-directory")
    cross_options.arguments(p)
    p.add_argument("--cross-dataset-compatibility", choices=("exact", "harmonized", "descriptive"))
    for key in ("allow-harmonized", "include-descriptive", "coverage-compatibility"):
        p.add_argument("--" + key, action=argparse.BooleanOptionalAction)
    p.add_argument("--combined-report-mode", choices=("compact", "standard", "full", "index"))
    for flag, dest in (
        ("recursive", "recursive"),
        ("cross-dataset", "cross_dataset"),
        ("cross-dataset-inference", "inference_enabled"),
        ("publish-individual-subsets", "publish_individual_subsets"),
        ("individual-reports", "individual_reports"),
        ("combined-report", "combined_report"),
        ("incremental", "incremental"),
        ("plots", "generate_plots"),
        ("latex", "export_latex"),
        ("markdown", "export_markdown"),
        ("csv", "export_csv"),
        ("json", "export_json"),
        ("progress", "progress"),
        ("include-legacy-results", "include_legacy_results"),
        ("prefer-cache-results", "prefer_cache_results"),
        ("strict-matching", "strict"),
    ):
        p.add_argument("--" + flag, dest=dest, action=argparse.BooleanOptionalAction)
    partial = p.add_mutually_exclusive_group()
    partial.add_argument("--include-partial-runs", dest="include_partial_runs", action="store_true")
    partial.add_argument("--exclude-partial-runs", dest="include_partial_runs", action="store_false")
    p.add_argument("--force", action="store_true")
    for name in ("dashboard_events", "experiment_metadata", "confusion_matrices"):
        flag = name.replace("_", "-")
        pair = p.add_mutually_exclusive_group()
        pair.add_argument("--" + flag, dest=name, action="store_true")
        pair.add_argument("--no-" + flag, dest=name, action="store_false")
    p.add_argument("--local-inventory", action="append", help="Approved local results-only manifest JSON")
    p.add_argument("--publication-inventory", action="append", help="Supplied publication manifest JSON")
    p.add_argument("--inventory-output", action="append", help="New comparison JSON file (default stdout)")
    p.add_argument("--report-root", dest="report_roots", action="append")
    retention.arguments(p)
    mode = p.add_mutually_exclusive_group()
    for option in (
        *retention.ACTIONS,
        "compare-inventories",
        "benchmark",
        "resources",
        "resource-history",
        "snapshots",
        "storage",
        "verify",
        "dry-run",
        "coverage-only",
        "missing-only",
        "list-datasets",
        "list-studies",
        "list-classifiers",
        "list-metrics",
    ):
        mode.add_argument("--" + option, dest="mode", action="store_const", const=option)
    verbosity = p.add_mutually_exclusive_group()
    verbosity.add_argument(
        "--verbose", action=argparse.BooleanOptionalAction, help="Print dataset JSON and diagnostics"
    )
    verbosity.add_argument("--quiet", action="store_true", help="Suppress analysis progress and summaries")
    return p


def _merge(defaults: dict, supplied: dict) -> dict:
    if not isinstance(supplied, dict) or set(supplied) - set(defaults):
        raise ValueError("Unknown or malformed ablation settings")
    merged = {}
    for key, default in defaults.items():
        value = supplied.get(key, default)
        if key == "combined_report":
            if type(value) is not bool and value != "auto":
                raise ValueError("combined_report must be true, false or auto")
        elif isinstance(default, dict) and default:
            value = _merge(default, value)
        elif (
            default is not None
            and type(value) is not type(default)
            and not (isinstance(default, float) and type(value) is int)
        ):
            raise ValueError(f"Invalid setting {key}")
        merged[key] = value
    return merged


def resolve(argv: list[str] | None = None) -> argparse.Namespace:
    """Apply explicit command-line selections after loading only relevant YAML fields."""
    args = vars(parser().parse_args(argv))
    selectors = {"dataset_root", "dataset_paths", "archives", "directory", "exclude_datasets"}
    explicit_selection = bool(selectors.intersection(args))
    if explicit_selection and "report_roots" in args:
        raise ValueError("Use either --report-root or dataset and output selectors")
    explicit_config = "config" in args
    path = args.pop("config", Path("config.yaml"))
    shared: Any = {}
    if path.exists() or explicit_config:
        text = path.read_text(encoding="utf-8")
        compatibility.validate_keys(text)
        shared = yaml.safe_load(text)
    if not isinstance(shared, dict) or not all(isinstance(shared.get(k, {}), dict) for k in ("paths", "stacking")):
        raise ValueError("Expected a YAML mapping")
    provenance = provenance_options.resolve(shared, argparse.Namespace(**args))
    if not provenance.enabled and provenance.policy == "strict":
        raise ValueError("Strict provenance requires enabled provenance reading")
    for name in ("provenance_enabled", "provenance_dir", "provenance_policy"):
        args.pop(name, None)
    config = _merge(DEFAULTS, shared.get("ablation", {}))
    if "dataset_root" in args:
        config["discovery"].update(dataset_paths=[], archives=[])
    if "archives" in args or "dataset_paths" in args:
        config["discovery"].update(dataset_paths=[], archives=[])
    for key in ("metrics", "studies", "runs", "augmentation_ratios"):
        if key in args:
            values = [v.strip() for group in args[key] for v in group.split(",")]
            args[key] = [v.replace("-", "_") for v in values] if key in ("metrics", "studies") else values
    if "studies" in args:
        choices = args.pop("studies")
        if set(choices) - set(STUDIES):
            raise ValueError("Unknown study")
        config["studies"] = {key: key in choices for key in STUDIES}
    if "cross_dataset" in args:
        config["studies"]["cross_dataset"] = args.pop("cross_dataset")
    cross_options.configure(config["cross_dataset"], args)
    compatibility.configure(config["cross_dataset"], args)
    execution = config["execution"]
    # Console preferences do not belong in scientific manifests.
    configured_verbose = execution.pop("verbose")
    args["verbose"] = not args.get("quiet", False) and args.get("verbose", configured_verbose)
    execution["mode"] = args.pop("execution_strategy", execution["mode"])
    stream = execution["streaming"]
    for field in stream:
        stream[field] = args.pop("streaming_enabled" if field == "enabled" else field, stream[field])
    if execution["mode"] not in ("memory", "streaming", "disk", "auto"):
        raise ValueError("Invalid execution strategy")
    if execution["mode"] in ("streaming", "disk") and not (stream["enabled"] and stream["spill_to_disk"]):
        raise ValueError("Explicit streaming and disk modes require intermediate storage")
    if any(type(v) is int and not int(k != "minimum_free_disk_mb") <= v <= 1_000_000 for k, v in stream.items()):
        raise ValueError("Invalid streaming capacity")
    directory = stream["temporary_directory"]
    if directory is not None and (not isinstance(directory, str) or not directory.strip()):
        raise ValueError("Expected a temporary directory path")
    sections = [
        config[key]
        for key in (
            "filters",
            "discovery",
            "statistics",
            "execution",
            "output",
            "matching",
            "reporting",
            "cross_dataset",
        )
    ]
    for section in sections:
        if isinstance(section, dict):
            for name in (section.keys() & args.keys()) - {"mode"}:
                section[name] = args.pop(name)
    settings = {key: value for section in sections for key, value in section.items() if not isinstance(value, dict)}
    if settings["combined_report_mode"] not in ("compact", "standard", "full", "index"):
        raise ValueError("Unsupported combined report mode")
    if not 1 <= settings["benchmark_repetitions"] <= 100:
        raise ValueError("Benchmark repetitions must be between 1 and 100")
    settings["execution_strategy"] = execution["mode"]
    settings["compatibility"] = config["cross_dataset"]["compatibility"]
    resources = settings["resources"] = config.pop("resources")
    for key in resources["history_retention"]:
        policy = resources["history_retention"]
        policy[key] = args.pop("resource_" + key, policy[key])
        if not 1 <= policy[key] <= 100000:
            raise ValueError("Invalid resource history retention")
    for key in resources:
        suffix = {
            "enabled": "monitoring",
            "sampling_interval_seconds": "sampling_interval",
            "export_summary": "summary",
            "export_history": "history_export",
            "export_samples": "samples",
            "generate_plots": "plots",
        }.get(key, key)
        resources[key] = args.pop("resource_" + suffix, resources[key])
    if not 0.01 <= resources["sampling_interval_seconds"] <= 86400:
        raise ValueError("Resource sampling interval must be between 0.01 and 86400 seconds")
    settings["retention"] = retention.configure(config.pop("retention"), args)
    for key in config["sources"].keys() & args.keys():
        config["sources"][key] = args.pop(key)
    inventory = config.pop("inventory")
    configured_roots = inventory.pop("report_roots")
    if args.get("mode") == "compare-inventories":
        for name, configured in inventory.items():
            values = args.pop(name, [])
            if len(set(values)) > 1:
                raise ValueError(f"Conflicting paths for {name}")
            selected_path = values[0] if values else configured
            if name == "inventory_output" and selected_path in (None, "-"):
                settings[name] = None
            elif not isinstance(selected_path, str) or not selected_path.strip() or "\x00" in selected_path:
                raise ValueError(f"Expected a path for {name}")
            else:
                settings[name] = Path(selected_path)
    elif inventory.keys() & args.keys():
        raise ValueError("Use --compare-inventories with inventory paths")
    if "report_roots" in args and args.get("mode") not in (
        *retention.ACTIONS,
        "snapshots",
        "storage",
        "verify",
        "resources",
        "resource-history",
    ):
        raise ValueError("--report-root requires an inventory command")
    settings["report_roots"] = [] if explicit_selection else configured_roots
    settings.update(args)
    for key in ("quiet", "verbose", "force", "after_workflow"):
        settings.setdefault(key, False)
    settings.update(config=config, mode=args.get("mode", "analyze"), enabled=config["enabled"])
    paths = shared.get("paths", {})
    if paths.get("datasets_dir") and not isinstance(paths["datasets_dir"], str):
        raise ValueError("Invalid dataset root")
    settings.setdefault("dataset_root", Path(paths.get("datasets_dir") or "Datasets"))
    for section, key in (("stacking", "results_dir"), ("paths", "output_dir"), ("paths", "data_augmentation_dir")):
        if name := shared.get(section, {}).get(key):
            settings["stage_names"] = [*settings["stage_names"], str(name)]
    for key in (
        *FILTERS,
        "report_roots",
        "dataset_paths",
        "archives",
        "exclude_datasets",
        "stage_names",
        "plot_formats",
    ):
        allowed = (str, float, int) if key in ("runs", "augmentation_ratios") else (str,)
        if any(type(v) not in allowed or not str(v).strip() for v in settings[key]):
            raise ValueError(f"Invalid {key}")
    settings["runs"] = [int(str(v)) for v in settings["runs"]]
    ratios = settings["augmentation_ratios"] = [float(v) for v in settings["augmentation_ratios"]]
    if any(n <= 0 for n in settings["runs"]) or any(not math.isfinite(v) or v < 0 for v in ratios):
        raise ValueError("Invalid run or augmentation ratio")
    if set(settings["metrics"]) - set(SCORES) or set(settings["plot_formats"]) - {"png", "svg"}:
        raise ValueError("Unknown metric or plot format")
    if settings["workers"] < 1 or settings["comparison_limit"] < 1 or settings["multiple_testing_correction"] != "holm":
        raise ValueError("Invalid execution or inference policy")
    if not settings["directory"].strip() or not any(config["studies"].values()):
        raise ValueError("Select an output directory and at least one study")
    config["source_units"] = compatibility.source_units(config["source_units"])
    refs = config["references"]
    ratio = refs["augmentation_ratio"]
    if not math.isfinite(ratio) or ratio < 0:
        raise ValueError("Invalid augmentation reference")
    if refs["classifier"] is not None and not isinstance(refs["classifier"], str):
        raise ValueError("Invalid classifier reference")
    settings["policy"] = Policy(
        settings["confidence_level"],
        settings["bootstrap_iterations"],
        settings["minimum_independent_sources"],
        settings["random_seed"],
        settings["symmetric"],
    )
    settings["provenance"] = provenance
    settings["bounds"] = Limits(**config["limits"])
    return argparse.Namespace(**settings)
