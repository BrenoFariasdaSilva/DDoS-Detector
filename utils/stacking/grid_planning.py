"""Select, report, and compare the canonical Stacking grid in both execution modes."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

GridPlan = list[tuple[str, bool, float | None, str]]
HyperparameterRuns = list[tuple[bool, dict, dict]]


@dataclass(frozen=True)
class ConfiguredGrid:
    """Eligible combinations and the rules and counts used for reporting."""

    plan: GridPlan
    full_plan: GridPlan
    only_rules: tuple
    only_summary: dict
    skip_rules: tuple
    skip_summary: dict


@dataclass(frozen=True)
class CachedRerunGrid:
    """Source union, prior ordering evidence, and completed destination rows."""

    config: dict
    destination_run: int
    source_runs: list[int]
    source_cache: dict
    ordering_cache: dict | None
    destination_cache: dict


def load_cached_rerun_grid(
    reference: str,
    config: dict,
    missing_source_message: str,
    *,
    resolve_destination: Callable[..., int],
    load_source: Callable[..., tuple[dict, list[int]]],
    build_run_config: Callable[[dict, int], dict],
    load_results: Callable[..., dict],
) -> CachedRerunGrid:
    """Choose the destination run, then verify source evidence before opening destination caches."""
    destination_run = resolve_destination(reference, config=config)
    source_cache, source_runs = load_source(reference, config=config)
    if not source_cache:
        raise ValueError(missing_source_message)
    ordering_cache = None
    if destination_run > 2:
        ordering_config = build_run_config(config, destination_run - 1)
        ordering_cache = load_results(reference, config=ordering_config, notify_discovery=True) or None
    destination_config = build_run_config(config, destination_run)
    destination_cache = load_results(reference, config=destination_config, notify_discovery=True)
    return CachedRerunGrid(
        destination_config, destination_run, source_runs, source_cache, ordering_cache, destination_cache
    )


def refresh_rerun_caches(reference, config, destination_run, runtime):
    """Refresh rerun membership and ordering after model recovery has committed rows."""
    source, _ = runtime.load_cached_rerun_source_cache(reference, config=config)
    ordering = None
    if destination_run > 2:
        prior = runtime.build_experiment_run_config(config, destination_run - 1)
        ordering = runtime.load_cache_results(reference, config=prior, notify_discovery=False) or None
    destination = runtime.load_cache_results(reference, config=config, notify_discovery=False)
    return source, ordering, destination


def select_configured_grid(
    hp_runs: HyperparameterRuns,
    augmentation_ratios: list[float],
    feature_modes: list[str],
    stacking_enabled: bool,
    config: dict,
    *,
    build_plan: Callable[[HyperparameterRuns, list[float | None], list[str], bool], GridPlan],
    retain_ensemble: Callable[[GridPlan, bool], GridPlan],
    apply_only: Callable[[GridPlan, tuple, str], tuple[GridPlan, dict]],
    format_only_summary: Callable[[dict], str],
    apply_skip: Callable[[GridPlan, tuple, str, int], tuple[GridPlan, dict]],
    get_run: Callable[[dict], int],
    warn: Callable[[str], None],
) -> ConfiguredGrid:
    """Apply allowlist then skip rules before consulting any cached results."""
    full_plan = build_plan(hp_runs, [None] + list(augmentation_ratios), feature_modes, stacking_enabled)
    canonical = retain_ensemble(full_plan, config.get("stacking", {}).get("stacking_only", False))
    only_rules = tuple(config.get("stacking", {}).get("compiled_only_combinations", ()))
    only_source = config.get("stacking", {}).get("only_combinations_source", "Default")
    canonical, only_summary = apply_only(canonical, only_rules, only_source)
    if only_rules:
        print(format_only_summary(only_summary))
        for rule_index, count in enumerate(only_summary.get("rule_match_counts", []), start=1):
            if count == 0:
                warn(f"Only rule matched no generated combinations: {only_rules[rule_index - 1].canonical}")
    skip_rules = tuple(config.get("stacking", {}).get("compiled_skip_combinations", ()))
    skip_source = config.get("stacking", {}).get("skip_combinations_source", "Default")
    eligible, skip_summary = apply_skip(canonical, skip_rules, skip_source, get_run(config))
    from utils.stacking.selection_validation import check_ensemble_projection
    from utils.stacking.hpo_destination import check_tuned_ensemble
    from utils.stacking.synthetic_lineage import check_ensemble

    check_ensemble(any(row[2] is not None and row[3] == "StackingClassifier" for row in eligible), config)

    for feature in dict.fromkeys(row[0] for row in eligible if row[3] == "StackingClassifier"):
        check_ensemble_projection(feature, config)
    check_tuned_ensemble(any(row[1] and row[3] == "StackingClassifier" for row in eligible), config)
    return ConfiguredGrid(eligible, full_plan, only_rules, only_summary, skip_rules, skip_summary)


def log_skipped_grid_combinations(
    skip_summary: dict,
    skip_rules: tuple,
    *,
    format_matches: Callable[[dict], list[str]],
    format_summary: Callable[[dict], str],
    warn: Callable[[str], None],
) -> None:
    """Emit canonical plan exclusions, totals, and unmatched-rule warnings."""
    for record in skip_summary.get("skipped_combinations", []):
        print(record["line"])
    for line in format_matches(skip_summary):
        print(line)
    for rule_index, count in enumerate(skip_summary.get("rule_match_counts", []), start=1):
        if count == 0:
            warn(f"Skip rule matched no generated combinations: {skip_rules[rule_index - 1].canonical}")
    print(format_summary(skip_summary))


def report_cache_aware_grid(
    evaluation_plan: GridPlan,
    cache_tasks: list[dict],
    cache: dict,
    feature_modes: list[str],
    reference: str,
    config: dict,
    execution_mode: str,
    attack_types: Any,
    label: str,
    skip_summary: dict,
    *,
    partition: Callable[..., tuple],
    annotate: Callable[..., None],
    format_skip_summary: Callable[..., str],
    print_header: Callable[..., None],
) -> None:
    """Report recovered and pending work and resolve ETA only for cache misses."""
    from utils.stacking.canonical_cache import report_reconciliation

    report_reconciliation(cache, cache_tasks, skip_summary)
    if cache_tasks:
        cached_results, pending_by_feature = partition(cache_tasks, cache, feature_modes, attack_types)
        pending_tasks = [task for tasks in pending_by_feature.values() for task in tasks]
        if pending_tasks:
            annotate(pending_tasks, reference, config, attack_types, cache)
        print(
            format_skip_summary(
                skip_summary, len(cached_results), sum(len(tasks) for tasks in pending_by_feature.values())
            )
        )
        print_header(
            label,
            evaluation_plan,
            execution_mode,
            attack_types,
            cached_results=cached_results,
            pending_by_feature=pending_by_feature,
            skip_summary=skip_summary,
        )
    else:
        print_header(label, evaluation_plan, execution_mode, attack_types, skip_summary=skip_summary)


def compare_augmented_grid_results(
    hp_runs: HyperparameterRuns,
    original_by_hp: dict,
    ratios_by_hp: dict,
    *,
    compare: Callable[[dict, dict], list[dict]],
) -> list[dict]:
    """Compare ratios with the matching baseline and preserve hyperparameter order."""
    rows = []
    for optimized, _, _ in hp_runs:
        ratios = ratios_by_hp[optimized]
        if ratios and optimized in original_by_hp:
            comparisons = compare(original_by_hp[optimized], ratios)
            label = "Optimized Hyperparameters" if optimized else "Default Hyperparameters"
            for row in comparisons:
                row["hyperparameter_mode"] = label
            rows.extend(comparisons)
    return rows
