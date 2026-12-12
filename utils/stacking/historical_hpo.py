"""Recover completed optimized variants without making them future HPO sources."""

from utils.stacking import canonical_cache
from utils.stacking.cache_identity import ResumeCache, scientific_parameters
from utils.stacking.grid_planning import select_configured_grid


def recover(reference, metadata, sample_count, modes, ratios, attacks, cache, config, runtime):
    """Apply the production rules and matcher using each authorized row's parameters.

    Feature/population descriptors come from the current inputs. Only effective
    estimator parameters come from a completed row; they never enter hp_runs.
    """
    if not config.get('stacking', {}).get('methods', {}).get('hyperparameter_optimization', True):
        return []
    models = runtime.classifier_catalog.enabled_stacking_prototypes(config=config)
    grid = select_configured_grid(
        [(True, models, {})],
        ratios,
        modes,
        False,
        config,
        build_plan=runtime.build_evaluation_plan,
        retain_ensemble=runtime.retain_stacking_classifier_plan,
        apply_only=runtime.apply_only_combination_rules,
        format_only_summary=runtime.format_only_summary_line,
        apply_skip=runtime.apply_skip_combination_rules,
        get_run=runtime.get_current_experiment_run,
        warn=lambda message: None,
    )
    tasks = runtime.build_feature_process_plan(
        grid.plan,
        metadata,
        sample_count,
        reference,
        config.get('execution', {}).get('execution_mode', 'combined_files'),
        runtime.get_current_experiment_run(config),
    )
    by_key = {}
    for task in tasks:
        key = runtime.build_resume_cache_key(
            task['execution_mode'],
            task['data_source_label'],
            task['experiment_mode'],
            task['augmentation_ratio'],
            attacks,
            task['feature_set'],
            task['classifier_name'],
            True,
        )
        by_key[key] = task
    recovered = {}
    for identity, row in cache.items():
        task = by_key.get(identity[:8])
        if task is None or canonical_cache.acceptance(row, config) not in ('verified', 'migrated', 'legacy_trusted'):
            continue
        model = models.get(task['classifier_name'])
        if model is None or type(model).__name__ != row.get('model'):
            continue
        recorded = dict(
            task, expected_model=row['model'], expected_parameters=scientific_parameters(row['hyperparameters'])
        )
        scoped = ResumeCache({identity: row})
        scoped.context_config = config
        scoped.conflicts = getattr(cache, 'conflicts', set())
        scoped.synthetic_namespace = getattr(cache, 'synthetic_namespace', False)
        match = runtime.feature_process_cache_result(recorded, scoped, attacks)
        if match is not None:
            recovered[canonical_cache.base_identity(match)] = match
    return list(recovered.values())


def include_completed(results, completed):
    """Export distinct completed configurations while preserving their metrics and provenance."""
    merged = {canonical_cache.base_identity(row): row for row in completed}
    merged.update({canonical_cache.base_identity(row): row for row in results})
    return list(merged.values())
