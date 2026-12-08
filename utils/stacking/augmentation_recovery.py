"""Restore a fully cached synthetic-ratio slice without opening its source data."""

from collections.abc import Callable
from typing import Any

from utils.stacking.grid_planning import GridPlan


def restore_cached_ratio_group(
    feature_mode_name: str,
    hyperparameters_enabled: bool,
    augmentation_ratio: float,
    evaluation_plan: GridPlan,
    orchestration_cache: dict,
    grid_progress: dict,
    total_steps: int,
    execution_mode: str,
    attack_types: Any,
    *,
    recover: Callable[..., tuple[bool, int]],
) -> dict:
    """Restore one complete ratio group and advance progress only after validation."""
    cached_group_results: dict[Any, Any] = {}  # Accumulate current canonical cached feature group.
    current_combination = grid_progress["current_combination"]  # Read next canonical global progress index.
    classifiers = [
        item[3]
        for item in evaluation_plan
        if item[0] == feature_mode_name and item[1] == hyperparameters_enabled and item[2] == augmentation_ratio
    ]  # Preserve classifier order from canonical plan.
    source_suffix = "_CombinedFiles" if execution_mode == "combined_files" else ""
    for classifier_name in classifiers:  # Recover every cached classifier in current canonical group.
        recovered, current_combination = recover(
            orchestration_cache,
            execution_mode,
            f"TrainingAugmented@{int(augmentation_ratio * 100)}%{source_suffix}",
            "original_training_augmented_training",
            augmentation_ratio,
            attack_types,
            feature_mode_name,
            classifier_name,
            cached_group_results,
            current_combination,
            total_steps,
            grid_progress["progress_bar"],
            hyperparameters_enabled=hyperparameters_enabled,
        )  # Reuse production cache recovery, progress, and notification flow.
        if not recovered:  # Reject cache drift after complete-ratio preflight.
            raise RuntimeError(
                f"Fully cached ratio {augmentation_ratio} lost combination {feature_mode_name} / {classifier_name}"
            )  # Preserve cache and plan consistency.
    grid_progress["current_combination"] = current_combination  # Advance shared progress after cached group recovery.
    return cached_group_results
