"""Shared Random Forest estimator construction."""

import os
import zipfile
from typing import Any

import numpy as np
import psutil

from sklearn.ensemble import RandomForestClassifier

from utils.stacking.disk_forest import DiskForestTrees, append_tree
from classifiers._random_forest_prediction import predict_random_forest as predict_exact

__all__ = ["create", "from_stacking_config", "hpo_config", "predict_exact"]


def create(**params: Any) -> RandomForestClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return RandomForestClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> RandomForestClassifier:
    """Build the stacking prototype using its established defaults."""
    n_jobs = config.get("evaluation", {}).get("n_jobs", 1)
    random_state = config.get("evaluation", {}).get("random_state", 42)
    rf_params = config.get("models", {}).get("random_forest", {})
    return create(
        n_estimators=rf_params.get('n_estimators', 100),
        random_state=rf_params.get('random_state', random_state),
        n_jobs=n_jobs,
    )


def hpo_config(n_jobs: int) -> tuple[RandomForestClassifier, dict[str, list[Any]]]:
    """Return the original HPO prototype and ordered parameter grid."""
    return (
        create(random_state=42, n_jobs=n_jobs),
        {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None],
        },
    )


def get_random_forest_tree_memory(model: RandomForestClassifier) -> dict:
    """
    Summarize retained Random Forest tree memory.

    :param model: Fitted Random Forest classifier.
    :return: Completed-tree memory summary.
    """

    completed_trees = getattr(
        model, "estimators_", []
    )  # Read completed public estimator objects only after each fit returns.
    node_count = 0  # Accumulate retained fitted tree nodes.
    tree_nbytes = 0  # Accumulate actual exposed tree-array storage.
    for estimator in completed_trees:  # Visit each completed fitted tree.
        tree = estimator.tree_  # Read sklearn's fitted public tree attribute.
        node_count += int(tree.node_count)  # Accumulate actual retained nodes.
        for array in (
            tree.children_left,
            tree.children_right,
            tree.feature,
            tree.threshold,
            tree.impurity,
            tree.n_node_samples,
            tree.weighted_n_node_samples,
            tree.value,
        ):  # Visit exposed fitted tree arrays.
            tree_nbytes += int(np.asarray(array).nbytes)  # Sum actual array storage without copying.
    return {
        "completed_trees": len(completed_trees),
        "node_count": node_count,
        "tree_nbytes": tree_nbytes,
    }  # Return compact factual tree memory data.


def fit_sequential(
    model,
    X_train,
    y_train,
    options,
    progress,
    *,
    config,
    feature_set,
    classifier_name,
    augmentation_ratio,
    forest_dataset_file,
    raise_if_cancelled,
    get_array_nbytes,
    create_feature_process_temp_directory,
    cleanup_feature_process_directory,
    format_training_feature_set,
    write_memory_phase_event,
):
    """Grow exactly one tree at a time, optionally spilling trees to disk.

    Storage allocation, progress and event publication are supplied by the
    experiment owner; HPO uses the native forest fit without this lifecycle.
    """
    original_estimators = int(model.n_estimators)
    # Only switch storage for large augmented sequential forests; other fit paths remain unchanged.
    memory_cfg = (config or {}).get("stacking", {}).get("memory_management", {})
    disk_threshold = int(memory_cfg.get("disk_forest_min_train_nbytes", 1073741824))
    original_seed = model.random_state
    use_disk = (
        forest_dataset_file is not None
        and augmentation_ratio is not None
        and model.n_jobs == 1
        and isinstance(original_seed, (int, np.integer))
        and getattr(X_train, "dtype", None) == np.dtype(np.float32)
        and disk_threshold >= 0
        and get_array_nbytes(X_train) >= disk_threshold
    )
    forest_directory = None
    archive = None
    total_nodes = total_bytes = 0
    try:  # Restore public estimator parameters after successful or failed tree growth.
        if use_disk:
            forest_directory = create_feature_process_temp_directory(forest_dataset_file, config=config)
            archive_path = os.path.join(forest_directory, "trees.zip")
            archive = zipfile.ZipFile(
                archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
            )
            # Each sklearn one-tree fit consumes exactly the next tree seed from this RNG.
            tree_rng = np.random.RandomState(int(original_seed))
            print(f"[MEMORY] Disk-backed Random Forest enabled: {archive_path}")
        with progress:  # Scope tree progress to the complete forest fit.
            for tree_count in range(
                1, original_estimators + 1
            ):  # Grow deterministic sklearn tree prefixes sequentially.
                raise_if_cancelled()  # Honor cancellation between completed trees.
                if use_disk:
                    model.set_params(n_estimators=1, warm_start=False, random_state=tree_rng)
                else:
                    model.set_params(
                        n_estimators=tree_count, warm_start=tree_count > 1
                    )  # Preserve sklearn's documented random-state skip for prior trees.
                model.fit(X_train, y_train, **options)  # Fit exactly one additional sklearn tree.
                tree_memory = get_random_forest_tree_memory(model)  # Measure completed tree arrays.
                if use_disk:
                    if len(model.estimators_) != 1:
                        raise RuntimeError("Expected exactly one fitted tree")
                    total_nodes += tree_memory["node_count"]
                    total_bytes += tree_memory["tree_nbytes"]
                    append_tree(archive, tree_count - 1, model.estimators_[0])
                    model.estimators_.clear()  # Release the tree before fitting the next one.
                    tree_memory = {"completed_trees": tree_count, "node_count": total_nodes, "tree_nbytes": total_bytes}
                process_memory = psutil.Process(
                    os.getpid()
                ).memory_info()  # Read current process memory after tree retention.
                system_memory = psutil.virtual_memory()  # Read current system RAM state.
                try:  # Preserve tree fitting when platform swap statistics are unavailable.
                    swap_memory = psutil.swap_memory()  # Read current system swap state.
                    swap_used_label = f"{swap_memory.used / (1024 ** 3):.2f} GiB"  # Format available swap usage.
                except (OSError, PermissionError):  # Tolerate restricted platform memory access.
                    swap_used_label = "unavailable"  # Report unavailable swap usage without failing training.
                print(
                    f"[RANDOM FOREST] Feature Set: {format_training_feature_set(feature_set)} | Trees:"
                    f" {tree_memory['completed_trees']}/{original_estimators} | Nodes: {tree_memory['node_count']:,} |"
                    f" Tree Storage: {tree_memory['tree_nbytes'] / (1024 ** 3):.2f} GiB | Storage:"
                    f" {'disk' if use_disk else 'RAM'} | RSS: {process_memory.rss / (1024 ** 3):.2f} GiB | VMS:"
                    f" {process_memory.vms / (1024 ** 3):.2f} GiB | RAM Available:"
                    f" {system_memory.available / (1024 ** 3):.2f} GiB | Swap Used: {swap_used_label}"
                )  # Report retained-tree and process memory after each completed tree.
                write_memory_phase_event(
                    "random_forest_tree_completed",
                    config=config,
                    feature_set_name=feature_set,
                    classifier_name=classifier_name,
                    tree_count=tree_memory["completed_trees"],
                    tree_total=original_estimators,
                    cumulative_node_count=tree_memory["node_count"],
                    retained_tree_nbytes=0 if use_disk else tree_memory["tree_nbytes"],
                    disk_tree_uncompressed_nbytes=tree_memory["tree_nbytes"] if use_disk else 0,
                    tree_storage="disk" if use_disk else "ram",
                    event_outcome="completed",
                )  # Publish tree-retention memory evidence through existing watcher.
                progress.report_unit(tree_count)  # Publish exact completed tree progress.
        if use_disk:
            assert archive is not None
            archive.close()
            archive = None
            model.estimators_ = DiskForestTrees(archive_path, original_estimators, owned_directory=forest_directory)
            forest_directory = None  # Ownership transferred to the fitted estimator.
        return model  # Return the fully fitted forest.
    finally:  # Restore configured public parameters without discarding fitted trees.
        if archive is not None:
            archive.close()
        if forest_directory is not None:
            cleanup_feature_process_directory(forest_directory)
        model.set_params(
            n_estimators=original_estimators, warm_start=False, random_state=original_seed
        )  # Preserve persisted estimator parameter identity.


def from_automl_params(
    clean_params: dict[str, Any],
    config: dict[str, Any],
    automl_random_state: int,
    n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    return create(random_state=automl_random_state, n_jobs=n_jobs, **clean_params)  # Create RF instance
