"""Scientific domains shared by classification analytics."""

import pandas as pd
import numpy as np


BOUNDED = {
    "weighted_f1_score",
    "macro_f1_score",
    "f1_score",
    "f1",
    "accuracy",
    "precision",
    "recall",
    "weighted_precision",
    "weighted_recall",
    "fpr",
    "fnr",
    "roc_auc_score",
    "explained_variance_ratio",
    "extra_trees_importance",
    "best_cv_f1_score",
    "test_f1_score",
    "cv_f1_score",
    "test_accuracy",
    "cv_accuracy",
    "test_precision",
    "test_recall",
    "test_fpr",
    "test_fnr",
    "macro_precision",
    "macro_recall",
    "balanced_accuracy",
    "false_positive_rate",
    "false_negative_rate",
    "roc_auc",
    "average_precision",
    "best_f1_final",
    "best_observed_f1",
    "fitness_f1",
    "jaccard",
    "eta_squared",
}
COUNTS = {
    "support",
    "n_features",
    "n_components",
    "n_samples_train",
    "n_samples_test",
    "number_of_samples",
    "number_of_features",
    "number_of_labels",
    "importance_rank",
    "generation",
    "experiment_run",
    "run_index",
    "selected_count",
    "population_count",
    "requested_masks",
    "computed_unique_masks",
    "recovered_mask_requests",
    "completed_mask_requests",
    "expected_folds",
    "valid_folds",
    "generated_num_samples",
    "output_rows",
    "input_rows_after_cleaning",
    "output_size_bytes",
    "source_size_bytes",
}


def valid_metric(values, *, counts=False):
    """Return numeric values and a mask for finite bounded metrics or counts."""
    data = pd.to_numeric(values, errors="coerce")
    valid = (
        np.isfinite(data)
        & (data >= 0)
        & ~values.map(lambda value: isinstance(value, (bool, np.bool_)))
    )
    valid &= (data % 1 == 0) if counts else (data <= 1)
    return data, valid


def metric_number(name, value):
    """Apply known persisted metric domains; unknown fields are finite-only."""
    from Dashboards.analytics import finite_number

    if isinstance(value, (bool, np.bool_)):
        return None
    number = finite_number(value)
    if number is None:
        return None
    name = name.casefold().replace("-", "_").replace(" ", "_")
    if name in BOUNDED and not 0 <= number <= 1:
        return None
    if name in COUNTS and (number < 0 or not number.is_integer()):
        return None
    if (
        name.endswith(("_time_s", "_seconds", "duration_s"))
        or name in {"elapsed_run_time", "elapsed_time_s"}
    ) and number < 0:
        return None
    if (
        name in {"matthews_corrcoef", "cohen_kappa", "pearson", "spearman"}
        and not -1 <= number <= 1
    ):
        return None
    return number
