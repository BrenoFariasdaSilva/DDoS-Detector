"""Stacking evaluation metrics and result column normalization; retain legacy metric semantics.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""

from typing import Any, cast


def compute_fpr_fnr(y_test, y_pred, *, confusion_matrix, np):
    """
    Computes the False Positive Rate and False Negative Rate from predictions.

    :param y_test: True target labels
    :param y_pred: Predicted target labels
    :return: Tuple (fpr, fnr) computed for binary or multiclass predictions
    """

    y_test_arr = np.asarray(y_test)  # Normalize true labels to numpy array for deterministic metric computation
    y_pred_arr = np.asarray(y_pred)  # Normalize predicted labels to numpy array for deterministic metric computation
    # Resolve unique labels from true labels to branch binary versus multiclass logic
    unique_labels = np.unique(y_test_arr)
    if len(unique_labels) == 2:  # Verify binary classification case for classic confusion-matrix decomposition
        tn, fp, fn, tp = confusion_matrix(y_test_arr, y_pred_arr).ravel()  # Extract binary confusion matrix components
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # Calculate binary False Positive Rate with zero-division guard
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # Calculate binary False Negative Rate with zero-division guard
    else:  # Handle multiclass classification with one-vs-rest aggregation
        # Build deterministic label universe including unseen predictions
        labels_union = np.unique(np.concatenate((y_test_arr, y_pred_arr)))
        # Build multiclass confusion matrix over full label universe
        cm = confusion_matrix(y_test_arr, y_pred_arr, labels=labels_union)
        tp = np.diag(cm).astype(float)  # Extract per-class true positives from confusion matrix diagonal
        # Compute per-class false positives from predicted-column totals
        fp = (cm.sum(axis=0) - np.diag(cm)).astype(float)
        fn = (cm.sum(axis=1) - np.diag(cm)).astype(float)  # Compute per-class false negatives from true-row totals
        # Compute per-class true negatives using one-vs-rest decomposition
        tn = (cm.sum() - (tp + fp + fn)).astype(float)
        # Compute per-class FPR with safe division
        fpr_per_class = np.divide(fp, fp + tn, out=np.zeros_like(fp, dtype=float), where=(fp + tn) > 0)
        # Compute per-class FNR with safe division
        fnr_per_class = np.divide(fn, fn + tp, out=np.zeros_like(fn, dtype=float), where=(fn + tp) > 0)
        support = cm.sum(axis=1).astype(float)  # Use per-class true-label support for weighted aggregation
        support_sum = float(support.sum())  # Compute total support to guard weighted averaging
        if support_sum > 0.0:  # Verify weighted averaging denominator is valid
            # Aggregate multiclass FPR as support-weighted one-vs-rest mean
            fpr = float(np.average(fpr_per_class, weights=support))
            # Aggregate multiclass FNR as support-weighted one-vs-rest mean
            fnr = float(np.average(fnr_per_class, weights=support))
        else:  # Handle degenerate empty-support case defensively
            fpr = 0.0  # Default multiclass FPR to zero when support is unavailable
            fnr = 0.0  # Default multiclass FNR to zero when support is unavailable
    return (fpr, fnr)  # Return the FPR and FNR tuple


def compute_classification_metrics(
    y_true,
    y_pred,
    class_labels,
    *,
    accuracy_score,
    compute_fpr_fnr,
    f1_score,
    json,
    normalize_metadata_for_json,
    np,
    precision_score,
    recall_score,
):
    """
    Compute canonical classification metrics from one prediction vector.

    :param y_true: Exact true labels used for evaluation.
    :param y_pred: Exact predicted labels produced by the classifier.
    :param class_labels: Original labels in fitted LabelEncoder order, or None when unavailable.
    :return: Accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR, macro F1, and per-class F1 JSON.
    """

    y_true_array = np.asarray(y_true)  # Normalize exact evaluated labels without changing their values.
    y_pred_array = np.asarray(y_pred)  # Normalize exact predictions without recomputation.
    if class_labels is None:  # Preserve encoded labels explicitly when no validated original-label mapping exists.
        # Build deterministic evaluated encoded-label order.
        metric_labels = np.unique(np.concatenate((y_true_array, y_pred_array)))
        # Preserve exact encoded label values in JSON-compatible form.
        serialized_labels = [normalize_metadata_for_json(value) for value in metric_labels.tolist()]
    else:  # Use fitted LabelEncoder ordering when caller provides its validated mapping.
        # Preserve original labels in encoder order.
        serialized_labels = [normalize_metadata_for_json(value) for value in np.asarray(class_labels).tolist()]
        metric_labels = np.arange(len(serialized_labels))  # Match LabelEncoder integer output positions.
        # Resolve every evaluated encoded value.
        observed_labels = set(np.unique(np.concatenate((y_true_array, y_pred_array))).tolist())
        # Reject an incompatible mapping instead of guessing labels.
        if not observed_labels.issubset(set(metric_labels.tolist())):
            # Surface invalid label metadata.
            raise ValueError(
                "Classification metrics lack mappings for encoded labels:"
                f" {sorted(observed_labels - set(metric_labels.tolist()))}"
            )
    # Compute one F1 score per deterministic class position.
    per_class_scores = f1_score(
        y_true_array, y_pred_array, labels=metric_labels, average=None, zero_division=cast(Any, 0)
    )
    # Serialize deterministic CSV-safe per-class metrics.
    per_class_json = json.dumps(
        [{"class_label": label, "f1_score": float(score)} for label, score in zip(serialized_labels, per_class_scores)],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    # Preserve binary and support-weighted multiclass error-rate semantics.
    fpr, fnr = compute_fpr_fnr(y_true_array, y_pred_array)
    # Return canonical metrics from the same evaluated vectors.
    return (
        accuracy_score(y_true_array, y_pred_array),
        precision_score(y_true_array, y_pred_array, average="weighted", zero_division=cast(Any, 0)),
        recall_score(y_true_array, y_pred_array, average="weighted", zero_division=cast(Any, 0)),
        f1_score(y_true_array, y_pred_array, average="weighted", zero_division=cast(Any, 0)),
        fpr,
        fnr,
        f1_score(y_true_array, y_pred_array, average="macro", zero_division=cast(Any, 0)),
        per_class_json,
    )


def extract_class_metrics(
    y_true,
    y_pred,
    *,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
):
    """
    Extract per-class and global classification metrics without recomputing predictions.

    :param y_true: True labels (array-like)
    :param y_pred: Predicted labels (array-like)
    :return: dict with structure specified by requirements
    """

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=cast(Any, 0))  # Generate report dict

    if not isinstance(report, dict):  # Ensure report has mapping semantics
        raise TypeError("classification_report did not return a dict as expected")  # Defensive type verification

    per_class = {}  # Prepare per-class metrics mapping
    for k, v in report.items():  # Iterate over report items (class labels and metrics)

        if k in ("accuracy", "macro avg", "weighted avg", "micro avg"):  # Skip aggregate keys
            continue  # Move to next item

        per_class[k] = {  # Populate per-class metric dict converting values to float
            "precision": float(v.get("precision", 0.0)),
            "recall": float(v.get("recall", 0.0)),
            "f1": float(v.get("f1-score", v.get("f1", 0.0))),
        }

    global_metrics = {  # Compute deterministic global metrics
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=cast(Any, 0))),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=cast(Any, 0))),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=cast(Any, 0))),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=cast(Any, 0))),
    }

    return {"per_class": per_class, "global": global_metrics}  # Return structured metrics


def normalize_stacking_metric_columns(df):
    """
    Migrate legacy stacking metric columns into the canonical schema.

    :param df: Stacking result DataFrame using current or legacy metric names.
    :return: DataFrame containing canonical metrics without obsolete aggregate columns.
    """

    normalized_df = df.copy()  # Preserve caller-owned DataFrames.
    normalized_df.columns = normalized_df.columns.str.strip()  # Normalize headers before legacy metric detection.
    duplicate_mask = normalized_df.columns.duplicated()  # Locate duplicate normalized headers.
    normalized_df = normalized_df.loc[:, ~duplicate_mask]  # Preserve the first occurrence of each header.
    legacy_metrics = (  # Define read-boundary aliases for historical weighted metrics.
        ("weighted_precision", "precision"),  # Map historical weighted precision.
        ("weighted_recall", "recall"),  # Map historical weighted recall.
        ("weighted_f1_score", "f1_score"),  # Map historical weighted F1.
    )  # Finish the fixed legacy metric mapping.
    for canonical_column, legacy_column in legacy_metrics:  # Process each compatibility alias once.
        if legacy_column not in normalized_df.columns:  # Leave current-only schemas unchanged.
            continue  # Move to the next compatibility alias.
        if canonical_column not in normalized_df.columns:  # Populate a missing canonical column from legacy storage.
            # Preserve historical numeric values exactly.
            normalized_df[canonical_column] = normalized_df[legacy_column]
        else:  # Fill only missing canonical values when both columns exist.
            canonical_values = normalized_df[canonical_column]  # Read canonical values once.
            legacy_values = normalized_df[legacy_column]  # Read historical values once.
            canonical_blank = canonical_values.map(  # Locate blank canonical strings.
                lambda value: isinstance(value, str) and not value.strip()  # Treat whitespace-only strings as empty.
            )  # Finish blank canonical detection.
            legacy_blank = legacy_values.map(  # Locate blank historical strings.
                lambda value: isinstance(value, str) and not value.strip()  # Reject whitespace-only aliases.
            )  # Finish blank historical detection.
            canonical_missing = canonical_values.isna() | canonical_blank  # Combine null and blank canonical cells.
            fill_mask = canonical_missing & legacy_values.notna() & ~legacy_blank  # Select safe legacy fills.
            normalized_df.loc[fill_mask, canonical_column] = legacy_values.loc[fill_mask]  # Copy legacy values exactly.
    for column in ("macro_f1_score", "per_class_f1_scores"):  # Add unavailable historical metrics as empty cells.
        if column not in normalized_df.columns:  # Preserve populated canonical columns on repeated migration.
            normalized_df[column] = None  # Serialize unavailable historical values as empty CSV cells.
    obsolete_columns = ["precision", "recall", "f1_score"]  # Identify obsolete persisted aggregate columns.
    normalized_df = normalized_df.drop(columns=obsolete_columns, errors="ignore")  # Remove migrated aliases.
    return normalized_df  # Return idempotent canonical metric storage.
