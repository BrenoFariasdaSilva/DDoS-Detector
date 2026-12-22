"""Single-pass report statistics for large descriptor inputs."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Avoid accumulating an identifier column as a distribution of millions of classes.
MAX_CLASSES = 4096
MAX_LABEL_CHARACTERS = 1024 * 1024


def _rows(before, after):
    return {
        "rows_before_step": before,
        "rows_after_step": after,
        "removed_rows_step": before - after,
        "removed_rows_step_proportion": round((before - after) / before, 6) if before else 0.0,
    }


def _merge_dtype(previous, current):
    """Promote integers to floats and retain mixed columns as objects."""
    if previous is None or previous == current:
        return current
    if previous.kind in "iuf" and current.kind in "iuf":
        return np.promote_types(previous, current)
    return np.dtype("object")


def stream_statistics(chunks, filepath, low_memory, descriptor, requested_label="Label", schema=None, augmented=None):
    """Reduce already parsed chunks, retaining only per-column and bounded class state.

    The reader handles low_memory. Report class counts are computed after row
    cleaning and before constant numeric feature removal, so a single-class
    numeric target remains identifiable. The optional schema describes the raw
    columns used by subsequent sampling scans.
    """
    total = nonmissing = clean_rows = 0
    columns = None
    counts: Counter[Any] = Counter()
    label_chars = 0
    overflow = False
    dtypes: dict[str, Any] = {}
    minima: dict[str, Any] = {}
    maxima: dict[str, Any] = {}
    for chunk in chunks:
        raw = list(chunk.columns.str.strip())
        if columns is None:
            columns = raw
            names = descriptor.sanitize_feature_names(columns)
            if len(set(names)) != len(names):
                raise ValueError("Ambiguous descriptor columns after sanitization")
            requested = (requested_label or "").strip().casefold()
            label = next((name for name in columns if name.casefold() == requested), None)
            if label is None and requested in ("", "label"):
                label = descriptor.detect_label_column(columns) or None
            # Preserve the report's last categorical column fallback separately
            # from explicit class detection used for embedding validation.
            candidate = label or columns[-1]
            key = names[columns.index(candidate)]
        elif raw != columns:
            raise ValueError("Inconsistent column names in descriptor chunks")
        for name, dtype in zip(columns, chunk.dtypes):
            dtypes[name] = _merge_dtype(dtypes.get(name), dtype)

        total += len(chunk)
        cleaned = descriptor.preprocess_dataframe(chunk, remove_zero_variance=False)
        nonmissing += cleaned.attrs["preprocessing_metrics"]["nan_removal"]["rows_after_step"]
        clean_rows += len(cleaned)
        if len(cleaned):
            numeric = cleaned.select_dtypes(include="number")
            for name, value in numeric.min().items():
                minima[name] = min(minima.get(name, value), value)
            for name, value in numeric.max().items():
                maxima[name] = max(maxima.get(name, value), value)
            del numeric
            if not overflow:
                for value, number in cleaned[key].value_counts().items():
                    if number == 0:
                        continue
                    if value not in counts:
                        label_chars += len(str(value))
                        if len(counts) >= MAX_CLASSES or label_chars > MAX_LABEL_CHARACTERS:
                            overflow = True
                            counts.clear()
                            break
                    counts[value] += int(number)
        del chunk, cleaned

    if columns is None:
        return None

    if schema is not None:
        schema.update(
            numeric=[name for name in columns if dtypes[name].kind in "iuf"],
            label=label,
            classes=list(counts) if label and not overflow else [],
            too_many_classes=bool(label and overflow),
        )
    report_label = key if label or dtypes[candidate].kind not in "iuf" else None
    if schema is not None and label is None and report_label is not None:
        schema["ambiguous_label"] = True
    if report_label is None:
        counts.clear()
        overflow = False
    # Min/max across the complete file distinguishes global constants from
    # columns that are constant only within each individual chunk.
    features = pd.DataFrame(
        {
            name: pd.Series(dtype=dtypes[col])
            for col, name in zip(columns, names)
            if name == report_label
            or dtypes[col].kind not in "iuf"
            or name not in minima
            or minima[name] != maxima[name]
        }
    )
    _, width, floats, ints, cats, other, categorical = descriptor.summarize_features(features)
    predictors = features.drop(columns=[report_label], errors="ignore")
    numeric = predictors.select_dtypes(include="number")
    encoded = predictors.shape[1] - numeric.shape[1]
    cast = int((~numeric.dtypes.isin([np.dtype("float64"), np.dtype("int64")])).sum())
    removed = len(columns) - width
    fraction = round(removed / len(columns), 6)
    metrics = {
        "nan_removal": _rows(total, nonmissing),
        "infinite_removal": _rows(nonmissing, clean_rows),
        "nan_inf": _rows(total, clean_rows),
        "zero_variance": {
            "features_before_step": len(columns),
            "features_after_step": width,
            "removed_features_step": removed,
            "removed_features_step_proportion": fraction,
        },
        "final": dict(_rows(total, clean_rows), features_before_step=len(columns), features_after_step=width),
    }
    path = Path(filepath)
    info = {
        "Dataset Name": path.name,
        "Size (GB)": f"{path.stat().st_size / 2**30:.3f}" if path.is_file() else "N/A",
        "original_num_rows": total,
        "rows_after_nan_removal": nonmissing,
        "removed_rows_nan": total - nonmissing,
        "rows_after_inf_removal": clean_rows,
        "removed_rows_inf": nonmissing - clean_rows,
        "rows_after_nan_inf_removal": clean_rows,
        "removed_rows_nan_inf": total - clean_rows,
        "rows_after_preprocessing": clean_rows,
        "original_num_features": len(columns),
        "features_after_zero_variance_removal": width,
        "removed_zero_variance_features": removed,
        "removed_zero_variance_features_proportion": fraction,
        "features_after_preprocessing": width,
        "features_transformed_for_experiment": cast + encoded,
        "features_transformed_for_experiment_proportion": round((cast + encoded) / width, 6) if width else 0.0,
        "features_cast_to_float64_int64": cast,
        "features_encoded_categorical": encoded,
        "preprocessing_metrics": metrics,
        "Feature Types": (
            f"{floats} numeric (float64), {ints} integer (int64), {cats} categorical"
            f" (object/category/bool/string), {other} other"
        ),
        "Categorical Features (object/string)": categorical,
        "_raw_class_counts": counts,
        "_raw_labels_list": list(counts) if label else [],
        "data_augmentation_samples": descriptor.get_augmented_sample_count(filepath, None)
        if augmented is None
        else augmented,
    }
    result = descriptor.aggregate_batch_dataset_info([info], filepath)
    if overflow:
        for field in ("Classes", "Class Distribution", "Labels List", "Number of Labels"):
            result[field] = "Unavailable (label cardinality or length limit exceeded)"
    return result
