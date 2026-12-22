"""Single-pass report statistics for large descriptor inputs."""

import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Avoid accumulating an identifier column as a distribution of millions of classes.
MAX_CLASSES = 4096
MAX_LABEL_CHARACTERS = 1024 * 1024


def resolve_label(columns, requested_label="Label"):
    """Return a unique stripped header. Never infer targets from feature values or positions."""
    requested = (requested_label or "Label").strip().casefold() or "label"
    headers = [name.strip() for name in columns]
    exact = [name for name in headers if name.casefold() == requested]
    if not exact and requested == "label":
        # Respect common exact aliases, including CSV comment-prefixed headers.
        # Substring guesses such as "target_port" can leak a predictor into the labels.
        exact = [
            name
            for name in headers
            if name.casefold().removeprefix("#").strip() in {"label", "class", "category", "target", "y"}
        ]
    if len(exact) != 1:
        return None
    # pandas can turn duplicate Label,Label into Label,Label.1 before we see it.
    duplicate = re.compile(re.escape(exact[0]) + r"\.\d+", re.IGNORECASE)
    return None if any(duplicate.fullmatch(name) for name in headers) else exact[0]


def sampling_diagnostics(schema, record):
    """Attach the cleaning audit and explain unusable populations before any sampling passes."""
    cleaning = schema["cleaning"]
    record.update(cleaning=cleaning, population=cleaning["clean_rows"], label_column=schema["label"])
    if schema.get("target_issue"):
        return schema["target_issue"]
    if not cleaning["clean_rows"]:
        return (
            f"No usable rows out of {cleaning['input_rows']} "
            f"(missing={cleaning['removed_missing']}, infinite={cleaning['removed_infinite']}). "
            "Inspect cleaning.missing_by_column and cleaning.infinite_by_column"
        )
    return None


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
    missing: Counter[str] = Counter()
    infinite: Counter[str] = Counter()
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
            label = resolve_label(columns, requested_label)
            key = names[columns.index(label)] if label else None
        elif raw != columns:
            raise ValueError("Inconsistent column names in descriptor chunks")
        for name, dtype in zip(columns, chunk.dtypes):
            dtypes[name] = _merge_dtype(dtypes.get(name), dtype)

        total += len(chunk)
        cleaned = descriptor.preprocess_dataframe(chunk, remove_zero_variance=False)
        remaining = cleaned.attrs["preprocessing_metrics"]["nan_removal"]["rows_after_step"]
        nonmissing += remaining
        # Recompute column masks only for affected steps. Counts can overlap
        # within a step. Infinite counts exclude rows already lost to missing data.
        if schema is not None and remaining < len(chunk):
            missing.update({c: int(n) for c, n in zip(columns, chunk.isna().sum()) if n})
        if schema is not None and len(cleaned) < remaining:
            complete = chunk.dropna() if remaining < len(chunk) else chunk
            by_column = complete.select_dtypes(include="number").isin([np.inf, -np.inf]).sum()
            infinite.update({c: int(by_column[n]) for c, n in zip(columns, names) if by_column.get(n)})
            del complete

        clean_rows += len(cleaned)
        if len(cleaned):
            numeric = cleaned.select_dtypes(include="number")
            for name, value in numeric.min().items():
                minima[name] = min(minima.get(name, value), value)
            for name, value in numeric.max().items():
                maxima[name] = max(maxima.get(name, value), value)
            del numeric
            if key is not None and not overflow:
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
        schema["cleaning"] = {
            "input_rows": total,
            "clean_rows": clean_rows,
            "removed_missing": total - nonmissing,
            "removed_infinite": nonmissing - clean_rows,
            "missing_by_column": dict(missing),
            "infinite_by_column": dict(infinite),
            "all_missing_columns": [c for c in columns if total and missing[c] == total],
        }
        if label is None:
            schema["target_issue"] = (
                f"Missing or ambiguous class_column_name {requested_label!r}. "
                "Verify the header and set dataset_labels to the actual class column"
            )
    report_label = key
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
        "data_augmentation_samples": (
            descriptor.get_augmented_sample_count(filepath, None) if augmented is None else augmented
        ),
    }
    result = descriptor.aggregate_batch_dataset_info([info], filepath)
    if overflow:
        for field in ("Classes", "Class Distribution", "Labels List", "Number of Labels"):
            result[field] = "Unavailable (label cardinality or length limit exceeded)"
    return result
