"""The immutable on-disk contract for Stacking result caches."""

import csv
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from typing import Final

CACHE_COLUMNS: Final = (
    "experiment_id",
    "experiment_run",
    "experiment_mode",
    "execution_mode",
    "data_source",
    "dataset",
    "attack_types_combined",
    "augmentation_ratio",
    "feature_selection_enabled",
    "hyperparameters_enabled",
    "data_augmentation_enabled",
    "hyperparameter_mode",
    "feature_set",
    "classifier_type",
    "model_name",
    "model",
    "exported_model_filename",
    "n_features",
    "n_samples_train",
    "n_samples_test",
    "accuracy",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1_score",
    "macro_f1_score",
    "per_class_f1_scores",
    "fpr",
    "fnr",
    "elapsed_time_s",
    "preprocessing_time_s",
    "feature_selection_time_s",
    "hyperparameter_optimization_time_s",
    "training_time_s",
    "inference_time_s",
    "cv_method",
    "rfe_ranking",
    "hyperparameters",
    "features_list",
    "Hardware",
    "cache_schema_version",
)
CACHE_SCHEMA_VERSION: Final = 2


class UnsupportedCacheSchemaError(ValueError):
    """A cache with a different format must be left intact."""


class InvalidCacheRecordError(ValueError):
    """A completed row cannot be safely interpreted or discarded."""


def cache_columns(config: dict) -> tuple[str, ...]:
    """Resolve the fixed schema and reject a conflicting configured override."""
    settings = config.get("stacking", {})
    if "cache_results_csv_columns" in settings:
        configured = settings["cache_results_csv_columns"]
        if not isinstance(configured, (list, tuple)) or tuple(configured) != CACHE_COLUMNS:
            raise UnsupportedCacheSchemaError("stacking.cache_results_csv_columns must match the fixed cache schema")
    return CACHE_COLUMNS


def parse_cache_flag(value: object) -> bool | None:
    """Decode an explicit boolean or exact numeric 0/1 without changing its stored form."""
    flag = str(value).strip().casefold()
    if flag in ("true", "false"):
        return flag == "true"
    try:
        numeric = Decimal(flag)
    except InvalidOperation:
        return None
    return numeric == 1 if numeric.is_finite() and numeric in (0, 1) else None


def validate_header(columns, source):
    """Require exact names, order, case and field count."""
    if tuple(columns) != CACHE_COLUMNS:
        raise UnsupportedCacheSchemaError(
            f"Unsupported Stacking cache header in {source}: expected the exact 40 columns in canonical order, "
            f"found {list(columns)!r}"
        )


def read_csv_rows(stream: Iterator[str], source: str) -> Iterator[list[str]]:
    """Read complete CSV records after checking the authoritative header."""
    reader = csv.reader(stream, strict=True)
    try:
        header = next(reader, [])
    except csv.Error as exc:
        raise UnsupportedCacheSchemaError(f"Malformed Stacking cache header in {source}: {exc}") from exc
    validate_header(header, source)
    has_records = False
    while True:
        try:
            row = next(reader, None)
        except csv.Error as exc:
            error = InvalidCacheRecordError if has_records else ValueError
            raise error(f"Malformed Stacking cache record in {source}, line {reader.line_num}: {exc}") from exc
        if row is None:
            return
        if not row:
            continue
        if len(row) != len(CACHE_COLUMNS):
            error = InvalidCacheRecordError if has_records or len(row) > len(CACHE_COLUMNS) else ValueError
            raise error(
                f"Malformed Stacking cache record in {source}, line {reader.line_num}: "
                f"expected 40 fields, found {len(row)}"
            )
        try:
            version = Decimal(row[-1])
        except InvalidOperation:
            version = None
        if version is None or not version.is_finite() or version != CACHE_SCHEMA_VERSION:
            raise UnsupportedCacheSchemaError(
                f"Unsupported cache_schema_version in {source}, line {reader.line_num}: {row[-1]!r}"
            )
        has_records = True
        yield row
