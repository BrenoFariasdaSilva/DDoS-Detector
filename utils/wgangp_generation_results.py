"""Validation and atomic CSV publication for completed WGAN-GP generation results."""

import csv
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Union

from utils.filesystem_sync import flush_and_sync


def count_persisted_output_rows(out_file: Union[str, Path]) -> int:
    """
    Count and validate the records in a fully published augmented CSV file.

    :param out_file: Path to the augmented CSV file.
    :return: Number of valid data records persisted on disk.
    """

    out_path = Path(out_file)  # Resolve the CSV produced by the generation step.
    previous_field_limit = csv.field_size_limit()  # Preserve the process-wide parser setting for other CSV users.
    reader = None  # Retain the physical line number if the CSV parser reports a malformed field.
    row_total = 0  # Count data records rather than physical lines, which may contain quoted newlines.
    try:  # Parse the persisted output and reject incomplete or malformed rows.
        csv.field_size_limit(
            max(previous_field_limit, 8 * 1024 * 1024)
        )  # Accommodate legitimate large metadata cells while bounding malformed fields.
        with out_path.open(
            "r", newline="", encoding="utf-8"
        ) as file_obj:  # Preserve quoted CSV newlines during record parsing.
            reader = csv.reader(file_obj)  # Use a quote-aware reader rather than a physical newline counter.
            header = next(reader, None)  # Read the declared output schema before iterating over records.
            if not header or any(not column for column in header):  # Reject a missing or malformed CSV header.
                raise ValueError(
                    f"Augmented CSV {out_path} does not contain a valid header"
                )  # Prevent false success for incomplete output.
            expected_fields = len(header)  # Require every data record to match the published schema.
            for row in reader:  # Validate every persisted synthetic record, including the final row.
                if len(row) != expected_fields:  # Identify a truncated, partially published, or malformed record.
                    raise ValueError(
                        f"Malformed augmented CSV {out_path} at physical line {reader.line_num}: expected"
                        f" {expected_fields} fields, found {len(row)}"
                    )  # Explain inconsistent record width.
                row_total += 1  # Count a successfully parsed data record.
    except csv.Error as error:  # Supply the file location and parser context missing from low-level exceptions.
        physical_line = reader.line_num if reader is not None else 0  # Identify where CSV parsing failed.
        raise ValueError(
            f"Malformed augmented CSV {out_path} near physical line {physical_line}: {error}"
        ) from error  # Preserve the original parser error for diagnosis.
    finally:  # Do not permanently modify parsing limits used by other repository components.
        csv.field_size_limit(previous_field_limit)  # Restore the original global CSV field-size limit.

    if row_total <= 0:  # Verify persisted augmented data rows exist.
        raise ValueError(
            f"Augmented CSV {out_path} does not contain persisted data rows"
        )  # Reject empty generated outputs.
    return row_total  # Return the validated number of synthetic records.


def validate_augmentation_sample_totals(
    args: Any, persisted_total_rows: int, *, convert: Callable[[Any, float], float]
) -> None:
    """
    Validate generated output rows before result persistence.

    :param args: Runtime arguments namespace carrying augmentation count attributes.
    :param persisted_total_rows: Data-row count read from the persisted augmented CSV.
    :return: None.
    """

    original_rows = int(convert(getattr(args, "_last_original_num_samples", 0), 0.0))  # Read source row count from args
    generated_rows = int(
        convert(getattr(args, "_last_generated_num_samples", 0), 0.0)
    )  # Read synthetic row count from args
    conceptual_total_rows = original_rows + generated_rows  # Calculate conceptual source plus generated population

    if original_rows < 0 or generated_rows < 0:  # Verify row counts are non-negative
        raise ValueError("Augmentation row counts must be non-negative")  # Raise before writing an invalid result row

    if persisted_total_rows != generated_rows:  # Verify persisted output count matches generated rows
        raise ValueError(  # Raise error
            f"Generated CSV row count {persisted_total_rows} does not equal generated {generated_rows}"  # Format error
        )  # Finish error

    args._last_total_num_samples_after_augmentation = int(conceptual_total_rows)  # Store total


def validate_completed_generation_row(
    row_runtime: Dict, results_cols_cfg: list, *, convert: Callable[[Any, float], float]
) -> None:
    """
    Validate required completed generation result fields.

    :param row_runtime: Runtime row values keyed by schema column.
    :param results_cols_cfg: Ordered CSV schema columns.
    :return: None.
    """

    # Resuming a completed checkpoint performs no new epoch; epoch_time_s is then
    # legitimately unknown, and should be blank rather than blocking persistence.
    required_fields = [
        "original_file",
        "generated_file",
        "original_num_samples",
        "generated_num_samples",
        "total_num_samples_after_augmentation",
        "generated_ratio",
        "epoch",
        "generated_time_s",
        "testing_time_s",
    ]
    missing_schema = [
        field for field in required_fields if field not in results_cols_cfg
    ]  # Find required fields absent from schema
    if missing_schema:  # Verify required fields are present in configured schema
        raise ValueError(
            f"Results CSV schema is missing required fields: {missing_schema}"
        )  # Raise before any row write
    missing_values = [
        field for field in required_fields if row_runtime.get(field) in (None, "")
    ]  # Find required fields without values
    if missing_values:  # Verify successful result fields have real values
        raise ValueError(
            f"Completed generation row is missing required values: {missing_values}"
        )  # Raise before any row write

    original_value = int(convert(row_runtime.get("original_num_samples"), 0.0))  # Convert source row count to integer
    generated_value = int(
        convert(row_runtime.get("generated_num_samples"), 0.0)
    )  # Convert synthetic row count to integer
    total_value = int(convert(row_runtime.get("total_num_samples_after_augmentation"), 0.0))  # Convert total
    ratio_value = convert(row_runtime.get("generated_ratio"), 0.0)  # Convert generated ratio to float
    completed_epoch_value = convert(row_runtime.get("epoch"), 0.0)  # Convert completed epoch to numeric value
    epoch_time_value = convert(
        row_runtime.get("epoch_time_s"), 0.0
    )  # Convert completed epoch duration to numeric seconds
    metric_fields = [
        "critic_loss",
        "generator_loss",
        "gp",
        "D_real",
        "D_fake",
        "wasserstein",
    ]  # Define WGAN-GP metric fields
    metric_present = any(
        row_runtime.get(field) not in (None, "") for field in metric_fields
    )  # Detect whether any final metric value is available
    missing_metrics = (
        [field for field in metric_fields if row_runtime.get(field) in (None, "")] if metric_present else []
    )  # Find missing metrics only when metric history exists

    if original_value < 0 or generated_value < 0:  # Verify row counts are non-negative
        raise ValueError("Completed generation row has negative sample counts")  # Raise before any row write
    if total_value != original_value + generated_value:  # Verify total
        raise ValueError(
            "Completed generation row violates original plus generated sample total"
        )  # Raise before any row write
    if (
        original_value > 0 and abs(ratio_value - (generated_value / original_value)) > 1e-12
    ):  # Verify generated ratio matches generated rows over source rows
        raise ValueError("Completed generation row has an inconsistent generated_ratio")  # Raise before any row write
    if completed_epoch_value <= 0.0:  # Verify completed epoch count is positive
        raise ValueError("Completed generation row has no completed epoch")  # Raise before any row write
    if row_runtime.get("epoch_time_s") not in (None, "") and epoch_time_value < 0.0:
        raise ValueError("Completed generation row has a negative epoch duration")
    if missing_metrics:  # Verify all WGAN-GP metrics are present when any final metric is present
        raise ValueError(
            f"Completed generation row is missing WGAN-GP metric values: {missing_metrics}"
        )  # Raise before any row write


def update_results_csv_row(
    results_csv_path: Path,
    ordered_row: list,
    results_cols_cfg: list,
    original_file: str,
    *,
    lock_backend: ModuleType | None,
) -> None:
    """Atomically insert or replace exactly one successful generation result per source CSV.

    Existing records for other sources are preserved. Duplicate entries for the
    current source are collapsed, including historical entries containing the
    source's path instead of its basename. Results are committed after every
    successful file rather than at the end of a multi-file execution.

    An incompatible existing header is an error, never grounds for silently
    discarding historical results. A temporary file and an optional POSIX lock
    protect the destination from interrupted and concurrent writes.
    """
    results_csv_path = Path(results_csv_path)
    if (
        not isinstance(results_cols_cfg, list)
        or not results_cols_cfg
        or len(set(results_cols_cfg)) != len(results_cols_cfg)
    ):
        raise ValueError("Results CSV schema must have unique, nonempty columns")
    if "original_file" not in results_cols_cfg:
        raise ValueError("Results CSV schema must include original_file for deduplication")
    if len(ordered_row) != len(results_cols_cfg):
        raise ValueError(f"Results row has {len(ordered_row)} fields but schema has {len(results_cols_cfg)}")

    def source_key(value: Any) -> str:
        return str(value or "").strip().replace("\\", "/").rstrip("/").split("/")[-1]

    key = source_key(original_file)
    if not key or key.lower() == "original_file":
        raise ValueError("Cannot upsert results without a valid original source filename")
    row_mapping = dict(zip(results_cols_cfg, ordered_row))
    if source_key(row_mapping.get("original_file")) != key:
        raise ValueError("Results row's original_file differs from the requested source")
    if not row_mapping.get("generated_file"):
        raise ValueError("Results row has no generated output filename")

    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = results_csv_path.with_name(results_csv_path.name + ".lock")
    temp_name = None
    # Persistent separate lock inode avoids invalidating the lock after os.replace.
    with open(lock_path, "a+b") as lock_file:
        if lock_backend is not None:
            lock_backend.flock(lock_file.fileno(), lock_backend.LOCK_EX)
        try:
            retained: list = []
            if results_csv_path.exists() and results_csv_path.stat().st_size:
                with open(results_csv_path, "r", newline="", encoding="utf-8-sig") as source_file:
                    reader = csv.DictReader(source_file)
                    existing_columns = reader.fieldnames
                    if (
                        not existing_columns
                        or len(set(existing_columns)) != len(existing_columns)
                        or set(existing_columns) != set(results_cols_cfg)
                    ):
                        raise ValueError(
                            f"Existing results CSV has a different schema: {existing_columns!r}; "
                            "preserving the file rather than overwriting historical entries"
                        )
                    for old in reader:
                        if None in old:  # Overflow columns indicate malformed rows.
                            raise ValueError("Malformed historical results row has unexpected extra fields")
                        if not any(str(value or "").strip() for value in old.values()):
                            continue
                        if all(old.get(column) == column for column in results_cols_cfg):
                            continue  # Ignore historical repeated header rows.
                        if source_key(old.get("original_file")) != key:
                            retained.append([old[column] for column in results_cols_cfg])
            # Write and fsync a unique same-directory temporary file before replacing.
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir=results_csv_path.parent,
                prefix=results_csv_path.name + ".",
                suffix=".tmp",
                delete=False,
            ) as destination:
                temp_name = destination.name
                writer = csv.writer(destination)
                writer.writerow(results_cols_cfg)
                writer.writerows(retained)
                writer.writerow(ordered_row)
                flush_and_sync(destination, os_module=os)
            if results_csv_path.exists():
                # Preserve an existing results file's permissions across replacement.
                import stat

                os.chmod(temp_name, stat.S_IMODE(results_csv_path.stat().st_mode))
            os.replace(temp_name, results_csv_path)
            temp_name = None
        finally:
            if temp_name is not None:
                try:
                    os.unlink(temp_name)
                except FileNotFoundError:
                    pass
            if lock_backend is not None:
                lock_backend.flock(lock_file.fileno(), lock_backend.LOCK_UN)
