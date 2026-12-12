"""Final file storage for Stacking."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from typing import Optional
import os
import pandas as pd
import tempfile


def normalize_experiment_run_column(
    df: pd.DataFrame,
    expected_experiment_run: int,
    source_path: str,
    *,
    parse_persisted_experiment_run_value: Callable[..., Any],
    validate_experiment_runs: Callable[..., Any],
) -> pd.DataFrame:
    """
    Normalize and validate the experiment_run column for one result file.

    :param df: Result DataFrame loaded from disk.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: DataFrame with a validated experiment_run column.
    """
    run_index = validate_experiment_runs(
        expected_experiment_run, "filename experiment_run"
    )  # Validate the filename-derived run.
    normalized_df = df.copy()  # Preserve caller-owned DataFrames.
    normalized_df.columns = normalized_df.columns.str.strip()  # Normalize header whitespace before column lookup.
    if "experiment_run" not in normalized_df.columns:  # Add the missing run column from the filename.
        normalized_df["experiment_run"] = run_index  # Assign every row to the file's run.
    else:  # Validate every persisted run value when the column exists.
        normalized_df["experiment_run"] = normalized_df["experiment_run"].map(
            lambda value: parse_persisted_experiment_run_value(value, f"{source_path} experiment_run")
        )  # Parse each scalar without truncation.
        conflicts = sorted(
            {int(value) for value in normalized_df["experiment_run"].tolist() if int(value) != run_index}
        )  # Collect filename conflicts.
        if conflicts:  # Reject files containing rows from another run.
            raise ValueError(
                f"{source_path} contains experiment_run values {conflicts} but filename requires {run_index}"
            )  # Surface the inconsistent persisted data.
    return normalized_df  # Return rows with a validated run column.


def normalize_final_results_dataframe(
    df: pd.DataFrame,
    config: Optional[dict],
    expected_experiment_run: int,
    source_path: str,
    *,
    CONFIG: dict,
    build_cache_identity_from_row: Callable[..., Any],
    deduplicate_cache_dataframe: Callable[..., Any],
    deserialize_cache_dataframe: Callable[..., Any],
    get_stacking_results_csv_columns: Callable[..., Any],
    normalize_final_identity_dataframe: Callable[..., Any],
    normalize_experiment_run_column: Callable[..., Any],
    normalize_stacking_metric_columns: Callable[..., Any],
    reorder_and_annotate_dataframe: Callable[..., Any],
) -> pd.DataFrame:
    """
    Normalize one final-result CSV to the current run-aware schema.

    :param df: Final-result DataFrame loaded from disk.
    :param config: Runtime configuration dictionary.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Normalized final-result DataFrame.
    """
    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    normalized_df = normalize_stacking_metric_columns(
        normalize_experiment_run_column(df, expected_experiment_run, source_path)
    )  # Apply run metadata and legacy weighted-metric aliases in memory.
    cache_like_df = normalize_final_identity_dataframe(
        normalized_df, config=config, expected_experiment_run=expected_experiment_run
    )  # Prepare final results for scientific identity validation.
    deserialize_cache_dataframe(
        deduplicate_cache_dataframe(cache_like_df)
    )  # Prove canonical identities are recoverable.
    normalized_df["_cache_identity"] = [
        build_cache_identity_from_row(row) for _, row in cache_like_df.iterrows()
    ]  # Attach canonical identities for final-file dedupe.
    normalized_df = normalized_df.drop_duplicates(subset=["_cache_identity"], keep="last").drop(
        columns=["_cache_identity"]
    )  # Keep the newest row per logical experiment.
    final_columns = get_stacking_results_csv_columns(config)  # Resolve configured final column order.
    for column in final_columns:  # Preserve configured schema columns after migration.
        if column not in normalized_df.columns:  # Add absent final columns without deleting historical extras.
            normalized_df[column] = None  # Initialize missing final values.
    normalized_df = reorder_and_annotate_dataframe(
        normalized_df, config=config
    )  # Apply final CSV ordering and hardware metadata.
    return normalized_df  # Return normalized final-result rows.


def read_validated_final_results_file(
    final_path: str,
    config: Optional[dict] = None,
    expected_experiment_run: Optional[int] = None,
    *,
    CONFIG: dict,
    get_current_experiment_run: Callable[..., Any],
    normalize_final_results_dataframe: Callable[..., Any],
    validate_experiment_runs: Callable[..., Any],
) -> pd.DataFrame:
    """
    Read and validate one final-result CSV file.

    :param final_path: Final-result CSV path.
    :param config: Runtime configuration dictionary.
    :param expected_experiment_run: Run index encoded by the filename.
    :return: Normalized final-result DataFrame.
    """
    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    run_index = (
        get_current_experiment_run(config)
        if expected_experiment_run is None
        else validate_experiment_runs(expected_experiment_run, "filename experiment_run")
    )  # Resolve expected row run.
    raw_df = pd.read_csv(final_path)  # Load the CSV source with pandas.
    normalized_df = normalize_final_results_dataframe(
        raw_df, config, run_index, final_path
    )  # Normalize and validate final rows.
    if normalized_df.empty:  # Reject empty final result files as unusable migration sources.
        raise ValueError(
            "Final-result file produced no recoverable result entries"
        )  # Surface invalid final-result content.
    return normalized_df  # Return normalized final rows.


def write_final_results_dataframe_temporary(
    final_path: str,
    result_df: pd.DataFrame,
    config: Optional[dict],
    expected_experiment_run: int,
    purpose: str,
    *,
    CONFIG: dict,
    build_cache_identity_from_row: Callable[..., Any],
    normalize_final_identity_dataframe: Callable[..., Any],
    normalize_final_results_dataframe: Callable[..., Any],
    read_validated_final_results_file: Callable[..., Any],
    remove_cache_temporary_file: Callable[..., Any],
    sync_cache_file_data: Callable[..., Any],
) -> str:
    """
    Stage one normalized final-result CSV transaction.

    :param final_path: Destination final-result CSV path.
    :param result_df: Complete final-result snapshot to stage.
    :param config: Runtime configuration dictionary.
    :param expected_experiment_run: Run index encoded by the destination filename.
    :param purpose: Short transaction purpose label.
    :return: Validated temporary file path.
    """
    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    final_dir = os.path.dirname(os.path.abspath(final_path))  # Resolve the destination directory.
    os.makedirs(final_dir, exist_ok=True)  # Ensure the directory exists before staging.
    prepared_df = normalize_final_results_dataframe(
        result_df, config, expected_experiment_run, final_path
    )  # Canonicalize the final snapshot before serialization.
    temporary_fd, temporary_path = tempfile.mkstemp(
        dir=final_dir, prefix=f".{os.path.basename(final_path)}.{purpose}.", suffix=".tmp"
    )  # Allocate a same-directory transaction file.
    temporary_file = None  # Track descriptor ownership during serialization.
    try:  # Serialize, synchronize, and re-read the staged final CSV.
        temporary_file = os.fdopen(
            temporary_fd, "w", encoding="utf-8", newline=""
        )  # Transfer the descriptor to a text stream.
        temporary_fd = -1  # Mark the descriptor as owned by the stream.
        with temporary_file:  # Close the temporary stream deterministically.
            temporary_file.write(prepared_df.to_csv(index=False, header=True))  # Serialize the final-result snapshot.
            sync_cache_file_data(temporary_file)  # Synchronize staged bytes before validation.
        validated_df = read_validated_final_results_file(
            temporary_path, config=config, expected_experiment_run=expected_experiment_run
        )  # Prove the staged file is readable.
        expected_identities = [
            build_cache_identity_from_row(row)
            for _, row in normalize_final_identity_dataframe(
                prepared_df, config=config, expected_experiment_run=expected_experiment_run
            ).iterrows()
        ]  # Build identities from the authoritative snapshot.
        validated_identities = [
            build_cache_identity_from_row(row)
            for _, row in normalize_final_identity_dataframe(
                validated_df, config=config, expected_experiment_run=expected_experiment_run
            ).iterrows()
        ]  # Build identities from the staged file.
        if expected_identities != validated_identities:  # Reject identity loss or reordering across serialization.
            raise ValueError(
                "Temporary final-result validation did not preserve every resume identity"
            )  # Prevent publication of inconsistent final results.
        return temporary_path  # Return the staged file ready for replacement.
    except Exception:  # Preserve the original staging failure.
        if temporary_fd >= 0:  # Close the raw descriptor when the stream did not take ownership.
            try:  # Avoid masking the persistence error.
                os.close(temporary_fd)  # Close the raw temporary descriptor.
            except OSError:  # Ignore already-closed descriptors.
                pass  # Preserve the original failure.
        remove_cache_temporary_file(temporary_path)  # Remove incomplete staged content.
        raise  # Surface the staging or validation error.
