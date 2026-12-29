"""Input formats for Stacking."""

from __future__ import annotations

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from colorama import Style
from scipy.io import arff as scipy_arff
from typing import Any
from typing import Optional
from utils import dataset_readers
import arff
import pandas as pd


def load_arff_with_scipy(
    input_path: str,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
) -> pd.DataFrame:
    """
    Load an ARFF file using scipy, decoding byte strings when necessary.

    :param input_path: Path to the ARFF file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the ARFF file.
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Loading ARFF file with scipy:"
            f" {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        return dataset_readers.read_scipy_arff(input_path, scipy_arff.loadarff, pd.DataFrame)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_arff_with_liac(
    input_path: str,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
) -> pd.DataFrame:
    """
    Load an ARFF file using the liac-arff library.

    :param input_path: Path to the ARFF file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the ARFF file.
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Loading ARFF file with liac-arff:"
            f" {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        return dataset_readers.read_liac_arff(input_path, arff.load, pd.DataFrame, pd.Index)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_arff_file(
    input_path: str,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    load_arff_with_liac: Callable[..., Any],
    load_arff_with_scipy: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
) -> pd.DataFrame:
    """
    Load an ARFF file, trying scipy first and falling back to liac-arff if needed.

    :param input_path: Path to the ARFF file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the ARFF file.
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        try:  # Attempt to load using scipy
            return load_arff_with_scipy(input_path, config=config)  # Return DataFrame from scipy loader
        except Exception as e:  # If scipy fails, warn and try liac-arff
            _exit_if_coordinator_memory_exhaustion()
            verbose_output(
                f"{BackgroundColors.YELLOW}Warning: Failed to load ARFF with scipy ({e}). Trying"
                f" liac-arff...{Style.RESET_ALL}",
                config=config,
            )  # Output fallback warning message

            try:  # Attempt to load using liac-arff
                return load_arff_with_liac(input_path, config=config)  # Return DataFrame from liac loader
            except Exception as e2:  # If both loaders fail
                _exit_if_coordinator_memory_exhaustion()
                raise RuntimeError(
                    f"Failed to load ARFF file with both scipy and liac-arff: {e2}"
                )  # Raise combined error
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_parquet_file(
    input_path: str,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
) -> pd.DataFrame:
    """
    Load a Parquet file into a pandas DataFrame.

    :param input_path: Path to the Parquet file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the Parquet file.
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Loading Parquet file: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        return pd.read_parquet(input_path)  # Load and return the Parquet file as a DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_txt_file(
    input_path: str,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
) -> pd.DataFrame:
    """
    Load a TXT file into a pandas DataFrame, assuming tab-separated values.

    :param input_path: Path to the TXT file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame containing the loaded dataset.
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Loading TXT file: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag from config
        df = pd.read_csv(input_path, sep="\t", low_memory=low_memory)  # Load TXT file using tab separator

        return df  # Return the DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def dispatch_format_loader(
    file_path: str,
    file_format: str,
    config=None,
    *,
    CONFIG: dict,
    load_arff_file: Callable[..., Any],
    load_parquet_file: Callable[..., Any],
    load_txt_file: Callable[..., Any],
    send_exception_via_telegram: Any,
) -> pd.DataFrame:
    """
    Dispatch dataset loading to the appropriate loader based on the given file format.

    :param file_path: Path to the dataset file to load.
    :param file_format: File format string: arff, csv, parquet, or txt.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the file.
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        supported_formats = {"arff", "csv", "parquet", "txt"}  # Set of supported file formats
        if file_format not in supported_formats:  # If the format is not supported
            raise ValueError(
                f"Unsupported file format: '{file_format}'. Supported: {sorted(supported_formats)}"
            )  # Raise error for unsupported format

        low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag from config

        if file_format in ("csv", "txt"):
            from utils.stacking.target_resolution import validate_header

            validate_header(file_path, "," if file_format == "csv" else "\t")

        if file_format == "arff":  # If the file format is ARFF
            return load_arff_file(file_path, config=config)  # Load and return ARFF file
        elif file_format == "csv":  # If the file format is CSV
            df = pd.read_csv(file_path, low_memory=low_memory)  # Load CSV file with configured memory mode
            return df  # Return the loaded CSV DataFrame
        elif file_format == "parquet":  # If the file format is Parquet
            return load_parquet_file(file_path, config=config)  # Load and return Parquet file
        elif file_format == "txt":  # If the file format is TXT
            return load_txt_file(file_path, config=config)  # Load and return TXT file
        return pd.DataFrame()  # Return empty DataFrame to satisfy return contract
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_augmented_dataset(
    file_path: str,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    dispatch_format_loader: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
    verify_filepath_exists: Callable[..., Any],
) -> Optional[pd.DataFrame]:
    """
    Load an augmented dataset file and return a DataFrame.

    Supports csv, txt, parquet, and arff formats via stacking.augmentation_file_format.

    :param file_path: Path to the augmented dataset file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: DataFrame or None if file not found or invalid.
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"\n{BackgroundColors.GREEN}Loading augmented dataset from:"
            f" {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config,
        )  # Output the loading augmented dataset message

        if not verify_filepath_exists(file_path):  # If the augmented dataset file does not exist
            print(f"{BackgroundColors.RED}Augmented dataset file not found: {file_path}{Style.RESET_ALL}")
            return None  # Return None

        file_format = config.get("stacking", {}).get(
            "augmentation_file_format", "csv"
        )  # Read configured augmentation file format

        verbose_output(
            f"{BackgroundColors.GREEN}Loading augmented dataset with format:"
            f" {BackgroundColors.CYAN}{file_format}{Style.RESET_ALL}",
            config=config,
        )  # Output the selected format message

        df = dispatch_format_loader(file_path, file_format, config=config)  # Dispatch to the appropriate loader

        df = dataset_readers.validate_tabular_columns(
            df, f"{BackgroundColors.RED}Augmented dataset must have at least 1 feature and 1 target.{Style.RESET_ALL}"
        )
        if df is None:
            return None

        from utils import provenance
        from utils.synthetic_integrity import validate_frame

        validate_frame(df, file_path, config)

        if provenance.enabled():
            provenance.record_input(file_path)
        return df  # Return the loaded DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_dataset(
    file_path: str,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    dispatch_format_loader: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
    verify_filepath_exists: Callable[..., Any],
) -> Optional[pd.DataFrame]:
    """
    Load a dataset file and return a DataFrame.

    Supports csv, txt, parquet, and arff formats via stacking.dataset_file_format.

    :param file_path: Path to the dataset file.
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: DataFrame
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Loading dataset from: {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config,
        )  # Output the loading dataset message

        if not verify_filepath_exists(file_path):  # If the dataset file does not exist
            print(f"{BackgroundColors.RED}Dataset file not found: {file_path}{Style.RESET_ALL}")
            return None  # Return None

        file_format = config.get("stacking", {}).get(
            "dataset_file_format", "csv"
        )  # Read configured dataset file format

        verbose_output(
            f"{BackgroundColors.GREEN}Loading dataset with format:"
            f" {BackgroundColors.CYAN}{file_format}{Style.RESET_ALL}",
            config=config,
        )  # Output the selected format message

        df = dispatch_format_loader(file_path, file_format, config=config)  # Dispatch to the appropriate loader

        df = dataset_readers.validate_tabular_columns(
            df, f"{BackgroundColors.RED}Dataset must have at least 1 feature and 1 target.{Style.RESET_ALL}"
        )
        if df is None:
            return None

        from utils import provenance

        if config.get("_synthetic_input"):
            from utils.synthetic_integrity import validate_frame

            validate_frame(df, file_path, config)

        if provenance.enabled():
            provenance.record_input(file_path)
        return df  # Return the loaded DataFrame
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
