"""Dataset identity and format helpers; preserve the original file naming policies.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""


def extract_attack_label_from_path(file_path, *, BackgroundColors, Path, Style, verbose_output):
    """
    Extract attack type label from file path for combined files evaluation.

    :param file_path: Path to the dataset CSV file
    :return: Attack type string extracted from filename or path
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Extracting attack label from path:"
        f" {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}"
    )  # Output the verbose message

    file_path_obj = Path(file_path)  # Create Path object from file path string
    filename_stem = file_path_obj.stem  # Extract filename without extension

    # Remove common suffixes from stem
    clean_stem = filename_stem.replace("_data_augmented", "").replace("_cleaned", "").replace("_processed", "")

    attack_label = clean_stem  # Set attack label to cleaned filename stem

    verbose_output(
        f"{BackgroundColors.GREEN}Extracted attack label: {BackgroundColors.CYAN}{attack_label}{Style.RESET_ALL}"
    )  # Output extracted label

    return attack_label  # Return attack type label string


def resolve_format_extension(file_format):
    """
    Resolve a file format string to its dot-prefixed file extension.

    :param file_format: File format string (arff, csv, parquet, txt).
    :return: Dot-prefixed file extension string.
    """

    extension_map = {  # Mapping of format strings to file extensions
        "arff": ".arff",
        "csv": ".csv",
        "parquet": ".parquet",
        "txt": ".txt",
    }
    return extension_map.get(file_format.lower(), ".csv")  # Return extension or fallback to .csv
