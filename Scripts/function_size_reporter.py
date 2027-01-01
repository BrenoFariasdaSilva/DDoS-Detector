"""
================================================================================
Function Size Reporter - function_size_reporter.py
================================================================================
Author      : Breno Farias da Silva
Created     : 2026-02-07
Description :
    Parses a Python source file using the AST module to detect all function
    definitions, compute their sizes, and generate a structured JSON report.

    Key features include:
        - Reads and parses Python files using the built-in ast module
        - Detects all class blocks and their methods
        - Detects all top-level functions
        - Detects all nested functions (functions defined inside another function)
        - Computes start line, end line, and size for each function block
        - Generates a structured JSON report sorted by function size (biggest first)

Usage:
    1. Configure TARGET_FILE_PATH in the Execution Constants section to target a Python file.
    2. Execute the script:
        $ python function_size_reporter.py
    3. The script generates function_size_report.json in the current directory.

Outputs:
    - function_size_report.json containing the full function size analysis
    - Execution log in ./Logs/function_size_reporter.log

TODOs:
    - Add CLI argument parsing for dynamic configuration
    - Add support for batch processing of multiple files
    - Add threshold filtering to report only functions above a given size

Dependencies:
    - Python >= 3.8
    - ast (built-in)
    - json (built-in)
    - atexit (built-in)
    - datetime (built-in)
    - os (built-in)
    - platform (built-in)
    - sys (built-in)
    - colorama
    - pathlib (built-in)

Assumptions & Notes:
    - Requires Python >= 3.8 for ast.end_lineno attribute support
    - Function size is defined as end_lineno - lineno + 1
    - Sound notification disabled on Windows platform
"""

if __name__ == "__main__":
    import sys as _sys
    from typing import TYPE_CHECKING

    _previous = _sys.dont_write_bytecode
    _sys.dont_write_bytecode = True
    try:
        if TYPE_CHECKING or __package__:
            from Scripts.maintenance_help import intercept_help
        else:
            from maintenance_help import intercept_help

        intercept_help(__file__)
    finally:
        _sys.dont_write_bytecode = _previous


if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle

        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass


import ast  # For parsing Python source files into an abstract syntax tree
import atexit  # For playing a sound when the program finishes
import datetime  # For getting the current date and time
import json  # For serializing the structured report to a JSON file
import math  # For rounding up average function size
import os  # For interacting with the filesystem
import platform  # For getting the operating system name
import sys  # For system-specific parameters and functions
from colorama import Style  # For coloring the terminal
from pathlib import Path  # For handling file paths
from typing import Optional, TypedDict, cast  # For optional type hints in function signatures

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)  # Project root directory
if PROJECT_ROOT not in sys.path:  # Ensure project root is in sys.path
    sys.path.insert(0, PROJECT_ROOT)  # Insert at the beginning
from Logger import Logger, SAO_PAULO_TIMEZONE_NAME  # noqa: E402 - direct script needs the project root first.


class FunctionMetadata(TypedDict):
    """JSON fields describing a method or module-level function."""

    function_name: str
    function_size: int
    start_line: int
    end_line: int


class NestedFunctionMetadata(TypedDict):
    """JSON fields describing a function nested inside another function."""

    nested_function_name: str
    parent_function_name: str
    function_size: int
    start_line: int
    end_line: int


# Macros:
class BackgroundColors:  # Colors for the terminal
    CYAN = "\033[96m"  # Cyan
    GREEN = "\033[92m"  # Green
    YELLOW = "\033[93m"  # Yellow
    RED = "\033[91m"  # Red
    BOLD = "\033[1m"  # Bold
    UNDERLINE = "\033[4m"  # Underline
    CLEAR_TERMINAL = "\033[H\033[J"  # Clear the terminal


# Execution Constants:
VERBOSE = False  # Set to True to output verbose messages
TARGET_FILE_PATH = ""  # Path to the target Python file to analyze
OUTPUT_FILE = None  # Output path computed at runtime from TARGET_FILE_PATH
MIN_FUNCTION_SIZE = (
    0  # Minimum function size in lines to include in the report (functions smaller than this are removed)
)

# Logger Setup:
logger = Logger(
    f"./Logs/{Path(__file__).stem}.log", clean=True, timestamp_timezone=SAO_PAULO_TIMEZONE_NAME
)  # Create a Logger instance
sys.stdout = logger  # Redirect stdout to the logger
sys.stderr = logger  # Redirect stderr to the logger

# Sound Constants:
SOUND_COMMANDS = {
    "Darwin": "afplay",
    "Linux": "aplay",
    "Windows": "start",
}  # The commands to play a sound for each operating system
SOUND_FILE = "./.assets/Sounds/NotificationSound.wav"  # The path to the sound file

# RUN_FUNCTIONS:
RUN_FUNCTIONS = {
    "Play Sound": True,  # Set to True to play a sound when the program finishes
}


# Functions Definitions:


def verbose_output(true_string="", false_string=""):
    """
    Outputs a message if the VERBOSE constant is set to True.

    :param true_string: The string to be outputted if the VERBOSE constant is set to True.
    :param false_string: The string to be outputted if the VERBOSE constant is set to False.
    :return: None
    """

    if VERBOSE and true_string != "":  # Verify if verbose logging is enabled and true_string is not empty
        print(true_string)  # Log the true_string if verbose logging is enabled
    elif false_string != "":  # Verify if false_string is not empty
        print(false_string)  # Log the false_string if verbose logging is not enabled


def resolve_target_path(target_file_path: Optional[str]) -> Optional[Path]:
    """
    Converts and validates the configured target file path.

    :param target_file_path: The configured target file path value to convert and validate.
    :return: A resolved Path object if conversion succeeds, or None if the input is invalid or empty.
    """

    if (
        target_file_path is not None and str(target_file_path).strip()
    ):  # Verify if target_file_path is not None and not empty before attempting to create a Path object
        try:  # Attempt to create a Path object from target_file_path for further validation
            return Path(str(target_file_path))  # Return the Path object created from the target_file_path string
        except Exception:  # Handle any exceptions that occur during Path object creation
            return None  # Return None if an error occurs during Path creation

    return None  # Return None if target_file_path is None or empty


def resolve_entry_with_trailing_space(current_path: str, entry: str, stripped_part: str) -> str:
    """
    Resolve and optionally rename a directory entry with trailing spaces.

    :param current_path: Current directory path.
    :param entry: Directory entry name.
    :param stripped_part: Normalized target name without surrounding spaces.
    :return: Resolved path after optional rename.
    """

    try:  # Wrap full function logic to ensure safe execution
        resolved = os.path.join(current_path, entry)  # Build resolved path

        if entry != stripped_part:  # Verify trailing spaces exist
            corrected = os.path.join(current_path, stripped_part)  # Build corrected path
            try:  # Attempt to rename entry
                os.rename(resolved, corrected)  # Rename entry to stripped version
                verbose_output(
                    true_string=(
                        f"{BackgroundColors.GREEN}Renamed: {BackgroundColors.CYAN}{resolved}{BackgroundColors.GREEN} ->"
                        f" {BackgroundColors.CYAN}{corrected}{Style.RESET_ALL}"
                    )
                )  # Log rename
                resolved = corrected  # Update resolved path after rename
            except Exception:  # Handle rename failure
                verbose_output(
                    true_string=(
                        f"{BackgroundColors.RED}Failed to rename: {BackgroundColors.CYAN}{resolved}{Style.RESET_ALL}"
                    )
                )  # Log failure

        return resolved  # Return resolved path
    except Exception:  # Catch unexpected errors
        return os.path.join(current_path, entry)  # Return fallback resolved path


def resolve_full_trailing_space_path(filepath: str) -> str:
    """
    Resolve trailing space issues across all path components.

    :param filepath: Path to resolve potential trailing space mismatches.
    :return: Corrected full path if matches are found, otherwise original filepath.
    """

    try:  # Wrap full function logic to ensure safe execution
        verbose_output(
            true_string=(
                f"{BackgroundColors.GREEN}Resolving full trailing space path for:"
                f" {BackgroundColors.CYAN}{filepath}{Style.RESET_ALL}"
            )
        )  # Log start

        if not isinstance(filepath, str) or not filepath:  # Verify filepath validity
            verbose_output(
                true_string=f"{BackgroundColors.YELLOW}Invalid filepath provided, skipping resolution.{Style.RESET_ALL}"
            )  # Log invalid input
            return filepath  # Return original

        filepath = os.path.expanduser(filepath)  # Expand ~ to user directory
        parts = filepath.split(os.sep)  # Split path into components

        if not parts:  # Verify path parts exist
            return filepath  # Return original

        if filepath.startswith(os.sep):  # Handle absolute paths
            current_path = os.sep  # Start from root
            parts = parts[1:]  # Remove empty root part
        else:
            current_path = parts[0] if parts[0] else os.getcwd()  # Initialize base
            parts = parts[1:] if parts[0] else parts  # Adjust parts

        for part in parts:  # Iterate over each path component
            if part == "":  # Skip empty parts
                continue  # Continue iteration

            try:  # Attempt to list current directory
                entries = (
                    os.listdir(current_path) if os.path.isdir(current_path) else []
                )  # List current directory entries
            except Exception:  # Handle failure to list directory contents
                verbose_output(
                    true_string=(
                        f"{BackgroundColors.RED}Failed to list directory:"
                        f" {BackgroundColors.CYAN}{current_path}{Style.RESET_ALL}"
                    )
                )  # Log failure
                return filepath  # Return original

            stripped_part = part.strip()  # Normalize current part
            match_found = False  # Initialize match flag

            for entry in entries:  # Iterate directory entries
                try:  # Attempt safe comparison for each entry
                    if entry.strip() == stripped_part:  # Compare stripped names
                        current_path = resolve_entry_with_trailing_space(
                            current_path, entry, stripped_part
                        )  # Resolve entry and update current path
                        match_found = True  # Mark match
                        break  # Stop searching
                except Exception:  # Handle any unexpected error during comparison
                    continue  # Continue on error

            if not match_found:  # If no match found for this segment
                verbose_output(
                    true_string=(
                        f"{BackgroundColors.YELLOW}No match for segment: {BackgroundColors.CYAN}{part}{Style.RESET_ALL}"
                    )
                )  # Log miss
                return filepath  # Return original

        return current_path  # Return fully resolved path

    except Exception:  # Catch unexpected errors to maintain stability
        verbose_output(
            true_string=(
                f"{BackgroundColors.RED}Error resolving full path: {BackgroundColors.CYAN}{filepath}{Style.RESET_ALL}"
            )
        )  # Log error
        return filepath  # Return original


def verify_filepath_exists(filepath):
    """
    Verify if a file or folder exists at the specified path.

    :param filepath: Path to the file or folder
    :return: True if the file or folder exists, False otherwise
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Verifying if the file or folder exists at the path:"
            f" {BackgroundColors.CYAN}{filepath}{Style.RESET_ALL}"
        )  # Output the verbose message

        if (
            not isinstance(filepath, str) or not filepath.strip()
        ):  # Verify for non-string or empty/whitespace-only input
            verbose_output(
                true_string=(
                    f"{BackgroundColors.YELLOW}Invalid filepath provided, skipping existence"
                    f" verification.{Style.RESET_ALL}"
                )
            )  # Log invalid input
            return False  # Return False for invalid input

        if os.path.exists(filepath):  # Fast path: original input exists
            return True  # Return True immediately

        candidate = str(filepath).strip()  # Normalize input to string and strip surrounding whitespace

        if (candidate.startswith("'") and candidate.endswith("'")) or (
            candidate.startswith('"') and candidate.endswith('"')
        ):  # Handle quoted paths from config files
            candidate = candidate[1:-1].strip()  # Remove wrapping quotes and trim again

        candidate = os.path.expanduser(candidate)  # Expand ~ to user home directory
        candidate = os.path.normpath(candidate)  # Normalize path separators and structure

        if os.path.exists(candidate):  # Verify normalized candidate directly
            return True  # Return True if normalized path exists

        repo_dir = os.path.dirname(os.path.abspath(__file__))  # Resolve repository directory
        cwd = os.getcwd()  # Capture current working directory

        alt = candidate.lstrip(os.sep) if candidate.startswith(os.sep) else candidate  # Prepare relative-safe path

        repo_candidate = os.path.join(repo_dir, alt)  # Build repo-relative candidate
        cwd_candidate = os.path.join(cwd, alt)  # Build cwd-relative candidate

        for path_variant in (repo_candidate, cwd_candidate):  # Iterate alternative base paths
            try:
                normalized_variant = os.path.normpath(path_variant)  # Normalize variant
                if os.path.exists(normalized_variant):  # Verify existence
                    return True  # Return True if found
            except Exception:
                continue  # Continue safely on error

        try:  # Attempt absolute path resolution as fallback
            abs_candidate = os.path.abspath(candidate)  # Build absolute path
            if os.path.exists(abs_candidate):  # Verify existence
                return True  # Return True if found
        except Exception:
            pass  # Ignore resolution errors

        for path_variant in (
            candidate,
            repo_candidate,
            cwd_candidate,
        ):  # Attempt trailing-space resolution on all variants
            try:  # Attempt to resolve trailing space issues across path components for this variant
                resolved = resolve_full_trailing_space_path(
                    path_variant
                )  # Resolve trailing space issues across path components
                if resolved != path_variant and os.path.exists(resolved):  # Verify resolved path exists
                    verbose_output(
                        f"{BackgroundColors.YELLOW}Resolved trailing space mismatch:"
                        f" {BackgroundColors.CYAN}{path_variant}{BackgroundColors.YELLOW} ->"
                        f" {BackgroundColors.CYAN}{resolved}{Style.RESET_ALL}"
                    )  # Log successful resolution
                    return True  # Return True if corrected path exists
            except Exception:  # Catch any exception during trailing space resolution
                continue  # Continue safely on error

        return False  # Not found after all resolution strategies
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        raise  # Re-raise to preserve original failure semantics


def analyze_file(filepath: Path) -> dict:
    """
    Reads, parses, and analyzes a single Python source file.

    :param filepath: Path object pointing to the Python source file to analyze.
    :return: A dictionary containing total_functions, classes, top-level functions, and nested functions.
    """

    source_text = read_source_file(filepath)  # Read the source file content with UTF-8 encoding
    tree = parse_ast_tree(source_text, filepath)  # Parse the source text into an abstract syntax tree

    return build_report(tree)  # Build and return the complete function size report for the file


def read_source_file(filepath: Path) -> str:
    """
    Reads and returns the full text content of a Python source file.

    :param filepath: Path object pointing to the target Python source file.
    :return: The full text content of the file as a UTF-8 decoded string.
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Reading source file: {BackgroundColors.CYAN}{filepath}{Style.RESET_ALL}"
    )  # Log the file read operation

    return filepath.read_text(encoding="utf-8")  # Read and return the file content with UTF-8 encoding


def parse_ast_tree(source_text: str, filepath: Path) -> ast.Module:
    """
    Parses Python source text into an AST module node.

    :param source_text: The full text content of the Python source file.
    :param filepath: Path object used for reporting the filename during parsing.
    :return: The root ast.Module node of the parsed abstract syntax tree.
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Parsing AST for: {BackgroundColors.CYAN}{filepath}{Style.RESET_ALL}"
    )  # Log the AST parsing operation

    return ast.parse(source_text, filename=str(filepath))  # Parse the source text and return the module node


def build_parent_map(tree: ast.Module) -> dict:
    """
    Builds a mapping from each AST node's id to its direct parent node.

    :param tree: The root ast.Module node of the abstract syntax tree.
    :return: A dictionary mapping id(child_node) to its direct parent AST node.
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Building AST parent map...{Style.RESET_ALL}"
    )  # Log the parent map construction

    parent_map = {}  # Initialize empty dictionary to store parent relationships

    for parent_node in ast.walk(tree):  # Walk every node in the AST tree
        for child_node in ast.iter_child_nodes(parent_node):  # Iterate over immediate children of the current node
            parent_map[id(child_node)] = parent_node  # Map the child node's id to its parent node

    return parent_map  # Return the completed parent map


def get_node_end_lineno(node: ast.AST) -> int:
    """
    Return the best-effort end line number for an AST node.

    :param node: The AST node to inspect.
    :return: The estimated end line number for the node.
    """

    max_lineno = getattr(node, "end_lineno", None)  # Try direct end_lineno attribute first

    if max_lineno is None:  # Verify if end_lineno was not provided by the parser
        max_lineno = getattr(node, "lineno", 0)  # Fallback to the node.lineno or zero when missing

    for child in ast.walk(node):  # Iterate all descendant nodes to find the largest line number
        child_end = getattr(child, "end_lineno", None)  # Attempt to read child's end_lineno attribute

        if child_end is not None:  # Verify the child provides an explicit end_lineno
            if child_end > max_lineno:  # Compare child's end with current maximum
                max_lineno = child_end  # Update maximum when child's end is larger
        else:  # Handle children that only expose lineno
            child_ln = getattr(child, "lineno", None)  # Attempt to read child's lineno attribute
            if child_ln is not None and child_ln > max_lineno:  # Verify and compare child's lineno
                max_lineno = child_ln  # Update maximum when child's lineno is larger

    return int(cast(int, max_lineno))  # Return the computed maximum as an integer


def collect_class_methods(tree: ast.Module, parent_map: dict) -> dict[str, list[FunctionMetadata]]:
    """
    Collects all method definitions inside class blocks from the AST.

    :param tree: The root ast.Module node of the abstract syntax tree.
    :param parent_map: A dictionary mapping id(node) to its direct parent AST node.
    :return: A dictionary mapping "Class ClassName" keys to sorted lists of method metadata.
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Collecting class methods from AST...{Style.RESET_ALL}"
    )  # Log the class method collection operation

    classes: dict[str, list[FunctionMetadata]] = {}  # Initialize empty dictionary to store class method data

    for node in ast.walk(tree):  # Walk every node in the AST tree
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):  # Verify if the node is a function definition
            parent_node = parent_map.get(id(node))  # Retrieve the parent node for the current function
            if isinstance(parent_node, ast.ClassDef):  # Verify if the parent is a class definition
                end_ln = get_node_end_lineno(node)  # Get best-effort end line for the function node
                size = end_ln - node.lineno + 1  # Compute function size as the line span using best-effort end
                entry: FunctionMetadata = {  # Build the method metadata dictionary
                    "function_name": node.name,  # Store the method name
                    "function_size": size,  # Store the computed size in lines
                    "start_line": node.lineno,  # Store the starting line number
                    "end_line": end_ln,  # Store the computed ending line number
                }
                class_key = f"Class {parent_node.name}"  # Build the class key string
                classes.setdefault(class_key, []).append(entry)  # Append the entry to the class key list

    for class_key in classes:  # Iterate over each class key to sort its methods
        classes[class_key].sort(key=lambda e: e["function_size"], reverse=True)  # Sort methods by size descending

    return classes  # Return the completed class methods dictionary


def collect_top_level_functions(tree: ast.Module, parent_map: dict) -> list[FunctionMetadata]:
    """
    Collects all function definitions that are direct children of the module node.

    :param tree: The root ast.Module node of the abstract syntax tree.
    :param parent_map: A dictionary mapping id(node) to its direct parent AST node.
    :return: A list of top-level function metadata dictionaries sorted by size descending.
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Collecting top-level functions from AST...{Style.RESET_ALL}"
    )  # Log the top-level function collection operation

    top_level: list[FunctionMetadata] = []  # Initialize empty list to store top-level function data

    for node in ast.walk(tree):  # Walk every node in the AST tree
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):  # Verify if the node is a function definition
            parent_node = parent_map.get(id(node))  # Retrieve the parent node for the current function
            if isinstance(parent_node, ast.Module):  # Verify if the parent is the module root
                end_ln = get_node_end_lineno(node)  # Get best-effort end line for the function node
                size = end_ln - node.lineno + 1  # Compute function size as the line span using best-effort end
                entry: FunctionMetadata = {  # Build the function metadata dictionary
                    "function_name": node.name,  # Store the function name
                    "function_size": size,  # Store the computed size in lines
                    "start_line": node.lineno,  # Store the starting line number
                    "end_line": end_ln,  # Store the computed ending line number
                }
                top_level.append(entry)  # Append the entry to the top-level list

    top_level.sort(key=lambda e: e["function_size"], reverse=True)  # Sort top-level functions by size descending

    return top_level  # Return the sorted list of top-level functions


def collect_nested_functions(tree: ast.Module, parent_map: dict) -> list[NestedFunctionMetadata]:
    """
    Collects all function definitions that are direct children of another function definition.

    :param tree: The root ast.Module node of the abstract syntax tree.
    :param parent_map: A dictionary mapping id(node) to its direct parent AST node.
    :return: A list of nested function metadata dictionaries sorted by size descending.
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Collecting nested functions from AST...{Style.RESET_ALL}"
    )  # Log the nested function collection operation

    nested: list[NestedFunctionMetadata] = []  # Initialize empty list to store nested function data

    for node in ast.walk(tree):  # Walk every node in the AST tree
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):  # Verify if the node is a function definition
            parent_node = parent_map.get(id(node))  # Retrieve the parent node for the current function
            if isinstance(
                parent_node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):  # Verify if the parent is also a function definition
                end_ln = get_node_end_lineno(node)  # Get best-effort end line for the nested function node
                size = end_ln - node.lineno + 1  # Compute function size as the line span using best-effort end
                entry: NestedFunctionMetadata = {  # Build the nested function metadata dictionary
                    "nested_function_name": node.name,  # Store the nested function name
                    "parent_function_name": parent_node.name,  # Store the parent function name
                    "function_size": size,  # Store the computed size in lines
                    "start_line": node.lineno,  # Store the starting line number
                    "end_line": end_ln,  # Store the computed ending line number
                }
                nested.append(entry)  # Append the entry to the nested list

    nested.sort(key=lambda e: e["function_size"], reverse=True)  # Sort nested functions by size descending

    return nested  # Return the sorted list of nested functions


def filter_functions_by_min_size(classes: dict, top_level: list, nested: list, min_size: int) -> tuple:
    """
    Filter functions below a minimum size threshold.

    :param classes: Mapping of class keys to lists of method metadata.
    :param top_level: List of top-level function metadata dictionaries.
    :param nested: List of nested function metadata dictionaries.
    :param min_size: Minimum function size in lines to keep.
    :return: Tuple of (classes, top_level, nested) filtered by the threshold.
    """

    if not min_size or int(min_size) <= 0:  # Verify if min_size is falsy or non-positive
        return classes, top_level, nested  # Return originals when no filtering is requested

    norm_min = int(min_size)  # Normalize the provided min_size to integer

    top_level = [
        e for e in top_level if e.get("function_size", 0) >= norm_min
    ]  # Filter out top-level functions smaller than threshold
    top_level.sort(key=lambda e: e["function_size"], reverse=True)  # Sort resulting top-level functions by size desc

    nested = [
        e for e in nested if e.get("function_size", 0) >= norm_min
    ]  # Filter out nested functions smaller than threshold
    nested.sort(key=lambda e: e["function_size"], reverse=True)  # Sort resulting nested functions by size desc

    new_classes = {}  # Prepare a new mapping for classes that have remaining methods

    for class_key, methods in classes.items():  # Iterate each class and its methods list
        filtered = [m for m in methods if m.get("function_size", 0) >= norm_min]  # Keep only methods meeting threshold

        if filtered:  # Verify filtered list is not empty before adding to new mapping
            filtered.sort(key=lambda e: e["function_size"], reverse=True)  # Sort the filtered methods by size desc
            new_classes[class_key] = filtered  # Store the filtered and sorted list for the class

    return new_classes, top_level, nested  # Return filtered structures as a tuple


def compute_avg_function_size(classes: dict, top_level: list, nested: list, total_functions: int) -> float:
    """
    Compute average function size for file.

    :param classes: Mapping of class keys to lists of method metadata.
    :param top_level: List of top-level function metadata dictionaries.
    :param nested: List of nested function metadata dictionaries.
    :param total_functions: Total number of functions detected in the file.
    :return: The average function size as a float.
    """

    total_function_size = 0  # Initialize accumulator for total size of all functions in file

    for entry in top_level:  # Iterate top-level functions to accumulate sizes
        total_function_size += entry.get("function_size", 0)  # Add each top-level function size to accumulator

    for entry in nested:  # Iterate nested functions to accumulate sizes
        total_function_size += entry.get("function_size", 0)  # Add each nested function size to accumulator

    for class_methods in classes.values():  # Iterate each class's methods lists to accumulate sizes
        for entry in class_methods:  # Iterate each method entry inside the class methods list
            total_function_size += entry.get("function_size", 0)  # Add each class method size to accumulator

    avg = (
        (total_function_size / total_functions) if total_functions > 0 else 0
    )  # Compute average size or zero when no functions

    return float(avg)  # Return the computed average as float


def build_report(tree: ast.Module) -> dict:
    """
    Builds the complete JSON report structure from the parsed AST.

    :param tree: The root ast.Module node of the abstract syntax tree.
    :return: A dictionary representing the complete function size report.
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Building function size report...{Style.RESET_ALL}"
    )  # Log the report build operation

    parent_map = build_parent_map(tree)  # Build the parent map for the entire AST tree
    classes = collect_class_methods(tree, parent_map)  # Collect all class method metadata
    top_level = collect_top_level_functions(tree, parent_map)  # Collect all top-level function metadata
    nested = collect_nested_functions(tree, parent_map)  # Collect all nested function metadata

    total_methods = sum(
        len(methods) for methods in classes.values()
    )  # Compute the total method count across all classes
    total_functions = total_methods + len(top_level) + len(nested)  # Compute the grand total across all categories

    avg_function_size = compute_avg_function_size(
        classes, top_level, nested, total_functions
    )  # Compute average size using the totals
    filtered_result = filter_functions_by_min_size(
        classes, top_level, nested, MIN_FUNCTION_SIZE
    )  # Call function to filter structures by MIN_FUNCTION_SIZE
    classes, top_level, nested = filtered_result  # Unpack filtered structures replacing originals

    total_methods = sum(
        len(methods) for methods in classes.values()
    )  # Compute total method count across filtered classes
    total_functions = total_methods + len(top_level) + len(nested)  # Compute grand total across filtered categories
    avg_function_size = compute_avg_function_size(
        classes, top_level, nested, total_functions
    )  # Recompute average for filtered set

    report = {  # Build the complete report dictionary after filtering and recomputation
        "total_functions": total_functions,  # Store the total function count after filtering
        "avg_function_size": int(math.ceil(avg_function_size)),  # Round up average function size to nearest integer
        "classes": classes,  # Store the class methods data after filtering
        "top-level functions": top_level,  # Store the top-level functions data after filtering
        "nested functions": nested,  # Store the nested functions data after filtering
    }

    return report  # Return the completed report dictionary


def save_report(report: dict, output_path: Path) -> None:
    """
    Serializes and saves the function size report to a JSON file on disk.

    :param report: The complete function size report dictionary to serialize.
    :param output_path: Path object pointing to the output JSON file location.
    :return: None
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Saving report to: {BackgroundColors.CYAN}{output_path}{Style.RESET_ALL}"
    )  # Log the report save operation

    with open(
        output_path, "w", encoding="utf-8"
    ) as report_file:  # Open the output file for writing with UTF-8 encoding
        json.dump(report, report_file, indent=2, ensure_ascii=False)  # Serialize the report dictionary with indentation

    print(
        f"{BackgroundColors.GREEN}Report saved to: {BackgroundColors.CYAN}{output_path}{Style.RESET_ALL}"
    )  # Log the successful save confirmation


def process_single_file(target_path: Optional[Path], target_file_path: str) -> bool:
    """
    Processes a single Python file and saves the analysis report.

    :param target_path: Path object pointing to the target Python source file, or None if path validation failed.
    :param target_file_path: The original target file path value used for existence validation and logging.
    :return: True if processing completed successfully, False if an error condition caused early exit.
    """

    if not verify_filepath_exists(target_file_path):  # Verify if the target file exists
        print(
            f"{BackgroundColors.RED}Error: Target file {BackgroundColors.CYAN}{target_file_path}{BackgroundColors.RED}"
            f" not found!{Style.RESET_ALL}"
        )  # Log the missing file error
        return False  # Return False to signal early exit due to missing file

    print(
        f"{BackgroundColors.GREEN}Analyzing file: {BackgroundColors.CYAN}{target_file_path}{Style.RESET_ALL}"
    )  # Log the analysis start message

    if (
        target_path is None
    ):  # Verify if target_path is still None after validation, which indicates an invalid path format
        print(f"{BackgroundColors.RED}Error: Invalid TARGET_FILE_PATH: {target_file_path}{Style.RESET_ALL}")
        return False  # Return False to signal early exit due to invalid path format

    if not target_path.exists() or not target_path.is_file():  # Verify if the target_path exists and is a file
        print(
            f"{BackgroundColors.RED}Error: Target file {BackgroundColors.CYAN}{target_path}{BackgroundColors.RED} not"
            f" found or is not a file!{Style.RESET_ALL}"
        )
        return False  # Return False to signal early exit due to missing file or invalid file type

    output_path = Path(
        f"./Scripts/function_size_report-{target_path.stem}.json"
    )  # Build the output path using the target file stem
    report = analyze_file(target_path)  # Analyze the single target file
    final_report = {"filename": target_path.name, **report}  # Prepend filename as first entry in the final report
    save_report(final_report, output_path)  # Save the single-file report to disk

    total = final_report["total_functions"]  # Retrieve the total function count from the report
    class_count = sum(len(v) for v in final_report["classes"].values())  # Compute the total class method count
    top_count = len(final_report["top-level functions"])  # Retrieve the top-level function count
    nested_count = len(final_report["nested functions"])  # Retrieve the nested function count

    print(
        f"{BackgroundColors.GREEN}Total functions detected: {BackgroundColors.CYAN}{total}{Style.RESET_ALL}"
    )  # Log the total function count
    print(
        f"{BackgroundColors.GREEN}Class methods: {BackgroundColors.CYAN}{class_count}{Style.RESET_ALL}"
    )  # Log the class method count
    print(
        f"{BackgroundColors.GREEN}Top-level functions: {BackgroundColors.CYAN}{top_count}{Style.RESET_ALL}"
    )  # Log the top-level function count
    print(
        f"{BackgroundColors.GREEN}Nested functions: {BackgroundColors.CYAN}{nested_count}{Style.RESET_ALL}"
    )  # Log the nested function count

    return True  # Return True to signal successful completion of single-file processing


def discover_python_files() -> list:
    """
    Discovers all Python source files in the current directory and the ./Scripts/ directory.

    :param: None
    :return: A sorted list of Path objects pointing to all discovered Python source files.
    """

    discovered = []  # Initialize empty list to store discovered Python file paths
    current_dir = Path(".")  # Reference the current working directory as a Path object

    for entry in current_dir.iterdir():  # Iterate over all entries in the current directory
        if entry.is_file() and entry.suffix == ".py":  # Verify the entry is a Python file
            discovered.append(entry.resolve())  # Append the resolved absolute path to the list

    scripts_dir = Path("./Scripts")  # Reference the Scripts subdirectory as a Path object

    if scripts_dir.is_dir():  # Verify if the Scripts directory exists
        for entry in scripts_dir.iterdir():  # Iterate over all entries in the Scripts directory
            if entry.is_file() and entry.suffix == ".py":  # Verify the entry is a Python file
                discovered.append(entry.resolve())  # Append the resolved absolute path to the list

    discovered.sort(key=lambda p: p.name)  # Sort discovered files alphabetically by their filename

    return discovered  # Return the sorted list of discovered Python file paths


def sort_files_by_largest_function(files_data: dict) -> dict:
    """
    Sort files by largest function size.

    :param files_data: Mapping of filename to its analysis report dictionary.
    :return: Ordered mapping of files sorted by largest function size descending.
    """

    max_sizes = {}  # Verify mapping from filename to its largest function size across all categories

    for fname, freport in files_data.items():  # Iterate over collected per-file reports to compute maxima
        max_fn_size = 0  # Initialize maximum function size for this file to zero

        top_list = freport.get("top-level functions", [])  # Retrieve top-level function entries list if present
        for entry in top_list:  # Iterate each top-level function entry to update maximum
            size = entry.get("function_size", 0)  # Read function_size value or default to zero
            if size > max_fn_size:  # Verify if this function's size is larger than current maximum
                max_fn_size = size  # Update maximum with larger size found

        nested_list = freport.get("nested functions", [])  # Retrieve nested function entries list if present
        for entry in nested_list:  # Iterate each nested function entry to update maximum
            size = entry.get("function_size", 0)  # Read function_size value or default to zero
            if size > max_fn_size:  # Verify if this function's size is larger than current maximum
                max_fn_size = size  # Update maximum with larger size found

        classes_dict = freport.get("classes", {})  # Retrieve classes mapping of lists of method entries
        for class_methods in classes_dict.values():  # Iterate lists of methods for every class in the report
            for entry in class_methods:  # Iterate each method entry inside the class methods list
                size = entry.get("function_size", 0)  # Read function_size value or default to zero
                if size > max_fn_size:  # Verify if this method's size is larger than current maximum
                    max_fn_size = size  # Update maximum with larger size found

        max_sizes[fname] = max_fn_size  # Store the computed maximum function size for this file

    sorted_fnames = sorted(
        max_sizes.items(), key=lambda kv: kv[1], reverse=True
    )  # Sort tuples (filename, max_size) by max_size desc

    sorted_files = {}  # Initialize ordered mapping for sorted files to preserve JSON insertion order
    for fname, _ in sorted_fnames:  # Iterate sorted filenames in desired order
        sorted_files[fname] = files_data[
            fname
        ]  # Copy original per-file report into ordered mapping maintaining internal structure

    return sorted_files  # Return ordered mapping of files sorted by largest function size


def process_multiple_files() -> None:
    """
    Discovers and processes all Python files in the project directories.

    :param: None
    :return: None
    """

    output_path = Path(
        "./Scripts/function_size_report-general.json"
    )  # Build the output path with the general suffix for multi-file mode
    python_files = discover_python_files()  # Discover all Python files in the current and Scripts directories

    print(
        f"{BackgroundColors.GREEN}Discovered {BackgroundColors.CYAN}{len(python_files)}{BackgroundColors.GREEN} Python"
        f" files for analysis.{Style.RESET_ALL}"
    )  # Log the number of discovered files

    files_data = {}  # Initialize empty dictionary to store per-file analysis results

    for filepath in python_files:  # Iterate over each discovered Python file
        print(
            f"{BackgroundColors.GREEN}Analyzing file: {BackgroundColors.CYAN}{filepath.name}{Style.RESET_ALL}"
        )  # Log the current file being analyzed
        file_report = analyze_file(filepath)  # Analyze the current Python file
        files_data[filepath.name] = file_report  # Store the per-file report under the filename key

    sorted_files = sort_files_by_largest_function(files_data)  # Sort files by largest function size descending

    multi_report = {  # Build the multi-file report dictionary with sorted files mapping
        "total_files_processed": len(python_files),  # Store the total number of processed files
        "files": sorted_files,  # Store the per-file analysis results in sorted order
    }  # End multi_report construction

    save_report(multi_report, output_path)  # Save the multi-file report to disk

    print(
        f"{BackgroundColors.GREEN}Total files processed: {BackgroundColors.CYAN}{len(python_files)}{Style.RESET_ALL}"
    )  # Log the total number of processed files


def to_seconds(obj):
    """
    Converts various time-like objects to seconds.

    :param obj: The object to convert (can be int, float, timedelta, datetime, etc.).
    :return: The equivalent time in seconds as a float, or None if conversion fails.
    """

    if obj is None:  # Verify if the object is None before attempting conversion
        return None  # Return None to signal failure to convert
    if isinstance(obj, (int, float)):  # Verify if the object is already numeric
        return float(obj)  # Return as float seconds directly
    if hasattr(obj, "total_seconds"):  # Verify if the object is a timedelta-like type
        try:  # Attempt to call total_seconds on the object
            return float(obj.total_seconds())  # Return total seconds from the timedelta
        except Exception:  # Handle conversion error and fall through
            pass  # Fall through on conversion error
    if hasattr(obj, "timestamp"):  # Verify if the object is a datetime-like type
        try:  # Attempt to call timestamp on the object
            return float(obj.timestamp())  # Return seconds since epoch from the datetime
        except Exception:  # Handle conversion error and fall through
            pass  # Fall through on conversion error
    return None  # Return None if no conversion was successful


def calculate_execution_time(start_time, finish_time=None):
    """
    Calculates the execution time between two time values and returns a human-readable string.

    :param start_time: The start time value (datetime, timedelta, int, or float).
    :param finish_time: The finish time value (datetime, timedelta, int, or float), or None for single-argument mode.
    :return: A human-readable string representation of the elapsed time such as "1h 2m 3s".
    """

    if finish_time is None:  # Verify if operating in single-argument mode
        total_seconds = to_seconds(start_time)  # Attempt to convert the single value to seconds
        if total_seconds is None:  # Verify if conversion returned None
            try:  # Attempt numeric coercion as fallback
                total_seconds = float(start_time)  # Coerce the value to float seconds
            except Exception:  # Handle coercion failure
                total_seconds = 0.0  # Default to zero on coercion failure
    else:  # Operate in two-argument mode to compute the difference
        st = to_seconds(start_time)  # Convert start time to seconds
        ft = to_seconds(finish_time)  # Convert finish time to seconds
        if st is not None and ft is not None:  # Verify both conversions succeeded
            total_seconds = ft - st  # Compute elapsed seconds by direct subtraction
        else:  # Fall back to alternative subtraction methods
            try:  # Attempt datetime/timedelta subtraction
                delta = finish_time - start_time  # Subtract the two time values
                total_seconds = float(delta.total_seconds())  # Extract seconds from the resulting timedelta
            except Exception:  # Handle subtraction failure
                try:  # Attempt final numeric coercion
                    total_seconds = float(finish_time) - float(start_time)  # Coerce both values and subtract
                except Exception:  # Handle numeric coercion failure
                    total_seconds = 0.0  # Default to zero on final failure

    if total_seconds is None:  # Verify total_seconds is not None before proceeding
        total_seconds = 0.0  # Default to zero if conversion produced None
    if total_seconds < 0:  # Verify total_seconds is non-negative
        total_seconds = abs(total_seconds)  # Use the absolute value for negative durations

    days = int(total_seconds // 86400)  # Compute full days from total seconds
    hours = int((total_seconds % 86400) // 3600)  # Compute remaining hours after days
    minutes = int((total_seconds % 3600) // 60)  # Compute remaining minutes after hours
    seconds = int(total_seconds % 60)  # Compute remaining seconds after minutes

    if days > 0:  # Verify if the duration includes full days
        return f"{days}d {hours}h {minutes}m {seconds}s"  # Return formatted days+hours+minutes+seconds string
    if hours > 0:  # Verify if the duration includes full hours
        return f"{hours}h {minutes}m {seconds}s"  # Return formatted hours+minutes+seconds string
    if minutes > 0:  # Verify if the duration includes full minutes
        return f"{minutes}m {seconds}s"  # Return formatted minutes+seconds string
    return f"{seconds}s"  # Return formatted seconds-only string


def play_sound():
    """
    Plays a sound when the program finishes and skips if the operating system is Windows.

    :param: None
    :return: None
    """

    current_os = platform.system()  # Retrieve the current operating system name
    if current_os == "Windows":  # Verify if the OS is Windows
        return  # Skip sound playback on Windows

    if verify_filepath_exists(SOUND_FILE):  # Verify if the sound file exists
        if current_os in SOUND_COMMANDS:  # Verify if the OS has a mapped sound command
            os.system(f"{SOUND_COMMANDS[current_os]} {SOUND_FILE}")  # Execute the OS-specific sound command
        else:  # Handle unsupported operating system for sound playback
            print(
                f"{BackgroundColors.RED}The {BackgroundColors.CYAN}{current_os}{BackgroundColors.RED} is not in the"
                f" {BackgroundColors.CYAN}SOUND_COMMANDS dictionary{BackgroundColors.RED}. Please add"
                f" it!{Style.RESET_ALL}"
            )  # Log the unsupported OS error message
    else:  # Handle missing sound file
        print(
            f"{BackgroundColors.RED}Sound file {BackgroundColors.CYAN}{SOUND_FILE}{BackgroundColors.RED} not found."
            f" Make sure the file exists.{Style.RESET_ALL}"
        )  # Log the missing sound file error message


def main():
    """
    Main function.

    :param: None
    :return: None
    """

    print(
        f"{BackgroundColors.CLEAR_TERMINAL}{BackgroundColors.BOLD}{BackgroundColors.GREEN}Welcome to the"
        f" {BackgroundColors.CYAN}Function Size Reporter{BackgroundColors.GREEN} program!{Style.RESET_ALL}",
        end="\n\n",
    )  # Output the welcome message

    start_time = datetime.datetime.now()  # Get the start time of the program

    target_path = resolve_target_path(
        TARGET_FILE_PATH
    )  # Resolve the configured TARGET_FILE_PATH to a validated Path object or None

    is_multi_file_mode = (
        TARGET_FILE_PATH is None
        or not str(TARGET_FILE_PATH).strip()
        or (target_path is not None and target_path.exists() and target_path.is_dir())
    )  # Determine if multi-file mode is active based on TARGET_FILE_PATH value

    if not is_multi_file_mode:  # Verify if single-file mode is active
        if not process_single_file(
            target_path, TARGET_FILE_PATH
        ):  # Process the single target file and verify if it completed successfully
            return  # Exit the main function early if single-file processing failed
    else:  # Handle multi-file mode when TARGET_FILE_PATH is None or empty
        process_multiple_files()  # Process all discovered Python files in multi-file mode

    finish_time = datetime.datetime.now()  # Get the finish time of the program
    print(
        f"{BackgroundColors.GREEN}Start time:"
        f" {BackgroundColors.CYAN}{start_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{BackgroundColors.GREEN}Finish time:"
        f" {BackgroundColors.CYAN}{finish_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{BackgroundColors.GREEN}Execution"
        f" time: {BackgroundColors.CYAN}{calculate_execution_time(start_time, finish_time)}{Style.RESET_ALL}"
    )  # Log the execution timing information
    print(
        f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Program finished.{Style.RESET_ALL}"
    )  # Log the program completion message
    (
        atexit.register(play_sound) if RUN_FUNCTIONS["Play Sound"] else None
    )  # Register the play_sound function to be called when the program finishes


if __name__ == "__main__":
    """
    This is the standard boilerplate that calls the main() function.

    :return: None
    """

    main()  # Call the main function
