"""
================================================================================
Python Functions Validator (function_order_validator.py)
================================================================================
Author      : Breno Farias da Silva
Created     : 2026-01-27
Description :
    This script scans Python files under a specified root directory (ROOT_DIR)
    and verifies whether functions are defined in the correct order according
    to the call hierarchy: each called function must appear above the function
    that calls it. It also detects functions defined multiple times.

    Key features include:
        - AST-based parsing for precise detection of function definitions and calls
        - Recursive scanning of Python files (skips directories in IGNORE_DIRS)
        - JSON report generation listing function order violations and multiple definitions
        - Integration with logging and terminal output
        - Cross-platform handling and sound notification on completion

Usage:
    1. Edit ROOT_DIR if necessary to point to the target directory.
    2. Execute the script:
        $ python function_order_validator.py
    3. Verify the generated JSON report for function order issues.

Outputs:
    - Scripts/functions_order_report.json — structured report of order violations and multiple definitions

TODOs:
    - Add CLI arguments for root directory and output path
    - Include function line numbers in the report
    - Add auto-correction or refactoring suggestion
    - Add logging instead of print statements

Dependencies:
    - Python >= 3.8
    - Standard library only (os, sys, ast, json, pathlib, typing, datetime, atexit, colorama)

Assumptions & Notes:
    - ROOT_DIR contains Python source files to scan
    - Files in IGNORE_DIRS are skipped
    - The report includes order violations and multiple function definitions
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


import ast  # For parsing Python code into an AST
import atexit  # For playing a sound when the program finishes
import datetime  # For getting the current date and time
import json  # For saving the function order report
import os  # For running a command in the terminal
import platform  # For getting the operating system name
import sys  # For system-specific parameters and functions
from collections import Counter  # For counting duplicates
from colorama import Style  # For coloring the terminal
from pathlib import Path  # For handling file paths
from typing import Any, Dict, List  # For type hinting

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)  # Project root directory
if PROJECT_ROOT not in sys.path:  # Ensure project root is in sys.path
    sys.path.insert(0, PROJECT_ROOT)  # Insert at the beginning
from Logger import (  # noqa: E402 - CLI/path bootstrap
    Logger,
    SAO_PAULO_TIMEZONE_NAME,
)  # For logging output to both terminal and file  # noqa: E402 - direct-script path bootstrap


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
ROOT_DIR = str(Path(__file__).resolve().parent / "..")  # Directory to scan
IGNORE_DIRS = {  # Directories to ignore during the scan
    ".assets",
    ".git",
    ".github",
    ".idea",
    "__pycache__",
    "Datasets",
    "env",
    "Logs",
    "venv",
}
OUTPUT_FILE = os.path.abspath(os.path.join(ROOT_DIR, "Scripts", "functions_order_report.json"))  # Output JSON file path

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


# Class Definitions:


class FunctionASTVisitor(ast.NodeVisitor):
    """
    AST visitor class to collect function definitions and function calls
    from a Python source file.

    Attributes:
        defined_funcs (List[str]): Names of functions defined in the file.
        called_funcs_map (Dict[str, List[str]]): Map of function names to functions they call.
        current_function (str | None): Tracks the function currently being visited.
    """

    def __init__(self):
        """
        Initializes the FunctionASTVisitor instance with empty lists and dictionaries
        to store function definitions and call relationships.
        """

        self.defined_funcs: List[str] = []  # List to store defined function names
        self.called_funcs_map: Dict[str, List[str]] = {}  # Map function -> functions it calls
        self.current_function: str | None = None  # Currently visited function

    def visit_FunctionDef(self, node):
        """
        Visits a function definition node in the AST.

        Records the function name, initializes its call list, and traverses child nodes.

        :param node: ast.FunctionDef node representing a function definition
        :return: None
        """

        func_name = node.name  # Get the function name
        self.defined_funcs.append(func_name)  # Add the function name to the defined functions list
        self.current_function = func_name  # Set the current function being visited
        self.called_funcs_map[func_name] = []  # Initialize the call list for this function
        self.generic_visit(node)  # Visit child nodes
        self.current_function = None  # Reset the current function

    def visit_Call(self, node):
        """
        Visits a function call node in the AST.

        If the call is a simple function call (not a method), adds it to the current function's call list.

        :param node: ast.Call node representing a function call
        :return: None
        """

        if (
            isinstance(node.func, ast.Name) and self.current_function
        ):  # If the call is a simple function call and we are inside a function
            self.called_funcs_map[self.current_function].append(
                node.func.id
            )  # Add the called function to the current function's call list
        self.generic_visit(node)  # Visit child nodes


# Functions Definitions:


def verbose_output(true_string="", false_string=""):
    """
    Outputs a message if the VERBOSE constant is set to True.

    :param true_string: The string to be outputted if the VERBOSE constant is set to True.
    :param false_string: The string to be outputted if the VERBOSE constant is set to False.
    :return: None
    """

    if VERBOSE and true_string != "":  # If VERBOSE is True and a true_string was provided
        print(true_string)  # Output the true statement string
    elif false_string != "":  # If a false_string was provided
        print(false_string)  # Output the false statement string


def is_ignored(path: str) -> bool:
    """
    Determines whether a given path should be ignored based on the IGNORE_DIRS set.

    :param path: Path to a file or directory
    :return: True if any part of the path matches a directory in IGNORE_DIRS, False otherwise
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Verifying if the path should be ignored:"
        f" {BackgroundColors.CYAN}{path}{Style.RESET_ALL}"
    )  # Output the verbose message

    parts = set(Path(path).parts)  # Split the path into its components
    return bool(parts.intersection(IGNORE_DIRS))  # Return True if any part is in IGNORE_DIRS


def collect_python_files(root_dir: str) -> List[str]:
    """
    Recursively collects all Python (.py) files under a root directory, skipping ignored directories.

    :param root_dir: Root directory to scan
    :return: List of absolute paths to Python files found under root_dir
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Collecting Python files under root directory:"
        f" {BackgroundColors.CYAN}{root_dir}{Style.RESET_ALL}"
    )  # Output the verbose message

    py_files = []  # Initialize list to store Python files

    for dirpath, dirnames, filenames in os.walk(root_dir):  # Walk through all directories and files under root_dir
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]  # Skip ignored directories

        for filename in filenames:  # Iterate over files
            if filename.endswith(".py"):  # Only consider Python files
                full_path = os.path.join(dirpath, filename)  # Get absolute path
                if os.path.isfile(full_path) and not is_ignored(full_path):  # Skip ignored paths
                    py_files.append(full_path)  # Add to list

    return py_files  # Return all Python files found


def extract_functions_and_calls(file_path: str) -> Dict[str, Any]:
    """
    Parses a Python file to extract all function definitions and function calls.

    Utilizes the FunctionASTVisitor class to traverse the AST of the file.

    :param file_path: Path to the Python file to parse
    :return: Dictionary with keys:
        - 'defined': list of function names defined in the file
        - 'called': list of function names called in the file
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Extracting functions and calls from file:"
        f" {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}"
    )  # Output the verbose message

    with open(file_path, "r", encoding="utf-8") as f:  # Open file with UTF-8 encoding
        source = f.read()  # Read the entire file content

    tree = ast.parse(source, filename=file_path)  # Parse the file into an AST

    visitor = FunctionASTVisitor()  # Instantiate the AST visitor
    visitor.visit(tree)  # Traverse the AST

    return {"defined": visitor.defined_funcs, "called": visitor.called_funcs_map}  # Return the collected data


def detect_function_order_violations(root_dir: str) -> Dict[str, Dict[str, List[str]]]:
    """
    Detects functions that are called before being defined and functions defined multiple times in Python files.

    :param root_dir: Root directory of Python project
    :return: Dict mapping relative file paths to dict with 'order_violations' and 'multiple_definitions'
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Detecting function order violations in root directory:"
        f" {BackgroundColors.CYAN}{root_dir}{Style.RESET_ALL}"
    )  # Output the verbose message

    violations: Dict[str, Dict[str, List[str]]] = {}  # Initialize dictionary to store violations
    py_files = collect_python_files(root_dir)  # Collect all Python files

    for py_file in py_files:  # Iterate over each Python file
        funcs_info = extract_functions_and_calls(py_file)  # Extract functions and calls
        defined_funcs = funcs_info["defined"]  # Get defined functions
        calls_map = funcs_info["called"]  # Get calls map
        defined_set = set()  # Set to track defined functions
        all_defined = set(defined_funcs)  # Set of all defined functions in the file
        file_violations = []  # List to store violations for this file

        for func in defined_funcs:  # Iterate over defined functions in order
            for called in calls_map.get(func, []):  # Verify each function it calls
                if (
                    called not in defined_set and called in all_defined
                ):  # If the called function is not yet defined and is user-defined in this file
                    file_violations.append(
                        f"Function '{func}' calls '{called}' before it is defined."
                    )  # Record the violation
            defined_set.add(func)  # Mark this function as defined
        duplicates = [
            name for name, count in Counter(defined_funcs).items() if count > 1
        ]  # Find functions defined multiple times
        if file_violations or duplicates:  # If there are violations or duplicates in this file
            rel_path = os.path.relpath(py_file, root_dir).replace("\\", "/")  # Get relative path
            violations[rel_path] = {
                "order_violations": file_violations,
                "multiple_definitions": duplicates,
            }  # Store data for this file
    return violations  # Return all violations found


def write_order_report(violations: Dict[str, Dict[str, List[str]]]):
    """
    Writes JSON report of function order violations and multiple definitions.

    :param violations: Dict mapping file paths to dict with violations and duplicates
    :return: None
    """

    verbose_output(
        f"{BackgroundColors.GREEN}Writing function order report to file: "
        f"{BackgroundColors.CYAN}{OUTPUT_FILE}{Style.RESET_ALL}"
    )  # Output the verbose message

    if not violations:  # If no issues found
        print("{BackgroundColors.GREEN}No function order violations or multiple definitions detected.{Style.RESET_ALL}")
        return  # Exit the function
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:  # Open output file with UTF-8 encoding
        json.dump(violations, file, indent=4)  # Write issues to JSON file
    print(
        f"{BackgroundColors.YELLOW}Function issues detected! Report saved to"
        f" {BackgroundColors.CYAN}{OUTPUT_FILE}{Style.RESET_ALL}"
    )


def to_seconds(obj):
    """
    Converts various time-like objects to seconds.

    :param obj: The object to convert (can be int, float, timedelta, datetime, etc.)
    :return: The equivalent time in seconds as a float, or None if conversion fails
    """

    if obj is None:  # None can't be converted
        return None  # Signal failure to convert
    if isinstance(obj, (int, float)):  # Already numeric (seconds or timestamp)
        return float(obj)  # Return as float seconds
    if hasattr(obj, "total_seconds"):  # Timedelta-like objects
        try:  # Attempt to call total_seconds()
            return float(obj.total_seconds())  # Use the total_seconds() method
        except Exception:
            pass  # Fallthrough on error
    if hasattr(obj, "timestamp"):  # Datetime-like objects
        try:  # Attempt to call timestamp()
            return float(obj.timestamp())  # Use timestamp() to get seconds since epoch
        except Exception:
            pass  # Fallthrough on error
    return None  # Couldn't convert


def calculate_execution_time(start_time, finish_time=None):
    """
    Calculates the execution time and returns a human-readable string.

    Accepts either:
    - Two datetimes/timedeltas: `calculate_execution_time(start, finish)`
    - A single timedelta or numeric seconds: `calculate_execution_time(delta)`
    - Two numeric timestamps (seconds): `calculate_execution_time(start_s, finish_s)`

    Returns a string like "1h 2m 3s".
    """

    if finish_time is None:  # Single-argument mode: start_time already represents duration or seconds
        total_seconds = to_seconds(start_time)  # Try to convert provided value to seconds
        if total_seconds is None:  # Conversion failed
            try:  # Attempt numeric coercion
                total_seconds = float(start_time)  # Attempt numeric coercion
            except Exception:
                total_seconds = 0.0  # Fallback to zero
    else:  # Two-argument mode: Compute difference finish_time - start_time
        st = to_seconds(start_time)  # Convert start to seconds if possible
        ft = to_seconds(finish_time)  # Convert finish to seconds if possible
        if st is not None and ft is not None:  # Both converted successfully
            total_seconds = ft - st  # Direct numeric subtraction
        else:  # Fallback to other methods
            try:  # Attempt to subtract (works for datetimes/timedeltas)
                delta = finish_time - start_time  # Try subtracting (works for datetimes/timedeltas)
                total_seconds = float(delta.total_seconds())  # Get seconds from the resulting timedelta
            except Exception:  # Subtraction failed
                try:  # Final attempt: Numeric coercion
                    total_seconds = float(finish_time) - float(start_time)  # Final numeric coercion attempt
                except Exception:  # Numeric coercion failed
                    total_seconds = 0.0  # Fallback to zero on failure

    if total_seconds is None:  # Ensure a numeric value
        total_seconds = 0.0  # Default to zero
    if total_seconds < 0:  # Normalize negative durations
        total_seconds = abs(total_seconds)  # Use absolute value

    days = int(total_seconds // 86400)  # Compute full days
    hours = int((total_seconds % 86400) // 3600)  # Compute remaining hours
    minutes = int((total_seconds % 3600) // 60)  # Compute remaining minutes
    seconds = int(total_seconds % 60)  # Compute remaining seconds

    if days > 0:  # Include days when present
        return f"{days}d {hours}h {minutes}m {seconds}s"  # Return formatted days+hours+minutes+seconds
    if hours > 0:  # Include hours when present
        return f"{hours}h {minutes}m {seconds}s"  # Return formatted hours+minutes+seconds
    if minutes > 0:  # Include minutes when present
        return f"{minutes}m {seconds}s"  # Return formatted minutes+seconds
    return f"{seconds}s"  # Fallback: only seconds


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


def play_sound():
    """
    Plays a sound when the program finishes and skips if the operating system is Windows.

    :param: None
    :return: None
    """

    current_os = platform.system()  # Get the current operating system
    if current_os == "Windows":  # If the current operating system is Windows
        return  # Do nothing

    if verify_filepath_exists(SOUND_FILE):  # If the sound file exists
        if current_os in SOUND_COMMANDS:  # If the platform.system() is in the SOUND_COMMANDS dictionary
            os.system(f"{SOUND_COMMANDS[current_os]} {SOUND_FILE}")  # Play the sound
        else:  # If the platform.system() is not in the SOUND_COMMANDS dictionary
            print(
                f"{BackgroundColors.RED}The {BackgroundColors.CYAN}{current_os}{BackgroundColors.RED} is not in the"
                f" {BackgroundColors.CYAN}SOUND_COMMANDS dictionary{BackgroundColors.RED}. Please add"
                f" it!{Style.RESET_ALL}"
            )
    else:  # If the sound file does not exist
        print(
            f"{BackgroundColors.RED}Sound file {BackgroundColors.CYAN}{SOUND_FILE}{BackgroundColors.RED} not found."
            f" Make sure the file exists.{Style.RESET_ALL}"
        )


def main():
    """
    Main function.

    :param: None
    :return: None
    """

    print(
        f"{BackgroundColors.CLEAR_TERMINAL}{BackgroundColors.BOLD}{BackgroundColors.GREEN}Welcome to the"
        f" {BackgroundColors.CYAN}Main Template Python{BackgroundColors.GREEN} program!{Style.RESET_ALL}",
        end="\n\n",
    )  # Output the welcome message
    start_time = datetime.datetime.now()  # Get the start time of the program

    violations = detect_function_order_violations(ROOT_DIR)  # Detect function order violations
    write_order_report(violations)  # Write the function order report

    finish_time = datetime.datetime.now()  # Get the finish time of the program
    print(
        f"{BackgroundColors.GREEN}Start time:"
        f" {BackgroundColors.CYAN}{start_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{BackgroundColors.GREEN}Finish time:"
        f" {BackgroundColors.CYAN}{finish_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{BackgroundColors.GREEN}Execution"
        f" time: {BackgroundColors.CYAN}{calculate_execution_time(start_time, finish_time)}{Style.RESET_ALL}"
    )  # Output the start and finish times
    print(
        f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Program finished.{Style.RESET_ALL}"
    )  # Output the end of the program message

    (
        atexit.register(play_sound) if RUN_FUNCTIONS["Play Sound"] else None
    )  # Register the play_sound function to be called when the program finishes


if __name__ == "__main__":
    """
    This is the standard boilerplate that calls the main() function.

    :return: None
    """

    main()  # Call the main function
