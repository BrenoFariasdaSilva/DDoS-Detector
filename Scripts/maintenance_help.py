"""Intercept inspection requests before legacy maintenance scripts can import operational dependencies."""

import argparse
from pathlib import Path
import sys

_SCAN = (
    " Recursively walk ROOT_DIR, the repository root, including untracked .py files. IGNORE_DIRS excludes"
    " .assets, .git, .github, .idea, __pycache__, Datasets, env, Logs and venv."
)

DESCRIPTIONS = {
    "comments_standardizer": (
        "Rewrite Python comments in place."
        + _SCAN
        + " Normalize capitalization and inline spacing using"
        " comment tokens. Modified files are overwritten as UTF-8 without a backup. Check directives, encoding"
        " and the entire diff before keeping changes. A failure can leave a partial rewrite."
    ),
    "configuration_sections_standardizer": (
        "Sort repository config.yaml recursively and group sections using Python filenames from the root"
        " and Scripts. Write the resulting YAML first to config.yaml and then to config.yaml.example."
        " Private values can enter the tracked example without redaction. Use sanitized input only and back"
        " up both files. Missing or empty input can replace the example with an empty configuration plus"
        " headers. Comments and formatting can change. Check both outputs even on a successful exit."
    ),
    "function_order_validator": (
        "Report repeated synchronous function names and possible calls before definition within each file."
        + _SCAN
        + " This AST heuristic checks simple call names, skips attribute calls and can conflate scopes"
        " or flag recursion. Parse errors can stop the scan. Findings overwrite Scripts/functions_order_report.json."
        " No findings leave any previous report in place. Findings alone do not cause a failing exit."
    ),
    "function_size_reporter": (
        "Measure line spans for synchronous and asynchronous functions, methods and nested functions."
        " With TARGET_FILE_PATH empty and MIN_FUNCTION_SIZE at 0 lines, scan .py files directly in the working"
        " directory and ./Scripts, including untracked files. No recursion. Overwrite"
        " ./Scripts/function_size_report-general.json. Equal filenames can replace earlier entries."
        " A configured single file uses ./Scripts/function_size_report-<stem>.json instead."
    ),
    "functions_committer": (
        "Warning! This command rewrites a file, creates real Git commits and runs git push."
        " FILE_PATH defaults to ./class_block_functions_committer.py relative to the working directory."
        " The script attempts to remove the inclusive range from START_FUNCTION validate_markers through"
        " END_FUNCTION extract_methods_between, then restore functions in reverse insertion order with"
        " three newlines as FUNCTION_SEPARATOR. Each step runs git add and git commit with COMMIT_PREFIX"
        " 'FEAT: Adding the' and waits three seconds. Unrelated staged changes can enter a commit."
        " Missing files or invalid markers can return early. Extraction can fail on ordinary definitions."
        " No rollback protects against incomplete files or partial history. Verify authorization, backups,"
        " branch, clean index, hooks and push destination before any run."
    ),
}


def build_parser(name: str, prog: str) -> argparse.ArgumentParser:
    """Build the help-only parser for a known script stem and display name, raising KeyError for unknown stems."""
    log_dir = "../Logs" if name == "comments_standardizer" else "./Logs"
    return argparse.ArgumentParser(
        prog=prog,
        allow_abbrev=False,
        description=DESCRIPTIONS[name],
        epilog=(
            "No operational flags, positional inputs, subcommands or dry run. Source constants control execution."
            " No YAML option overrides. VERBOSE defaults to false. Ordinary invocation can set a process title,"
            f" clear the terminal and truncate {log_dir}/{name}.log relative to the working directory."
            " RUN_FUNCTIONS enables a completion sound where supported. Use the repository root and an"
            " environment with project dependencies for actual work. Unrecognized arguments do not prevent"
            " execution. For offline help use one switch alone. Mixed help exits with status 2."
            f" Example: python -B Scripts/{name}.py --help"
        ),
    )


def intercept_help(path: str) -> None:
    """Exit before maintenance setup for help or invalid combinations, leaving ordinary argv untouched."""
    arguments = sys.argv[1:]
    if not any(token.partition("=")[0] in {"-h", "--h", "--he", "--hel", "--help"} for token in arguments):
        return
    script = Path(path)
    parser = build_parser(script.stem, script.name)
    if arguments not in (["-h"], ["--help"]):
        parser.error("use -h or --help alone")
    parser.parse_args(arguments)
