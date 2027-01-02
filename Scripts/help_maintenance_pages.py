"""Describe maintenance recipes from fixed contracts without importing any operational script."""

from Scripts.help_maintenance import options
from Scripts.help_pages import Operation

_FILES = {
    "comments_standardizer": (
        (
            "Back up writable Python sources, including untracked work. A custom VENV inside the scan tree"
            " may be rewritten if its name is outside IGNORE_DIRS."
        ),
        "Review changes in place, including files outside Git. Check diffs before staging anything.",
    ),
    "configuration_sections_standardizer": (
        "Provide sanitized repository config.yaml. Check both destination paths and permissions first.",
        (
            "Inspect config.yaml and config.yaml.example for lost settings or exposed secrets before staging."
            " The writes are sequential and can leave the files inconsistent."
        ),
    ),
    "function_order_validator": (
        "Provide readable UTF-8 Python sources. The scan can include custom environment directories.",
        "Check the current run for findings before relying on Scripts/functions_order_report.json.",
    ),
    "function_size_reporter": (
        "Provide parseable Python files in the repository root and Scripts. Check for duplicate basenames.",
        "Inspect Scripts/function_size_report-general.json for per-file statistics ordered by largest function.",
    ),
    "functions_committer": (
        (
            "Requires Git on PATH, an authorized checkout, valid source markers and configured Git identity."
            " Confirm the target file, branch, staged content, upstream and authentication before execution."
        ),
        (
            "Inspect the working file, index, local history and remote. A successful commit does not guarantee"
            " a successful push. Do not retry automatically after a failure."
        ),
    ),
    "imports_placement": (
        "Provide readable UTF-8 Python sources and write access to Scripts and the parent-level Logs directory.",
        "Check Scripts/imports_placement_report.json for import locations. Review lazy imports before moving any.",
    ),
    "imports_scanner": (
        "Provide readable UTF-8 Python files. The scan omits sibling trees such as utils and tests.",
        "Read the file count, paths and sorted module list in console output or the log. No JSON report.",
    ),
    "readme_committer": (
        (
            "Back up README.md. Configured runs require write access, Git on PATH, an authorized branch,"
            " configured identity and push access. Check heading matches, including lines inside code fences."
        ),
        (
            "Empty markers can yield a validation message and a successful exit without commits."
            " After a configured run inspect the document, index, history and remote before retrying."
        ),
    ),
    "standalone_comments_cleaner": (
        (
            "Check FILES in Scripts/standalone_comments_cleaner.py for the exact writable targets."
            " The list covers 11 root files and 8 paths under Scripts. It does not use the Git index."
        ),
        "Review each file in place, including untracked edits. No backup or automatic rollback is created.",
    ),
    "unused_functions_finder": (
        "Provide readable UTF-8 Python sources and write access to Scripts. Custom environments can enter the scan.",
        "Check the latest run before using Scripts/unused_functions_report.json. Findings alone do not fail Make.",
    ),
}


def _logs(stem: str) -> str:
    """Separate the script logger from the launcher stream and identify default path collisions."""
    outside = stem in {"comments_standardizer", "imports_placement"}
    directory = "../Logs" if outside else "./Logs"
    overlap = (
        "The default script log is outside the repository."
        if outside
        else "The defaults collide. Startup may erase prior output and mirrored lines can appear twice."
    )
    return (
        f"The worker normally truncates {directory}/{stem}.log on startup and mirrors output there."
        f" Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/{stem}.log."
        f" {overlap} Choose a distinct LOG_FILE. Make log settings do not relocate the worker log."
    )


def operation(target: str) -> Operation:
    """Bind a reviewed maintenance target to its parser and fixed Make launcher, rejecting unknown names."""
    inputs, outputs = _FILES[target]
    stem = "readme_sections_committer" if target == "readme_committer" else target
    arguments = options(stem)
    script = f"./Scripts/{stem}.py"
    yaml = (
        "The worker rewrites repository config.yaml as data. Its contents do not select the operation."
        if target == "configuration_sections_standardizer"
        else "The worker has no YAML settings."
    )
    examples: tuple[str, ...] = (f"make {target} help", f"make {target} DETACH=")
    if target in {
        "function_order_validator",
        "function_size_reporter",
        "imports_placement",
        "imports_scanner",
        "unused_functions_finder",
    }:
        examples += (f'make {target} DETACH=1 LOG_DIR="launch logs" LOG_FILE=report-launch.log',)
    return Operation(
        target=target,
        purpose=str(arguments.parser.description),
        unix=(
            f"Foreground uses venv/bin/python3 -m utils.service_setup run-experiment {script}."
            f" Detached launch uses the same interpreter with -m utils.detached launch, a log path and {script}."
            " RUN_AND_LOG skips prepare-experiment for this maintenance target."
        ),
        windows=(
            f"Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment {script}."
            " DETACH and LOG_FILE have no effect."
        ),
        prerequisites=(
            "From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing"
            " environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images."
            " Recursive make services-setup invokes utils.service_setup before the script."
        ),
        presets=(
            "No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only"
            " standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help."
            " Mixed help is invalid. Unknown arguments can still run the full operation."
        ),
        make=(
            "VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on"
            " Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively."
            " LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults"
            " to empty for foreground. Any nonempty value including 0 requests background execution."
        ),
        environment=(
            "OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config."
            " For setup state use absolute XDG_STATE_HOME from the selected producer or local provider,"
            " then the inherited value, then ~/.local/state. See make dependencies help for installation"
            " and provider settings."
            " Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input."
        ),
        yaml=yaml
        + " Linux service setup independently reads repository config.yaml when present."
        " telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution"
        " defaults. Maintenance scripts do not run as supervised experiments.",
        precedence=(
            "Command-line assignments override Make defaults and inherited ARGS, empty by default."
            " Explicit PYTHON overrides the path derived from VENV. Only script constants control the task."
            " VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound."
        ),
        inputs=inputs,
        outputs=outputs,
        effects=(
            "Setup can download packages and browsers, install Linux libraries and provision user services."
            " Make creates LOG_DIR and clears the terminal. The script can change its process title and play"
            " a local sound on completion outside Windows. Only the help example skips setup and execution."
        ),
        logs=_logs(stem),
        errors=(
            "Check setup errors, terminal support, file permissions and script output. A successful detached"
            " launch does not establish task success. Avoid competing runs and preserve backups."
        ),
        quoting="Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.",
        examples=examples,
        arguments=arguments,
    )
