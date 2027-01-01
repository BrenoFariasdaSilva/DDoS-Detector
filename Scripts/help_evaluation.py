"""Describe the baseline Make launcher without importing the experiment."""

from dataclasses import replace

from Scripts.help_main import options
from Scripts.help_pages import Arguments, Operation


def experiment(
    target: str,
    *,
    purpose: str,
    presets: str,
    yaml: str,
    inputs: str,
    outputs: str,
    effects: str,
    errors: str,
    examples: tuple[str, ...],
    arguments: Arguments,
    log_directory: str = "./Logs",
) -> Operation:
    """Describe RUN_AND_LOG recipes whose script and application log share the target name."""
    return Operation(
        target=target,
        purpose=purpose,
        unix=(
            "venv/bin/python3 -m utils.service_setup prepare-experiment before launch. "
            f"Foreground uses the same interpreter with -m utils.service_setup run-experiment ./{target}.py. "
            f"Detached runs use -m utils.detached launch with a log path and ./{target}.py."
        ),
        windows=f"venv/Scripts/python.exe -m utils.service_setup run-experiment ./{target}.py in the foreground only.",
        prerequisites=(
            "Run GNU Make at the repository root. experiment-dependencies creates a missing venv with "
            "python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt "
            "and runs utils.table_images. Allow network access for installation."
        ),
        presets=presets,
        make=(
            "VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. "
            "PYTHON overrides the environment interpreter for installation and launch. "
            "Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch."
        ),
        environment=(
            "OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). "
            "Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached."
        ),
        yaml=yaml,
        precedence="Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.",
        inputs=inputs,
        outputs=outputs,
        effects=effects,
        logs=(
            f"The application opens {log_directory}/{target}.log, clearing it on the initial attempt. Unix detached"
            f" output also opens LOG_DIR/LOG_FILE for append (defaults ./Logs and {target}.log). Use a distinct"
            " LOG_FILE name to separate these streams. These variables do not relocate the application log."
        ),
        errors=errors,
        quoting=(
            "Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. "
            "Examples use POSIX quoting with double quotes around paths containing spaces."
        ),
        examples=examples,
        arguments=arguments,
    )


def evaluation() -> Operation:
    """Describe the main recipe separately from its shared parser and recovery options."""
    return experiment(
        "main",
        purpose="Train and evaluate baseline classifiers on the datasets selected in main.py.",
        presets="No injected script options, subcommands, positional inputs or flag abbreviations.",
        yaml=(
            "Linux service preparation reads repository config.yaml independently of --config. "
            "Linux provider selection also checks telegram.enabled there. In the selected evaluation file, "
            "telegram.enabled controls notifications and telegram.verify_env controls environment verification "
            "(both boolean, default true). Service setup failure can suppress delivery. "
            "The models section does not select baseline classifiers."
        ),
        inputs=(
            "DATASETS in main.py selects Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv and "
            "Feature_Analysis/Genetic_Algorithm_Results.txt under that dataset directory. "
            "Strict provenance rejects this legacy feature list even when present because the training population "
            "is unknown. Compatibility mode warns and continues without feature selection if the list is missing."
        ),
        outputs="Dataset Results directories hold classification reports, extended metrics and summaries.",
        effects=(
            "Creates the log directory, clears the terminal and may provision Linux services, send Telegram "
            "notifications, record provenance and restart after OOM. Training can consume substantial CPU and memory. "
            "Successful evaluation can play a local completion sound on exit. "
            "Detached launch success does not establish training success."
        ),
        errors=(
            "Check interpreter paths, terminal settings, service preparation, input files and label selection. "
            "Make reports failed recipes. Inspect detached logs for later errors."
        ),
        examples=(
            "make main",
            """make main ARGS='--config "profiles/local run.yaml" --target-column Label'""",
            "make main DETACH=1 LOG_FILE=baseline-launch.log ARGS=--oom-max-restart-attempts=2",
        ),
        arguments=options(),
    )


def delegate(target: str, operation: Operation, purpose: str) -> Operation:
    """Retain the actual launcher and settings for an alias with a single prerequisite and no recipe."""
    source = operation.target
    return replace(
        operation,
        target=target,
        purpose=f"{purpose} Delegate to {source} without additional flags. " + operation.purpose,
        prerequisites=f"The {target} goal requires {source} and has no recipe of its own. " + operation.prerequisites,
        examples=tuple(example.replace(f"make {source}", f"make {target}", 1) for example in operation.examples),
    )


def default_evaluation() -> Operation:
    """Expose the default goal with main's launcher, options and operational requirements."""
    return delegate("all", evaluation(), "Default goal for bare make.")
