"""Describe quality, rewrite and dependency snapshot recipes without running tools or reading the index."""

from Scripts.help_pages import NoArguments, Operation

_TRACKED = (
    "TRACKED_PYTHON uses git ls-files -z -- '*.py' and splits NUL-delimited UTF-8 names."
    " Tools receive indexed paths as separate arguments and read working files, including unstaged edits."
    " Add new files to the index for coverage. Untracked files are absent from the list."
)
_TOOLS = "CHECK_PYTHON runs PYTHON -W error -c to launch each module with -W error and the tracked paths."
_LINT = "pyproject.toml selects Ruff E4, E7, E9, F and W. .flake8 sets 120 columns and extends ignores with E203."
_BLACK = (
    "Black uses pyproject.toml with Python 3.12, 120 columns, preview, string processing and skipped normalization."
)
_TYPES = "pyproject.toml targets Python 3.12, checks untyped function bodies and exempts selected missing imports."
_PIP = "Check installed package metadata for missing or incompatible dependencies. No requirements file comparison."


def _quality(
    target: str,
    purpose: str,
    command: str,
    presets: str,
    inputs: str,
    outputs: str,
    errors: str,
    *,
    effects: str = "No requested source rewrites. Python and tools may write caches.",
    pip: bool = False,
) -> Operation:
    """Share environment creation and fixed argument handling while keeping the freeze executable independent."""
    make = (
        "VENV defaults to venv. PYTHON_CMD creates it using python3 on Unix or python on Windows."
        " PYTHON defaults to VENV/bin/python3 or VENV/Scripts/python.exe respectively."
        " No positional arguments, subcommands or ARGS forwarding."
    )
    if pip:
        make += " PIP defaults to VENV/bin/pip on Unix or VENV/Scripts/pip.exe on Windows."
    return Operation(
        target=target,
        purpose=purpose,
        unix=f"venv/bin/{'pip' if pip else 'python3'} {command}",
        windows=f"venv/Scripts/{'pip' if pip else 'python'}.exe {command}",
        prerequisites=(
            "Use GNU Make at the repository root. A missing VENV path triggers PYTHON_CMD -m venv followed"
            " by PYTHON -m pip install --no-user --upgrade pip, which may use the network. Existing paths"
            " skip both steps, even if incomplete. No project or developer packages are installed automatically."
        ),
        presets=presets,
        make=make,
        environment="OS selects platform defaults. PATH must resolve the bootstrap command and any required Git.",
        yaml="No YAML settings or configuration overrides through ARGS.",
        precedence=(
            "Command-line assignments override Makefile defaults. Explicit executable paths override paths"
            " derived from VENV. Use a trusted environment and one executable path per variable."
        ),
        inputs=inputs,
        outputs=outputs,
        effects=effects,
        errors="Make reports failures as nonzero. Check the selected environment and permissions. " + errors,
        quoting="Quote assignments containing spaces. Pass Make variables outside ARGS.",
        examples=(f"make {target}", f'make {target} VENV="quality tools"'),
        arguments=NoArguments.VERIFIED,
    )


def check_build() -> Operation:
    """Enumerate the five independent prerequisites and distinguish aggregate checks from tests and repair."""
    return _quality(
        "check-build",
        "Run syntax, lint, formatting, type and installed dependency checks.",
        "is the default interpreter for the prerequisite recipes. No separate build recipe.",
        "Serial order is check-syntax, check-lint, check-format, check-types, check-dependencies."
        " Parallel Make may overlap these checks. Includes no tests, check-docstrings, check-help or fixes.",
        _TRACKED + " Install project requirements and dev-dependencies first. " + _TOOLS,
        "Compilation count followed in serial mode by Ruff, Flake8, Black, mypy and pip check results."
        " See each prerequisite page for its exact flags and settings.",
        "A failed prerequisite fails the aggregate. Rerun that target alone for diagnostics.",
    )


def check_syntax() -> Operation:
    """Describe in-memory compilation and the assertion guarding an empty Python inventory."""
    return _quality(
        "check-syntax",
        "Compile tracked Python sources without executing them.",
        "-W error -c with an inline compile loop.",
        "Read each path as bytes and compile in exec mode under the selected Python. Warnings become errors.",
        _TRACKED,
        "Print the compiled file count on success. The loop writes no compiled files.",
        "Check missing paths, syntax and warnings. An empty list fails the assertion unless assertions are disabled.",
    )


def check_lint() -> Operation:
    """Separate the two ordered lint commands and their rule sources."""
    return _quality(
        "check-lint",
        "Check Python style and static lint rules.",
        "-W error -m ruff check then PYTHON -W error -m flake8",
        _TOOLS + " " + _LINT,
        _TRACKED + " Install dev-dependencies first.",
        "Reports lint findings without requesting automatic fixes.",
        "A Ruff failure normally stops the recipe before Flake8. Resolve diagnostics and rerun both.",
    )


def check_format() -> Operation:
    """Explain Black's check-only mode separately from the style rewrite."""
    return _quality(
        "check-format",
        "Find Python files that Black would reformat.",
        "-W error -m black --check",
        _TOOLS + " " + _BLACK,
        _TRACKED + " Install dev-dependencies first.",
        "Reports formatting differences without applying them.",
        "Check the Black version and parse errors. Review local edits before considering fix-style.",
    )


def check_types() -> Operation:
    """Identify the package roots and external typing inputs required by mypy."""
    return _quality(
        "check-types",
        "Run mypy with explicit package bases.",
        "-W error -m mypy --explicit-package-bases",
        _TOOLS + " " + _TYPES,
        _TRACKED + " Install project packages and development stubs. mypy can also follow imports.",
        "Reports type and import diagnostics.",
        "Check package roots, MYPYPATH, installed stubs and duplicate module names.",
    )


def check_dependencies() -> Operation:
    """Describe installed distribution consistency independently of project pins and source checks."""
    return _quality(
        "check-dependencies",
        "Verify dependency compatibility in the selected Python environment.",
        "-m pip check.",
        _PIP + " Uses PYTHON independently of PIP.",
        "Requires pip. No Git inventory or development tools required.",
        "Reports conflicts or success. A fresh environment can pass without project packages.",
        "Inspect the reported distribution names and version ranges. No repair is attempted.",
    )


def fix_style() -> Operation:
    """Identify both writing passes and limit the Ruff fix list without limiting Black."""
    return _quality(
        "fix-style",
        "Rewrite tracked Python files in place. Preserve a backup of local edits first.",
        "-W error -m black then PYTHON -W error -m ruff check --fix --fixable W291,W292,W293",
        _TOOLS
        + " "
        + _BLACK
        + " Ruff fixes only trailing whitespace, missing final newline and blank-line whitespace.",
        _TRACKED + " Install dev-dependencies first. Avoid simultaneous edits.",
        "Review git diff and rerun check-build. Other enabled Ruff rules can still report findings.",
        "Black failure normally stops Ruff. Either pass can leave partial edits even if Make fails.",
        effects="Black can reformat whole files beyond the three Ruff rules. Both passes can change unstaged work.",
    )


def generate_requirements() -> Operation:
    """Warn that the shell truncates the tracked dependency list before invoking the selected pip."""
    return _quality(
        "generate_requirements",
        "Replace requirements.txt with a package snapshot. Back up the existing file before running.",
        "freeze > requirements.txt",
        "PIP freeze without filters and without --all. PYTHON does not select PIP.",
        "Use the intended populated environment. No Git inventory. A new environment may yield an empty snapshot.",
        "Review requirements.txt for development packages, local paths and private URLs before sharing.",
        "Check PIP and the output directory. A failed command can leave an empty or partial file.",
        effects="Shell redirection truncates requirements.txt before pip starts, even if the executable is missing.",
        pip=True,
    )
