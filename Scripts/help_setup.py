"""Describe fixed Make setup recipes without probing interpreters, installing tools or reading user settings."""

from dataclasses import replace

from Scripts.help_pages import NoArguments, Operation

_MAKE = (
    "VENV selects the environment directory and defaults to venv. PYTHON selects the executable"
    " and defaults to VENV/bin/python3 on Unix or VENV/Scripts/python.exe on Windows. ARGS is not forwarded."
)
_ORDER = (
    "Command-line Make assignments override ordinary Makefile defaults and inherited settings."
    " Keep PYTHON inside the chosen environment. An explicit PYTHON overrides the path computed from VENV."
)
_QUOTING = 'Quote paths containing spaces as one assignment, for example VENV="local tools". Keep flags out of paths.'


def _packages(target: str, purpose: str, files: str, install: str) -> Operation:
    """Describe the shared environment prerequisite and the exact pip argument sequence for a package goal."""
    return Operation(
        target=target,
        purpose=purpose,
        unix=f"venv/bin/python3 -m pip install --no-user {install}",
        windows=f"venv/Scripts/python.exe -m pip install --no-user {install}",
        prerequisites=(
            "Run GNU Make from the repository root. If the VENV path is missing, Make runs PYTHON_CMD -m venv"
            " with that directory, then PYTHON -m pip install --no-user --upgrade pip. An existing path skips"
            " both steps even if incomplete. The package install runs on each invocation."
        ),
        presets="Fixed pip arguments. No package selectors or additional flags.",
        make=_MAKE + " PYTHON_CMD bootstraps with python3 on Unix or python on Windows by default.",
        environment="OS selects the platform. Check PATH for Python and pip settings for indexes and proxies.",
        yaml="No YAML settings. Neither execution nor telegram controls package installation.",
        precedence=_ORDER,
        inputs=files + " Use a writable environment with pip, compatible Python and access to the required packages.",
        outputs="Installs or updates packages in the selected Python environment.",
        effects="Can create directories, download packages, update caches and replace installed versions.",
        errors="Check venv support, permissions, wheels, versions and network. Partial installs can remain.",
        quoting=_QUOTING,
        examples=(f"make {target}", f'make {target} VENV="local tools"'),
        arguments=NoArguments.VERIFIED,
    )


def experiment_dependencies() -> Operation:
    """Explain production package installation and the no-argument table renderer preflight."""
    page = _packages(
        "experiment-dependencies",
        "Install packages and test PNGs.",
        "requirements.txt.",
        "-r requirements.txt",
    )
    probe = " then PYTHON -m utils.table_images"
    return replace(
        page,
        unix=page.unix + probe if page.unix else None,
        windows=page.windows + probe if page.windows else None,
        presets=(
            "After pip succeeds, run preflight with no options. The internal --render, --timeout-ms and --backend"
            " controls in utils.table_images.build_cli_parser are unavailable through Make."
            " Inspect them with python -B -m utils.table_images --help."
        ),
        environment=page.environment
        + " Preflight subprocesses set PIP_USER=0, override PLAYWRIGHT_BROWSERS_PATH with"
        " sys.prefix/playwright-browsers and default PLAYWRIGHT_DOWNLOAD_CONNECTION_TIMEOUT to 30000 ms.",
        outputs=page.outputs + " Tests temporary PNGs. Native fallback can differ in CSS styling.",
        effects=page.effects
        + " Can wait 1500 seconds for a setup lock, reinstall pinned Playwright, download"
        " Chromium, install Linux libraries as root or via sudo -n and start headless browsers.",
        errors=page.errors
        + " If managed Chromium fails, setup can try system browsers and then native rendering."
        " Check filelock, Pillow, Beautiful Soup and Matplotlib. A failed native probe stops setup.",
    )


def services_setup() -> Operation:
    """Identify Linux service discovery, independent boot policy and strict default setup status."""
    return Operation(
        target="services-setup",
        purpose="Provision configured user services without launching or replaying experiments.",
        unix="venv/bin/python3 -m utils.service_setup. Only Linux provisions services. Other systems report SKIP.",
        windows="venv/Scripts/python.exe -m utils.service_setup. Reports SKIP after imports.",
        prerequisites="GNU Make at the repository root. No prerequisites. Supply an environment with dependencies.",
        presets=(
            "Default setup only. No prepare-experiment, run-experiment or run-telegram command. Neither --role"
            " nor --env-file is forwarded. See utils.service_cli.build_cli_parser via"
            " python -B -m utils.service_setup --help."
        ),
        make=_MAKE + " OS selects the platform. PYTHON_CMD is unused.",
        environment=(
            "Under absolute XDG_CONFIG_HOME (default ~/.config), ddos-telegram/authority.env selects relay,"
            " producer.env selects producer and local.env selects local delivery. Local excludes distributed roles."
            " Without explicit providers, checkout .env can select local, routed, peer or first-start delivery."
            " For boot or service state, use XDG_STATE_HOME from the selected producer or local provider,"
            " then the inherited value, then ~/.local/state. Require an absolute path. A conflict with an"
            " existing host binding blocks setup. Provider settings do not redirect XDG_CONFIG_HOME."
        ),
        yaml=(
            "Linux reads repository config.yaml only. Missing file means SKIP. telegram.enabled (boolean, default"
            " true) gates Telegram independently of boot installation. execution.boot_recovery.policy defaults"
            " to auto and follows execution.oom_recovery.enabled (default true). enabled requests boot even"
            " without OOM recovery. disabled conflicts with active OOM restart. boot_recovery.backend accepts"
            " auto (default), systemd or cron."
        ),
        precedence=_ORDER
        + " Per-script boot_recovery and oom_recovery override execution keys. stacking.oom_recovery.enabled"
        " overrides stacking.auto_restart_on_oom (default true), which overrides the shared flag."
        " Conflicting explicit boot backends block setup.",
        inputs="Linux needs a YAML mapping and private owned providers (0600, no symlinks) for notifications.",
        outputs="Read JSON status. SKIP or Telegram NOT CONFIGURED can succeed. Blocked setup fails Make.",
        effects=(
            "Can register hosts, write credentials and state, configure user systemd or boot cron,"
            " enable lingering and start Telegram services via systemd. Uses network as needed. Retains boot pauses."
        ),
        errors="Check provider ownership, conflicting routing, absolute state paths and user service availability.",
        quoting=_QUOTING,
        examples=("make services-setup", 'make services-setup VENV="local tools"'),
        arguments=NoArguments.VERIFIED,
    )


def dependencies() -> Operation:
    """Compose the experiment prerequisite with the subsequent recursive service invocation."""
    page = experiment_dependencies()
    service = services_setup()
    return replace(
        page,
        target="dependencies",
        purpose="Install experiment dependencies, verify image support and prepare configured services.",
        prerequisites="Run experiment-dependencies before recursive make services-setup. " + page.prerequisites,
        unix=f"{page.unix} then recursive Make runs {service.unix}",
        windows=f"{page.windows} then recursive Make runs {service.windows}",
        presets=f"{page.presets} {service.presets}",
        environment=f"{page.environment} {service.environment}",
        yaml="Package installation and table checks use no YAML. " + service.yaml,
        precedence=service.precedence + " Command-line overrides propagate to recursive Make.",
        inputs=page.inputs + " " + service.inputs,
        outputs=f"{page.outputs} {service.outputs}",
        effects=f"{page.effects} {service.effects}",
        errors=f"{page.errors} {service.errors} A service failure leaves installed packages in place.",
        examples=("make dependencies", 'make dependencies VENV="local tools"'),
    )


def dev_dependencies() -> Operation:
    """Distinguish the constrained developer install from the production requirements prerequisite."""
    return _packages(
        "dev-dependencies",
        "Install development tools and type stubs without running checks, browser preflight or service setup.",
        "requirements-dev.txt selects packages. requirements.txt constrains versions without requesting the full"
        " runtime install. Run experiment-dependencies first for a complete development environment.",
        "-c requirements.txt -r requirements-dev.txt",
    )


def clean() -> Operation:
    """Describe the three deletion commands and shell-dependent fallbacks without inspecting any paths."""
    return Operation(
        target="clean",
        purpose="Warning! Delete the selected environment and Python caches without confirmation or rollback.",
        unix=(
            "Run rm -rf -- on the quoted VENV path, then find . -type f -name '*.pyc' -delete"
            " and find . -type d -name '__pycache__' -delete. The last step can remove only empty directories."
        ),
        windows=(
            "The same commands run first. On all systems each failure tries its fallback via || in the same shell."
            " In order these are rmdir /S /Q on the quoted VENV path, del /S /Q *.pyc and rmdir /S /Q __pycache__."
            " These require compatible command processing. Native Windows find searches text."
            " The final fallback recursively removes only the top-level __pycache__ tree, including other contents."
        ),
        prerequisites=(
            "GNU Make at the repository root. No prerequisites or Python setup. The target is .PHONY even if"
            " a file named clean exists. Check that no experiment or service depends on the affected paths."
        ),
        presets="Fixed deletion sequence. No positional inputs, subcommands, exclusion list or script parser.",
        make=(
            "VENV is a single path, default venv. A relative path starts at the working directory."
            " Changing VENV does not restrict either cache scan. ARGS is not forwarded."
        ),
        environment=(
            "OS does not select a cleanup branch. The recipe shell and PATH determine which tools run."
            " The primary commands need rm and find with -delete support."
        ),
        yaml="No YAML settings. No configuration file selects or protects paths.",
        precedence="Command-line VENV overrides the Makefile default, which normally replaces inherited VENV.",
        inputs=(
            "Verify the working directory and resolved VENV first. There is no virtual environment or checkout"
            " boundary check. Absolute paths and parent references can delete files outside the checkout."
        ),
        logs="Foreground console only. No task log or detached execution. DETACH has no effect.",
        outputs=(
            "No report. Inspect remaining files after any failure. A successful fallback can mask an earlier error."
        ),
        effects=(
            "Deletes the VENV path and its contents, even unrelated files. Recursive cache searches start at ."
            " and include ignored, untracked and tracked files. Back up anything valuable before execution."
            " The examples below inspect help only and do not validate the selected path."
        ),
        errors=(
            "Check permissions, locked files and nonempty caches. Fallbacks redirect stderr with 2>nul, which can"
            " create or truncate a file named nul on POSIX. POSIX rmdir treats /S and /Q as paths."
            " A failed fallback normally stops Make after any earlier deletions."
        ),
        quoting="Quote trusted assignments with spaces outside ARGS. Avoid shell metacharacters and Make expressions.",
        examples=("make clean help", 'make clean VENV="local tools" ARGS="--help"'),
        arguments=NoArguments.VERIFIED,
    )
