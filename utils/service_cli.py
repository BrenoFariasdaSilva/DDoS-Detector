"""Declare service setup and launch arguments without accessing providers, settings or service managers."""

import argparse
from pathlib import Path

ROLES = {"local", "producer", "relay"}

_SETUP = (
    "On Linux, read repository config.yaml. Skip successfully on other platforms or when that file is absent."
    " Per-script boot_recovery and oom_recovery override execution settings. Boot policy auto follows OOM"
    " recovery. Explicit enabled requests installation too. Conflicting backends or disabled boot with active"
    " OOM recovery block setup. Preserve maintenance pauses and never replay experiments during installation."
    " With telegram.enabled true (default), validate providers and install eligible user services."
    " This can register hosts, write credentials and recovery state, start processes and use the network."
)
_PROVIDERS = (
    "Under absolute XDG_CONFIG_HOME (default ~/.config), ddos-telegram/authority.env selects relay,"
    " producer.env selects producer and local.env selects standalone delivery. Local cannot coexist with"
    " distributed roles. Without an explicit provider, repository .env can select peer or first-start setup,"
    " a routed producer or local delivery. Conflicting enrollment or routing can block setup."
)


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build a fresh service command tree for the given name or the invoking script, without parsing argv."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Omit the command to run service setup. " + _SETUP,
        epilog=(
            _PROVIDERS
            + " Missing providers can report NOT CONFIGURED. Read JSON status for each stage."
            " Successful setup or skip returns 0. Blocked setup returns nonzero, normally 2."
            " Use -h or --help after a command for its options. Example for real setup: python -m utils.service_setup"
        ),
    )
    commands = parser.add_subparsers(dest="command")
    commands.add_parser(
        "prepare-experiment",
        help="prepare required services and report optional Telegram failures",
        description=_SETUP + " " + _PROVIDERS,
        epilog=(
            "No command arguments. Example: python -m utils.service_setup prepare-experiment."
            " Return 0 on success or skip. Status 42 warns the launcher to continue without Telegram after"
            " a notification failure. Configuration and required boot failures remain blocking."
            " The Make launcher uses DDOS_CAPTURE_STATE_ROOT=1 with file descriptor 3 open to receive"
            " a validated XDG_STATE_HOME when available."
        ),
    )
    experiment = commands.add_parser(
        "run-experiment",
        help="preserve an experiment while applying its Telegram role",
        description=(
            "Replace this process with the current Python interpreter and inherit the worker exit status."
            " This can start real experiments, create outputs and send notifications. No installation step."
            " Only eligible Linux repository experiments and telegram_bot.py apply provider selection."
            " Inspection flags bypass that selection. Repository config.yaml controls telegram.enabled"
            " (default true, even without the file). False bypasses provider injection."
        ),
        epilog=(
            "Prefer producer, then local. A relay alone cannot supply a worker. With no provider, existing"
            " TELEGRAM_API_KEY and CHAT_ID can suffice without routing. DDOS_NOTIFICATION_SETUP_FAILED=1"
            " or DDOS_NOTIFICATIONS_DISABLED=1 suppresses notifications on the provider path."
            " Provider errors disable notifications for experiments but block telegram_bot.py."
            " Example: python -m utils.service_setup run-experiment ./pca.py --config \"my settings.yaml\""
        ),
    )
    experiment.add_argument(
        "arguments",
        nargs=argparse.REMAINDER,
        help=(
            "Required trusted script path followed by optional worker arguments, in order. Quote spaces."
            " Missing script returns 2. A worker --config does not change wrapper settings."
            " Before a literal --, -h or --help displays wrapper help. For worker help use python pca.py --help."
        ),
    )
    run = commands.add_parser(
        "run-telegram",
        help="run one configured role after guarded bootstrap admission",
        description=(
            "Start one foreground service after bootstrap admission. This can open sockets, process queued"
            " messages and write service state. Both options are required with no defaults. Last value wins."
            " Use only the explicit provider, independent of YAML discovery. Return the service status or"
            " 2 for blocked validation."
        ),
        epilog='Example: python -m utils.service_setup run-telegram --role local --env-file "/srv/site A/local.env"',
    )
    run.add_argument(
        "--role",
        choices=sorted(ROLES),
        required=True,
        help=(
            "Lowercase local for direct delivery, producer for routed delivery, relay for the TLS authority."
            " Only producer accepts and requires routing settings. Relay needs absolute XDG_STATE_HOME,"
            " a listen host and port 1024 through 65535, plus adjacent relay.json, relay.crt and relay.key."
        ),
    )
    run.add_argument(
        "--env-file",
        type=Path,
        required=True,
        help=(
            "Canonical absolute path without symlinks to an owned private UTF-8 dotenv file. Use mode 0600."
            " Supply explicit values including TELEGRAM_API_KEY and CHAT_ID without interpolation."
            " Provider values replace inherited credentials. Quote paths containing spaces."
        ),
    )
    return parser


def parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse argv or the process arguments, exiting before launch for wrapper help.

    REMAINDER consumes even help switches after a script. Treat those as wrapper
    requests up to the worker's literal separator. Keep ordinary values intact.
    """
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    if args.command == "run-experiment":
        for token in args.arguments:
            if token == "--":
                break
            if token.partition("=")[0] in {"-h", "--h", "--he", "--hel", "--help"}:
                return parser.parse_args(["run-experiment", token])
    return args
