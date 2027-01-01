"""Explain the Telegram Make launcher without accessing credentials or contacting a delivery service."""

from Scripts.help_bot import options
from Scripts.help_pages import Operation


def bot() -> Operation:
    """Distinguish offline inspection, ordinary service setup and explicit acceptance into the Telegram outbox."""
    return Operation(
        target="telegram_bot",
        purpose=(
            "Inspect the bot CLI or explicitly queue one real test notification. Use make telegram_bot help for"
            " offline inspection. The bare target runs setup first, then the script prints usage without a test."
        ),
        unix=(
            "Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./telegram_bot.py."
            " Detached launches use -m utils.detached launch with a log path and the same script and provider checks."
        ),
        windows=(
            "Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./telegram_bot.py."
            " Offline help works. Real queue writes require POSIX file locks and are unsupported on native Windows."
        ),
        prerequisites=(
            "Use GNU Make at the repository root. dependencies runs experiment-dependencies to create a missing"
            " virtual environment, upgrade pip on creation, install requirements.txt and run utils.table_images."
            " Recursive make services-setup runs utils.service_setup. Allow network access for installation."
        ),
        presets=(
            "No injected flags, positional arguments or subcommands. ARGS goes to"
            " utils.telegram_bot_cli.build_cli_parser. Delivery worker and relay options are unsupported. There is no"
            " dry run for --send-test."
        ),
        make=(
            "VENV selects the environment directory (venv). PYTHON_CMD sets the bootstrap interpreter"
            " (python3 on Unix, python on Windows). PYTHON overrides the environment interpreter."
            " Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests detachment."
        ),
        environment=(
            "OS selects the platform. Unix detachment sets PYTHONUNBUFFERED=1. DDOS_NOTIFICATIONS_DISABLED=1 blocks"
            " acceptance. On Linux with Telegram enabled, DDOS_NOTIFICATION_SETUP_FAILED=1 also disables notifications"
            " for this launch. Linux checks XDG_CONFIG_HOME (default ~/.config) for ddos-telegram providers."
        ),
        yaml=(
            "The script has no YAML options. Linux services-setup reads repository config.yaml when present."
            " telegram.enabled (boolean, default true) controls Telegram service setup and Linux launch provider"
            " selection. False skips Telegram setup and provider selection. The bot can still queue a real test."
            " telegram.verify_env does not gate this command."
        ),
        precedence=(
            "Make command-line assignments override defaults and inherited ARGS (empty by default)."
            " Linux provider selection prefers a configured producer or local role, with checkout .env fallback."
            " The selected provider replaces inherited Telegram settings. Without a provider, a complete unrouted"
            " environment can suffice. The script loads .env without overriding existing variables."
        ),
        inputs=(
            "Only use the final example on POSIX with explicit permission to send to the verified chat."
            " Supply TELEGRAM_API_KEY and CHAT_ID privately and grant the bot permission to send."
        ),
        outputs=(
            "A successful test queues Test message in a private host and account outbox under"
            " XDG_STATE_HOME/ddos-detector/telegram (default ~/.local/state/ddos-detector/telegram)."
            " Portable routing uses the home-based location. Queue acceptance does not confirm delivery."
        ),
        effects=(
            "Make creates the log directory, clears the terminal and may provision Linux boot recovery and Telegram"
            " services. A test can wake or launch a delivery worker, contact Telegram and play a completion sound."
            " Repeating the command can send another notification."
        ),
        logs=(
            "Foreground prints to the terminal. Unix detached output appends to LOG_DIR/LOG_FILE"
            " (defaults ./Logs and telegram_bot.log). Detached startup does not confirm queue acceptance."
        ),
        errors=(
            "Linux provider errors can stop launch. Missing credentials can also produce a warning and normal exit"
            " without queuing. Check private provider permissions, queue storage, locks and delivery worker status"
            " before retrying."
        ),
        quoting=(
            "Keep credentials out of ARGS. Quote Make path assignments with spaces. The last example requests a real"
            " test."
        ),
        examples=(
            "make telegram_bot help",
            'make telegram_bot ARGS="--help"',
            'make telegram_bot ARGS="--send-test"',
        ),
        arguments=options(),
    )
