"""Shared Telegram runtime context without owning transport or process state."""

from collections.abc import Callable
import os
from pathlib import Path
from typing import Any


def publish_device_context(module: Any, source_file: str, *, system_name: Callable, basename: Callable) -> None:
    """Publish the device then the script name in the original assignment order."""
    if os.environ.get('DDOS_NOTIFICATIONS_DISABLED') == '1':
        return
    try:
        module.TELEGRAM_DEVICE_INFO = f"{module.get_local_ip()} - {system_name()}"
    except OSError:
        module.TELEGRAM_DEVICE_INFO = 'unavailable'
        print('Telegram device lookup unavailable. Experiment continues without device details.', flush=True)
    module.RUNNING_CODE = basename(source_file)
    execution_id = os.environ.get('DDOS_DETECTOR_OOM_EXECUTION_ID')
    if execution_id:
        module.EXECUTION_ID = execution_id


def telegram_env_file(source_file: str, verify_env: bool = True) -> str | None:
    """Use the repository provider unless explicitly configured for complete environment credentials."""
    if os.environ.get('DDOS_NOTIFICATIONS_DISABLED') == '1':
        return os.devnull
    if verify_env is False and os.environ.get('TELEGRAM_API_KEY') and os.environ.get('CHAT_ID'):
        return None
    return str(Path(source_file).resolve().parent / '.env')


def report_exception(error: Exception, notify: Callable) -> None:
    """Report an existing exception; the caller owns the bare re-raise policy."""
    print(str(error))
    notify(type(error), error, error.__traceback__)


def strip_ansi(text: str) -> str:
    """Remove terminal color sequences without importing Telegram transport."""
    import re

    cleaned = re.sub(r"\x1B\[[0-?]*[ -/]*[@-~]", "", text)
    return re.sub(r"\[\d+(?:;\d+)*m", "", cleaned)


def escape_markdown_v2(text: str) -> str:
    """Escape Telegram MarkdownV2 literals, including existing backslashes."""
    import re

    return re.sub(r"([_\*\[\]\(\)~`>\#\+\-\=\|\{\}\.\!])", r"\\\1", str(text).replace('\\', '\\\\'))


def notification_stream_id(script: str, execution_id: str) -> str:
    """Share causal ordering across native and recovery notices for one execution."""
    name = Path(str(script)).stem
    if name == 'extra_trees':
        name = 'extratrees'
    return f'{name}:{execution_id}'
