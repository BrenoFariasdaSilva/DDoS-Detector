"""Shared Telegram runtime context without owning transport or process state."""

from collections.abc import Callable
from typing import Any


def publish_device_context(module: Any, source_file: str, *, system_name: Callable, basename: Callable) -> None:
    """Publish the device then the script name in the original assignment order."""
    module.TELEGRAM_DEVICE_INFO = f"{module.get_local_ip()} - {system_name()}"
    module.RUNNING_CODE = basename(source_file)


def report_exception(error: Exception, notify: Callable) -> None:
    """Report an existing exception; the caller owns the bare re-raise policy."""
    print(str(error))
    notify(type(error), error, error.__traceback__)
