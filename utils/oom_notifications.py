"""Send supervisor lifecycle notices through a separate, short-lived Telegram sender.

The supervisor never waits for Telegram network calls. The sender uses the
framework's outbound queue, starts no inbound polling, and exits at pipe EOF.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Thread
from typing import Any


class OomNotificationCallback:
    def __init__(self, script_name: str, cwd: str | None = None):
        self.script_name = script_name
        self.cwd = cwd
        self.process: subprocess.Popen | None = None
        self.saw_oom = False
        self.sent: set[tuple[str, object]] = set()

    def __call__(self, event: dict[str, object]) -> None:
        kind = str(event.get('event'))
        if kind.startswith('boot_'):
            message = (
                f"Boot recovery {kind.removeprefix('boot_')} on host {event.get('host')}; "
                f"attempt {event.get('attempt')}/{event.get('max_attempts')}. {event.get('reason', '')}"
            )
        elif kind == 'confirmed_oom':
            self.saw_oom = True
            message = (
                f"Confirmed OOM ({event.get('evidence')}), process {event.get('child_pid')}, "
                f"status {event.get('exit_status')}; retry {event.get('attempt')}/{event.get('max_attempts')}."
            )
        elif not self.saw_oom:
            return
        elif kind == 'restart_scheduled':
            message = (
                f"OOM restart {event.get('next_attempt')}/{event.get('max_attempts')} scheduled in"
                f" {event.get('delay_seconds')}s."
            )
        elif kind == 'restart_started':
            message = (
                f"OOM restart {event.get('attempt')}/{event.get('max_attempts')} started (process"
                f" {event.get('child_pid')})."
            )
        elif kind == 'recovered':
            message = f"OOM recovery succeeded on attempt {event.get('attempt')} (process {event.get('child_pid')})."
        elif kind == 'retry_exhausted':
            message = (
                f"OOM retry limit exhausted after {event.get('attempt')} attempts; execution failed with status"
                f" {event.get('exit_status')}."
            )
        elif kind in {'unrecoverable_failure', 'launch_refused', 'restart_failed'}:
            message = f"OOM recovery ended without success: {kind}; attempt {event.get('attempt')}."
        else:
            return
        key = (kind, event.get('attempt'))
        if key in self.sent:
            return
        if self.process is None or self.process.poll() is not None:
            if self.process is not None and self.process.stdin is not None:
                self.process.stdin.close()
            worker_env = os.environ.copy()
            worker_env['PYTHONPATH'] = (
                str(Path(__file__).resolve().parents[1]) + os.pathsep + worker_env.get('PYTHONPATH', '')
            )
            self.process = subprocess.Popen(
                [sys.executable, '-m', 'utils.oom_notifications', '--worker'],
                stdin=subprocess.PIPE,
                start_new_session=True,
                env=worker_env,
                cwd=self.cwd,
            )
            assert self.process.stdin is not None
            os.set_blocking(self.process.stdin.fileno(), False)
            Thread(target=self.process.wait, daemon=True, name='oom-telegram-reaper').start()
        assert self.process.stdin is not None
        data = (
            json.dumps(
                {
                    'script': self.script_name,
                    'execution_id': event.get('execution_id'),
                    'message': message,
                    'recovery_kind': 'Boot' if kind.startswith('boot_') else 'OOM',
                },
                sort_keys=True,
            ).encode('utf-8')
            + b'\n'
        )
        if len(data) > 4096:
            raise ValueError('OOM notification is too large')
        written = os.write(self.process.stdin.fileno(), data)
        if written != len(data):
            raise OSError('OOM notification pipe accepted a partial message')
        self.sent.add(key)

    def close(self) -> None:
        if self.process is not None and self.process.stdin is not None:
            self.process.stdin.close()


def build_oom_notification_callback(
    config: dict, script_name: str, cwd: str | None = None
) -> OomNotificationCallback | None:
    """Enable outbound notices only for configured Telegram runs with credentials."""
    telegram_config = config.get('telegram', {})
    if not isinstance(telegram_config, dict) or telegram_config.get('enabled', True) is not True:
        return None
    provider = Path(cwd or '.') / '.env'
    if not provider.is_file():
        return None
    from dotenv import dotenv_values

    credentials = dotenv_values(provider)
    if not (os.environ.get('TELEGRAM_API_KEY') or credentials.get('TELEGRAM_API_KEY')) or not (
        os.environ.get('CHAT_ID') or credentials.get('CHAT_ID')
    ):
        return None
    return OomNotificationCallback(script_name, cwd)


def _run_worker() -> None:
    """Commit every pipe event to the durable queue before network delivery."""
    import telegram_bot

    bot: Any = None
    drainer: subprocess.Popen | None = None
    for line in sys.stdin:
        try:
            event = json.loads(line)
            if bot is None:
                bot = telegram_bot.TelegramBot()
            prefix = (
                f"DDoS-Detector {event.get('recovery_kind', 'OOM')} recovery - {event['script']} - "
                f"Execution ID: {event['execution_id']}: {event['message']}"
            )
            telegram_bot.enqueue_telegram_messages(
                bot, [telegram_bot.escape_markdown_v2(telegram_bot.strip_ansi(prefix))]
            )
            if drainer is None or drainer.poll() is not None:
                drainer = subprocess.Popen(
                    [sys.executable, '-m', 'utils.oom_notifications', '--drain'],
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                Thread(target=drainer.wait, daemon=True, name='oom-telegram-drain-reaper').start()
        except Exception:
            print('[OOM RECOVERY] Telegram queueing failed', file=sys.stderr, flush=True)


def _drain_worker() -> None:
    """Bound one network drain while leaving undelivered queue items durable."""
    import telegram_bot

    if hasattr(signal, 'SIGALRM'):
        signal.alarm(120)
    try:
        telegram_bot.drain_telegram_queue(telegram_bot.TelegramBot())
    finally:
        if hasattr(signal, 'SIGALRM'):
            signal.alarm(0)


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        _run_worker()
    elif sys.argv[1:] == ['--drain']:
        _drain_worker()
    else:
        raise SystemExit(2)
