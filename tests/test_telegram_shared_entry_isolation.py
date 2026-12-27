"""Exercise experiment Telegram initialization without importing training backends."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import platform
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

import telegram_bot
from utils import dataset_paths, notification_context
from utils.boot_recovery import EXPERIMENTS
from utils.hpo_notifications import TelegramSettings


@pytest.mark.parametrize('name', sorted(EXPERIMENTS))
def test_disabled_run_never_reads_provider_or_starts_control(name, tmp_path, monkeypatch, capsys):
    """Run each real setup and verifier against an isolated script location with inherited credentials."""
    script = Path(__file__).resolve().parents[1] / f'{name}.py'
    definitions: list[ast.stmt] = [
        node
        for node in ast.parse(script.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in {'setup_telegram_bot', 'verify_dot_env_file'}
    ]
    forbidden = Mock(side_effect=AssertionError('disabled notification operation'))
    monkeypatch.setenv('DDOS_NOTIFICATIONS_DISABLED', '1')
    monkeypatch.setenv('TELEGRAM_API_KEY', '222:synthetic')
    monkeypatch.setenv('CHAT_ID', '123')
    monkeypatch.setattr(telegram_bot, 'load_dotenv', forbidden)
    monkeypatch.setattr(telegram_bot, 'Bot', forbidden)
    monkeypatch.setattr(telegram_bot.TelegramBot, '_acquire_inbound_polling_lock', forbidden)
    monkeypatch.setattr(telegram_bot.TelegramBot, '_start_shared_control', forbidden)
    scope: dict[str, Any] = {
        '__file__': str(tmp_path / script.name),
        'Path': forbidden,
        'sys': sys,
        'os': os,
        'platform': platform,
        'BackgroundColors': SimpleNamespace(GREEN='', RED=''),
        'Style': SimpleNamespace(RESET_ALL=''),
        'verbose_output': Mock(),
        'ensure_execution_id': lambda _: 'RUN',
        'TelegramSettings': TelegramSettings,
        'telegram_module': SimpleNamespace(get_local_ip=forbidden),
        'TelegramBot': telegram_bot.TelegramBot,
        'TELEGRAM_BOT': None,
        'dataset_paths': dataset_paths,
        'notification_context': notification_context,
    }
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(script), 'exec'), scope)
    options = {'start_inbound_listener': True} if name == 'stacking' else {}
    result = scope['setup_telegram_bot']({'telegram': {'enabled': True}}, **options)
    client = result if name == 'extratrees' else scope['TELEGRAM_BOT']
    if client is not None:
        assert client.bot is None and not client.TELEGRAM_BOT_TOKEN
        assert client.start_inbound_listener() is False
    forbidden.assert_not_called()
    if name == 'extratrees':
        # Unlike most experiment scripts Extra Trees calls the constructor without an exception wrapper.
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv('DDOS_NOTIFICATIONS_DISABLED')
        failure = Mock(side_effect=ValueError('invalid 222:synthetic'))
        monkeypatch.setattr(telegram_bot, 'Bot', failure)
        scope['telegram_module'].get_local_ip = lambda: '127.0.0.1'
        failed = scope['setup_telegram_bot']({'telegram': {'verify_env': False}})
        failure.assert_called_once()
        assert failed.bot is None and not failed.TELEGRAM_BOT_TOKEN
        output = capsys.readouterr()
        assert '222:synthetic' not in output.out + output.err
        assert 'Continuing without' in output.err


def test_provider_and_device_lookup_failures_are_redacted(monkeypatch, capsys):
    monkeypatch.delenv('DDOS_NOTIFICATIONS_DISABLED', raising=False)
    unavailable = Mock(side_effect=PermissionError('private information'))
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'exists', unavailable)
        assert not dataset_paths.verify_env_file('entry.py', Path, print, None, None)
    module = SimpleNamespace(get_local_ip=unavailable)
    notification_context.publish_device_context(
        module, '/entry.py', system_name=platform.system, basename=os.path.basename
    )
    assert module.RUNNING_CODE == 'entry.py'
    assert module.TELEGRAM_DEVICE_INFO == 'unavailable'
    output = capsys.readouterr().out
    assert 'private information' not in output
    assert 'permissions' in output and 'Experiment continues' in output
