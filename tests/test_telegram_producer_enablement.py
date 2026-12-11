"""Disabled Telegram setup must not touch credentials or initialize a client."""

import importlib
from unittest.mock import Mock

import pytest


@pytest.fixture(autouse=True)
def isolate_shared_notification_context(monkeypatch):
    import telegram_bot

    monkeypatch.delenv('TELEGRAM_API_KEY', raising=False)
    monkeypatch.delenv('CHAT_ID', raising=False)
    for name in ('TELEGRAM_BOT', 'TELEGRAM_DEVICE_INFO', 'RUNNING_CODE', 'EXECUTION_ID'):
        monkeypatch.setattr(telegram_bot, name, getattr(telegram_bot, name))


@pytest.mark.parametrize(
    'name', ['main', 'genetic_algorithm', 'dataset_converter', 'dataset_descriptor', 'pca', 'rfe', 'stacking', 'wgangp']
)
def test_disabled_setup_is_side_effect_free(name, monkeypatch):
    module = importlib.import_module(name)
    factory = Mock(side_effect=AssertionError('disabled client initialization'))
    verifier = Mock(side_effect=AssertionError('disabled credential access'))
    monkeypatch.setattr(module, 'TelegramBot', factory)
    monkeypatch.setattr(module, 'verify_dot_env_file', verifier)
    previous_bot = object()
    monkeypatch.setattr(module, 'TELEGRAM_BOT', previous_bot)
    monkeypatch.setattr(module.telegram_module, 'TELEGRAM_BOT', previous_bot)
    module.setup_telegram_bot({'telegram': {'enabled': False}})
    assert module.TELEGRAM_BOT is None
    assert module.telegram_module.TELEGRAM_BOT is None
    factory.assert_not_called()
    verifier.assert_not_called()


@pytest.mark.parametrize(
    'name,attribute',
    [('genetic_algorithm', 'CONFIG'), ('rfe', 'CONFIG'), ('dataset_converter', 'DEFAULTS'), ('pca', 'app_cfg')],
)
def test_setup_uses_effective_disabled_config(name, attribute, monkeypatch):
    module = importlib.import_module(name)
    config = {'telegram': {'enabled': False}}
    monkeypatch.setattr(module, attribute, config, raising=False)
    verifier = Mock(side_effect=AssertionError('disabled credential access'))
    monkeypatch.setattr(module, 'verify_dot_env_file', verifier)
    monkeypatch.setattr(module, 'send_exception_via_telegram', Mock())
    module.setup_telegram_bot()
    verifier.assert_not_called()


@pytest.mark.parametrize(
    'name', ['main', 'genetic_algorithm', 'dataset_converter', 'dataset_descriptor', 'pca', 'rfe', 'stacking', 'wgangp']
)
def test_enabled_setup_uses_verified_repository_provider(name, monkeypatch):
    from pathlib import Path

    module = importlib.import_module(name)
    bot = object()
    factory = Mock(return_value=bot)
    monkeypatch.setattr(module, 'TELEGRAM_BOT', None)
    verifier = Mock(side_effect=AssertionError('verification disabled'))
    monkeypatch.setattr(module, 'TelegramBot', factory)
    monkeypatch.setattr(module, 'verify_dot_env_file', verifier)
    monkeypatch.setattr(module.notification_context, 'publish_device_context', Mock())
    module.setup_telegram_bot({'telegram': {'enabled': True, 'verify_env': False}})
    assert module.TELEGRAM_BOT is bot
    assert module.telegram_module.TELEGRAM_BOT is bot
    captured = []
    monkeypatch.setattr(module.telegram_module, 'send_telegram_message', lambda owner, text: captured.append(owner))
    module.telegram_module.send_exception_via_telegram(RuntimeError, RuntimeError('fixture'), None)
    assert captured == [bot]
    verifier.assert_not_called()
    assert module.__file__ is not None
    factory.assert_called_once_with(env_file=str(Path(module.__file__).resolve().parent / '.env'))


def test_main_resolves_selected_notification_config_without_credentials(tmp_path, monkeypatch):
    from types import SimpleNamespace

    module = importlib.import_module('main')
    monkeypatch.setattr(module, 'TELEGRAM_BOT', None)
    path = tmp_path / 'selected.yaml'
    path.write_text('telegram:\n  enabled: false\n', encoding='utf-8')
    monkeypatch.setattr(module, 'runtime_args', SimpleNamespace(config=str(path)), raising=False)
    verifier = Mock(side_effect=AssertionError('disabled credential access'))
    monkeypatch.setattr(module, 'verify_dot_env_file', verifier)
    module.setup_telegram_bot()
    verifier.assert_not_called()
    assert module.TELEGRAM_BOT is None


def test_converter_preserves_shared_policy_during_config_merge(tmp_path, monkeypatch):
    module = importlib.import_module('dataset_converter')
    config = tmp_path / 'selected.yaml'
    config.write_text('dataset_converter:\n  verbose: false\ntelegram:\n  enabled: false\n', encoding='utf-8')
    monkeypatch.setattr(module, 'DEFAULTS', None)
    monkeypatch.setattr(module, 'TELEGRAM_CONFIG', None)
    module.initialize_defaults(str(config))
    assert module.TELEGRAM_CONFIG == {'enabled': False}
    assert module.DEFAULTS == module.get_default_config()
    verifier = Mock(side_effect=AssertionError('disabled credential access'))
    monkeypatch.setattr(module, 'verify_dot_env_file', verifier)
    module.setup_telegram_bot()
    verifier.assert_not_called()


def test_extra_trees_uses_repository_provider_and_respects_disabled(monkeypatch):
    from pathlib import Path

    module = importlib.import_module('extratrees')
    bot = object()
    factory = Mock(return_value=bot)
    monkeypatch.setattr(module, 'TelegramBot', factory)
    monkeypatch.setattr(module.notification_context, 'publish_device_context', Mock())
    assert module.setup_telegram_bot({'telegram': {'enabled': False}}) is None
    factory.assert_not_called()
    assert module.setup_telegram_bot({'telegram': {'enabled': True, 'verify_env': False}}) is bot
    assert module.__file__ is not None
    factory.assert_called_once_with(env_file=str(Path(module.__file__).resolve().parent / '.env'))


@pytest.mark.parametrize('verify_env', [True, False])
@pytest.mark.parametrize('credentials', [(), ('TELEGRAM_API_KEY',), ('CHAT_ID',), ('TELEGRAM_API_KEY', 'CHAT_ID')])
def test_environment_only_provider_requires_explicit_opt_out_and_complete_credentials(
    tmp_path, monkeypatch, verify_env, credentials
):
    from utils.notification_context import telegram_env_file

    for name in credentials:
        monkeypatch.setenv(name, 'fixture')
    source = tmp_path / 'entry.py'
    expected = None if not verify_env and len(credentials) == 2 else str(tmp_path / '.env')
    assert telegram_env_file(str(source), verify_env) == expected
    assert not (tmp_path / '.env').exists()


@pytest.mark.parametrize(
    'name',
    [
        'main',
        'genetic_algorithm',
        'dataset_converter',
        'dataset_descriptor',
        'pca',
        'rfe',
        'stacking',
        'wgangp',
        'extratrees',
        'hyperparameters_optimization',
    ],
)
def test_complete_environment_with_verification_disabled_selects_environment_provider(name, monkeypatch):
    from types import SimpleNamespace

    module = importlib.import_module(name)
    monkeypatch.setenv('TELEGRAM_API_KEY', '123456:fixture-token')
    monkeypatch.setenv('CHAT_ID', '123')
    monkeypatch.setattr(module, 'TELEGRAM_BOT', None)
    factory = Mock(return_value=SimpleNamespace(bot=object()))
    monkeypatch.setattr(module, 'TelegramBot', factory)
    monkeypatch.setattr(module.notification_context, 'publish_device_context', Mock())
    if hasattr(module, 'verify_dot_env_file'):
        monkeypatch.setattr(module, 'verify_dot_env_file', Mock(side_effect=AssertionError('verification disabled')))
    module.setup_telegram_bot({'telegram': {'enabled': True, 'verify_env': False}})
    factory.assert_called_once_with(env_file=None)
