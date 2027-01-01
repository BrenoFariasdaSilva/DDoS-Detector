"""Exercise the bot CLI offline with no credentials, delivery worker or sound playback."""

import asyncio
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from unittest.mock import AsyncMock, Mock

import pytest

from Scripts.cli_action_coverage import verify_actions
from Scripts.help_bot import options, section
from Scripts.help_documentation import reviewed_section

_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("args", [(), ("-h",), ("--help",), ("--send-test", "--he"), ("--help=",)])
def test_bot_offline(tmp_path: Path, args: tuple[str, ...]) -> None:
    """Check implicit and explicit help before any bot imports, including mixed and malformed requests."""
    for name in (
        "telegram_bot.py",
        "utils/__init__.py",
        "utils/telegram_bot_cli.py",
        "Scripts/help_bot.py",
        "Scripts/help_arguments.py",
        "Scripts/help_pages.py",
        "Scripts/parser_metadata.py",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        copyfile(_ROOT / name, tmp_path / name)
    before = set(tmp_path.rglob("*"))
    result = subprocess.run(
        [sys.executable, "-E", "-S", "telegram_bot.py", *args], cwd=tmp_path, capture_output=True, text=True, timeout=10
    )
    assert set(tmp_path.rglob("*")) == before
    if args == ("--help=",):
        assert result.returncode == 2 and "error:" in result.stderr and not result.stdout
        return
    assert result.returncode == 0 and not result.stderr
    assert section(options()) in result.stdout
    assert "Acceptance does not confirm receipt" in result.stdout


def test_bot_missing_switch() -> None:
    """Reject a published page without the sole notification switch."""
    target = "telegram_bot"
    text, pin = reviewed_section((_ROOT / "Makefile").read_text(encoding="utf-8"), target)
    assert verify_actions(target, options(), text.partition("--send-test  ")[0], pin).problem


@pytest.mark.parametrize("flags", [[], ["--send-test"], ["--s", "--send-test"]])
def test_bot_opt_in(monkeypatch: pytest.MonkeyPatch, flags: list[str]) -> None:
    """Accept exactly one test per explicit request with a fake producer and intercepted sound registration."""
    import telegram_bot as worker

    bot = Mock()
    bot.send_messages = AsyncMock()
    create = Mock(return_value=bot)
    register = Mock()
    monkeypatch.setattr(worker, "TelegramBot", create)
    monkeypatch.setattr(worker, "atexit", Mock(register=register))
    monkeypatch.setattr(sys, "argv", ["telegram_bot.py", *flags])
    asyncio.run(worker.main())
    if flags:
        create.assert_called_once_with()
        bot.send_messages.assert_awaited_once_with(["Test message"])
        register.assert_called_once_with(worker.play_sound)
    else:
        create.assert_not_called()
        register.assert_not_called()
