"""Transaction boundaries, routing safety and cooldowns of the shared Telegram authority."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from utils import telegram_authority as authority
from utils import telegram_queue
from utils.telegram_relay import RelayStore, validate_config

TOKEN = "10001:offline-only"
CHAT = "101"
USERS = {CHAT: ["77"]}
SESSION = "a" * 32
SECOND = "b" * 32
EPOCH = 1_800_000_000


@pytest.fixture
def control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> authority.ControlAuthority:
    """No service or transport starts in these transaction tests."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "outbound"))
    monkeypatch.setenv("TOKEN_TEST", TOKEN)
    monkeypatch.setenv("LEFT_KEY", "1" * 32)
    monkeypatch.setenv("RIGHT_KEY", "2" * 32)
    config = validate_config(
        {
            "bots": {"lab": {"token_env": "TOKEN_TEST", "default_chat_id": CHAT, "control_users": USERS}},
            "producers": {
                name: {"secret_env": name.upper() + "_KEY", "destinations": {"lab": [CHAT]}}
                for name in ("left", "right")
            },
        }
    )
    return authority.ControlAuthority(RelayStore(str(tmp_path.resolve() / "relay")).path, config)


def _act(
    control: authority.ControlAuthority,
    action: str = "pull",
    session: str = SESSION,
    producer: str = "left",
    **extra: Any,
) -> dict[str, Any]:
    return control.exchange(
        producer,
        dict(bot="lab", execution="RUN", session=session, action=action, chat_id=CHAT, **extra),
    )


def _update(number: int, text: str, date: int = EPOCH) -> dict[str, Any]:
    return {
        "update_id": number,
        "message": {"chat": {"id": int(CHAT)}, "from": {"id": 77}, "text": text, "date": date},
    }


def test_batch_rollback_and_offset_recovery(control, monkeypatch):
    """No partial receipt on failure. A lower duplicate cannot rewind a current cursor."""
    bot = control.bots["lab"]
    monkeypatch.setattr(authority.time, "time", lambda: EPOCH - 1)
    _act(control)
    monkeypatch.setattr(authority.time, "time", lambda: EPOCH)
    first = _update(2, "hello")
    with pytest.raises(ValueError, match="identifier"):
        control._persist(bot, USERS, [first, {}])
    with control._transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM control_updates").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM control_deliveries").fetchone() == (0,)
        assert db.execute("SELECT next_id FROM control_poll").fetchone() == (None,)
    control._persist(bot, USERS, [first, first, _update(20, "world")])
    restarted = authority.ControlAuthority(control.path, control.config)
    restarted._persist(bot, USERS, [first])
    with restarted._transaction() as db:
        assert db.execute("SELECT next_id FROM control_poll").fetchone() == (21,)
        assert db.execute("SELECT COUNT(*) FROM control_deliveries").fetchone() == (2,)
    assert _act(restarted)["message"]["text"] == "hello"
    assert _act(restarted)["message"]["text"] == "hello"
    for _ in range(2):
        assert _act(restarted, "ack", update_id=2)["status"] == "active"
    assert _act(restarted)["message"]["text"] == "world"
    later = EPOCH + 8 * 86400
    monkeypatch.setattr(authority.time, "time", lambda: later)
    restarted._persist(bot, USERS, [_update(1, "after idle", later)])
    with restarted._transaction() as db:
        assert db.execute("SELECT next_id FROM control_poll").fetchone() == (2,)


def test_membership_and_uncertain_effects(control, monkeypatch):
    """A fresh incarnation cannot inherit commands, even with a reused execution ID."""
    bot = control.bots["lab"]
    monkeypatch.setattr(authority.time, "time", lambda: EPOCH - 1)
    _act(control)
    _act(control, session=SECOND, producer="right")
    monkeypatch.setattr(authority.time, "time", lambda: EPOCH)
    control._persist(
        bot,
        USERS,
        [
            _update(1, "hello"),
            _update(4, "skip execution=RUN combination=2"),
            _update(5, f" skip execution=run@{SESSION} combination=4"),
            _update(6, "skip\texecution=RUN combination=1"),
            _update(7, f"skip execution=RUN@{SECOND} combination=1", EPOCH - 1),
            _update(8, '"skip" execution=RUN combination=2'),
        ],
    )
    with pytest.raises(PermissionError):
        _act(control, "ack", update_id=1)
    assert _act(control)["message"]["text"] == "hello"
    with pytest.raises(PermissionError):
        _act(control, "ack", producer="right", update_id=1)
    with pytest.raises(PermissionError):
        _act(control, "ack", update_id=5)
    _act(control, "ack", update_id=1)
    assert _act(control)["message"]["text"] == "skip execution=RUN combination=4"
    monkeypatch.setattr(authority.time, "time", lambda: EPOCH + authority.SESSION_SECONDS)
    assert _act(control)["status"] == "finished"
    assert _act(control, session="c" * 32)["message"] is None
    with control._transaction() as db:
        assert db.execute(
            "SELECT update_id,session,state FROM control_deliveries ORDER BY update_id,session"
        ).fetchall() == [(1, SESSION, "acked"), (1, SECOND, "expired"), (5, SESSION, "uncertain")]
        notices = [text for (text,) in db.execute("SELECT text FROM control_notices ORDER BY id")]
        assert len(notices) == 6
        assert "Ambiguous execution" in notices[0]
        assert "not yet registered" in notices[2]
        assert any("expired" in text for text in notices)
        assert any("uncertain" in text for text in notices)


def test_shared_retry_after(control, monkeypatch):
    """The next request honors the later of the independent Bot API cooldowns."""
    monkeypatch.setattr(authority.time, "time", lambda: EPOCH)
    assert authority._sender_delay(TOKEN, CHAT) == 0
    authority._defer_sends(TOKEN, CHAT, EPOCH + 90)
    authority._defer_sends(TOKEN, CHAT, EPOCH + 5)
    path, permit = telegram_queue.authority_paths(TOKEN, CHAT)
    assert telegram_queue.read_queue(path)[0]["bot_not_before"] == EPOCH + 90
    assert authority._sender_delay(TOKEN, CHAT) == 90
    with telegram_queue.locked(permit):
        assert authority._sender_delay(TOKEN, CHAT) == 90
        telegram_queue.write_queue(path, [{"bot_not_before": EPOCH + 60}])
        assert authority._sender_delay(TOKEN, CHAT) == 0
