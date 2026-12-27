"""Exercise local poller succession under real locks and an offline transport."""

from __future__ import annotations

from contextlib import contextmanager
import os
import sqlite3
import threading

import pytest

from utils import telegram_authority as authority
from utils import telegram_poll_lock

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX account locks")
TOKEN = "10001:offline-succession"
CHAT = "101"


@pytest.fixture
def control(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "outbound"))
    monkeypatch.setenv("TOKEN_TEST", TOKEN)
    monkeypatch.setattr(telegram_poll_lock, "_account_home", lambda: tmp_path)
    monkeypatch.setattr(authority, "SUCCESSION_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(authority, "_request", lambda *_: pytest.fail("unexpected transport request"))
    config = {"bots": {"lab": {"token_env": "TOKEN_TEST", "default_chat_id": CHAT, "control_users": {CHAT: ["77"]}}}}
    return authority.ControlAuthority(tmp_path / "state.sqlite3", config)


def test_joined_successor_resumes_offset_without_releasing_ownership(control, monkeypatch, caplog):
    calls: list[tuple[threading.Thread, int | None]] = []
    resumed = threading.Event()
    paused = threading.Event()
    release = threading.Event()
    persist = control._persist

    def fail_after_commit(*args):
        persist(*args)
        if len(calls) == 1:
            paused.set()
            release.wait(5)
            raise SystemExit(TOKEN)

    def request(token, offset):
        calls.append((threading.current_thread(), offset))
        if len(calls) == 1:
            return 200, {"ok": True, "result": [{"update_id": 19}]}
        resumed.set()
        return 200, {"ok": True, "result": []}

    monkeypatch.setattr(control, "_persist", fail_after_commit)
    monkeypatch.setattr(authority, "_request", request)
    with control.running():
        assert paused.wait(5)
        try:
            with pytest.raises(RuntimeError, match="already active"), control.running():
                pytest.fail("competing relay started")
            assert len(calls) == 1
        finally:
            release.set()
        assert resumed.wait(5)
        assert not calls[0][0].is_alive()
        assert calls[0][0] is not calls[1][0]
        assert [call[1] for call in calls[:2]] == [None, 20]
        with telegram_poll_lock.poll_lock(TOKEN) as lease:
            assert lease is None
    with telegram_poll_lock.poll_lock(TOKEN) as lease:
        assert lease is not None
    assert TOKEN not in caplog.text
    assert all(not worker.is_alive() for worker, _ in calls)


def test_successor_waits_for_readable_state_then_resumes(control, monkeypatch):
    transaction = control._transaction
    unavailable = threading.Event()
    recovered = threading.Event()
    resumed = threading.Event()
    calls: list[str] = []

    @contextmanager
    def intermittent():
        if calls and not recovered.is_set():
            unavailable.set()
            raise sqlite3.OperationalError("temporary storage outage")
        with transaction() as db:
            yield db

    def poll(bot, token, entry, stop):
        calls.append(bot)
        if len(calls) > 1:
            resumed.set()
            stop.wait(5)

    monkeypatch.setattr(control, "_transaction", intermittent)
    monkeypatch.setattr(control, "_serve", poll)
    with control.running():
        assert unavailable.wait(5)
        assert calls == [control.bots["lab"]]
        recovered.set()
        assert resumed.wait(5)
    assert calls == [control.bots["lab"]] * 2


@pytest.mark.parametrize("problem", ["outstanding", "webhook", "external poller", "invalid", "missing", "replaced"])
def test_uncertain_state_never_authorizes_successor(control, monkeypatch, problem):
    calls = []
    finished = threading.Event()
    supervise = control._supervise

    def watch(*args):
        supervise(*args)
        finished.set()

    def stopped(bot, token, entry, stop):
        calls.append(bot)
        if len(calls) > 1:
            stop.set()
            return
        if problem == "replaced":
            control.path.rename(control.path.with_suffix(".old"))
            authority.ControlAuthority(control.path, control.config)
            return
        with control._transaction() as db:
            if problem == "outstanding":
                db.execute("UPDATE control_poll SET outstanding=1")
            elif problem == "missing":
                db.execute("DELETE FROM control_poll")
            else:
                db.execute("UPDATE control_poll SET health=?", (problem,))

    monkeypatch.setattr(control, "_serve", stopped)
    monkeypatch.setattr(control, "_supervise", watch)
    with control.running():
        assert finished.wait(5)
    assert calls == [control.bots["lab"]]


def test_conflict_remains_stopped_while_storage_recovers(control, monkeypatch, caplog):
    calls = []
    failed = threading.Event()
    restored = threading.Event()
    saved = threading.Event()
    transaction = control._transaction

    def request(*args):
        calls.append(1)
        return 409, {"description": "offline conflict " + TOKEN}

    @contextmanager
    def unavailable():
        if calls and not restored.is_set():
            failed.set()
            raise sqlite3.OperationalError(TOKEN)
        with transaction() as db:
            yield db
        if calls:
            saved.set()

    monkeypatch.setattr(control, "_transaction", unavailable)
    monkeypatch.setattr(authority, "_request", request)
    with control.running():
        assert failed.wait(5)
        assert control._conflicts == {control.bots["lab"]: "external poller"}
        assert not saved.is_set()
        restored.set()
        assert saved.wait(5)
    with transaction() as db:
        assert db.execute("SELECT health,outstanding FROM control_poll").fetchall() == [("external poller", 0)]
    with control.running():
        pass
    assert calls == [1]
    assert TOKEN not in caplog.text


def test_shutdown_does_not_replace_worker(control, monkeypatch):
    started = threading.Event()
    calls = []

    def serve(bot, token, entry, stop):
        calls.append(bot)
        started.set()
        stop.wait(5)

    monkeypatch.setattr(control, "_serve", serve)
    with control.running():
        assert started.wait(5)
    assert calls == [control.bots["lab"]]
