"""Durable Telegram ingress for a fixed, authenticated delivery relay."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
import hashlib
import http.client
import json
import logging
from pathlib import Path
import re
import shlex
import sqlite3
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from utils import telegram_poll_lock, telegram_queue
from utils.telegram_control import parse_skip_command

API_BASE = "https://api.telegram.org"
POLL_SECONDS = 5
HANDOVER_SECONDS = 16
SUCCESSION_RETRY_SECONDS = 5
OFFSET_WINDOW = 6 * 86400
SESSION_SECONDS = 86400
LOG = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS control_runs (
    bot TEXT, producer TEXT, session TEXT, chat TEXT, execution TEXT, joined REAL, seen REAL, finished REAL,
    PRIMARY KEY(bot,session));
CREATE INDEX IF NOT EXISTS control_targets ON control_runs(bot,chat,execution);
CREATE INDEX IF NOT EXISTS control_expiry ON control_runs(bot,seen) WHERE finished IS NULL;
CREATE TABLE IF NOT EXISTS control_updates (
    bot TEXT, update_id INTEGER, outcome TEXT, text TEXT, sender INTEGER, PRIMARY KEY(bot,update_id));
CREATE TABLE IF NOT EXISTS control_deliveries (
    bot TEXT, session TEXT, update_id INTEGER, state TEXT, PRIMARY KEY(bot,session,update_id));
CREATE INDEX IF NOT EXISTS control_waiting ON control_deliveries(bot,session,update_id)
    WHERE state IN ('pending','offered');
CREATE TABLE IF NOT EXISTS control_notices (
    id INTEGER PRIMARY KEY, bot TEXT, chat TEXT, text TEXT, queued REAL);
CREATE INDEX IF NOT EXISTS control_unsent ON control_notices(bot,id) WHERE queued IS NULL;
CREATE TABLE IF NOT EXISTS control_poll (
    bot TEXT PRIMARY KEY, next_id INTEGER, advanced REAL, outstanding INTEGER DEFAULT 0, retry_after REAL DEFAULT 0,
    health TEXT DEFAULT 'starting', last_success REAL);
"""


def producer_destinations(config: dict[str, Any], producer: str) -> dict[str, list[str]]:
    """Resolve destination policy for a producer authenticated by the relay."""
    entry = config["producers"].get(producer)
    if entry is None and re.fullmatch("auto-[a-f0-9]{64}", producer):
        entry = config.get("enrollment")
    return entry["destinations"] if entry else {}


def validate_control(config: dict[str, Any]) -> None:
    """Reject duplicate authority identities and malformed chat/user allowlists."""
    tokens: set[str] = set()
    for entry in config["bots"].values():
        token = telegram_queue.environment()[entry["token_env"]]
        if token in tokens:
            raise ValueError("use one relay alias per bot token")
        tokens.add(token)
        if "control_users" not in entry:
            continue
        users = entry["control_users"]
        if not isinstance(users, dict) or not users:
            raise ValueError("missing control allowlist")
        for chat, allowed in users.items():
            if not isinstance(chat, str) or not re.fullmatch(r"-?[1-9][0-9]{0,18}", chat):
                raise ValueError("invalid Telegram control chat")
            if (
                not isinstance(allowed, list)
                or not allowed
                or not all(isinstance(uid, str) and re.fullmatch(r"[1-9][0-9]{0,18}", uid) for uid in allowed)
            ):
                raise ValueError("invalid Telegram control users")


def _notice(db: sqlite3.Connection, bot: str, chat: str, text: str) -> None:
    db.execute("INSERT INTO control_notices(bot,chat,text) VALUES(?,?,?)", (bot, chat, "[CONTROL] " + text))


def _finish(db: sqlite3.Connection, bot: str, session: str, now: float) -> None:
    run = db.execute("SELECT chat, execution FROM control_runs WHERE bot=? AND session=?", (bot, session)).fetchone()
    db.execute("UPDATE control_runs SET finished=? WHERE bot=? AND session=?", (now, bot, session))
    for previous, state in (("pending", "expired"), ("offered", "uncertain")):
        count = db.execute(
            "UPDATE control_deliveries SET state=? WHERE bot=? AND session=? AND state=?",
            (state, bot, session, previous),
        ).rowcount
        if count:
            _notice(db, bot, run[0], f"{run[1]}@{session} finished. {count} {state} update(s). Reconcile before retry.")


def _expire(db: sqlite3.Connection, bot: str, now: float) -> None:
    for (session,) in db.execute(
        "SELECT session FROM control_runs WHERE bot=? AND finished IS NULL AND seen<=?",
        (bot, now - SESSION_SECONDS),
    ).fetchall():
        _finish(db, bot, session, now)


def _pull(db: sqlite3.Connection, bot: str, session: str, chat: str, allowed: list[str]) -> dict[str, Any] | None:
    row = db.execute(
        """SELECT d.update_id,u.text,u.sender FROM control_deliveries d JOIN control_updates u USING(bot,update_id)
           WHERE d.bot=? AND d.session=? AND d.state IN ('pending','offered') ORDER BY d.rowid LIMIT 1""",
        (bot, session),
    ).fetchone()
    if row is None:
        return None
    if str(row[2]) not in allowed:
        raise PermissionError("sender authorization changed, reconcile pending commands")
    db.execute(
        "UPDATE control_deliveries SET state='offered' WHERE bot=? AND session=? AND update_id=?",
        (bot, session, row[0]),
    )
    return {"update_id": row[0], "text": row[1], "chat_id": int(chat), "from_user_id": row[2]}


def _route(
    db: sqlite3.Connection, bot: str, users: dict[str, list[str]], update: dict[str, Any], now: float
) -> tuple[str, str | None, int | None]:
    message = update.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("chat"), dict):
        return "ignored", None, None
    chat = str(message["chat"].get("id"))
    if type(message["chat"].get("id")) is not int or chat not in users:
        return "unauthorized chat", None, None
    sender = message.get("from")
    uid = sender.get("id") if isinstance(sender, dict) and not sender.get("is_bot") else None
    if type(uid) is not int or str(uid) not in users[chat] or "sender_chat" in message:
        return "unauthorized sender", None, None
    text, date, number = message.get("text"), message.get("date"), update["update_id"]

    def reject(reason: str) -> tuple[str, None, None]:
        _notice(db, bot, chat, f"Update {number} rejected. {reason}")
        return reason, None, None

    if not isinstance(text, str) or not text.strip():
        return "ignored", None, None
    if type(date) is not int or not 0 < date <= now or len(text) > 4096:
        return reject("Invalid message date or length.")
    try:
        first = shlex.split(text)[:1]
    except ValueError:
        first = []
    if first == ["skip"] or re.match(r"skip(?:\s|$)", text.strip()):
        if not text.strip().startswith("skip "):
            return reject("Invalid skip command.")
        try:
            target = parse_skip_command(text).execution_id
        except ValueError:
            return reject("Invalid skip command.")
        execution, sep, session = target.partition("@")
        query = "SELECT session,joined,seen,finished FROM control_runs WHERE bot=? AND chat=? AND execution=?"
        params = [bot, chat, execution]
        if sep:
            query += " AND session=?"
            params.append(session.lower())
        rows = db.execute(query + " LIMIT 2", params).fetchall()
        if not rows:
            return reject("Unknown execution.")
        if len(rows) != 1:
            return reject("Ambiguous execution. Use execution=ID@session.")
        session, joined, seen, finished = rows[0]
        if finished is not None:
            return reject("Execution finished.")
        if date <= joined:
            return reject("Execution was not yet registered. Check the target and retry.")
        if now - seen > 60:
            _notice(db, bot, chat, f"Update {number} queued for offline execution {execution}@{session}.")
        if sep:
            text = shlex.join(
                f"execution={execution}" if part.startswith("execution=") else part for part in shlex.split(text)
            )
        recipients = [(session,)]
    else:
        recipients = db.execute(
            "SELECT session FROM control_runs WHERE bot=? AND chat=? AND finished IS NULL AND joined<?",
            (bot, chat, date),
        ).fetchall()
        if not recipients:
            return reject("No eligible executions.")
    db.executemany(
        "INSERT INTO control_deliveries VALUES(?,?,?,'pending')",
        ((bot, session, number) for (session,) in recipients),
    )
    return "routed", text, uid


class ControlAuthority:
    """Bind long polls, registrations and ordered delivery receipts to one relay database."""

    def __init__(self, path: Path, config: dict[str, Any]):
        """Validate routing and initialize persistent polling state for each enabled bot."""
        validate_control(config)
        self.path = path
        self.config = config
        # A storage failure must never turn an observed conflict into a restart.
        self._conflicts: dict[str, str] = {}
        self.bots = {
            alias: hashlib.sha256(telegram_queue.environment()[entry["token_env"]].encode()).hexdigest()
            for alias, entry in config["bots"].items()
            if "control_users" in entry
        }
        with self._transaction() as db:
            db.executescript(_SCHEMA)
            db.executemany("INSERT OR IGNORE INTO control_poll(bot) VALUES(?)", ((bot,) for bot in self.bots.values()))

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.execute("PRAGMA synchronous=EXTRA")
            db.execute("BEGIN IMMEDIATE")
            yield db

    def exchange(self, producer: str, body: dict[str, Any]) -> dict[str, Any]:
        """Register on first pull. Only the authenticated owner may fetch, acknowledge or finish."""
        fields = {"bot", "chat_id", "execution", "session", "action"}
        if not isinstance(body, dict) or not all(isinstance(body.get(key), str) for key in fields):
            raise ValueError("invalid control exchange")
        alias, chat, execution, session, action = (
            body[k] for k in ("bot", "chat_id", "execution", "session", "action")
        )
        if action == "ack":
            fields.add("update_id")
            if type(body.get("update_id")) is not int or not 0 <= body["update_id"] < 2**63:
                raise ValueError("invalid acknowledgement")
        if set(body) != fields or action not in ("pull", "finish", "ack"):
            raise ValueError("invalid control action")
        if not re.fullmatch(r"[a-f0-9]{32}", session) or not re.fullmatch(r"[A-Z0-9_.:-]{1,128}", execution):
            raise ValueError("invalid execution identity")
        destinations = producer_destinations(self.config, producer)
        if alias not in self.bots or chat not in destinations.get(alias, []):
            raise PermissionError("control destination not authorized")
        bot = self.bots[alias]
        allowed = self.config["bots"][alias]["control_users"].get(chat)
        if not allowed:
            raise PermissionError("control disabled")
        with self._transaction() as db:
            now = time.time()
            _expire(db, bot, now)
            row = db.execute(
                "SELECT producer,chat,execution,finished FROM control_runs WHERE bot=? AND session=?", (bot, session)
            ).fetchone()
            if row is None:
                if action != "pull":
                    raise PermissionError("unknown execution")
                count = db.execute(
                    "SELECT COUNT(*) FROM control_runs WHERE bot=? AND producer=? AND finished IS NULL", (bot, producer)
                ).fetchone()[0]
                if producer not in self.config["producers"]:
                    count = db.execute(
                        "SELECT COUNT(*) FROM control_runs WHERE bot=? AND finished IS NULL", (bot,)
                    ).fetchone()[0]
                if count >= 512:
                    raise ValueError("control session capacity reached")
                db.execute(
                    "INSERT INTO control_runs VALUES(?,?,?,?,?,?,?,NULL)",
                    (bot, producer, session, chat, execution, now, now),
                )
            elif row[:3] != (producer, chat, execution):
                raise PermissionError("execution identity mismatch")
            elif row[3] is not None:
                return {"status": "finished", "target": f"{execution}@{session}", "message": None}
            db.execute("UPDATE control_runs SET seen=? WHERE bot=? AND session=?", (now, bot, session))
            message = None
            if action == "finish":
                _finish(db, bot, session, now)
            elif action == "ack":
                changed = db.execute(
                    """UPDATE control_deliveries SET state='acked' WHERE bot=? AND session=? AND update_id=?
                       AND state IN ('offered','acked')""",
                    (bot, session, body["update_id"]),
                ).rowcount
                if not changed:
                    raise PermissionError("invalid delivery acknowledgement")
            else:
                message = _pull(db, bot, session, chat, allowed)
            status = "finished" if action == "finish" else "active"
            return {"status": status, "target": f"{execution}@{session}", "message": message}

    @contextmanager
    def running(self) -> Iterator[None]:
        """Hold every bot's ownership until all outstanding polls finish."""
        stop = threading.Event()
        workers: list[threading.Thread] = []
        with ExitStack() as locks:
            for alias, bot in self.bots.items():
                entry = self.config["bots"][alias]
                token = telegram_queue.environment()[entry["token_env"]]
                if locks.enter_context(telegram_poll_lock.poll_lock(token)) is None:
                    raise RuntimeError("Telegram poller already active for this account")
                path = telegram_queue.authority_paths(token, entry["default_chat_id"])[0]
                owner = locks.enter_context(telegram_queue.locked(path + ".poll.lock", blocking=False))
                if owner is None:
                    raise RuntimeError("Telegram poller already active")
                binding = [{"state": hashlib.sha256(str(self.path.resolve()).encode()).hexdigest()}]
                previous = telegram_queue.read_queue(path + ".poll.state")
                if previous and previous != binding:
                    raise RuntimeError("Telegram poller bound to another relay state directory")
                telegram_queue.write_queue(path + ".poll.state", binding)
                with self._transaction() as db:
                    health = db.execute("SELECT health FROM control_poll WHERE bot=?", (bot,)).fetchone()[0]
                if health in ("webhook", "external poller"):
                    LOG.warning("Telegram control %s: %s conflict remains blocked. Verify ownership.", bot[:8], health)
                    continue
                workers.append(threading.Thread(target=self._supervise, args=(bot, token, entry, stop)))
            started = []
            try:
                for worker in workers:
                    worker.start()
                    started.append(worker)
                yield
            finally:
                stop.set()
                for worker in started:
                    worker.join()

    def _supervise(self, bot: str, token: str, entry: dict[str, Any], stop: threading.Event) -> None:
        """Replace only a joined worker while retaining both polling locks and the same database."""
        state = self.path.stat()

        def poll() -> None:
            try:
                self._serve(bot, token, entry, stop)
            except BaseException:
                # The private worker may exit via SystemExit. Never print a transport traceback.
                LOG.warning("Telegram control %s: polling worker exited unexpectedly.", bot[:8])

        while not stop.is_set():
            if bot in self._conflicts:
                self._record_conflict(bot, stop)
                return
            worker = threading.Thread(target=poll, name="telegram-poll-" + bot[:8])
            worker.start()
            worker.join()
            if bot in self._conflicts:
                self._record_conflict(bot, stop)
                return
            if stop.is_set():
                return
            LOG.warning("Telegram control %s: worker stopped. Checking durable state before replacement.", bot[:8])
            while not stop.wait(SUCCESSION_RETRY_SECONDS):
                try:
                    current = self.path.stat()
                    if (state.st_dev, state.st_ino) != (current.st_dev, current.st_ino):
                        LOG.warning("Telegram control %s: relay database changed. Polling blocked.", bot[:8])
                        return
                    with self._transaction() as db:
                        row = db.execute("SELECT health,outstanding FROM control_poll WHERE bot=?", (bot,)).fetchone()
                except (OSError, sqlite3.Error):
                    LOG.warning("Telegram control %s: recovery state unavailable. Retrying.", bot[:8])
                    continue
                if not row or row[0] not in ("starting", "ok", "error", "cooldown") or row[1] != 0:
                    LOG.warning("Telegram control %s: unresolved polling state. Replacement blocked.", bot[:8])
                    return
                LOG.info("Telegram control %s: previous poller joined. Resuming from the saved offset.", bot[:8])
                break

    def _record_conflict(self, bot: str, stop: threading.Event) -> None:
        """Keep polling stopped even if a conflict cannot immediately be persisted."""
        kind = self._conflicts[bot]
        LOG.warning("Telegram control %s: %s conflict. Polling stopped. Verify ownership.", bot[:8], kind)
        while True:
            try:
                with self._transaction() as db:
                    if (
                        db.execute("UPDATE control_poll SET health=?,outstanding=0 WHERE bot=?", (kind, bot)).rowcount
                        != 1
                    ):
                        raise sqlite3.DatabaseError("poll state missing")
                del self._conflicts[bot]
                return
            except sqlite3.Error:
                LOG.warning("Telegram control %s: cannot persist conflict. Check storage before restarting.", bot[:8])
                if stop.wait(SUCCESSION_RETRY_SECONDS):
                    return

    def _forward(self, bot: str, token: str, entry: dict[str, Any]) -> None:
        chat = entry["default_chat_id"]
        with self._transaction() as db:
            rows = db.execute(
                "SELECT id,chat,text FROM control_notices WHERE bot=? AND queued IS NULL ORDER BY id LIMIT 16", (bot,)
            ).fetchall()
        for number, target, text in rows:
            telegram_queue.enqueue(
                token,
                chat,
                [text],
                target_chat_id=target,
                event_id=f"control:{bot}:{number}",
                stream_id=f"control:{target}",
                parse_mode=None,
            )
            with self._transaction() as db:
                db.execute("UPDATE control_notices SET queued=? WHERE id=?", (time.time(), number))

    def _persist(self, bot: str, users: dict[str, list[str]], batch: list[Any]) -> None:
        with self._transaction() as db:
            now = time.time()
            _expire(db, bot, now)
            high = None
            for update in batch:
                number = update.get("update_id") if isinstance(update, dict) else None
                if type(number) is not int or not 0 <= number < 2**63 - 1:
                    raise ValueError("invalid Telegram update identifier")
                high = max(number, high if high is not None else number)
                if db.execute("SELECT 1 FROM control_updates WHERE bot=? AND update_id=?", (bot, number)).fetchone():
                    continue
                outcome, text, uid = _route(db, bot, users, update, now)
                db.execute("INSERT INTO control_updates VALUES(?,?,?,?,?)", (bot, number, outcome, text, uid))
            if high is not None:
                db.execute(
                    """UPDATE control_poll SET next_id=?,advanced=? WHERE bot=?
                       AND (next_id IS NULL OR next_id<=? OR advanced<=?)""",
                    (high + 1, now, bot, high, now - OFFSET_WINDOW),
                )
            db.execute("UPDATE control_poll SET outstanding=0,health='ok',last_success=? WHERE bot=?", (now, bot))

    def _serve(self, bot: str, token: str, entry: dict[str, Any], stop: threading.Event) -> None:
        delays: dict[str, float] = {}

        def warn(reason: str) -> None:
            if time.monotonic() >= delays.get(reason, 0):
                LOG.warning("Telegram control %s: %s", bot[:8], reason)
                delays[reason] = time.monotonic() + 60

        failures = 0
        while not stop.is_set():
            try:
                self._forward(bot, token, entry)
                with self._transaction() as db:
                    offset, advanced, outstanding, retry = db.execute(
                        "SELECT next_id,advanced,outstanding,retry_after FROM control_poll WHERE bot=?", (bot,)
                    ).fetchone()
                # Existing process recovery assumes bounded request arrival and server expiry.
                # This delay never authorizes a replacement worker or a different host.
                if outstanding and stop.wait(HANDOVER_SECONDS):
                    return
                if retry > time.time():
                    _defer_sends(token, entry["default_chat_id"], retry)
                if stop.wait(max(0.0, retry - time.time())):
                    return
                wait = _sender_delay(token, entry["default_chat_id"])
                if wait > 0:
                    stop.wait(min(wait, 60))
                    continue
                # Telegram can choose a fresh ID after a week of inactivity. Deduplicate any backlog locally.
                if advanced is None or time.time() - advanced >= OFFSET_WINDOW:
                    offset = None
                with self._transaction() as db:
                    db.execute("UPDATE control_poll SET outstanding=1 WHERE bot=?", (bot,))
                status, response = _request(token, offset)
                if status == 409 or response.get("error_code") == 409:
                    kind = "webhook" if "webhook" in str(response.get("description")).lower() else "external poller"
                    self._conflicts[bot] = kind
                    return
                if status == 429 or response.get("error_code") == 429:
                    params = response.get("parameters")
                    seconds = params.get("retry_after") if isinstance(params, dict) else None
                    delay = seconds if type(seconds) is int and 0 < seconds < 2**31 else 60
                    until = time.time() + delay
                    with self._transaction() as db:
                        db.execute(
                            "UPDATE control_poll SET retry_after=?,outstanding=0,health='cooldown' WHERE bot=?",
                            (until, bot),
                        )
                    _defer_sends(token, entry["default_chat_id"], until)
                    warn("Telegram rate limit. Retrying after cooldown.")
                    continue
                result = response.get("result")
                if status != 200 or response.get("ok") is not True or not isinstance(result, list):
                    raise ValueError("Telegram rejected poll")
                self._persist(bot, entry["control_users"], result)
                failures = 0
                stop.wait(0.1)
            except Exception as error:
                # Transport exceptions may contain the full bot URL. Never emit their contents or traceback.
                warn(f"{type(error).__name__}. Check relay storage, network and credentials. Retrying.")
                try:
                    with self._transaction() as db:
                        db.execute("UPDATE control_poll SET health='error' WHERE bot=?", (bot,))
                except sqlite3.Error:
                    warn("Cannot persist poll health. Check relay storage.")
                failures = min(6, failures + 1)
                stop.wait(2**failures)


def _sender_delay(token: str, chat: str) -> float:
    """Read the atomically replaced Retry-After marker without waiting for outbound requests."""
    path, _ = telegram_queue.authority_paths(token, chat)
    controls = telegram_queue.read_queue(path)
    return max(0.0, float(controls[0].get("retry_after", 0)) - time.time()) if controls else 0.0


def _defer_sends(token: str, chat: str, retry: float) -> None:
    """Share inbound Retry-After with the relay's existing notification and reply dispatcher."""
    path, permit = telegram_queue.authority_paths(token, chat)
    with telegram_queue.locked(permit):
        controls = telegram_queue.read_queue(path)
        state: dict[str, Any] = (
            controls[0] if controls else {"bot_not_before": 0, "chats": {}, "streams": {}, "sequence": 0}
        )
        state["retry_after"] = max(float(state.get("retry_after", 0)), retry)
        state["bot_not_before"] = max(float(state["bot_not_before"]), state["retry_after"])
        telegram_queue.write_queue(path, [state])


def _request(token: str, offset: int | None) -> tuple[int, dict[str, Any]]:
    """Use verified TLS without redirects or proxy inheritance. Only the offline harness substitutes loopback."""
    endpoint = urlsplit(API_BASE)
    connection: http.client.HTTPConnection
    if endpoint.scheme == "https":
        connection = http.client.HTTPSConnection(endpoint.netloc, timeout=10)
    elif endpoint.scheme == "http" and endpoint.hostname == "127.0.0.1":
        connection = http.client.HTTPConnection(endpoint.netloc, timeout=10)
    else:
        raise ValueError("invalid polling endpoint")
    request: dict[str, Any] = {"timeout": POLL_SECONDS, "allowed_updates": ["message"], "limit": 100}
    if offset is not None:
        request["offset"] = offset
    with closing(connection):
        connection.request("POST", f"/bot{token}/getUpdates", json.dumps(request), {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status in (409, 429):
                try:
                    data = json.loads(response.read(65536))
                except (ValueError, OSError, RecursionError, http.client.HTTPException):
                    data = {}
                return response.status, data if isinstance(data, dict) else {}
            raw = response.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError("oversized Telegram response")
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError("invalid Telegram response")
            return response.status, body
