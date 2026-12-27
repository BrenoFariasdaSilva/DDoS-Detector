"""Isolated process tests for Telegram polling ownership and durable command delivery."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import signal
import socket
import sqlite3
import ssl
import subprocess
import sys
import threading
import time
from typing import Any
from urllib import error, request
from urllib.parse import parse_qsl

import pytest

TOKEN = "100001:offline-fixture"
ROOT = Path(__file__).resolve().parents[1]
DEADLINE = 30
LOOPBACK = "127.0.0.1"


class BotAPI:
    """A token-wide poll barrier and externally observed acknowledgement ledger."""

    def __init__(self):
        """Start with an empty update stream and no injected faults."""
        self.cv = threading.Condition()
        self.pending: list[dict[str, Any]] = []
        self.offsets: list[int] = []
        self.sent: list[str] = []
        self.active = 0
        self.peak = 0
        self.callers: set[str] = set()
        self.conflicts = 0
        self.stop = False
        self.faults: list[str] = []
        self.poll_times: list[float] = []
        self.lose_send = False
        self.send_times: list[float] = []

    def publish(self, *updates):
        """Append updates and wake any outstanding long poll."""
        with self.cv:
            self.pending.extend(updates)
            self.cv.notify_all()

    def poll(self, caller, form):
        """Apply offset confirmations and detect competing requests for the same bot."""
        with self.cv:
            self.callers.add(caller)
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.cv.notify_all()
            try:
                if self.active > 1:
                    self.conflicts += 1
                    return 409, {"ok": False, "error_code": 409, "description": "Conflict: competing getUpdates"}
                offset = int(form.get("offset", 0))
                self.offsets.append(offset)
                if offset < 0:
                    self.pending = self.pending[offset:]
                else:
                    self.pending = [u for u in self.pending if u["update_id"] >= offset]
                self.poll_times.append(time.monotonic())
                if self.faults:
                    fault = self.faults.pop(0)
                    if fault == "timeout":
                        self.cv.wait_for(lambda: self.stop, timeout=11)
                        return 0, {}
                    if fault == "disconnect":
                        return 0, {}
                    code = 409 if fault in ("external poller", "webhook") else int(fault)
                    return code, {
                        "ok": False,
                        "error_code": code,
                        "description": "Conflict: " + fault,
                        "parameters": {"retry_after": 2},
                    }
                if float(form.get("timeout", 0)):
                    self.cv.wait_for(lambda: self.pending or self.stop, timeout=5)
                return 200, {"ok": True, "result": self.pending[:100]}
            finally:
                self.active -= 1
                self.cv.notify_all()


def handler(api):
    """Build an HTTP handler backed by the shared fake bot."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path.count("/") == 2:
                _, token, method = self.path.split("/")
                caller = self.headers["X-Caller"]
            else:
                _, caller, token, method = self.path.split("/")
            assert token == "bot" + TOKEN
            raw = self.rfile.read(int(self.headers["Content-Length"])).decode()
            form = json.loads(raw) if raw.startswith("{") else dict(parse_qsl(raw))
            if method == "getMe":
                status, data = 200, {"ok": True, "result": {"id": 100001, "first_name": "Test", "is_bot": True}}
            elif method == "getUpdates":
                status, data = api.poll(caller, form)
            elif method == "sendMessage":
                with api.cv:
                    assert caller == "relay"
                    assert int(form["chat_id"]) == 101
                    api.sent.append(form["text"])
                    api.send_times.append(time.monotonic())
                    if api.lose_send:
                        api.lose_send = False
                        return
                    message = {
                        "message_id": len(api.sent),
                        "date": int(time.time()),
                        "chat": {"id": int(form["chat_id"]), "type": "private"},
                    }
                    status, data = 200, {"ok": True, "result": message}
                    api.cv.notify_all()
            else:
                raise AssertionError(method)
            if not status:
                return
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


@contextmanager
def bot_service():
    """Serve the simulated Bot API on a temporary loopback port."""
    api = BotAPI()
    with ThreadingHTTPServer((LOOPBACK, 0), handler(api)) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield api, server.server_port
        finally:
            with api.cv:
                api.stop = True
                api.cv.notify_all()
            server.shutdown()
            thread.join()
            with api.cv:
                assert api.cv.wait_for(lambda: api.active == 0, DEADLINE)


BOOTSTRAP = """
import os, sys, functools, json, threading, signal, select
from pathlib import Path
def guard(event, args):
    if event == "subprocess.Popen":
        os._exit(92)
    if event in ("socket.connect", "socket.getaddrinfo"):
        host = args[1][0] if event == "socket.connect" else args[0]
        if host != "127.0.0.1":
            os._exit(91)
sys.addaudithook(guard)
def crash_boundary():
    # Keep this thread parked until the parent observes the marker and kills us.
    print("reached crash boundary " + os.environ["CRASH"], flush=True)
    threading.Event().wait()
import telegram_bot as tb
tb.Bot = functools.partial(tb.Bot, base_url=os.environ["BASE"])
from utils import oom_notifications, telegram_poll_lock
# Each simulated machine gets its own account home. Never lock the developer's account.
telegram_poll_lock._account_home = lambda: Path(os.environ["HOME"])
wake, stop = threading.Event(), threading.Event()
oom_notifications._kick_drainer = lambda *args: wake.set()
def deliver():
    sender = tb.TelegramBot()
    while not stop.is_set():
        wake.wait(.25)
        wake.clear()
        tb.drain_telegram_queue(sender)
sender = threading.Thread(target=deliver)
def finish():
    stop.set()
    wake.set()
    sender.join(20)
    assert not sender.is_alive()

"""

LEGACY = """
bot = tb.TelegramBot()
assert bot.start_inbound_listener(poll_timeout_seconds=10)
input()
bot.stop_inbound_listener()
"""


@contextmanager
def process(home, caller, port, script, **settings):
    """Run a child interpreter with isolated state and capture its diagnostics."""
    home = home.resolve()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = {
        "HOME": str(home),
        "TMPDIR": str(home),
        "PATH": os.defpath,
        "PYTHONPATH": str(ROOT),
        "BASE": f"http://{LOOPBACK}:{port}/{caller}/bot",
        "TELEGRAM_API_KEY": TOKEN,
        "PTB_TIMEDELTA": "true",
        "CHAT_ID": "101",
        **settings,
    }
    with (
        (home / f"{caller}.log").open("ab") as log,
        subprocess.Popen(
            [sys.executable, "-Bu", "-W", "error", "-c", BOOTSTRAP + script],
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=home,
            env=env,
        ) as worker,
    ):
        try:
            yield worker
        finally:
            if worker.poll() is None:
                worker.kill()
            worker.wait(timeout=DEADLINE)


def test_isolated_local_pollers_reproduce_conflict(tmp_path):
    """Two independent local-mode processes still model the pre-relay deployment."""
    with bot_service() as (api, port), process(tmp_path / "a", "a", port, LEGACY) as a:
        with api.cv:
            assert api.cv.wait_for(lambda: api.active == 1 and len(api.offsets) == 2, DEADLINE)
        with process(tmp_path / "b", "b", port, LEGACY) as b:
            with api.cv:
                assert api.cv.wait_for(lambda: api.conflicts > 0, DEADLINE)
                assert api.peak == 2 and api.callers == {"a", "b"}
                api.stop = True
                api.cv.notify_all()
            for worker in (a, b):
                worker.communicate(b"stop\n", timeout=DEADLINE)
                assert worker.returncode == 0


AUTHORITY = """
from utils import telegram_authority, telegram_relay
# The control poller can log a conflict before the main thread installs its signal handlers.
forward = telegram_relay.forward_pending
def first_iteration(store, config):
    telegram_relay.forward_pending = forward
    Path(f"ready-{os.getpid()}").touch()
    return forward(store, config)
telegram_relay.forward_pending = first_iteration
telegram_authority.API_BASE = os.environ["BASE"].rsplit("/", 2)[0]
original = telegram_authority.http.client.HTTPConnection.request
def identified(self, method, url, body, headers):
    original(self, method, url, body, dict(headers, **{"X-Caller": os.environ["BASE"].split("/")[-2]}))
telegram_authority.http.client.HTTPConnection.request = identified
if "CRASH" in os.environ:
    persist = telegram_authority.ControlAuthority._persist
    def crash(self, bot, users, batch):
        if batch and os.environ["CRASH"] == "before":
            crash_boundary()
        persist(self, bot, users, batch)
        if batch:
            crash_boundary()
    telegram_authority.ControlAuthority._persist = crash
sender.start()
try:
    raise SystemExit(telegram_relay.main(["serve", "--state-dir", str(Path("state").resolve()),
         "--config", "config.json", "--port", os.environ["PORT"], "--cert", "cert", "--key", "key"]))
finally:
    finish()
"""

RUN = """
from types import SimpleNamespace
from utils import runtime_registry as registry, telegram_control
from utils.stacking import runtime_recovery as control

tb.EXECUTION_ID = execution = os.environ["RUN"]
bot = tb.TelegramBot()
name = os.environ["NAME"]
tasks = [{"global_id": i} for i in range(1, 100)]
plan = registry.RuntimeCombinationRegistry()
plan.register_tasks(execution, tasks)
state = {"lock": threading.RLock(), "flags": bytearray(100)}

runtime = SimpleNamespace(
    TELEGRAM_BOT=bot,
    RUNTIME_COMBINATION_REGISTRY=plan,
    REGISTRY_SKIPPED=registry.SKIPPED, REGISTRY_ACTIVE=registry.ACTIVE,
    REGISTRY_FAILED=registry.FAILED, REGISTRY_STARTING=registry.STARTING,
    REGISTRY_COMPLETED=registry.COMPLETED,
    mark_feature_process_runtime_skip=control.mark_feature_process_runtime_skip,
    parse_skip_command=telegram_control.parse_skip_command,
    resolve_runtime_skip_command_target=functools.partial(control.resolve_runtime_skip_command_target, registry=plan),

    format_skip_ack=telegram_control.format_skip_ack,
)
from utils.telegram_control_client import SharedControl
from utils import telegram_relay
record = SharedControl._record
def checkpoint(self, update_id, status):
    if status == "dispatched" and os.environ.get("CRASH") == "before":
        crash_boundary()
    result = record(self, update_id, status)
    if os.environ.get("CRASH") == status:
        crash_boundary()
    return result
SharedControl._record = checkpoint
exchange = telegram_relay.control_exchange
rejoin = threading.Event()
signal.signal(signal.SIGUSR1, lambda *_: rejoin.set())
def response(*args):
    if os.environ.get("OFFLINE") and not rejoin.is_set():
        raise ConnectionRefusedError()
    result = exchange(*args)
    if os.environ.pop("PAUSE_AFTER_REGISTRATION", ""):
        os.environ["OFFLINE"] = "1"
    if args[2]["action"] == "ack" and os.environ.pop("LOSE_ACK", ""):
        print("Lost receipt")
        raise ConnectionResetError()
    return result
telegram_relay.control_exchange = response
complete = bot.complete_inbound_message
def witness(msg, reply=None):
    if msg["text"].startswith("skip "):
        key = telegram_control.parse_skip_command(msg["text"]).combination_id
        assert control.feature_process_runtime_skip_requested({"global_id": key}, {"runtime_skip_state": state})
        assert plan.get(execution, key)["lifecycle_state"] == registry.SKIPPED
    with open(name + ".effects", "a") as effects:
        print(json.dumps([msg["update_id"], msg["text"]]), file=effects, flush=True)
        os.fsync(effects.fileno())
    if os.environ.get("CRASH") == "effect":
        crash_boundary()
    complete(msg, reply=reply)
bot.complete_inbound_message = witness
assert bot.start_inbound_listener()
sender.start()
try:
    assert tb.accept_telegram_message(bot, "notice" + name, event_id="notice" + name)
    while not select.select([sys.stdin], [], [], .03)[0]:
        for msg in bot.drain_inbound_messages():
            control.handle_feature_process_runtime_skip_message(msg, execution, state, set(), _runtime=runtime)
    bot.stop_inbound_listener()
finally:
    finish()
"""

HOSTS = ("east", "west", "south")
SECRETS = {host: host + "x" * 40 for host in HOSTS}


def update(number, text, chat=101, user=77):
    """Construct a synthetic Telegram text update with an explicit identity."""
    return {
        "update_id": number,
        "message": {
            "message_id": number,
            "chat": {"id": chat, "type": "private"},
            "from": {"id": user, "is_bot": False},
            "date": int(time.time()),
            "text": text,
        },
    }


def wait(predicate, details, timeout=DEADLINE):
    """Wait for observable progress and report the last state on timeout."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail(str(details()))
        time.sleep(0.05)


def rows(path, sql):
    """Read a journal snapshot, allowing for schema creation during startup."""
    if not path.exists():
        return []
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        try:
            return db.execute(sql).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return []
            raise


class Cluster:
    """Each host gets its own state, provider, trust roots and child interpreters."""

    def __init__(self, directory, api, port, stack):
        """Create a private authority configuration and certificate for this test."""
        self.root = directory.resolve()
        self.api = api
        self.api_port = port
        self.stack = stack
        self.authority = self.root / "authority"
        self.authority.mkdir(mode=0o700)
        self.db = self.authority / "state" / "relay.sqlite3"
        config = {
            "bots": {
                "lab": {"token_env": "TELEGRAM_API_KEY", "default_chat_id": "101", "control_users": {"101": ["77"]}}
            },
            "producers": {h: {"secret_env": h, "destinations": {"lab": ["101"]}} for h in HOSTS},
        }
        path = self.authority / "config.json"
        path.write_text(json.dumps(config))
        path.chmod(0o600)
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "1",
                "-keyout",
                "key",
                "-out",
                "cert",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=IP:127.0.0.1",
            ],
            cwd=self.authority,
            check=True,
            capture_output=True,
        )
        with socket.socket() as sock:
            sock.bind((LOOPBACK, 0))
            self.port = sock.getsockname()[1]
        self.url = f"https://{LOOPBACK}:{self.port}"
        self.workers: dict[str, subprocess.Popen] = {}

    def serve(self, name="relay", **settings):
        """Start a relay process with optional fault injection."""
        worker = self.stack.enter_context(
            process(self.authority, name, self.api_port, AUTHORITY, PORT=str(self.port), **SECRETS, **settings)
        )
        self.workers[name] = worker
        return worker

    def run(self, host, execution, name, **settings):
        """Launch an independent controller with its host credentials."""
        home = self.root / host
        home.mkdir(mode=0o700, exist_ok=True)
        secret = home / "secret"
        cert = home / "cert"
        if not secret.exists():
            secret.write_text(SECRETS[host])
            secret.chmod(0o600)
            cert.write_bytes((self.authority / "cert").read_bytes())
        env = {
            "DDOS_TELEGRAM_RELAY_PRODUCER": host,
            "DDOS_TELEGRAM_RELAY_URL": self.url,
            "DDOS_TELEGRAM_RELAY_SECRET_FILE": str(secret),
            "DDOS_TELEGRAM_RELAY_CA_FILE": str(cert),
            "DDOS_TELEGRAM_RELAY_BOT": "lab",
            "NAME": name,
            "RUN": execution,
            **settings,
        }
        worker = self.stack.enter_context(process(home, name, self.api_port, RUN, **env))
        self.workers[name] = worker
        return worker

    def diagnostics(self):
        """Collect recent process, API and routing evidence for failed assertions."""
        return {
            "workers": {name: worker.poll() for name, worker in self.workers.items()},
            "logs": {p.name: p.read_text()[-500:] for p in self.root.glob("*/*.log")},
            "offsets": self.api.offsets[-10:],
            "sent": self.api.sent[-5:],
            "pending": len(self.api.pending),
            "runs": self.runs(),
            "deliveries": self.deliveries()[-10:],
        }

    def runs(self):
        """Read registered host, execution and session identities."""
        return rows(self.db, "SELECT producer,execution,session FROM control_runs")

    def deliveries(self):
        """Read per-session delivery states in update order."""
        return rows(self.db, "SELECT session,update_id,state FROM control_deliveries ORDER BY update_id")

    def effects(self, host, name):
        """Read the observed effects recorded by one controller."""
        path = self.root / host / (name + ".effects")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def reject(self, payload, producer, secret, code):
        """Check the HTTP status of a rejected control request over TLS."""
        from utils.telegram_relay import _binding

        req = request.Request(
            self.url + "/v1/control",
            data=json.dumps(payload).encode(),
            headers={
                "X-Producer-ID": producer,
                "Authorization": "Bearer " + secret,
                "X-Bot-Binding": _binding(TOKEN, payload),
            },
        )
        context = ssl.create_default_context(cafile=str(self.authority / "cert"))
        opener = request.build_opener(request.ProxyHandler({}), request.HTTPSHandler(context=context))
        with pytest.raises(error.HTTPError) as caught:
            opener.open(req, timeout=5)
        with caught.value as response:
            assert response.code == code

    def outbox(self):
        """Read the persisted outbound events from the authority."""
        return [
            json.loads(line)
            for path in self.authority.rglob("*.jsonl")
            if not path.name.startswith("bot-")
            for line in path.read_text().splitlines()
        ]

    def stop_ready_relay(self, worker):
        """Wait for the main loop before requesting a graceful shutdown."""
        marker = self.authority / f"ready-{worker.pid}"
        wait(marker.exists, self.diagnostics)
        marker.unlink()
        worker.terminate()
        assert worker.wait(timeout=DEADLINE) == 0

    def shutdown(self):
        """Stop controllers before the relay and check poll cleanup and log redaction."""
        for worker in self.workers.values():
            if worker.poll() is None:
                if worker is self.workers["relay"]:
                    continue
                worker.communicate(b"stop\n", timeout=DEADLINE)
                assert worker.returncode == 0, self.diagnostics()
        self.stop_ready_relay(self.workers["relay"])
        assert self.api.active == 0
        for log in self.root.glob("*/*.log"):
            content = log.read_text()
            for private in [TOKEN, *SECRETS.values(), "Traceback", "Warning:"]:
                assert private not in content, log.name


@pytest.fixture
def cluster(tmp_path):
    """Keep the fake API alive until every child process exits."""
    with bot_service() as (api, port), ExitStack() as stack:
        yield Cluster(tmp_path, api, port, stack)


def test_shared_delivery_and_skip_effects(cluster):
    """Real TLS, three host scopes, six overlapping plans and a seeded burst."""
    c = cluster
    c.serve()
    jobs = {(h, f"RUN{i}"): f"{h}{i}" for h in HOSTS for i in (1, 2)}
    for (host, execution), name in jobs.items():
        c.run(host, execution, name, PAUSE_AFTER_REGISTRATION="1" if host == "east" else "")
    wait(lambda: len(c.runs()) == len(jobs) and c.api.active, c.diagnostics)
    sessions = {(host, run): session for host, run, session in c.runs()}
    assert jobs.keys() == sessions.keys() and len(set(sessions.values())) == len(jobs)
    duplicate = c.serve("duplicate")
    assert duplicate.wait(timeout=DEADLINE) == 2, c.diagnostics()
    assert "active relay" in (c.authority / "duplicate.log").read_text()
    joined = rows(c.db, "SELECT max(joined) FROM control_runs")[0][0]
    wait(lambda: int(time.time()) > joined, c.diagnostics)
    expected: dict[str, list[list[Any]]] = {session: [] for session in sessions.values()}
    batch = [
        update(10, "ignored", chat=404),
        update(20, "ignored", user=404),
        update(30, "skip execution=RUN2 combination=1"),
        update(40, "skip malformed"),
        update(50, "skip execution=MISSING combination=2"),
    ]
    for index, ((host, execution), session) in enumerate(sessions.items(), 1):
        number = 50 + index * 3
        text = f"skip execution={execution}@{session} combination={index}"
        batch.append(update(number, text))
        expected[session].append([number, text.replace(f"@{session}", "")])
    randomizer = random.Random(715)
    for number in range(100, 340, 3):
        text = f"broadcast {randomizer.getrandbits(64)}"
        batch.append(update(number, text))
        for recipient in expected.values():
            recipient.append([number, text])
    c.api.publish(*batch, batch[-1])
    slow_id = sessions["east", "RUN1"]
    expected_acks = Counter((key, row[0], "acked") for key, entries in expected.items() for row in entries)
    wait(lambda: len(c.deliveries()) == len(expected_acks) and not c.api.pending, c.diagnostics)
    payload = {"bot": "lab", "chat_id": "101", "execution": "RUN1", "session": slow_id, "action": "pull"}
    c.reject(payload, "west", SECRETS["west"], 403)
    c.reject(payload, "east", SECRETS["west"], 403)
    c.reject(dict(payload, action="ack", update_id=53), "west", SECRETS["west"], 403)
    c.reject(dict(payload, action="ack", update_id=100), "east", SECRETS["east"], 403)
    wait(lambda: sum(state == "acked" for _, _, state in c.deliveries()) == 4 * 81, c.diagnostics, 60)
    assert not c.effects("east", "east1")
    assert {state for session, _, state in c.deliveries() if session == slow_id} == {"pending"}
    assert not c.effects("east", "east2")
    c.workers["east1"].send_signal(signal.SIGUSR1)
    wait(lambda: sum(state == "acked" for _, _, state in c.deliveries()) == 5 * 81, c.diagnostics, 60)
    c.workers["east2"].send_signal(signal.SIGUSR1)
    wait(lambda: Counter(c.deliveries()) == expected_acks, c.diagnostics, 60)
    wait(lambda: len(c.api.sent) >= 21, c.diagnostics, 60)
    for (host, run), name in jobs.items():
        session = sessions[host, run]
        assert c.effects(host, name) == expected[session]
        assert sum("notice" + name in text for text in c.api.sent) == 1
        assert sum(session in text and "Removed from pending" in text for text in c.api.sent) == 1
        assert sum(session in text and "Registered target" in text for text in c.api.sent) == 1
    assert len(c.api.sent) == 21
    assert all(b - a >= 1 for a, b in zip(c.api.send_times, c.api.send_times[1:]))
    assert len(rows(c.db, "SELECT outcome FROM control_updates")) == len(batch)
    assert rows(c.db, "SELECT COUNT(*) FROM events WHERE forwarded_at IS NOT NULL") == [(18,)]
    assert c.api.offsets[-1] == 338
    assert c.api.callers == {"relay"} and c.api.peak == 1 and c.api.conflicts == 0
    wait(
        lambda: Counter(
            entry
            for host in HOSTS
            for path in (c.root / host).rglob("*.control.sqlite3")
            for entry in rows(path, "SELECT session,update_id,'acked' FROM deliveries WHERE state='acknowledged'")
        )
        == expected_acks,
        c.diagnostics,
    )
    c.shutdown()
    assert len(c.outbox()) == 21
    assert all(record["status"] == "delivered" and not record["ambiguous_attempts"] for record in c.outbox())


@pytest.mark.parametrize("fault", ["external poller", "webhook"])
def test_conflict_stops_until_operator_restart(cluster, fault):
    """Verify that a polling conflict survives restart until explicitly cleared."""
    cluster.api.faults = [fault]
    worker = cluster.serve("conflict")
    wait(lambda: rows(cluster.db, "SELECT health FROM control_poll") == [(fault,)], cluster.diagnostics)
    cluster.stop_ready_relay(worker)
    assert len(cluster.api.offsets) == 1
    assert f"{fault} conflict" in (cluster.authority / "conflict.log").read_text()
    from utils import telegram_relay

    blocked = cluster.serve("blocked")
    wait(lambda: "conflict remains blocked" in (cluster.authority / "blocked.log").read_text(), cluster.diagnostics)
    cluster.stop_ready_relay(blocked)
    assert len(cluster.api.offsets) == 1
    fingerprint = telegram_relay.control_status(cluster.db.parent)["pollers"][0]["bot"]
    assert (
        telegram_relay.main(["clear-conflict", "--state-dir", str(cluster.db.parent), "--fingerprint", fingerprint])
        == 0
    )
    cluster.api.publish(update(11, "wrong chat", chat=2))
    cluster.serve()
    wait(lambda: cluster.api.offsets[-1] == 12, cluster.diagnostics)
    assert cluster.api.peak == 1 and not cluster.api.conflicts
    cluster.shutdown()


@pytest.mark.parametrize("fault", ["429", "503", "disconnect", "timeout"])
def test_bot_api_failure_preserves_backlog_and_backs_off(cluster, fault):
    """Verify retry delays and eventual delivery of pending updates."""
    api = cluster.api
    api.faults = [fault]
    api.publish(update(17, "not for this chat", chat=2))
    cluster.serve()
    wait(lambda: len(api.offsets) == 3, cluster.diagnostics, 40)
    assert api.offsets == [0, 0, 18]
    assert api.poll_times[1] - api.poll_times[0] >= 1.99
    assert api.peak == 1 and not api.conflicts and not api.pending
    assert rows(cluster.db, "SELECT update_id,outcome FROM control_updates") == [(17, "unauthorized chat")]
    cluster.shutdown()


@pytest.mark.parametrize("point", ["before", "after", "poll"])
def test_authority_kill_and_handover(cluster, point):
    """Check exclusive ownership and offset recovery after a forced exit."""
    api = cluster.api
    worker = cluster.serve("first", CRASH=point)
    wait(lambda: api.active == 1, cluster.diagnostics)
    if point == "poll":
        worker.kill()
    else:
        api.publish(update(12, "unauthorized", user=3))
        marker = f"reached crash boundary {point}"
        wait(lambda: marker in (cluster.authority / "first.log").read_text(), cluster.diagnostics)
        worker.kill()
    assert worker.wait(timeout=DEADLINE) == -signal.SIGKILL
    expected = [(12,)] if point == "after" else []
    assert rows(cluster.db, "SELECT update_id FROM control_updates") == expected
    cluster.serve()
    if point == "poll":
        wait(lambda: api.active == 0, cluster.diagnostics)
        api.publish(update(12, "unauthorized", user=3))
    wait(lambda: api.offsets[-1] == 13, cluster.diagnostics)
    assert api.offsets == ([0, 13] if point == "after" else [0, 0, 13])
    assert rows(cluster.db, "SELECT update_id FROM control_updates") == [(12,)]
    assert api.callers == {"first", "relay"} and api.peak == 1 and not api.conflicts
    cluster.shutdown()


def test_storage_failure_rolls_back_entire_batch(cluster):
    """Verify that failed persistence leaves the batch available for replay."""
    cluster.serve()
    wait(lambda: cluster.api.active == 1, cluster.diagnostics)
    with closing(sqlite3.connect(cluster.db)) as db, db:
        db.execute(
            "CREATE TRIGGER full BEFORE INSERT ON control_updates WHEN NEW.update_id=43 "
            "BEGIN SELECT RAISE(ABORT,'no space'); END"
        )
        cluster.api.publish(update(41, "first"), update(43, "second"))
        wait(lambda: rows(cluster.db, "SELECT health FROM control_poll") == [("error",)], cluster.diagnostics)
        assert not rows(cluster.db, "SELECT update_id FROM control_updates")
        assert not rows(cluster.db, "SELECT id FROM control_notices")
        assert cluster.api.offsets == [0]
        db.execute("DROP TRIGGER full")
    wait(lambda: not cluster.api.pending, cluster.diagnostics)
    assert rows(cluster.db, "SELECT update_id FROM control_updates ORDER BY update_id") == [(41,), (43,)]
    assert cluster.api.offsets == [0, 0, 44]
    cluster.shutdown()


def test_client_kills_and_replacement_do_not_replay_effects(cluster):
    """Uncertain old plans require reconciliation. A new registration must never inherit their work."""
    c = cluster
    c.serve()
    boundaries = ("before", "dispatched", "effect", "completed", "acknowledged")
    clients = {key: c.run("east", key.upper(), key, CRASH=key) for key in boundaries}
    c.run("west", "SURVIVOR", "survivor", LOSE_ACK="1")
    wait(lambda: len(c.runs()) == len(boundaries) + 1, c.diagnostics)
    joined = rows(c.db, "SELECT max(joined) FROM control_runs")[0][0]
    wait(lambda: int(time.time()) > joined, c.diagnostics)
    sessions = {execution.lower(): session for _, execution, session in c.runs()}
    commands = {key: f"skip execution={key.upper()} combination=4" for key in sessions}
    batch = [update(i, text) for i, text in enumerate(commands.values(), 1)]
    c.api.publish(*batch, update(33, "follow up"))
    for key, worker in clients.items():
        marker = f"reached crash boundary {key}"
        wait(lambda: marker in (c.root / "east" / f"{key}.log").read_text(), c.diagnostics)
        worker.kill()
        assert worker.wait(timeout=DEADLINE) == -signal.SIGKILL, c.diagnostics()
        observed = c.effects("east", key)
        assert len(observed) == int(key not in ("before", "dispatched"))
        if observed:
            assert observed[0][1] == commands[key]
    wait(lambda: len(c.effects("west", "survivor")) == 2, c.diagnostics)
    assert "Lost receipt" in (c.root / "west" / "survivor.log").read_text()
    assert [row[1] for row in c.effects("west", "survivor")] == [commands["survivor"], "follow up"]
    with closing(sqlite3.connect(c.db)) as db, db:
        db.execute("UPDATE control_runs SET seen=0 WHERE producer='east'")
    c.run("east", "EFFECT", "replacement")
    wait(lambda: len(c.runs()) == len(boundaries) + 2, c.diagnostics)
    for key, session in sessions.items():
        states = [state for target, _, state in c.deliveries() if target == session]
        if key == "survivor":
            assert states == ["acked", "acked"]
        else:
            assert states == ["acked" if key == "acknowledged" else "uncertain", "expired"]
    newest = rows(c.db, "SELECT max(joined) FROM control_runs")[0][0]
    wait(lambda: int(time.time()) > newest, c.diagnostics)
    c.api.publish(update(44, "new membership"))
    wait(lambda: len(c.effects("east", "replacement")) > 0, c.diagnostics)
    assert c.effects("east", "replacement") == [[44, "new membership"]]
    assert c.api.peak == 1 and not c.api.conflicts
    c.shutdown()


def test_lost_send_response_preserves_ambiguous_attempt(cluster):
    """One accepted reply loses its response. Recovery may duplicate precisely that send."""
    cluster.api.lose_send = True
    cluster.serve()
    cluster.run("east", "ONE", "one")
    wait(lambda: len(cluster.api.sent) == 3, cluster.diagnostics)
    cluster.shutdown()
    first, *rest = cluster.api.sent
    assert Counter(rest)[first] == 1 and len(set(rest)) == 2
    receipts = cluster.outbox()
    assert sorted(item["ambiguous_attempts"] for item in receipts) == [0, 1]
    assert all(item["status"] == "delivered" for item in receipts)


def test_identical_portable_environment_across_hosts(cluster):
    """Enroll three private homes from the same file and route to six sessions."""
    import base64

    c = cluster
    policy = c.authority / "config.json"
    config = json.loads(policy.read_text())
    config["producers"] = {}
    config["enrollment"] = {"secret_env": "DDOS_TELEGRAM_ENROLLMENT_KEY", "destinations": {"lab": ["101"]}}
    policy.write_text(json.dumps(config))
    join = "a" * 64
    c.serve(DDOS_TELEGRAM_ENROLLMENT_KEY=join)
    certificate = ssl.PEM_cert_to_DER_cert((c.authority / "cert").read_text())
    common = (
        f"TELEGRAM_API_KEY={TOKEN}\nCHAT_ID=101\nDDOS_TELEGRAM_CONTROL_MODE=shared\n"
        f"DDOS_TELEGRAM_RELAY_URL={c.url}\nDDOS_TELEGRAM_RELAY_BOT=lab\n"
        f"DDOS_TELEGRAM_RELAY_JOIN={join}\nDDOS_TELEGRAM_RELAY_CERT={base64.b64encode(certificate).decode()}\n"
    )
    prepare = """
from utils import service_setup, telegram_setup, boot_registry
boot_registry.host_identity = lambda: Path.home().name
provider = Path.cwd() / ".env"
telegram_setup.portable_client(service_setup._provider(provider),create=True)
service_setup.telegram_arguments("producer",provider)
os.environ.update(service_setup.load_provider_environment(provider,base=dict(os.environ)))
"""
    for host in HOSTS:
        home = c.root / host
        home.mkdir(mode=0o700)
        path = home / ".env"
        path.write_text(common)
        path.chmod(0o600)
        for idx in range(2):
            name = host + str(idx)
            c.workers[name] = c.stack.enter_context(
                process(home, name, c.api_port, prepare + RUN, NAME=name, RUN=f"RUN{idx}")
            )
    wait(lambda: len(c.runs()) == 6, c.diagnostics)
    assert sorted(Counter(row[0] for row in c.runs()).values()) == [2, 2, 2]
    joined = rows(c.db, "SELECT max(joined) FROM control_runs")[0][0]
    wait(lambda: int(time.time()) > joined, c.diagnostics)
    c.api.publish(update(91, "broadcast"))
    wait(lambda: Counter(c.deliveries()) == Counter((s, 91, "acked") for _, _, s in c.runs()), c.diagnostics)
    wait(lambda: len(c.api.sent) == 12, c.diagnostics, 60)
    for host in HOSTS:
        for idx in range(2):
            assert c.effects(host, host + str(idx)) == [[91, "broadcast"]]
    assert c.api.callers == {"relay"} and c.api.peak == 1 and c.api.conflicts == 0
    c.shutdown()
