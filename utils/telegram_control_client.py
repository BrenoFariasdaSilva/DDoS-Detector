"""Serial command delivery for one coordinator incarnation over the authenticated relay."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
import uuid

from utils import telegram_queue


class _Expired(Exception):
    """A finished session can never acknowledge another delivery."""


class SharedControl:
    """Keep a single command outstanding until its application and reply are durable.

    A process restart always gets a fresh session, even during automatic recovery.
    Skip flags belong to the old worker plan and cannot be restored blindly. A
    dispatched record without a completed decision needs operator reconciliation
    against that plan. The relay retains the corresponding unacknowledged work.
    """

    def __init__(
        self,
        token: str,
        chat_id: str,
        execution: str,
        deliver: Callable[[dict[str, Any]], None],
        reply: Callable[[str, str], bool],
    ) -> None:
        """Bind a fresh session to this process, provider and command callbacks."""
        self.session = uuid.uuid4().hex
        # Recovery IDs may be lowercase UUIDs. The command grammar normalizes IDs to uppercase.
        self.execution = execution.upper()
        self._pid = os.getpid()
        self._provider = dict(telegram_queue.environment())
        self._token = token
        self._chat = chat_id
        self._deliver = deliver
        self._reply = reply
        self._pending: int | None = None
        self._result: str | None = None
        self._completed = threading.Event()
        self._registered = False
        self._warn_after = 0.0
        self._heartbeat: tuple[float, float] | None = None

    def current(self) -> bool:
        """Reject inherited queues and stale offers even before a suspended listener wakes."""
        from utils.telegram_authority import SESSION_SECONDS

        stamp = self._heartbeat
        if stamp is None or self._pid != os.getpid():
            return False
        # Include machine suspend and guard against wall clock adjustments.
        return max(time.time() - stamp[0], time.monotonic() - stamp[1]) < SESSION_SECONDS - 60

    def complete(self, message: dict[str, Any], reply: str | None) -> None:
        """Signal application completion without waiting on the network or storage."""
        if (
            self._pid != os.getpid()
            or message.get('_shared_session') != self.session
            or self._pending is None
            or self._pending != message.get('update_id')
            or self._completed.is_set()
        ):
            raise ValueError('No matching shared Telegram delivery')
        self._result = reply
        self._completed.set()

    def _record(self, update_id: int, state: str) -> str:
        path = Path(telegram_queue.queue_paths(self._token, self._chat)[0]).with_suffix('.control.sqlite3')
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('PRAGMA synchronous=EXTRA')
            db.execute(
                'CREATE TABLE IF NOT EXISTS deliveries (session TEXT, update_id INTEGER, state TEXT,'
                ' PRIMARY KEY(session,update_id))'
            )
            if state == 'dispatched':
                db.execute('INSERT OR IGNORE INTO deliveries VALUES (?,?,?)', (self.session, update_id, state))
            else:
                db.execute(
                    'UPDATE deliveries SET state=? WHERE session=? AND update_id=?', (state, self.session, update_id)
                )
            return str(
                db.execute(
                    'SELECT state FROM deliveries WHERE session=? AND update_id=?', (self.session, update_id)
                ).fetchone()[0]
            )

    def _exchange(self, action: str, **extra: Any) -> dict[str, Any]:
        from utils.telegram_relay import control_exchange

        response = control_exchange(
            self._token,
            self._chat,
            {'action': action, 'execution': self.execution, 'session': self.session, **extra},
        )
        if response['target'] != f'{self.execution}@{self.session}' or response['status'] not in ('active', 'finished'):
            raise ValueError('Unexpected control response')
        return response

    def _acknowledge(self) -> None:
        update_id = self._pending
        if update_id is None or not self._completed.is_set():
            return
        if self._result is not None:
            event = f'control-{self.session}-{update_id}'
            if not self._reply(f'{self.execution}@{self.session} | {self._result}', event):
                raise RuntimeError('Control reply is awaiting local acceptance')
            self._result = None
        self._record(update_id, 'completed')
        if self._exchange('ack', update_id=update_id)['status'] != 'active':
            raise _Expired('Session expired during acknowledgement')
        self._record(update_id, 'acknowledged')
        self._pending = None
        self._completed.clear()

    def _receive(self, message: dict[str, Any]) -> None:
        update_id = message['update_id']
        if (
            type(update_id) is not int
            or str(message['chat_id']) != self._chat
            or not isinstance(message['text'], str)
            or not message['text']
        ):
            raise ValueError('Invalid control delivery')
        if self._pending is not None:
            if update_id != self._pending:
                raise ValueError('Pending delivery changed')
            return
        state = self._record(update_id, 'dispatched')
        self._pending = update_id
        if state in ('completed', 'acknowledged'):
            self._completed.set()
            return
        self._deliver({**message, '_shared_session': self.session})

    def run(self, stop: threading.Event) -> None:
        """Renew membership while waiting for the coordinator to drain its queue."""
        with telegram_queue.delivery_environment(self._provider):
            delay = 1.0
            peer = bool(self._provider.get('DDOS_TELEGRAM_PEER_GROUP'))
            renewing = finished = False
            while not stop.is_set():
                if self._pid != os.getpid():
                    return
                try:
                    if renewing:
                        # A local deadline can precede relay expiry. Confirm closure before
                        # registering again, even if an earlier finish response was lost.
                        if not finished and self._exchange('finish')['status'] != 'finished':
                            raise RuntimeError('Previous control session remains active')
                        if stop.is_set() or self._pid != os.getpid():
                            return
                        self.session = uuid.uuid4().hex
                        self._registered = renewing = finished = False
                    if peer and self._pending is not None and not self.current():
                        raise _Expired
                    self._acknowledge()
                    if self._heartbeat is not None and not self.current():
                        raise _Expired
                    sent = (time.time(), time.monotonic())
                    response = self._exchange('pull')
                    if response['status'] == 'finished':
                        finished = True
                        raise _Expired
                    self._heartbeat = sent
                    if not self.current():
                        raise _Expired
                    if stop.is_set():
                        break
                    if not self._registered:
                        notice = f"[CONTROL] Registered target {response['target']}"
                        if not self._reply(notice, f'control-{self.session}-registered'):
                            raise RuntimeError('Registration notice is awaiting local acceptance')
                        self._registered = True
                    message = response['message']
                    if message is not None and not stop.is_set():
                        if not self.current():
                            raise _Expired
                        self._receive(message)
                    delay = 1.0
                    if self._pending is None:
                        stop.wait(1)
                    else:
                        self._completed.wait(1)
                except _Expired:
                    self._heartbeat = None
                    if peer and self._pending is None and not self._completed.is_set() and self._result is None:
                        renewing = True
                        print('Telegram control session expired. Rejoining automatically with a fresh target.')
                        stop.wait(delay)
                        delay = min(delay * 2, 30)
                        continue
                    print('Telegram control session expired. Review outstanding commands before restarting.')
                    return
                except Exception as error:
                    if time.monotonic() >= self._warn_after:
                        print(
                            f'Telegram shared control unavailable ({type(error).__name__}).'
                            ' Check relay, credentials and storage. Reconcile any incomplete command.'
                        )
                        self._warn_after = time.monotonic() + 60
                    stop.wait(delay)
                    delay = min(delay * 2, 30)
            if self._pid != os.getpid():
                return
            try:
                self._acknowledge()
                self._exchange('finish')
            except Exception as error:
                print(f'Telegram control shutdown incomplete ({type(error).__name__}). Check relay for pending work.')
