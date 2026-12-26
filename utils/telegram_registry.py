"""Prepare or explicitly serve a private, write-once Telegram registration record."""

from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack, closing
import hmac
import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
import os
import re
import secrets
import selectors
import sqlite3
import ssl
import subprocess
import sys
import tempfile
from typing import Any, cast

from utils import telegram_bootstrap as bootstrap
from utils import telegram_handoff as handoff
from utils import telegram_diagnostics as diagnostics
from utils import telegram_election as election
from utils import telegram_setup as setup
from utils import telegram_queue
from utils.telegram_relay import BoundedTLSServer

CHECKOUT_ENV = Path(__file__).resolve().parents[1] / '.env'


def _database(directory: Path) -> sqlite3.Connection:
    return sqlite3.connect((directory / 'registry.sqlite3').as_uri() + '?mode=rw', uri=True, timeout=5)


def prepare(directory: Path, values: dict[str, str], users: list[str], *, staging: bool = False) -> None:
    """Generate one private transfer file offline. Never replace an existing registry."""
    if directory.resolve() != directory or directory.exists():
        raise diagnostics.SetupProblem(
            'refusing to replace an existing registry',
            'Inspect the existing database and keys. If this is the intended prepared registry, run make'
            ' telegram-registry instead.',
        )
    common = setup.seed(values)
    users = users or [common['CHAT_ID']]
    if not all(re.fullmatch('[1-9][0-9]{0,18}', uid) for uid in users):
        raise diagnostics.SetupProblem('group chats require explicit sender IDs', diagnostics.SENDERS)
    addresses = setup.private_addresses()
    if not 1 <= len(addresses) <= 8:
        raise diagnostics.SetupProblem(
            'expected one to eight active private IPv4 addresses',
            'Check active private network interfaces and VPN connectivity on the registration host.',
        )
    port = 49152 + secrets.randbelow(16384)
    directory.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        work = Path(temp) / 'registry'
        work.mkdir(mode=0o700)
        setup.create_certificate(work, addresses)
        common[election.REGISTRY] = ','.join(f'https://{ip}:{port}/owner' for ip in addresses)
        common[election.ACCESS] = secrets.token_hex(32)
        common[election.CERT] = base64.b64encode(ssl.PEM_cert_to_DER_cert((work / 'relay.crt').read_text())).decode()
        common[election.USERS] = ','.join(users)
        setup._write(work / '.env', setup._environment(common))
        if staging:
            setup._write(work / 'origin', bootstrap._intent(values, common))
        setup._write(work / 'registry.sqlite3', '')
        with closing(_database(work)) as db, db:
            db.execute(handoff.OWNER_SCHEMA)
        for path in work.iterdir():
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        telegram_queue._sync_directory(work / '.env')
        work.rename(directory)
        telegram_queue._sync_directory(directory)


class Registry(BoundedTLSServer):
    """Serialize claims in SQLite across concurrent private listeners."""

    def __init__(self, address: tuple[str, int], directory: Path, values: dict[str, str]):
        """Load the private server key and validate the existing database before listening."""
        self.directory = directory
        self.values = values
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2
        self.context.load_cert_chain(directory / 'relay.crt', directory / 'relay.key', password=lambda: '')
        with closing(_database(directory)) as db:
            if handoff.retired(db):
                raise diagnostics.SetupProblem('retired registry', diagnostics.OWNERSHIP)
            owner = db.execute('SELECT record FROM owner').fetchone()
            if owner is not None:
                election._decode(values, owner[0])
        super().__init__(address, Handler, self.context)

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Keep request contents out of logs."""
        print('Registration request failed. Check client TLS settings and connectivity.', flush=True)


class Handler(BaseHTTPRequestHandler):
    """Expose only authenticated read and conditional create on one record."""

    def log_message(self, format: str, *args: Any) -> None:
        """Omit access logging to protect private deployment information."""

    def _reply(self, code: int, body: bytes = b'') -> None:
        if code in (400, 403, 503):
            problem = diagnostics.rejected(code)
            print(
                json.dumps(
                    {
                        'status': 'REJECTED',
                        'stage': 'registry request',
                        'http_status': code,
                        'detail': problem.detail,
                        'action': problem.action,
                    }
                ),
                flush=True,
            )
        self.send_response(code)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _handle(self, write: bool) -> None:
        server = cast(Registry, self.server)
        auth = self.headers.get('Authorization', '')
        if (
            self.path != '/owner'
            or not auth.isascii()
            or not hmac.compare_digest(auth, 'Bearer ' + server.values[election.ACCESS])
        ):
            self._reply(403)
            return
        try:
            with closing(_database(server.directory)) as db:
                if not write:
                    row = db.execute('SELECT record FROM owner WHERE id=1').fetchone()
                    if row:
                        self._reply(200, row[0])
                    else:
                        self._reply(404)
                    return
                size = int(self.headers.get('Content-Length', '0'))
                if (
                    self.headers.get('If-None-Match') != '*'
                    or self.headers.get('Transfer-Encoding')
                    or not 0 < size <= election._LIMIT
                ):
                    self._reply(400)
                    return
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError('incomplete registration')
                election._decode(server.values, body)
                db.execute('PRAGMA synchronous=EXTRA')
                with db:
                    created = db.execute('INSERT OR IGNORE INTO owner VALUES (1,?)', (body,)).rowcount
                self._reply(201 if created else 412)
        except (TypeError, ValueError, KeyError):
            self._reply(400)
        except sqlite3.Error:
            self._reply(503)

    def do_GET(self) -> None:
        """Read the existing claim without changing ownership."""
        self._handle(False)

    def do_PUT(self) -> None:
        """Accept the first authenticated claim only."""
        self._handle(True)


def serve(directory: Path, *, receiving: bool = False) -> None:
    """Listen only on the saved private interfaces currently present on this host."""
    from utils.service_setup import _provider

    values = election.registration_settings(_provider(CHECKOUT_ENV))
    try:
        certificate = ssl.PEM_cert_to_DER_cert((directory / 'relay.crt').read_text())
    except ValueError as exc:
        raise diagnostics.SetupProblem(
            'invalid prepared registry certificate',
            'Restore the original relay.crt and matching relay.key on the registration host.',
        ) from exc
    if election.registry_certificate(values) != certificate:
        raise diagnostics.SetupProblem(
            'checkout certificate differs from the prepared registry', diagnostics.REGISTRY_CREDENTIALS
        )
    if not re.fullmatch('[a-f0-9]{64}', values[election.ACCESS]):
        raise diagnostics.SetupProblem('invalid registry credential', diagnostics.REGISTRY_CREDENTIALS)
    available = setup.private_addresses()
    with ExitStack() as stack:
        selector = stack.enter_context(selectors.DefaultSelector())
        for host, port in election.registry_addresses(values):
            if host in available:
                server = stack.enter_context(Registry((host, port), directory, values))
                selector.register(server, selectors.EVENT_READ, server)
        if not selector.get_map():
            raise diagnostics.SetupProblem(
                'no prepared private address available',
                'Run make telegram-registry on the prepared host with its saved private interface active. Check the VPN'
                ' and DDOS_TELEGRAM_REGISTRY.',
            )
        print(
            'Registration is available. Run make services-setup on the intended relay first for a new group, then on'
            ' joining hosts. Stop with Ctrl-C after new hosts join.',
            flush=True,
        )
        if receiving:
            selector.register(sys.stdin, selectors.EVENT_READ, None)
        while True:
            for key, _ in selector.select():
                if key.data is None:
                    return
                key.data.handle_request()


def main() -> int:
    """Prepare or resume the selected registry and report safe recovery steps."""
    from utils.service_setup import _provider

    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('prepare').add_argument('--user', action='append', default=[])
    actions.add_parser('serve')
    actions.add_parser('join')
    args = parser.parse_args()
    directory = Path.home() / '.config' / 'ddos-telegram-registration'
    target = os.environ.get('DDOS_REGISTRY_TARGET', '')
    receiving = os.environ.get('DDOS_REGISTRY_RECEIVE') == '1'
    try:
        with bootstrap.exclusive(directory):
            if args.action == 'prepare':
                values = _provider(CHECKOUT_ENV)
                if not directory.exists():
                    bootstrap.unused()
                    if os.path.lexists(directory.with_suffix('.pending')) or {
                        election.CERT,
                        election.ACCESS,
                        election.REGISTRY,
                    }.intersection(values):
                        raise diagnostics.SetupProblem(
                            'checkout has existing registration settings or pending setup', bootstrap._FOREIGN
                        )
                    bootstrap.check_seed(values)
                users = args.user or (values[election.USERS].split(',') if election.USERS in values else [])
                prepare(directory, values, users)
                print('Prepared a new registry. Run make telegram-registry on this host to activate it.')
            elif args.action == 'join':
                handoff.join(directory, CHECKOUT_ENV, target)
            elif target:
                settings = election.registration_settings(_provider(CHECKOUT_ENV))
                bootstrap.unused()
                handoff.move(directory, settings, target)
            else:
                bootstrap.bootstrap(directory, CHECKOUT_ENV, receiving=receiving)
                serve(directory, receiving=receiving)
    except KeyboardInterrupt:
        return 0 if args.action == 'serve' else 130
    except (ValueError, OSError, sqlite3.Error, KeyError, subprocess.SubprocessError, TypeError, RuntimeError) as exc:
        print(
            json.dumps(diagnostics.blocked('registry ' + args.action, exc)),
            file=sys.stderr if receiving else sys.stdout,
        )
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
