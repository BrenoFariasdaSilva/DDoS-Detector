"""Transfer permission to host one unused registry over a verified SSH connection."""

from __future__ import annotations

import base64
from contextlib import closing
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from urllib.parse import urlsplit
import tempfile

from utils import telegram_election as election, telegram_setup as setup
from utils.telegram_diagnostics import SetupProblem, OWNERSHIP

_RETRY = (
    'Retry the same make telegram-registry TARGET=user@private-ip on the original host. Keep both registry directories'
    ' intact.'
)
OWNER_SCHEMA = 'CREATE TABLE owner(id INTEGER PRIMARY KEY CHECK(id=1), record BLOB NOT NULL)'
_RETIREMENT = 'CREATE TABLE registry_retirement (target TEXT, challenge TEXT)'
_STOP = "CREATE TRIGGER stop_claims BEFORE INSERT ON owner BEGIN SELECT RAISE(ABORT,'retired'); END"
_PREFIX = b'ddos-registry-retirement-v1:'
_REQUEST = 'REGISTRY-REQUEST '
_SSH = ['ssh', '-T', '-o', 'ServerAliveInterval=60', '-o', 'ServerAliveCountMax=5']


def destination(target: str) -> str:
    """Accept only an explicit account and private IPv4 destination, never SSH options."""
    user, _, address = target.partition('@')
    if re.fullmatch('[a-zA-Z_][a-zA-Z0-9_.-]*', user) and re.fullmatch(r'[0-9.]+', address):
        try:
            if any(ipaddress.IPv4Address(address) in net for net in setup._PRIVATE):
                return address
        except ValueError:
            pass
    raise SetupProblem('invalid registry target', 'Set TARGET to the intended SSH user@private-ip.')


def _proof(settings: dict[str, str], address: str, challenge: str) -> str:
    return election._mac(
        settings, 'retire-v1', json.dumps([address, challenge, settings[election.REGISTRY], settings[election.ACCESS]])
    )


def _openssl(*args: str, data: bytes) -> bytes:
    return subprocess.run(['openssl', *args], input=data, capture_output=True, check=True, timeout=15).stdout


def verify(certificate: bytes, challenge: str, signature: bytes) -> None:
    """Check the release against the previous registry certificate pinned in the checkout."""
    try:
        key = _openssl('x509', '-inform', 'DER', '-pubkey', '-noout', data=certificate)
        with tempfile.TemporaryDirectory() as tmp:
            public, signed = Path(tmp) / 'public.pem', Path(tmp) / 'signature'
            public.write_bytes(key)
            signed.write_bytes(signature)
            _openssl(
                'dgst',
                '-sha256',
                '-verify',
                str(public),
                '-signature',
                str(signed),
                data=_PREFIX + challenge.encode('ascii'),
            )
    except subprocess.CalledProcessError as error:
        raise SetupProblem('registry handoff signature verification failed', _RETRY) from error


def retired(db: sqlite3.Connection) -> bool:
    """Only the original single-owner schema and its permanent retirement are supported."""
    schema = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type IN ('table','trigger','view')"))
    if schema == {'owner': OWNER_SCHEMA}:
        return False
    if schema == {'owner': OWNER_SCHEMA, 'registry_retirement': _RETIREMENT, 'stop_claims': _STOP}:
        return True
    raise SetupProblem('unexpected registry schema or incomplete retirement', OWNERSHIP)


def retire(directory: Path, settings: dict[str, str], target: str, request: str) -> bytes:
    """Serialize retirement against the original INSERT OR IGNORE, including old listeners."""
    from utils.telegram_registry import _database

    challenge, _, proof = request.partition(' ')
    if not re.fullmatch('[0-9a-f]{64}', challenge) or not hmac.compare_digest(
        _proof(settings, destination(target), challenge), proof
    ):
        raise SetupProblem('target does not match the original registration group', _RETRY)
    signature = _openssl(
        'dgst',
        '-sha256',
        '-sign',
        str(directory / 'relay.key'),
        '-passin',
        'pass:',
        data=_PREFIX + challenge.encode('ascii'),
    )
    verify(election.registry_certificate(settings), challenge, signature)
    with closing(_database(directory)) as db, db:
        db.execute('PRAGMA synchronous=EXTRA')
        db.execute('BEGIN IMMEDIATE')
        inactive = retired(db)
        if db.execute('SELECT 1 FROM owner').fetchone():
            raise SetupProblem('existing owner prevents registry handoff', OWNERSHIP)
        if inactive:
            if db.execute('SELECT target,challenge FROM registry_retirement').fetchall() != [(target, challenge)]:
                raise SetupProblem('registry already retired or inconsistent', _RETRY)
        else:
            db.execute(_RETIREMENT)
            db.execute('INSERT INTO registry_retirement VALUES (?,?)', (target, challenge))
            db.execute(_STOP)
    return signature


def receive(old: dict[str, str], new: dict[str, str]) -> None:
    """Bind the response to this machine, account and newly staged certificate."""
    from utils.boot_registry import host_identity

    peer = os.environ.get('SSH_CONNECTION', '').split()
    if len(peer) != 4 or peer[2] not in {host for host, _ in election.registry_addresses(new)}:
        raise SetupProblem('handoff requires SSH to an active private address', _RETRY)
    challenge = hashlib.sha256(
        json.dumps([host_identity(), os.getuid(), peer[2], new[election.CERT]]).encode()
    ).hexdigest()
    print(_REQUEST + challenge + ' ' + _proof(old, peer[2], challenge), flush=True)
    line = sys.stdin.buffer.readline(2048)
    if not line.endswith(b'\n'):
        raise SetupProblem('handoff interrupted before authorization', _RETRY)
    verify(election.registry_certificate(old), challenge, base64.b64decode(line.strip(), validate=True))


def move(directory: Path, settings: dict[str, str], target: str) -> None:
    """Run the ordinary Make target remotely. Keep the SSH stream open while serving."""
    from utils.telegram_bootstrap import validate

    destination(target)
    validate(directory, settings, empty=True, moving=True)
    command = 'cd "$HOME/DDoS-Detector" && make -s telegram-registry REGISTRY_RECEIVE=1'
    print('Checking destination and original ownership. Keep this SSH session open during enrollment.', flush=True)
    with subprocess.Popen([*_SSH, target, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        assert child.stdout is not None and child.stdin is not None
        try:
            line = child.stdout.readline(2048).decode('ascii').strip()
            if not line.startswith(_REQUEST):
                raise SetupProblem(
                    'target did not request handoff',
                    'Check SSH access, updated checkout and private .env on the target. Run make telegram-registry'
                    ' there for diagnostics.',
                )
            signature = retire(directory, settings, target, line[len(_REQUEST) :])
            print(
                'Original registry retired. Once activated, restart on the destination with make telegram-registry. If'
                ' activation was interrupted, retry the same TARGET.',
                flush=True,
            )
            child.stdin.write(base64.b64encode(signature) + b'\n')
            child.stdin.flush()
            for output in child.stdout:
                print(output.decode('utf-8', errors='replace').rstrip(), flush=True)
            if child.wait():
                raise SetupProblem('remote registry stopped before normal shutdown', _RETRY)
        finally:
            if child.poll() is None:
                child.terminate()


def join(directory: Path, checkout: Path, target: str) -> None:
    """Adopt only an authenticated successor that already has the intended relay."""
    from utils import telegram_bootstrap as bootstrap, telegram_checkout
    from utils.service_setup import _provider

    address = destination(target)
    if os.path.lexists(directory) or os.path.lexists(directory.with_suffix('.pending')):
        raise SetupProblem('registry state on a joining account', OWNERSHIP)
    bootstrap.unused()
    telegram_checkout._revision(checkout)
    initial = _provider(checkout)
    old = election.registration_settings(initial)
    command = (
        """cd "$HOME/DDoS-Detector" && venv/bin/python3 -c 'from utils import telegram_handoff as h; h.send_route()'"""
    )
    try:
        result = subprocess.run(
            [*_SSH, target, command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True, timeout=90
        )
        origin, endpoints, certificate, bearer = json.loads(result.stdout)
        if not all(isinstance(field, str) for field in (origin, endpoints, certificate, bearer)):
            raise ValueError()
    except (ValueError, subprocess.SubprocessError, OSError) as exc:
        raise SetupProblem(
            'could not read the destination route',
            'Verify SSH access, checkout version and completed host preparation. Retry make telegram-registry-join with'
            ' the same TARGET.',
        ) from exc
    new = {**old, election.REGISTRY: endpoints, election.CERT: certificate, election.ACCESS: bearer}
    if old != new and origin != bootstrap._intent(old, new):
        raise SetupProblem('registry was not activated from this group', OWNERSHIP)
    direct = ','.join(
        f'https://{host}:{port}/owner' for host, port in election.registry_addresses(new) if host == address
    )
    if not direct:
        raise SetupProblem('registry does not include the SSH destination', OWNERSHIP)
    record = election._registry({**new, election.REGISTRY: direct})
    if not record or urlsplit(election._decode(new, record)[election._URL]).hostname != address:
        raise SetupProblem(
            'intended relay not registered',
            'Run make services-setup on the registration host first. Verify relay ownership before joining.',
        )
    bootstrap.unused()
    telegram_checkout.install(checkout, initial, new)
    print('Verified the relay and installed its registration settings. Starting local service setup.', flush=True)


def send_route() -> None:
    """Return only the registry route over the SSH pipe after host activation."""
    from utils.telegram_registry import CHECKOUT_ENV
    from utils.service_setup import _private_text, _provider

    if sys.stdout.isatty() or not os.environ.get('SSH_CONNECTION'):
        raise SystemExit('Use make telegram-registry-join on the joining account.')
    directory = Path.home() / '.config/ddos-telegram-registration'
    settings = election.registration_settings(_provider(CHECKOUT_ENV))
    print(
        json.dumps(
            [
                _private_text(directory / 'activation'),
                settings[election.REGISTRY],
                settings[election.CERT],
                settings[election.ACCESS],
            ]
        )
    )
