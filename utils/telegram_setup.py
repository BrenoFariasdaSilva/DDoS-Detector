"""Create one private Telegram relay and portable producer settings without contacting Telegram."""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import socket
import ssl
import subprocess
import tempfile

from utils import telegram_diagnostics as diagnostics

JOIN = 'DDOS_TELEGRAM_RELAY_JOIN'
CERT = 'DDOS_TELEGRAM_RELAY_CERT'
KEY = 'DDOS_TELEGRAM_ENROLLMENT_KEY'
PORTABLE = {JOIN, CERT}
_PRIVATE = tuple(ipaddress.IPv4Network(net) for net in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16'))


def producer_id(nonce: str) -> str:
    """Bind a public producer name to a private random host credential."""
    return 'auto-' + hashlib.sha256(nonce.encode('ascii')).hexdigest()


def proof(key: str, nonce: str) -> str:
    """Scope enrollment to this random host credential."""
    return hmac.new(key.encode('ascii'), ('producer-v1:' + nonce).encode('ascii'), 'sha256').hexdigest()


def identity_path() -> Path:
    """Separate machines and accounts even on a shared home directory."""
    from utils.boot_registry import host_identity

    return Path.home() / '.local' / 'state' / 'ddos-telegram' / f'{host_identity()}-{os.getuid()}' / 'identity'


def _write(path: Path, value: str) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w', encoding='ascii') as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


def _environment(values: Mapping[str, str]) -> str:
    if not all(re.fullmatch(r'[A-Za-z0-9_./,:=+@-]+', v) for v in values.values()):
        raise diagnostics.SetupProblem('invalid provider value', diagnostics.ROLE)
    return ''.join(f'{k}={v}\n' for k, v in values.items())


def host_credential(values: Mapping[str, str], *, create: bool = False) -> str:
    """Keep retries under one producer identity across restarts and group key rotations."""
    from utils import telegram_queue
    from utils.service_setup import _private_text

    path = identity_path()
    parent = path.parent
    if parent.resolve() != parent:
        raise diagnostics.SetupProblem('identity path must be canonical', diagnostics.IDENTITY)
    if create:
        base = parent.parent
        telegram_queue._private_directory(base)
        with telegram_queue._mutation_lock(str(base / (parent.name + '.lock')), bounded=True):
            if not parent.exists():
                with tempfile.TemporaryDirectory(dir=base) as staging:
                    candidate = Path(staging) / parent.name
                    candidate.mkdir(mode=0o700)
                    _write(candidate / path.name, secrets.token_hex(32))
                    telegram_queue._sync_directory(candidate / path.name)
                    candidate.rename(parent)
                    telegram_queue._sync_directory(parent)
    info = parent.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise diagnostics.SetupProblem('identity directory must be private', diagnostics.IDENTITY)
    secret = _private_text(path)
    if not re.fullmatch('[a-f0-9]{64}', secret):
        raise diagnostics.SetupProblem('invalid producer identity', diagnostics.IDENTITY)
    origin = values.get('DDOS_TELEGRAM_PEER_GROUP') or values.get('DDOS_TELEGRAM_RELAY_URL', '').rstrip('/')
    return hmac.new(secret.encode(), (parent.name + '/' + origin).encode(), 'sha256').hexdigest()


def portable_client(values: Mapping[str, str], *, create: bool = False) -> tuple[str, str, ssl.SSLContext]:
    """Validate a portable provider and use only the certificate supplied by the operator."""
    if {
        'DDOS_TELEGRAM_RELAY_PRODUCER',
        'DDOS_TELEGRAM_RELAY_SECRET_FILE',
        'DDOS_TELEGRAM_RELAY_CA_FILE',
        'DDOS_TELEGRAM_CONTROL_API_KEY',
    }.intersection(values):
        raise diagnostics.SetupProblem('portable and manual providers cannot be combined', diagnostics.ROUTING)
    key = values.get(JOIN, '')
    if values.get('DDOS_TELEGRAM_CONTROL_MODE') != 'shared' or not re.fullmatch('[a-f0-9]{64}', key):
        raise diagnostics.SetupProblem('invalid shared enrollment', diagnostics.ROLE)
    data = base64.b64decode(values.get(CERT, ''), validate=True)
    if not data:
        raise diagnostics.SetupProblem('missing relay certificate', diagnostics.ROLE)
    context = ssl.create_default_context(cadata=data)
    nonce = host_credential(values, create=create)
    return producer_id(nonce), nonce + '.' + proof(key, nonce), context


def private_addresses() -> list[str]:
    """List active private IPv4 interfaces without contacting other machines."""
    import psutil

    active = psutil.net_if_stats()
    addresses = {
        entry.address
        for name, entries in psutil.net_if_addrs().items()
        if name in active and active[name].isup
        for entry in entries
        if entry.family == socket.AF_INET and any(ipaddress.IPv4Address(entry.address) in net for net in _PRIVATE)
    }
    return sorted(addresses)


def _address() -> str:
    addresses = private_addresses()
    peer = os.environ.get('SSH_CONNECTION', '').split()
    if len(peer) == 4 and peer[2] in addresses:
        return peer[2]
    preferred = os.environ.get('DDOS_REGISTRATION_INTERFACE')
    if preferred and preferred in addresses:
        return preferred
    if len(addresses) != 1:
        raise diagnostics.SetupProblem(
            'expected exactly one active private IPv4 address',
            'Connect over SSH to the intended private relay address and verify the interface is active.',
        )
    return addresses.pop()


def seed(values: Mapping[str, str]) -> dict[str, str]:
    """Export only the Telegram credentials, with local polling explicitly disabled."""
    token, chat = values.get('TELEGRAM_API_KEY', ''), values.get('CHAT_ID', '')
    if not re.fullmatch(r'[0-9]+:[\w-]+', token, re.ASCII) or not re.fullmatch(r'-?[1-9][0-9]{0,18}', chat):
        raise diagnostics.SetupProblem('invalid Telegram credentials', diagnostics.CREDENTIALS)
    return {'TELEGRAM_API_KEY': token, 'CHAT_ID': chat, 'DDOS_TELEGRAM_CONTROL_MODE': 'shared'}


def create_certificate(work: Path, addresses: list[str]) -> None:
    """Generate a private TLS key and matching IP certificate in the staging directory."""
    subprocess.run(
        [
            'openssl',
            'req',
            '-x509',
            '-newkey',
            'rsa:3072',
            '-nodes',
            '-days',
            '365',
            '-keyout',
            'relay.key',
            '-out',
            'relay.crt',
            '-subj',
            '/CN=Telegram relay',
            '-addext',
            'subjectAltName=' + ','.join('IP:' + addr for addr in addresses),
        ],
        cwd=work,
        check=True,
        capture_output=True,
        timeout=60,
    )
    (work / 'relay.key').chmod(0o600)


def initialize(
    values: Mapping[str, str], directory: Path, users: list[str], *, enrollment_key: str | None = None
) -> None:
    """Prepare a new authority in one atomic directory installation without starting it."""
    common = seed(values)
    chat = common['CHAT_ID']
    if dict(values) != common:
        raise diagnostics.SetupProblem('use a clean Telegram seed for first installation', diagnostics.ROLE)
    users = users or [chat]
    if not all(re.fullmatch('[1-9][0-9]{0,18}', uid) for uid in users):
        raise diagnostics.SetupProblem(
            'group chats require explicit authorized user IDs',
            'Pass --user NUMERIC_ID once for each authorized sender when preparing the authority.',
        )
    if directory.resolve() != directory or directory.exists():
        raise diagnostics.SetupProblem('refusing to replace existing service configuration', diagnostics.ROLE)
    address = _address()
    with socket.socket() as listener:
        listener.bind((address, 0))
        port = str(listener.getsockname()[1])
    key = enrollment_key or secrets.token_hex(32)
    alias = 'bot-' + secrets.token_hex(8)
    root = Path.home() / '.local' / 'state' / 'ddos-telegram-authority'
    if root.exists() or root.resolve() != root:
        raise diagnostics.SetupProblem(
            'existing or redirected authority state requires manual reconciliation', diagnostics.OWNERSHIP
        )
    authority = {
        'TELEGRAM_API_KEY': common['TELEGRAM_API_KEY'],
        'CHAT_ID': chat,
        KEY: key,
        'XDG_STATE_HOME': str(root),
        'DDOS_TELEGRAM_RELAY_LISTEN_HOST': address,
        'DDOS_TELEGRAM_RELAY_LISTEN_PORT': port,
    }
    config = {
        'bots': {alias: {'token_env': 'TELEGRAM_API_KEY', 'default_chat_id': chat, 'control_users': {chat: users}}},
        'producers': {},
        'enrollment': {'secret_env': KEY, 'destinations': {alias: [chat]}},
    }
    directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as stage:
        work = Path(stage) / 'ddos-telegram'
        work.mkdir(mode=0o700)
        create_certificate(work, [address])
        _write(work / 'authority.env', _environment(authority))
        _write(work / 'relay.json', json.dumps(config))
        common.update(
            {
                JOIN: key,
                CERT: base64.b64encode(ssl.PEM_cert_to_DER_cert((work / 'relay.crt').read_text())).decode(),
                'DDOS_TELEGRAM_RELAY_URL': f'https://{address}:{port}',
                'DDOS_TELEGRAM_RELAY_BOT': alias,
            }
        )
        (work / 'transfer').mkdir(mode=0o700)
        _write(work / 'transfer' / '.env', _environment(common))
        from utils.service_setup import telegram_arguments

        telegram_arguments('relay', work / 'authority.env')
        work.rename(directory)


def main() -> int:
    """Export a Telegram-only seed or prepare the single designated authority."""
    from utils.service_setup import _provider

    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('export')
    actions.add_parser('authority').add_argument('--user', action='append', default=[])
    args = parser.parse_args()
    try:
        values = _provider(Path.cwd() / '.env')
        if args.action == 'export':
            folder = Path.home() / '.config' / 'ddos-telegram-seed'
            folder.mkdir(mode=0o700, parents=True, exist_ok=False)
            _write(folder / '.env', _environment(seed(values)))
            print('Private Telegram seed written to ~/.config/ddos-telegram-seed/.env')
        else:
            config = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config')) / 'ddos-telegram'
            initialize(values, config, args.user)
            print('Authority prepared. Copy only ddos-telegram/transfer/.env to trusted producers.')
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(json.dumps(diagnostics.blocked('telegram ' + args.action, error)))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
