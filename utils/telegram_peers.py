"""Recover a committed owner from trusted peers without making discovery an election."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import hmac
import ipaddress
import json
import os
import re
import subprocess
import sys
from pathlib import Path
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit

from utils import telegram_autojoin as autojoin, telegram_election as election, telegram_setup as setup
from utils.telegram_diagnostics import SetupProblem, OWNERSHIP

PEER = autojoin.PEER
is_seed = autojoin.is_seed
seed_roles = autojoin.seed_roles
_GROUP = '239.255.71.38'
_PORT = 45738
_LIMIT = 8192
_DOMAIN = b'ddos-peer-owner-v1:'
RECONCILING = 'Claim response uncertain. Messages remain queued. Retrying the original registry automatically.'
WAITING = (
    'No verified owner. Messages remain queued. Retrying peer discovery automatically. Check LAN multicast and relay'
    ' reachability.'
)


def provider(settings: dict[str, str]) -> dict[str, str]:
    """Keep the queue identity independent of the current availability of a relay."""
    values = election.registration_settings(settings)
    election.registry_addresses(values)
    key = election._mac(values, 'join-v1', '')
    return {**values, setup.JOIN: key, PEER: hashlib.sha256(key.encode()).hexdigest()}


def validate(values: Mapping[str, str]) -> None:
    settings = {k: v for k, v in values.items() if k not in (PEER, setup.JOIN)}
    expected = autojoin.provider(settings) if is_seed(settings) else provider(settings)
    if expected != values:
        raise SetupProblem('inconsistent peer provider', OWNERSHIP)


def _path(values: Mapping[str, str]) -> Path:
    # The seed producer's join key changes during resolution. Its queue and pin do not.
    group = values[PEER] if PEER in values else hashlib.sha256(values[setup.JOIN].encode()).hexdigest()
    if not re.fullmatch('[a-f0-9]{64}', group):
        raise ValueError('invalid peer identity')
    return setup.identity_path().with_name('peer-' + group)


def packet(values: Mapping[str, str]) -> bytes:
    """Publish only the existing TLS route. Never publish a bearer, token, chat or enrollment key."""
    body = json.dumps([values[k] for k in (election._URL, election._BOT, setup.CERT)]).encode()
    return hmac.digest(values[setup.JOIN].encode(), _DOMAIN + body, 'sha256') + body


def decode(values: Mapping[str, str], data: bytes) -> dict[str, str]:
    """Authenticate before parsing. Only accept literal private destinations and pinned TLS."""
    if not 32 < len(data) <= _LIMIT:
        raise ValueError('invalid peer packet size')
    if PEER in values and election.REGISTRY not in values:
        values = autojoin.decode(values, data)
        url, alias, cert = (values[k] for k in (election._URL, election._BOT, setup.CERT))
    else:
        body = data[32:]
        if not hmac.compare_digest(data[:32], hmac.digest(values[setup.JOIN].encode(), _DOMAIN + body, 'sha256')):
            raise ValueError('unverified route')
        url, alias, cert = json.loads(body)
    if not isinstance(url, str):
        raise ValueError('invalid peer address')
    address = urlsplit(url)
    if (
        not address.hostname
        or not address.port
        or url != f'https://{address.hostname}:{address.port}'
        or not any(ipaddress.IPv4Address(address.hostname) in network for network in setup._PRIVATE)
        or not isinstance(alias, str)
        or not re.fullmatch('bot-[0-9a-f]{16}', alias)
        or not isinstance(cert, str)
    ):
        raise ValueError('invalid peer route')
    return {**values, election._URL: url, election._BOT: alias, setup.CERT: cert}


def resolve(values: Mapping[str, str]) -> Mapping[str, str]:
    """Read a complete route per operation. Absence is retryable, never a local-send fallback."""
    if PEER not in values:
        return values
    from utils.service_setup import _private_text

    try:
        return decode(values, bytes.fromhex(_private_text(_path(values))))
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ConnectionError(WAITING) from error


def remember(values: Mapping[str, str], data: bytes) -> None:
    """Pin an immutable route only after validation. A different announcement cannot displace it."""
    new = decode(values, data)
    setup.portable_client(new)
    path = _path(values)
    try:
        election._publish(path, data.hex())
    except FileExistsError:
        if resolve(values) != new:
            raise SetupProblem('conflicting peer route', OWNERSHIP)


def _socket(addresses: list[str]) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('', _PORT))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
        for host in addresses:
            sock.setsockopt(
                socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(_GROUP) + socket.inet_aton(host)
            )
        sock.settimeout(1)
        return sock
    except BaseException:
        sock.close()
        raise


def _broadcast(sock: socket.socket, addresses: list[str], data: bytes) -> None:
    for host in addresses:
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(host))
        sock.sendto(data, (_GROUP, _PORT))


def recover(path: Path) -> None:
    """Finish a deferred first claim in an isolated process, using the original write-once authority."""
    from utils import boot_registry, service_setup

    repo = Path(__file__).resolve().parents[1]
    os.environ.setdefault('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}')
    host = boot_registry.host_identity()
    config = path.parents[3]
    pending = path.name == 'pending.conf'
    expected = 'pending.conf' if pending else 'peer.conf'
    if path != config / 'ddos-telegram' / 'election' / (host + '-' + str(os.getuid())) / expected:
        raise SetupProblem('unexpected peer path', OWNERSHIP)
    hint = path.with_name('ingress')
    if hint.exists():
        preferred = service_setup._private_text(hint)
        if preferred in setup.private_addresses():
            os.environ['DDOS_REGISTRATION_INTERFACE'] = preferred
    values = service_setup._provider(path)
    validate(values)
    settings = election.registration_settings(service_setup._provider(repo / '.env'))
    if provider(settings) != values:
        raise SetupProblem('changed peer provider', OWNERSHIP)
    recovery = path.parent / 'recovery'
    completed = path.with_name('pending-complete') if pending else recovery / 'complete'
    if _path(values).exists() and (completed.exists() or (not pending and not recovery.exists())):
        return
    state_hint = path.with_name('state-root')
    if state_hint.exists():
        os.environ['XDG_STATE_HOME'] = os.fsdecode(bytes.fromhex(service_setup._private_text(state_hint)))
    state = boot_registry.state_path(repo, host)
    boot_registry.bind_state_root(state, host, create=False)
    scope = boot_registry.scope_identity(repo, host)

    def service(authority: Path) -> service_setup.TelegramService:
        return service_setup.TelegramService(
            repo, state / 'telegram' / 'relay', scope, host, role='relay', env_file=authority, config_home=config
        )

    def check(authority: Path, producer: Path) -> None:
        relay = service(authority)
        relay.preflight()
        relay._systemd_capability(enable_linger=True)

    roles = dict(
        election.roles(
            settings, config / 'ddos-telegram' if pending else recovery, provision=True, reconcile=pending, check=check
        )
    )
    route = packet(service_setup._provider(roles['producer']))
    if _path(values).exists() and packet(resolve(values)) != route:
        raise SetupProblem('conflicting recovery route', OWNERSHIP)
    if 'relay' in roles:
        service(roles['relay']).install()
    remember(values, route)
    if not completed.exists():
        election._publish(completed, values[PEER])


def _retry(path: Path) -> None:
    """Keep provider validation and service installation out of the delivery process environment."""
    subprocess.run(
        [sys.executable, '-m', 'utils.telegram_peers', str(path)],
        check=True,
        timeout=120,
        env={
            k: v
            for k, v in os.environ.items()
            if k in {'HOME', 'PATH', 'LANG', 'LC_ALL', 'TMPDIR', 'XDG_RUNTIME_DIR', 'DBUS_SESSION_BUS_ADDRESS'}
        },
        stdin=subprocess.DEVNULL,
    )


def _advertise(sock: socket.socket, addresses: list[str], values: dict[str, str], path: Path | None) -> None:
    """Forward existing pins. Never grant a seed producer authority to elect a new owner."""
    from utils.service_setup import _private_text

    if PEER in values and election.REGISTRY not in values:
        data = bytes.fromhex(_private_text(_path(values)))
        decode(values, data)
        _broadcast(sock, addresses, data)
        return
    route = resolve(values)
    _broadcast(sock, addresses, packet(route))
    if path:
        try:
            envelope = autojoin.announcement(path, route, Path(__file__).resolve().parents[1] / '.env')
            if envelope and len(envelope) <= _LIMIT:
                _broadcast(sock, addresses, envelope)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            print('Shared seed advertisement unavailable. Check the committed route and checkout settings.', flush=True)


def discover(values: dict[str, str], stop: threading.Event, path: Path | None = None) -> None:
    """Retry on interface changes. Advertise pinned routes, never provisional candidates."""
    if path is not None and path.name == 'pending.conf':
        # An announcement cannot settle whether our original PUT won.
        while not stop.is_set():
            try:
                if path.with_name('pending-complete').exists() and _path(values).exists():
                    break
                _retry(path)
                if path.with_name('pending-complete').exists() and _path(values).exists():
                    break
            except (OSError, subprocess.SubprocessError):
                pass
            print(RECONCILING, flush=True)
            stop.wait(60)
    waiting = PEER in values
    seed_only = waiting and election.REGISTRY not in values
    if seed_only and not _path(values).exists():
        print(WAITING, flush=True)
    retry = 0.0
    announced = False
    while not stop.is_set():
        try:
            incomplete = (
                path is not None
                and (path.parent / 'recovery').exists()
                and not (path.parent / 'recovery' / 'complete').exists()
            )
            if waiting and not seed_only and (incomplete or not _path(values).exists()) and time.monotonic() >= retry:
                retry = time.monotonic() + 60
                try:
                    if path and incomplete:
                        _retry(path)
                    else:
                        owner = election._registry(values)
                        if owner:
                            remember(values, packet(election._decode(values, owner)))
                        elif path:
                            _retry(path)
                except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
                    print(WAITING, flush=True)
            addresses = setup.private_addresses()
            if not addresses:
                stop.wait(5)
                continue
            with _socket(addresses) as sock:
                until = time.monotonic() + 15
                while not stop.is_set() and time.monotonic() < until:
                    if not waiting or _path(values).exists():
                        _advertise(sock, addresses, values, path)
                        if not announced:
                            print(
                                'Authenticated owner route pinned. Delivery retries automatically. Polling health is'
                                ' separate.',
                                flush=True,
                            )
                            announced = True
                        stop.wait(5)
                        continue
                    try:
                        data, _ = sock.recvfrom(_LIMIT + 1)
                        remember(values, data)
                    except (TimeoutError, ValueError, TypeError, KeyError, ssl.SSLError):
                        continue
        except (ValueError, OSError, KeyError, TypeError):
            print(
                'Telegram discovery unavailable. Check private network interfaces and multicast. Retrying.', flush=True
            )
            stop.wait(10)


def start(path: Path, values: dict[str, str], stop: threading.Event) -> None:
    """Only a committed election provider or a managed waiting provider participates."""
    if PEER in values:
        validate(values)
    elif path.name != 'producer.conf' or not (path.parent / 'owner.json').is_file():
        return
    threading.Thread(target=discover, args=(values, stop, path), name='telegram-peers', daemon=True).start()


if __name__ == '__main__':
    try:
        recover(Path(sys.argv[1]))
    except Exception as error:
        print(f'Telegram ownership unresolved ({type(error).__name__}). Local queue retained.', flush=True)
        raise SystemExit(1) from None
