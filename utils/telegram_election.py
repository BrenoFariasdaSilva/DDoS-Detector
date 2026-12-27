"""Claim one persistent Telegram relay during setup, before any polling starts."""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Callable
import hmac
import http.client
import json
import os
from pathlib import Path
import re
import socket
import ssl
import tempfile
from urllib.parse import urlsplit

from utils import telegram_diagnostics as diagnostics
from utils import telegram_queue, telegram_setup

REGISTRY = 'DDOS_TELEGRAM_REGISTRY'
ACCESS = 'DDOS_TELEGRAM_REGISTRY_BEARER'
CERT = 'DDOS_TELEGRAM_REGISTRY_CERT'
USERS = 'DDOS_TELEGRAM_AUTHORIZED_USERS'
MARKERS = {REGISTRY, ACCESS, CERT, USERS}
_LIMIT = 16384
_URL = 'DDOS_TELEGRAM_RELAY_URL'
_BOT = 'DDOS_TELEGRAM_RELAY_BOT'


def registry_addresses(values: dict[str, str]) -> list[tuple[str, int]]:
    """Require the same HTTPS owner endpoints on the registry and its clients."""
    addresses = []
    endpoints = values[REGISTRY].split(',')
    if not 1 <= len(endpoints) <= 8:
        raise diagnostics.SetupProblem('invalid registry interface count', diagnostics.ENDPOINTS)
    for endpoint in endpoints:
        try:
            origin = urlsplit(endpoint)
            port = origin.port
        except ValueError as exc:
            raise diagnostics.SetupProblem('invalid registry address', diagnostics.ENDPOINTS) from exc
        if (
            origin.scheme != 'https'
            or not origin.hostname
            or origin.username is not None
            or origin.query
            or origin.fragment
            or origin.path != '/owner'
            or not port
        ):
            raise diagnostics.SetupProblem('invalid registry address', diagnostics.ENDPOINTS)
        addresses.append((origin.hostname, port))
    return addresses


def registry_certificate(values: dict[str, str]) -> bytes:
    """Decode the pinned certificate without reporting its contents."""
    try:
        return base64.b64decode(values.get(CERT, ''), validate=True)
    except ValueError as exc:
        raise diagnostics.SetupProblem(
            'invalid registry certificate encoding', 'Restore DDOS_TELEGRAM_REGISTRY_CERT from the prepared group.'
        ) from exc


def _registry(values: dict[str, str], data: bytes | None = None) -> bytes | None:
    """Use only the pinned registry certificate, including when trying a second interface."""
    access = values.get(ACCESS, '')
    certificate = registry_certificate(values)
    if not certificate or not re.fullmatch('[a-f0-9]{64}', access):
        raise diagnostics.SetupProblem('private registry credentials required', diagnostics.REGISTRY_CREDENTIALS)
    try:
        context = ssl.create_default_context(cadata=certificate)
    except (ValueError, ssl.SSLError) as exc:
        raise diagnostics.SetupProblem(
            'invalid registry trust certificate',
            'Verify DDOS_TELEGRAM_REGISTRY_CERT against the prepared registry certificate.',
        ) from exc
    headers = {'Authorization': 'Bearer ' + access, 'Cache-Control': 'no-store'}
    if data is not None:
        headers.update({'If-None-Match': '*', 'Content-Type': 'application/json'})
    failures = []
    for host, port in registry_addresses(values):
        connection = http.client.HTTPSConnection(host, port, timeout=5, context=context)
        try:
            connection.request('GET' if data is None else 'PUT', '/owner', body=data, headers=headers)
            with connection.getresponse() as response:
                if data is not None and response.status in (201, 412):
                    return None
                if data is None:
                    if response.status == 404:
                        return None
                    if response.status == 200:
                        return response.read(_LIMIT + 1)
                raise diagnostics.rejected(response.status)
        except (OSError, http.client.HTTPException) as error:
            failures.append(diagnostics.transport_failure(error))
        finally:
            connection.close()
    raise diagnostics.RegistryUnavailable(data is not None, failures)


def _mac(values: dict[str, str], purpose: str, body: str) -> str:
    context = [purpose, values['CHAT_ID'], values.get(USERS, ''), values.get(CERT, ''), body]
    return hmac.new(values['TELEGRAM_API_KEY'].encode(), json.dumps(context).encode(), 'sha256').hexdigest()


def _claim(values: dict[str, str], candidate: Path) -> bytes:
    from utils.service_setup import _provider, _private_text, telegram_arguments

    private = _provider(candidate / 'transfer' / '.env')
    authority = _provider(candidate / 'authority.env')
    alias = private[_BOT]
    expected = telegram_setup.seed(values)
    chat = expected['CHAT_ID']
    key = _mac(values, 'join-v1', '')
    users = values.get(USERS, chat).split(',')
    url = 'https://' + authority['DDOS_TELEGRAM_RELAY_LISTEN_HOST'] + ':' + authority['DDOS_TELEGRAM_RELAY_LISTEN_PORT']
    cert = base64.b64encode(ssl.PEM_cert_to_DER_cert((candidate / 'relay.crt').read_text())).decode()
    config = json.loads(_private_text(candidate / 'relay.json'))
    if (
        private != {**expected, _URL: url, _BOT: alias, telegram_setup.CERT: cert, telegram_setup.JOIN: key}
        or authority['TELEGRAM_API_KEY'] != expected['TELEGRAM_API_KEY']
        or authority['CHAT_ID'] != chat
        or authority[telegram_setup.KEY] != key
        or config['bots']
        != {alias: {'token_env': 'TELEGRAM_API_KEY', 'default_chat_id': chat, 'control_users': {chat: users}}}
        or config['producers']
        or config['enrollment']['destinations'] != {alias: [chat]}
    ):
        raise diagnostics.SetupProblem('stale candidate configuration', diagnostics.OWNERSHIP)
    telegram_arguments('relay', candidate / 'authority.env')
    payload = json.dumps({k: private[k] for k in (_URL, _BOT, telegram_setup.CERT)}, sort_keys=True)
    return json.dumps([payload, _mac(values, 'owner-v1', payload)]).encode('ascii')


def _decode(values: dict[str, str], record: bytes) -> dict[str, str]:
    if not 0 < len(record) <= _LIMIT:
        raise diagnostics.SetupProblem('invalid registry record size', diagnostics.OWNERSHIP)
    body, tag = json.loads(record)
    if (
        not isinstance(body, str)
        or not isinstance(tag, str)
        or not hmac.compare_digest(tag, _mac(values, 'owner-v1', body))
    ):
        raise diagnostics.SetupProblem('registry owner authentication failed', diagnostics.OWNERSHIP)
    settings = json.loads(body)
    if not isinstance(settings, dict) or set(settings) != {_URL, _BOT, telegram_setup.CERT}:
        raise diagnostics.SetupProblem('invalid owner settings', diagnostics.OWNERSHIP)
    return {**telegram_setup.seed(values), **settings, telegram_setup.JOIN: _mac(values, 'join-v1', '')}


def _durable(candidate: Path) -> None:
    """Order local private-key persistence before publication of its public certificate."""
    for path in candidate.rglob('*'):
        if path.is_file():
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
    for path in (candidate / 'transfer' / '.env', candidate / 'authority.env', candidate):
        telegram_queue._sync_directory(path)


def _publish(path: Path, text: str) -> None:
    """Expose a complete local record or leave no destination on interruption."""
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        pending = Path(stage) / 'new'
        telegram_setup._write(pending, text)
        os.link(pending, path)
        telegram_queue._sync_directory(path)


def registration_settings(values: dict[str, str]) -> dict[str, str]:
    """Validate the shared registration settings on both sides of enrollment."""
    from utils.service_setup import telegram_settings

    values = telegram_settings(values)
    if not MARKERS.issubset(values) or not values.get(REGISTRY) or values.get('DDOS_TELEGRAM_CONTROL_MODE') != 'shared':
        missing = sorted(key for key in MARKERS if not values.get(key))
        guidance = (
            'Restore these checkout settings from the prepared group: ' + ', '.join(missing)
            if missing
            else 'Set DDOS_TELEGRAM_CONTROL_MODE=shared in the checkout .env.'
        )
        raise diagnostics.SetupProblem('incomplete first-start configuration', guidance)
    if set(values) - MARKERS != set(telegram_setup.seed(values)):
        raise diagnostics.SetupProblem(
            'first-start configuration conflicts with additional Telegram service settings', diagnostics.ROUTING
        )
    users = values[USERS].split(',')
    if not all(re.fullmatch('[1-9][0-9]{0,18}', user) for user in users):
        raise diagnostics.SetupProblem('group chats require an explicit sender allowlist', diagnostics.SENDERS)
    return values


def _bind_claim(candidate: Path, claim: bytes, *, create: bool) -> None:
    """Keep the exact proposed identity across ambiguous writes and later restarts."""
    from utils.service_setup import _private_text

    path = candidate.with_name('claim.sha256')
    fingerprint = hashlib.sha256(claim).hexdigest()
    if create and not os.path.lexists(path):
        _publish(path, fingerprint)
    if not path.is_file() or _private_text(path) != fingerprint:
        raise diagnostics.SetupProblem('restore the original claim and candidate', diagnostics.OWNERSHIP)


def roles(
    values: dict[str, str],
    directory: Path,
    *,
    provision: bool,
    defer: bool = False,
    reconcile: bool = False,
    check: Callable[[Path, Path], None] | None = None,
) -> list[tuple[str, Path]]:
    """Discover or resume one owner. Launches use only the locally pinned result."""
    from utils.boot_registry import host_identity
    from utils.service_setup import _private_text

    values = registration_settings(values)
    users = values[USERS].split(',')
    local = directory / 'election' / (host_identity() + '-' + str(os.getuid()))
    if local.resolve() != local:
        raise diagnostics.SetupProblem(
            'noncanonical configuration directory',
            'Check HOME and XDG_CONFIG_HOME for absolute paths without symlinks on this account.',
        )
    if provision:
        telegram_queue._private_directory(local)
    elif not local.exists():
        raise diagnostics.SetupProblem(
            'no local Telegram registration for this account',
            'Run make services-setup on this account before checking the queue or launching experiments.',
        )
    candidate = local / 'candidate'
    pinned = local / 'owner.json'
    provider = local / 'producer.conf'
    with telegram_queue._mutation_lock(str(local / 'setup.lock'), bounded=defer):
        from utils import telegram_peers as peers

        pending = local / 'pending.conf'
        waiting = local / 'peer.conf'
        if os.path.lexists(local / 'claim.sha256') and not candidate.is_dir():
            raise diagnostics.SetupProblem('restore the original candidate', diagnostics.OWNERSHIP)
        if os.path.lexists(pending):
            from utils.service_setup import _provider

            if os.path.lexists(waiting) or not candidate.is_dir() or _provider(pending) != peers.provider(values):
                raise diagnostics.SetupProblem('conflicting interrupted claim', diagnostics.OWNERSHIP)
            _bind_claim(candidate, _claim(values, candidate), create=False)
            if not reconcile and not os.path.lexists(pinned):
                return [('producer', pending)]
        elif reconcile:
            raise diagnostics.SetupProblem('missing interrupted claim', diagnostics.OWNERSHIP)
        if os.path.lexists(waiting):
            if os.path.lexists(pinned) or os.path.lexists(provider) or os.path.lexists(candidate):
                raise diagnostics.SetupProblem('conflicting local registration history', diagnostics.OWNERSHIP)
            from utils.service_setup import _provider

            if _provider(waiting) != peers.provider(values):
                raise diagnostics.SetupProblem('peer group changed', diagnostics.OWNERSHIP)
            recovery = local / 'recovery'
            if (recovery / 'election' / local.name / 'owner.json').exists():
                recovered = dict(roles(values, recovery, provision=False))
                if 'relay' in recovered:
                    return [('relay', recovered['relay']), ('producer', waiting)]
            return [('producer', waiting)]
        if pinned.exists():
            saved = json.loads(_private_text(pinned))
            record = saved['record'].encode('ascii')
            common = _decode(values, record)
            owner = saved['leader']
            if type(owner) is not bool or (owner and (not candidate.is_dir() or _claim(values, candidate) != record)):
                raise diagnostics.SetupProblem(
                    'restore the elected relay state before restarting', diagnostics.OWNERSHIP
                )
        else:
            if not provision:
                raise diagnostics.SetupProblem(
                    'run service setup before launching experiments',
                    'Run make services-setup on this account before launching the experiment.',
                )
            try:
                record = _registry(values)
                if record is None:
                    if not candidate.exists():
                        telegram_setup.initialize(
                            telegram_setup.seed(values), candidate, users, enrollment_key=_mac(values, 'join-v1', '')
                        )
                    claim = _claim(values, candidate)
                    proposed = _decode(values, claim)
                    telegram_setup.portable_client(proposed, create=True)
                    if check:
                        check(candidate / 'authority.env', provider)
                    address = urlsplit(proposed[_URL])
                    if not address.hostname or not address.port:
                        raise diagnostics.SetupProblem('invalid candidate origin', diagnostics.OWNERSHIP)
                    # A previous preflight may have stopped after selecting an ephemeral port.
                    with socket.socket() as reservation:
                        reservation.bind((address.hostname, address.port))
                        _durable(candidate)
                        _bind_claim(candidate, claim, create=True)
                        _registry(values, claim)
                        record = _registry(values)
            except diagnostics.RegistryUnavailable as error:
                if not defer or os.path.lexists(provider):
                    raise
                # A PUT or its verification may have lost the response. Retain the
                # exact candidate and reconcile it against the original registry.
                if os.path.lexists(candidate):
                    _bind_claim(candidate, _claim(values, candidate), create=True)
                    waiting = pending
                peer = peers.provider(values)
                telegram_setup.host_credential(peer, create=True)
                session = os.environ.get('SSH_CONNECTION', '').split()
                hint = local / 'ingress'
                if len(session) == 4 and session[2] in telegram_setup.private_addresses() and not hint.exists():
                    _publish(hint, session[2])
                state = os.environ.get('XDG_STATE_HOME')
                if state and Path(state).is_absolute() and not (local / 'state-root').exists():
                    _publish(local / 'state-root', os.fsencode(state).hex())
                _publish(waiting, telegram_setup._environment(peer))
                print(
                    json.dumps(
                        {
                            'status': 'QUEUED',
                            'service': 'telegram',
                            'attempts': diagnostics.blocked('registration', error)['attempts'],
                            'action': peers.RECONCILING if waiting == pending else peers.WAITING,
                        }
                    ),
                    flush=True,
                )
                return [('producer', waiting)]
            if not record:
                raise diagnostics.SetupProblem(
                    'missing owner after conditional creation',
                    'Keep the same candidate and registry database. Check the registry terminal and retry make'
                    ' services-setup.',
                )
            common = _decode(values, record)
            owner = candidate.exists() and _claim(values, candidate) == record
            if not provider.exists():
                _publish(provider, telegram_setup._environment(common))
            if _private_text(provider) != telegram_setup._environment(common):
                raise diagnostics.SetupProblem('incomplete producer installation', diagnostics.OWNERSHIP)
            _publish(pinned, json.dumps({'record': record.decode('ascii'), 'leader': owner}))
        if _private_text(provider) != telegram_setup._environment(common):
            raise diagnostics.SetupProblem('producer settings have changed', diagnostics.OWNERSHIP)
        services = [('producer', pending if not reconcile and pending.exists() else provider)]
        if owner:
            services.insert(0, ('relay', candidate / 'authority.env'))
        return services
