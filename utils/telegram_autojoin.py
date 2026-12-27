"""Join an authenticated shared group without a local registry configuration.

Only a producer can be created here. The seed identifies a trust group, never an
electorate. Discovery neither grants polling rights nor prepares an authority.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import hmac
import json
import os
from pathlib import Path
import re

from utils import telegram_election as election, telegram_queue, telegram_setup as setup
from utils.telegram_diagnostics import OWNERSHIP, ROUTING, SENDERS, SetupProblem

PEER = 'DDOS_TELEGRAM_PEER_GROUP'
_DOMAIN = b'ddos-peer-seed-v2:'
_MODE = 'DDOS_TELEGRAM_CONTROL_MODE'


def is_seed(values: dict[str, str]) -> bool:
    """Recognize only explicit shared intent without partial registry or relay settings."""
    from utils.service_setup import telegram_settings

    return values.get(_MODE) == 'shared' and set(telegram_settings(values)) <= {
        _MODE,
        'TELEGRAM_API_KEY',
        'CHAT_ID',
        election.USERS,
    }


def provider(values: dict[str, str]) -> dict[str, str]:
    if not is_seed(values):
        raise SetupProblem('conflicting shared seed settings', ROUTING)
    common = setup.seed(values)
    users = values.get(election.USERS, common['CHAT_ID'])
    if not all(re.fullmatch('[1-9][0-9]{0,18}', user) for user in users.split(',')):
        raise SetupProblem('shared groups require explicit authorized users', SENDERS)
    common[election.USERS] = users
    key = election._mac(common, 'discovery-v2', '')
    return {**common, setup.JOIN: key, PEER: hashlib.sha256(key.encode()).hexdigest()}


def seed_roles(values: dict[str, str], directory: Path, *, provision: bool) -> list[tuple[str, Path]]:
    """Reuse the account election lock so conflicting enrollment cannot replace a seed."""
    from utils.boot_registry import host_identity
    from utils.service_setup import _provider

    settings = provider(values)
    local = directory / 'election' / (host_identity() + '-' + str(os.getuid()))
    path = local / 'peer.conf'
    if local.resolve() != local or (not provision and not path.is_file()):
        raise SetupProblem('missing or redirected shared producer state', OWNERSHIP)
    if provision:
        telegram_queue._private_directory(local)
    with telegram_queue._mutation_lock(str(local / 'setup.lock'), bounded=True):
        if any(p.name not in ('setup.lock', 'peer.conf') for p in local.iterdir()):
            raise SetupProblem('conflicting local registration history', OWNERSHIP)
        if os.path.lexists(path):
            if _provider(path) != settings:
                raise SetupProblem('shared producer settings changed', OWNERSHIP)
        elif provision:
            setup.host_credential(settings, create=True)
            election._publish(path, setup._environment(settings))
        else:
            raise SetupProblem('missing shared producer settings', OWNERSHIP)
    return [('producer', path)]


def announcement(path: Path, values: Mapping[str, str], checkout: Path) -> bytes | None:
    """Advertise a committed owner. Never forward a provisional candidate or registry credentials."""
    from utils.service_setup import _private_text, _provider

    pin = path.with_name('owner.json')
    if path.name == 'peer.conf':
        pin = path.parent / 'recovery' / 'election' / path.parent.name / 'owner.json'
    if not pin.is_file():
        return None
    settings = election.registration_settings(_provider(checkout))
    saved = json.loads(_private_text(pin))
    if not isinstance(saved, dict) or type(saved.get('leader')) is not bool or not isinstance(saved.get('record'), str):
        raise SetupProblem('invalid committed owner', OWNERSHIP)
    record = saved['record']
    route = election._decode(settings, record.encode('ascii'))
    if any(values.get(k) != v for k, v in route.items()):
        raise SetupProblem('producer differs from committed route', OWNERSHIP)
    common = provider({**setup.seed(settings), election.USERS: settings[election.USERS]})
    # The public registry certificate binds the original join-v1 derivation.
    # Include the original authenticated record so recipients can check it independently.
    body = json.dumps([settings[election.CERT], record]).encode()
    return hmac.digest(common[setup.JOIN].encode(), _DOMAIN + body, 'sha256') + body


def decode(values: Mapping[str, str], data: bytes) -> dict[str, str]:
    """Verify both the seed envelope and the original authenticated ownership claim."""
    common = {**setup.seed(values), election.USERS: values[election.USERS]}
    key = election._mac(common, 'discovery-v2', '')
    body = data[32:]
    if not hmac.compare_digest(data[:32], hmac.digest(key.encode(), _DOMAIN + body, 'sha256')):
        raise ValueError('unverified shared route')
    certificate, record = json.loads(body)
    if not isinstance(certificate, str) or not isinstance(record, str) or not certificate:
        raise ValueError('invalid shared route')
    settings = {**common, election.CERT: certificate}
    route = election._decode(settings, record.encode('ascii'))
    return {**values, **route}
