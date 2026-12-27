"""Exercise shared producer discovery without a network, bot access or registry listener."""

import base64
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import hmac
import json
import os
import ssl
import threading
from unittest.mock import Mock

import pytest

from utils import boot_registry, service_setup, telegram_autojoin as autojoin, telegram_election as election
from utils import telegram_peers as peers, telegram_queue as queue, telegram_setup as setup

TOKEN = '987654321:synthetic-token'
CHAT = '214784278'
HOST = '192.168.72.37'
SEED = setup.seed({'TELEGRAM_API_KEY': TOKEN, 'CHAT_ID': CHAT})


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path.resolve()))
    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'fixture')
    monkeypatch.setattr(queue, '_host_identity', lambda: 'fixture')
    monkeypatch.setattr(setup, 'private_addresses', lambda: [HOST])
    monkeypatch.setattr(election, '_registry', lambda *_: pytest.fail('unexpected registry request'))
    monkeypatch.setattr(peers, '_retry', lambda *_: pytest.fail('unexpected claim attempt'))
    monkeypatch.setattr(peers, '_socket', lambda *_: pytest.fail('unexpected discovery socket'))
    monkeypatch.setattr(peers, '__file__', str(tmp_path / 'utils/telegram_peers.py'))


@pytest.fixture(scope='module')
def certificate(tmp_path_factory):
    directory = tmp_path_factory.mktemp('certificate')
    setup.create_certificate(directory, [HOST])
    return base64.b64encode(ssl.PEM_cert_to_DER_cert((directory / 'relay.crt').read_text())).decode()


def committed(root, cert, port=34567):
    root.mkdir()
    group = {
        **SEED,
        election.USERS: CHAT,
        election.REGISTRY: 'https://192.168.72.11:12345/owner',
        election.ACCESS: '1' * 64,
        election.CERT: cert,
    }
    setup._write(root / '.env', setup._environment(group) + 'ZENODO_ACCESS_TOKEN=unrelated\n')
    settings = {election._URL: f'https://{HOST}:{port}', election._BOT: 'bot-0123456789abcdef', setup.CERT: cert}
    body = json.dumps(settings, sort_keys=True)
    record = json.dumps([body, election._mac(group, 'owner-v1', body)])
    setup._write(root / 'owner.json', json.dumps({'record': record, 'leader': False}))
    route = election._decode(group, record.encode())
    path = root / 'producer.conf'
    setup._write(path, setup._environment(route))
    data = autojoin.announcement(path, route, root / '.env')
    assert data
    return data, route


def test_seed_setup_only_provisions_a_producer(tmp_path):
    checkout = tmp_path / '.env'
    setup._write(checkout, setup._environment(SEED) + 'ZENODO_ACCESS_TOKEN=preserved\n')
    saved = checkout.read_bytes()
    config = tmp_path / '.config'
    with ThreadPoolExecutor(max_workers=3) as pool:
        roles = list(pool.map(lambda _: service_setup.configured_services(tmp_path, config, True), range(3)))
    assert all(role == service_setup.configured_services(tmp_path, config) for role in roles)
    ((kind, path),) = roles[0]
    assert kind == 'producer' and path.name == 'peer.conf'
    assert {entry.name for entry in path.parent.iterdir()} == {'peer.conf', 'setup.lock'}
    assert checkout.read_bytes() == saved
    assert path.stat().st_mode & 0o777 == 0o600
    assert 'ZENODO_ACCESS_TOKEN' not in path.read_text()
    assert service_setup.telegram_arguments(kind, path)[-1] == 'producer'
    values = service_setup._provider(path)
    assert values[election.USERS] == CHAT
    with pytest.raises(ConnectionError):
        peers.resolve(values)
    with queue.delivery_environment(values):
        assert queue.relay_selected()
        item = queue.accept(TOKEN, CHAT, ['message'], event_id='accepted')
        assert item.item_id
    checkout.write_text(setup._environment({**SEED, election.USERS: '55555'}))
    with pytest.raises(ValueError, match='changed'):
        service_setup.configured_services(tmp_path, config, True)
    assert service_setup._provider(path) == values


@pytest.mark.parametrize('prior', ['candidate', 'pending.conf', 'producer.conf', 'owner.json', 'recovery'])
def test_seed_cannot_override_existing_registration(tmp_path, prior):
    folder = tmp_path / 'election' / f'fixture-{os.getuid()}'
    folder.mkdir(parents=True)
    (folder / prior).write_text('existing')
    with pytest.raises(ValueError, match='conflicting'):
        peers.seed_roles(SEED, tmp_path, provision=True)
    assert not (folder / 'peer.conf').exists()
    assert (folder / prior).read_text() == 'existing'


@pytest.mark.parametrize(
    'extra',
    [
        election.REGISTRY,
        election.ACCESS,
        election.CERT,
        election._URL,
        setup.JOIN,
        setup.CERT,
        'DDOS_TELEGRAM_RELAY_SECRET_FILE',
        'DDOS_TELEGRAM_CONTROL_API_KEY',
    ],
)
def test_incomplete_configuration_never_becomes_a_seed(extra):
    malformed = {**SEED, extra: ''}
    assert not peers.is_seed(malformed)
    with pytest.raises(ValueError):
        autojoin.provider(malformed)


def test_explicit_shared_mode_and_authorized_chat_required():
    assert not peers.is_seed({'TELEGRAM_API_KEY': TOKEN, 'CHAT_ID': CHAT})
    group = {**SEED, 'CHAT_ID': '-123'}
    for invalid in [group, {**group, election.USERS: ''}, {**group, election.USERS: '3,-5'}]:
        with pytest.raises(ValueError):
            autojoin.provider(invalid)
    peers.validate(autojoin.provider({**group, election.USERS: '123,456'}))


def test_authenticated_discovery_pins_a_route_without_changing_outbox(tmp_path, certificate, monkeypatch, capsys):
    root = tmp_path / 'enrolled'
    packet, route = committed(root, certificate)
    ((_, path),) = peers.seed_roles(SEED, tmp_path, provision=True)
    values = service_setup._provider(path)
    for secret in (TOKEN, CHAT, '1' * 64, values[setup.JOIN], route[setup.JOIN], 'unrelated', 'PRIVATE KEY'):
        assert secret.encode() not in packet
    with queue.delivery_environment(values):
        before = queue.queue_paths(TOKEN, CHAT)
        accepted = queue.accept(TOKEN, CHAT, ['pending'], event_id='queued')
    outgoing = []
    monkeypatch.setattr(peers, '__file__', str(root / 'utils/telegram_peers.py'))
    monkeypatch.setattr(peers, '_broadcast', lambda sock, addresses, data: outgoing.append(data))
    peers._advertise(Mock(), [HOST], route, root / 'producer.conf')
    assert outgoing == [peers.packet(route), packet]
    stop = threading.Event()
    messages = iter([b'junk', peers.packet(route), packet])

    class Socket:
        def recvfrom(self, limit):
            return next(messages), (HOST, 9999)

    def broadcast(sock, addresses, data):
        assert data == packet
        stop.set()

    monkeypatch.setattr(peers, '_socket', lambda _: nullcontext(Socket()))
    monkeypatch.setattr(peers, '_broadcast', broadcast)
    peers.discover(values, stop, path)
    resolved = peers.resolve(values)
    assert all(resolved[key] == value for key, value in route.items())
    assert peers.resolve(resolved) == resolved
    assert setup.host_credential(resolved) == setup.host_credential(values)
    assert setup.portable_client(resolved)[0] == setup.producer_id(setup.host_credential(values))
    with queue.delivery_environment(resolved):
        assert queue.queue_paths(TOKEN, CHAT) == before
        assert queue.read_queue(before[0])[0]['item_id'] == accepted.item_id
    peers.remember(values, packet)
    other, _ = committed(tmp_path / 'competing', certificate, port=44444)
    with pytest.raises(ValueError, match='conflict'):
        peers.remember(values, other)
    assert peers.resolve(values) == resolved
    logs = capsys.readouterr()
    assert 'queued' in logs.out and 'pinned' in logs.out
    assert TOKEN not in logs.out + logs.err


def test_announcements_reject_missing_pins_and_mismatched_groups(tmp_path, certificate):
    root = tmp_path / 'enrolled'
    packet, route = committed(root, certificate)
    path = root / 'producer.conf'
    with pytest.raises(ValueError):
        autojoin.announcement(path, {**route, setup.JOIN: '0' * 64}, root / '.env')
    (root / 'owner.json').unlink()
    assert autojoin.announcement(path, route, root / '.env') is None
    values = autojoin.provider(SEED)
    for changes in ({'TELEGRAM_API_KEY': '2:wrong'}, {'CHAT_ID': '5432'}, {election.USERS: '542'}):
        with pytest.raises(ValueError):
            peers.decode(autojoin.provider({**SEED, **changes}), packet)
    cert, record = json.loads(packet[32:])
    changed = json.dumps([cert, record.replace('34567', '34568')]).encode()
    tampered = hmac.digest(values[setup.JOIN].encode(), autojoin._DOMAIN + changed, 'sha256') + changed
    for invalid in (packet[:-1], packet + b'junk', tampered, peers.packet(route)):
        with pytest.raises(ValueError):
            peers.decode(values, invalid)
    assert not peers._path(values).exists()
