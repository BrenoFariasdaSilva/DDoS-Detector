"""Recover a trusted Telegram route without network traffic or a running service."""

import base64
from contextlib import nullcontext
import io
import json
import ssl
import threading

import pytest

from utils import boot_registry, telegram_election as election, telegram_peers as peers
from utils import telegram_queue as queue, telegram_relay as relay, telegram_setup as setup

HOST = '192.168.7.22'
ORIGIN = f'https://{HOST}:56214'
TOKEN = '123456789:synthetic-token'
CHAT = '9823456723'


@pytest.fixture(scope='module')
def certificate(tmp_path_factory):
    work = tmp_path_factory.mktemp('tls')
    setup.create_certificate(work, [HOST])
    return base64.b64encode(ssl.PEM_cert_to_DER_cert((work / 'relay.crt').read_text())).decode()


@pytest.fixture
def group(tmp_path, monkeypatch, certificate):
    monkeypatch.setenv('HOME', str(tmp_path.resolve()))
    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'synthetic-peer')
    monkeypatch.setattr(queue, '_host_identity', lambda: 'synthetic-peer')
    monkeypatch.setattr(setup, 'private_addresses', lambda: [HOST])
    monkeypatch.setattr(relay, '_open_request', lambda *_: pytest.fail('unexpected relay request'))
    monkeypatch.setattr(peers, '_socket', lambda *_: pytest.fail('unexpected multicast socket'))
    monkeypatch.setattr(election, '_registry', lambda *_: pytest.fail('unexpected registry request'))
    settings = {
        **setup.seed({'TELEGRAM_API_KEY': TOKEN, 'CHAT_ID': CHAT}),
        election.USERS: CHAT,
        election.REGISTRY: 'https://192.168.7.50:55111/owner',
        election.ACCESS: 'f' * 64,
        election.CERT: certificate,
    }
    values = peers.provider({**settings, 'ZENODO_ACCESS_TOKEN': 'unrelated'})
    assert 'ZENODO_ACCESS_TOKEN' not in values
    peers.validate(values)
    setup.host_credential(values, create=True)
    route = {
        **setup.seed(settings),
        setup.JOIN: values[setup.JOIN],
        setup.CERT: certificate,
        election._URL: ORIGIN,
        election._BOT: 'bot-0123456789abcdef',
    }
    return values, route


def test_private_announcement_and_immutable_route(group):
    values, route = group
    with pytest.raises(ConnectionError):
        peers.resolve(values)
    data = peers.packet(route)
    for secret in (TOKEN, CHAT, values[election.ACCESS], values[setup.JOIN], 'PRIVATE KEY'):
        assert secret.encode() not in data
    peers.remember(values, data)
    path = peers._path(values)
    assert path.stat().st_mode & 0o777 == 0o600
    before = path.read_bytes()
    peers.remember(values, data)
    with pytest.raises(ValueError, match='conflict'):
        peers.remember(values, peers.packet({**route, election._URL: ORIGIN[:-1] + '5'}))
    assert path.read_bytes() == before
    assert peers.packet(peers.resolve(values)) == data
    assert peers.resolve(route) == route


def test_rejects_damaged_and_foreign_announcements(group):
    values, route = group
    packet = peers.packet(route)
    foreign = {**route, setup.JOIN: 'a' * 64}
    with pytest.raises(ValueError):
        peers.remember(values, peers.packet({**route, election._BOT: 'bot-invalid'}))
    for data in (b'', b'x' * 9000, packet[:-1], bytes([packet[0] ^ 1]) + packet[1:], peers.packet(foreign)):
        with pytest.raises(ValueError):
            peers.remember(values, data)
    with pytest.raises(ValueError):
        peers.validate({**values, peers.PEER: 'a' * 64})
    assert not peers._path(values).exists()


@pytest.mark.parametrize(
    'url',
    [
        'http://192.168.1.2:1234',
        'https://8.8.8.8:2345',
        'https://127.0.0.1:4567',
        ORIGIN + '/extra',
        'https://user@192.168.7.22:56214',
    ],
)
def test_rejects_untrusted_destinations_even_with_valid_signature(group, url):
    values, route = group
    with pytest.raises(ValueError):
        peers.remember(values, peers.packet({**route, election._URL: url}))
    assert not peers._path(values).exists()


def test_invalid_certificate_and_corrupt_pin_never_select_local_delivery(group):
    values, route = group
    with pytest.raises((ValueError, ssl.SSLError)):
        peers.remember(values, peers.packet({**route, setup.CERT: 'invalid'}))
    assert not peers._path(values).exists()
    peers.remember(values, peers.packet(route))
    peers._path(values).write_text('corrupt')
    with queue.delivery_environment(values):
        assert queue.relay_selected()
        with pytest.raises(ConnectionError):
            peers.resolve(values)


def test_discovery_recovers_from_an_authenticated_peer_after_registry_outage(group, monkeypatch, capsys):
    values, route = group
    stop = threading.Event()
    data = peers.packet(route)
    packets = iter([b'junk', data])

    def offline(settings):
        raise ConnectionError(TOKEN)

    class PeerSocket:
        def recvfrom(self, limit):
            return next(packets), (HOST, 9000)

    def advertised(sock, addresses, message):
        assert message == data
        stop.set()

    monkeypatch.setattr(election, '_registry', offline)
    monkeypatch.setattr(peers, '_socket', lambda _: nullcontext(PeerSocket()))
    monkeypatch.setattr(peers, '_broadcast', advertised)
    peers.discover(values, stop)
    assert stop.is_set()
    assert peers.packet(peers.resolve(values)) == data
    output = capsys.readouterr()
    for secret in (TOKEN, CHAT, values[election.ACCESS], values[setup.JOIN]):
        assert secret not in output.out + output.err


def test_pending_item_resumes_on_same_queue_and_requires_a_durable_receipt(group, tmp_path, monkeypatch):
    values, route = group
    store = relay.RelayStore(str(tmp_path.resolve() / 'relay'))
    with queue.delivery_environment(values):
        item = queue.accept(TOKEN, CHAT, ['original'], event_id='notification')
        path, lock = queue.queue_paths(TOKEN, CHAT)
        assert not relay.transfer_pending(TOKEN, CHAT)
        (pending,) = queue.read_queue(path)
        assert pending.get('status', 'pending') == 'pending' and pending['item_id'] == item.item_id
        assert 'relay_receipt' not in pending
    peers.remember(values, peers.packet(route))

    resolved = peers.resolve(values)
    assert setup.host_credential(resolved) == setup.host_credential(values)
    with queue.delivery_environment(resolved):
        assert queue.queue_paths(TOKEN, CHAT) == (path, lock)

    def submit(request, context):
        assert request.full_url == ORIGIN + '/v1/events'
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        assert TOKEN.encode() not in request.data
        assert request.get_header('X-producer-id') == setup.producer_id(setup.host_credential(values))
        receipt = store.accept(request.get_header('X-producer-id'), json.loads(request.data))
        response = io.BytesIO(json.dumps(receipt).encode())
        setattr(response, 'status', 200)
        return response

    monkeypatch.setattr(relay, '_open_request', submit)
    retry = max(relay.time.time(), pending['next_attempt_at']) + 1
    monkeypatch.setattr(relay.time, 'time', lambda: retry)
    with queue.delivery_environment(values):
        assert queue.queue_paths(TOKEN, CHAT) == (path, lock)
        assert relay.transfer_pending(TOKEN, CHAT)
        (accepted,) = queue.read_queue(path)
        assert accepted['status'] == 'relay_accepted'
        assert accepted['relay_receipt']['item_id'] == item.item_id
        assert accepted['messages'] == pending['messages']
        assert relay.transfer_pending(TOKEN, CHAT)
        assert len(store.pending()) == 1
