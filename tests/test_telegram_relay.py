"""Real TLS handoff with independent producer stores and durable relay receipts."""

from contextlib import contextmanager
import json
import os
import socket
import ssl
import subprocess
import sys
import threading
from urllib.error import HTTPError, URLError

import pytest

from utils import telegram_queue
from utils import telegram_relay as relay

SECRET = 'isolated-producer-secret-with-at-least-32-characters'


def event(identity='event-1', chat='1', text='literal \\!'):
    return {
        'item_id': identity,
        'bot': 'research',
        'chat_id': chat,
        'record': {'item_id': identity, 'messages': [text], 'chat_id': chat, 'stream_id': 'run-1', 'created_at': 123.0},
    }


def config():
    return {
        'bots': {'research': {'token_env': 'RELAY_TEST_BOT', 'default_chat_id': '1'}},
        'producers': {'host-a': {'secret_env': 'RELAY_TEST_SECRET', 'destinations': {'research': ['1', '2']}}},
    }


@pytest.fixture
def credentials(monkeypatch):
    monkeypatch.setenv('RELAY_TEST_BOT', '100000:fixture-not-a-real-token')
    monkeypatch.setenv('RELAY_TEST_SECRET', SECRET)


@pytest.fixture
def tls_files(tmp_path):
    certificate, key = tmp_path / 'cert.pem', tmp_path / 'key.pem'
    result = subprocess.run(
        [
            'openssl',
            'req',
            '-x509',
            '-newkey',
            'rsa:2048',
            '-nodes',
            '-days',
            '1',
            '-keyout',
            str(key),
            '-out',
            str(certificate),
            '-subj',
            '/CN=localhost',
            '-addext',
            'subjectAltName=DNS:localhost,IP:127.0.0.1',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return certificate, key


@contextmanager
def running_server(tmp_path, tls_files, port=0):
    certificate, key = tls_files
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    store = relay.RelayStore(str(tmp_path / 'authority'))
    with relay.RelayHTTPServer(('127.0.0.1', port), store, config(), context) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server, store
        finally:
            server.shutdown()
            thread.join()


def configure_client(monkeypatch, tmp_path, tls_files, port):
    secret = tmp_path / 'producer.secret'
    secret.write_text(SECRET)
    secret.chmod(0o600)
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_URL', f'https://localhost:{port}')
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_PRODUCER', 'host-a')
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_SECRET_FILE', str(secret))
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_CA_FILE', str(tls_files[0]))
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_BOT', 'research')


def test_store_receipt_survives_restart_and_rejects_identity_conflict(tmp_path):
    directory = str(tmp_path / 'authority')
    store = relay.RelayStore(directory)
    original = event()
    receipt = store.accept('host-a', original)
    restarted = relay.RelayStore(directory)
    assert restarted.accept('host-a', original) == receipt
    assert restarted.pending() == [('host-a', original)]
    assert restarted.status('host-b', original['item_id']) is None
    with pytest.raises(ValueError, match='different payload'):
        restarted.accept('host-a', event(text='changed'))
    assert restarted.pending() == [('host-a', original)]
    assert restarted.path.stat().st_mode & 0o777 == 0o600


def test_https_auth_authorization_idempotency_and_certificate_verification(
    tmp_path, monkeypatch, credentials, tls_files
):
    with running_server(tmp_path, tls_files) as (server, store):
        configure_client(monkeypatch, tmp_path, tls_files, server.server_port)
        accepted = relay.submit_event(event())
        assert accepted['status'] == 'relay_accepted'
        assert relay.submit_event(event()) == accepted
        assert len(store.pending()) == 1
        with pytest.raises(HTTPError) as forbidden:
            relay.submit_event(event('unauthorized', chat='3'))
        assert forbidden.value.code == 403
        forbidden.value.close()
        with pytest.raises(HTTPError) as conflict:
            relay.submit_event(event(text='changed'))
        assert conflict.value.code == 409
        conflict.value.close()
        monkeypatch.delenv('DDOS_TELEGRAM_RELAY_CA_FILE')
        with pytest.raises(URLError):
            relay.submit_event(event('untrusted'))
        assert len(store.pending()) == 1


def test_transfer_preserves_outbox_when_relay_offline_and_commits_receipt_after_reconnect(
    tmp_path, monkeypatch, credentials, tls_files
):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'producer'))
    with socket.socket() as unavailable:
        unavailable.bind(('127.0.0.1', 0))
        port = unavailable.getsockname()[1]
        configure_client(monkeypatch, tmp_path, tls_files, port)
    telegram_queue.enqueue('fixture-token', '1', ['first'], event_id='lifecycle')
    path, _ = telegram_queue.queue_paths('fixture-token', '1')
    assert relay.transfer_pending('fixture-token', '1') is False
    queued = telegram_queue.read_queue(path)
    assert queued[0]['messages'] == ['first'] and queued[0]['attempts'] == 1
    assert 'relay_receipt' not in queued[0]
    queued[0]['next_attempt_at'] = 0
    telegram_queue.write_queue(path, queued)
    with running_server(tmp_path, tls_files, port=port) as (server, store):
        configure_client(monkeypatch, tmp_path, tls_files, server.server_port)
        assert relay.transfer_pending('fixture-token', '1') is True
        accepted = telegram_queue.read_queue(path)[0]
        assert accepted['status'] == 'relay_accepted'
        assert accepted['messages'] == ['first']
        assert accepted['relay_receipt']['item_id'] == accepted['item_id']
        assert len(store.pending()) == 1
        assert relay.transfer_pending('fixture-token', '1') is True
        assert len(store.pending()) == 1


def test_bridge_retries_after_relay_commit_and_retains_original_context(tmp_path, monkeypatch, credentials):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'authority-outbox'))
    from utils import oom_notifications

    monkeypatch.setattr(oom_notifications, '_kick_drainer', lambda *args: None)
    store = relay.RelayStore(str(tmp_path / 'authority'))
    store.accept('host-a', event())
    assert relay.forward_pending(store, config()) == 1
    token = os.environ['RELAY_TEST_BOT']
    path, _ = telegram_queue.queue_paths(token, '1')
    records = telegram_queue.read_queue(path)
    assert len(records) == 1
    assert records[0]['context']['producer'] == 'host-a'
    assert records[0]['context']['original_created_at'] == 123.0
    assert records[0]['messages'] == event()['record']['messages']
    assert records[0]['event_id'] == relay.authority_event_id('host-a', 'event-1')
    # Recreate the uncertain boundary: authority commit survived; relay bridge ACK did not.
    with store._connect() as connection:
        connection.execute('UPDATE events SET forwarded_at=NULL')
    assert relay.forward_pending(store, config()) == 1
    assert len(telegram_queue.read_queue(path)) == 1


def test_three_independent_producer_processes_use_one_tls_authority(tmp_path, monkeypatch, credentials, tls_files):
    with running_server(tmp_path, tls_files) as (server, store):
        configure_client(monkeypatch, tmp_path, tls_files, server.server_port)
        commands = []
        for index, script in enumerate(('ga', 'hpo', 'stacking')):
            environment = os.environ.copy()
            environment['XDG_STATE_HOME'] = str(tmp_path / f'host-{index}')
            source = (
                'import json, sys; from utils import telegram_queue as q; '
                'from utils.telegram_relay import transfer_pending; '
                'q.enqueue("fixture-token", "1", [sys.argv[1]], event_id=sys.argv[1]); '
                'assert transfer_pending("fixture-token", "1"); '
                'p,_=q.queue_paths("fixture-token","1"); '
                'print(json.dumps(q.read_queue(p)))'
            )
            commands.append(
                subprocess.Popen(
                    [sys.executable, '-W', 'error', '-c', source, script],
                    env=environment,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        accepted_ids = []
        for process in commands:
            stdout, stderr = process.communicate(timeout=20)
            assert process.returncode == 0, stderr
            assert stderr == ''
            records = json.loads(stdout)
            assert len(records) == 1 and records[0]['status'] == 'relay_accepted'
            accepted_ids.append(records[0]['item_id'])
        pending = store.pending()
        assert len(pending) == 3
        assert {value['item_id'] for _, value in pending} == set(accepted_ids)
        assert {value['record']['messages'][0] for _, value in pending} == {'ga', 'hpo', 'stacking'}


def test_client_rejects_plaintext_and_credential_bearing_urls(tmp_path, monkeypatch):
    for address in ('http://localhost:8000', 'https://user:pass@localhost:8000', 'https://localhost/path'):
        monkeypatch.setenv('DDOS_TELEGRAM_RELAY_URL', address)
        with pytest.raises(ValueError):
            relay.submit_event(event())


@pytest.mark.parametrize(
    'field,value',
    [
        ('created_at', True),
        ('created_at', -1),
        ('created_at', float('inf')),
        ('pid', '100'),
        ('schema_version', 0),
        ('parse_mode', ['HTML']),
        ('context', []),
        ('event_id', {}),
        ('chat_id', 'other'),
    ],
)
def test_untrusted_record_schema_rejects_invalid_values(field, value):
    invalid = event()
    invalid['record'][field] = value
    with pytest.raises(ValueError):
        relay.validate_event(invalid)


def test_poisoned_bridge_prefix_does_not_starve_healthy_tail(tmp_path, monkeypatch, credentials):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'authority-outbox'))
    from utils import oom_notifications

    monkeypatch.setattr(oom_notifications, '_kick_drainer', lambda *args: None)
    store = relay.RelayStore(str(tmp_path / 'authority'))
    for index in range(100):
        invalid = event(f'poison-{index}')
        invalid['bot'] = 'removed-bot'
        store.accept('host-a', invalid)
    store.accept('host-a', event('healthy'))
    assert relay.forward_pending(store, config()) == 0
    status = relay.delivery_status(store, config(), 'host-a', 'poison-0')
    assert status is not None and status['status'] == 'bridge_blocked'
    assert relay.forward_pending(store, config()) == 1
    assert store.pending() == []
    assert store.retry('host-a', 'poison-0')
    assert len(store.pending()) == 1
    assert store.pending()[0][1]['item_id'] == 'poison-0'


def test_end_to_end_status_distinguishes_handoff_pending_blocked_and_confirmed(tmp_path, monkeypatch, credentials):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'authority-outbox'))
    from utils import oom_notifications

    monkeypatch.setattr(oom_notifications, '_kick_drainer', lambda *args: None)
    store = relay.RelayStore(str(tmp_path / 'authority'))
    store.accept('host-a', event())
    accepted = relay.delivery_status(store, config(), 'host-a', 'event-1')
    assert accepted is not None and accepted['status'] == 'relay_accepted'
    relay.forward_pending(store, config())
    pending = relay.delivery_status(store, config(), 'host-a', 'event-1')
    assert pending is not None and pending['status'] == 'pending'
    token = os.environ['RELAY_TEST_BOT']
    path, _ = telegram_queue.queue_paths(token, '1')
    records = telegram_queue.read_queue(path)
    records[0].update(status='rejected', last_error='Forbidden')
    telegram_queue.write_queue(path, records)
    rejected = relay.delivery_status(store, config(), 'host-a', 'event-1')
    assert rejected is not None and rejected['status'] == 'rejected'
    records[0]['status'] = 'delivered'
    records[0]['parts'][0].update(status='confirmed', acknowledgement={'message_id': 123, 'chat_id': 1})
    telegram_queue.write_queue(path, records)
    confirmed = relay.delivery_status(store, config(), 'host-a', 'event-1')
    assert confirmed is not None and confirmed['status'] == 'delivered'
    assert confirmed['parts'][0]['acknowledgement']['message_id'] == 123
    assert 'messages' not in json.dumps(confirmed)
    assert token not in json.dumps(confirmed)


def test_permanent_transfer_failure_is_visible_and_does_not_block_healthy_destination(
    tmp_path, monkeypatch, credentials, tls_files
):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'producer'))
    with running_server(tmp_path, tls_files) as (server, store):
        configure_client(monkeypatch, tmp_path, tls_files, server.server_port)
        telegram_queue.enqueue('fixture-token', '1', ['forbidden'], target_chat_id='3')
        telegram_queue.enqueue('fixture-token', '1', ['healthy'], target_chat_id='1')
        assert relay.transfer_pending('fixture-token', '1') is False
        path, _ = telegram_queue.queue_paths('fixture-token', '1')
        records = telegram_queue.read_queue(path)
        assert records[0]['status'] == 'blocked'
        assert records[0]['last_error'] == 'relay_http_403'
        assert records[0]['messages'] == ['forbidden']
        assert records[1]['status'] == 'relay_accepted'
        assert len(store.pending()) == 1
        assert store.pending()[0][1]['record']['messages'] == ['healthy']
        assert relay.transfer_pending('fixture-token', '1') is True
        assert telegram_queue.read_queue(path)[0]['attempts'] == 1


def test_deferred_stream_head_prevents_later_handoff_but_other_stream_progresses(
    tmp_path, monkeypatch, credentials, tls_files
):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'producer'))
    with running_server(tmp_path, tls_files) as (server, store):
        configure_client(monkeypatch, tmp_path, tls_files, server.server_port)
        telegram_queue.enqueue('fixture-token', '1', ['head'], stream_id='ordered')
        telegram_queue.enqueue('fixture-token', '1', ['tail'], stream_id='ordered')
        telegram_queue.enqueue('fixture-token', '1', ['unrelated'], stream_id='independent')
        path, _ = telegram_queue.queue_paths('fixture-token', '1')
        records = telegram_queue.read_queue(path)
        records[0]['next_attempt_at'] = 9999999999
        telegram_queue.write_queue(path, records)
        assert relay.transfer_pending('fixture-token', '1')
        accepted = store.pending()
        assert len(accepted) == 1 and accepted[0][1]['record']['messages'] == ['unrelated']
        records = telegram_queue.read_queue(path)
        assert records[1].get('status', 'pending') == 'pending'
        records[0]['next_attempt_at'] = 0
        telegram_queue.write_queue(path, records)
        assert relay.transfer_pending('fixture-token', '1')
        assert relay.transfer_pending('fixture-token', '1')
        assert [value['record']['messages'][0] for _, value in store.pending()] == ['unrelated', 'head', 'tail']


def test_late_failed_transfer_cannot_regress_concurrently_accepted_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'producer'))
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_URL', 'https://relay.example.test:18443')
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_PRODUCER', 'host-a')
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_BOT', 'research')
    telegram_queue.enqueue('fixture-token', '1', ['immutable event'], event_id='concurrent')
    path, _ = telegram_queue.queue_paths('fixture-token', '1')
    first_submitted = threading.Event()
    accepted_elsewhere = threading.Event()
    thread_result = []

    def interleaved_submit(value):
        if threading.current_thread().name == 'late-transfer':
            first_submitted.set()
            assert accepted_elsewhere.wait(5)
            raise OSError('response lost after competing receipt committed')
        return {
            'version': 1,
            'producer': 'host-a',
            'item_id': value['item_id'],
            'payload_hash': relay._digest(value),
            'status': 'relay_accepted',
        }

    monkeypatch.setattr(relay, 'submit_event', interleaved_submit)
    late = threading.Thread(
        target=lambda: thread_result.append(relay.transfer_pending('fixture-token', '1')), name='late-transfer'
    )
    late.start()
    try:
        assert first_submitted.wait(5)
        assert relay.transfer_pending('fixture-token', '1')
        committed = telegram_queue.read_queue(path)
        assert committed[0]['status'] == 'relay_accepted'
    finally:
        accepted_elsewhere.set()
        late.join(timeout=5)
    assert not late.is_alive()
    assert thread_result == [False]
    assert telegram_queue.read_queue(path) == committed


def test_relay_commit_requests_directory_durable_sqlite_mode(tmp_path):
    from contextlib import closing

    store = relay.RelayStore(str(tmp_path / 'relay'))
    with closing(store._connect()) as connection:
        assert connection.execute('PRAGMA synchronous').fetchone() == (3,)


def test_control_authentication_and_health(monkeypatch, tmp_path, tls_files, credentials, capsys):
    """An idle TLS peer cannot stall registrations. Bind each request to its host, token and chat."""
    settings = config()
    settings['bots']['research']['control_users'] = {'1': ['7']}
    settings['producers']['host-b'] = settings['producers']['host-a']
    with pytest.raises(ValueError, match='independent secret'):
        relay.validate_config(settings)
    del settings['producers']['host-b']
    monkeypatch.setattr(sys.modules[__name__], 'config', lambda: settings)
    with running_server(tmp_path, tls_files) as (server, store):
        configure_client(monkeypatch, tmp_path, tls_files, server.server_port)
        token = os.environ['RELAY_TEST_BOT']
        request = {'action': 'pull', 'execution': 'A', 'session': 'a' * 32}
        with socket.create_connection(server.server_address) as idle:
            idle.sendall(b'\x16')
            for key, chat in [(token, '2'), ('wrong', '1')]:
                with pytest.raises(HTTPError) as error:
                    relay.control_exchange(key, chat, request)
                with error.value as response:
                    assert response.code == 403
            assert relay.control_exchange(token, '1', request)['status'] == 'active'
        assert relay.main(['control-status', '--state-dir', str(store.path.parent)]) == 1
        output = capsys.readouterr().out
        assert token not in output and SECRET not in output
        assert json.loads(output)['pollers'][0]['registered'] == 1


def test_portable_provider_enrolls_independent_hosts(tmp_path, monkeypatch):
    """Use byte-identical providers on three hosts and verify TLS owner isolation."""
    from concurrent.futures import ThreadPoolExecutor
    from utils import boot_registry, service_setup, telegram_setup

    root = tmp_path.resolve()
    monkeypatch.setenv('HOME', str(root))
    monkeypatch.setattr(telegram_setup, '_address', lambda: '127.0.0.1')
    token = '100:synthetic'
    seed = telegram_setup.seed({'TELEGRAM_API_KEY': token, 'CHAT_ID': '1', 'UNRELATED': 'private'})
    assert set(seed) == {'TELEGRAM_API_KEY', 'CHAT_ID', 'DDOS_TELEGRAM_CONTROL_MODE'}
    directory = root / 'config' / 'ddos-telegram'
    telegram_setup.initialize(seed, directory, [])
    with pytest.raises(ValueError, match='replace'):
        telegram_setup.initialize(seed, directory, [])
    authority = service_setup._provider(directory / 'authority.env')
    common = directory / 'transfer' / '.env'
    values = service_setup._provider(common)
    assert 'DDOS_TELEGRAM_RELAY_PRODUCER' not in values
    assert telegram_setup.KEY not in values and 'UNRELATED' not in values
    assert values[telegram_setup.JOIN] == authority[telegram_setup.KEY]
    for name, value in authority.items():
        monkeypatch.setenv(name, value)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(directory / 'relay.crt', directory / 'relay.key')
    store = relay.RelayStore(str(root / 'state'))
    policy = json.loads((directory / 'relay.json').read_text())
    address = ('127.0.0.1', int(authority['DDOS_TELEGRAM_RELAY_LISTEN_PORT']))
    with relay.RelayHTTPServer(address, store, policy, context) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            identities = []
            for idx in range(3):
                host = str(idx)
                monkeypatch.setattr(boot_registry, 'host_identity', lambda: host)
                checkout = root / host
                checkout.mkdir()
                path = checkout / '.env'
                path.write_bytes(common.read_bytes())
                path.chmod(0o600)
                assert service_setup.configured_services(checkout, checkout / 'config') == [('producer', path)]
                with ThreadPoolExecutor(max_workers=4) as pool:
                    ids = list(pool.map(lambda _: telegram_setup.portable_client(values, create=True)[0], range(4)))
                assert len(set(ids)) == 1
                identities.append(ids[0])
                assert service_setup.telegram_arguments('producer', path)[-1] == 'producer'
                _, manifest = service_setup.provider_snapshot(path)
                assert str(telegram_setup.identity_path()) in manifest
                with telegram_queue.delivery_environment(values):
                    receipt = relay.submit_event(dict(event('same-id'), bot=values['DDOS_TELEGRAM_RELAY_BOT']))
                    assert receipt['producer'] == ids[0]
                    session = f'{idx:032x}'
                    request = {'session': session, 'execution': 'R', 'action': 'pull'}
                    assert relay.control_exchange(token, '1', request)['status'] == 'active'
                    if idx:
                        with pytest.raises(HTTPError) as rejected:
                            relay.control_exchange(token, '1', dict(request, session='0' * 32))
                        rejected.value.close()
                        assert rejected.value.code == 403
                assert telegram_setup.portable_client(values)[0] == ids[0]
            assert len(set(identities)) == len(store.pending()) == 3
            with telegram_queue.delivery_environment({**values, telegram_setup.JOIN: '0' * 64}):
                with pytest.raises(HTTPError) as denied:
                    relay.submit_event(dict(event(), bot=values['DDOS_TELEGRAM_RELAY_BOT']))
                denied.value.close()
                assert denied.value.code == 403
            with pytest.raises(ValueError, match='combined'):
                telegram_setup.portable_client({**values, 'DDOS_TELEGRAM_RELAY_PRODUCER': 'override'})
            with pytest.raises(ValueError, match='certificate'):
                telegram_setup.portable_client({**values, telegram_setup.CERT: ''})
            with pytest.raises(ValueError, match='conflicting'):
                _conflicting(checkout)
            assert service_setup.configured_services(checkout, directory.parent)[-1] == ('producer', path)
            rotated = {**values, telegram_setup.JOIN: '1' * 64}
            assert telegram_setup.portable_client(rotated)[0] == identities[-1]
            with telegram_queue.delivery_environment(values):
                original_path = telegram_queue.queue_paths(token, '1')
            with telegram_queue.delivery_environment(rotated):
                assert telegram_queue.queue_paths(token, '1') == original_path
            with telegram_queue.delivery_environment({**values, 'XDG_STATE_HOME': str(root / 'other')}):
                assert telegram_queue.queue_paths(token, '1') == original_path
            telegram_setup.identity_path().unlink()
            with pytest.raises(FileNotFoundError):
                telegram_setup.portable_client(values, create=True)
            telegram_setup.identity_path().write_text('broken')
            telegram_setup.identity_path().chmod(0o600)
            with pytest.raises(ValueError, match='invalid producer identity'):
                telegram_setup.portable_client(values, create=True)
            with pytest.raises(ValueError, match='changed'):
                service_setup.load_provider_environment(path, base={}, expected_manifest=manifest)
        finally:
            server.shutdown()
            thread.join()


def _conflicting(checkout):
    from utils import service_setup

    private = checkout / 'config' / 'ddos-telegram'
    private.mkdir(parents=True)
    (private / 'local.env').touch(mode=0o600)
    return service_setup.configured_services(checkout, checkout / 'config')


def test_automatic_relay_fails_closed_on_ambiguity(tmp_path, monkeypatch):
    """Disallow arbitrary interfaces and unsigned group sender selection."""
    import psutil
    from types import SimpleNamespace
    from utils import telegram_setup

    group = telegram_setup.seed({'TELEGRAM_API_KEY': '100:fixture', 'CHAT_ID': '-1'})
    with pytest.raises(ValueError, match='authorized'):
        telegram_setup.initialize(group, tmp_path.resolve() / 'relay', [])
    monkeypatch.setattr(psutil, 'net_if_stats', lambda: {'net': SimpleNamespace(isup=True)})
    for addresses in ([], ['127.0.0.1', '192.0.2.1'], ['10.0.0.1', '192.168.1.2']):
        monkeypatch.setattr(
            psutil,
            'net_if_addrs',
            lambda: {'net': [SimpleNamespace(address=a, family=socket.AF_INET) for a in addresses]},
        )
        with pytest.raises(ValueError, match='exactly one'):
            telegram_setup._address()
