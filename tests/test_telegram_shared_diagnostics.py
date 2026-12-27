"""Exercise the setup and registry CLIs without external requests or live services."""

import errno
import http.client
import json
import socket
import ssl
import sys
from unittest.mock import MagicMock

import pytest

from utils import boot_registry, service_setup, telegram_delivery, telegram_diagnostics as diagnostics
from utils import telegram_election as election, telegram_registry as registry, telegram_setup as setup

SECRET = 'sensitive-fixture'
VALUES = {
    'TELEGRAM_API_KEY': '771:' + SECRET,
    'CHAT_ID': '87654321',
    'DDOS_TELEGRAM_CONTROL_MODE': 'shared',
    election.USERS: '87654321',
    election.REGISTRY: 'https://private.invalid:4567/owner,https://other.invalid:4568/owner',
    election.CERT: 'Y2VydA==',
    election.ACCESS: 'f' * 64,
    'ZENODO_ACCESS_TOKEN': SECRET,
}


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setenv('HOME', str(root))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(root / '.config'))
    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'fixture')
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(registry, 'CHECKOUT_ENV', root / '.env')
    monkeypatch.setattr(ssl, 'create_default_context', lambda **kwargs: object())
    (root / 'config.yaml').write_text('telegram: {enabled: true}\n')
    setup._write(root / '.env', setup._environment(VALUES))
    return root


def connection(result):
    client = MagicMock()
    if isinstance(result, Exception):
        client.request.side_effect = result
    else:
        client.getresponse.return_value.__enter__.return_value.status = result
    return client


def read_report(text):
    for value in (SECRET, VALUES[election.CERT], VALUES[election.ACCESS], VALUES['CHAT_ID'], '.invalid', 'https://'):
        assert value not in text
    report = json.loads(text)
    assert report['status'] == 'BLOCKED'
    return report


def test_setup_reports_all_failed_attempts_without_claiming(checkout, monkeypatch, capsys):
    clients = [connection(ConnectionRefusedError(SECRET)), connection(TimeoutError(SECRET))]
    monkeypatch.setattr(http.client, 'HTTPSConnection', MagicMock(side_effect=clients))
    monkeypatch.setattr(service_setup, '_boot_choice', lambda config: None)
    monkeypatch.setattr(service_setup.TelegramService, 'preflight', lambda self: None)
    monkeypatch.setattr(service_setup.TelegramService, 'install', lambda self: {'role': self.role})
    monkeypatch.setattr(boot_registry, 'bind_state_root', lambda *args, **kwargs: None)
    original = (checkout / '.env').read_bytes()
    assert service_setup.setup(checkout) == 0
    output = capsys.readouterr().out
    assert SECRET not in output and VALUES[election.ACCESS] not in output
    report, active = map(json.loads, output.splitlines())
    assert active['role'] == 'producer' and active['status'] == 'ACTIVE'
    assert report['status'] == 'QUEUED'
    assert report['attempts'] == [
        {'endpoint': 1, 'failure': 'connection refused'},
        {'endpoint': 2, 'failure': 'timeout'},
    ]
    assert 'automatically' in report['action'] and 'queued' in report['action']
    assert (checkout / '.env').read_bytes() == original
    selected = service_setup.configured_services(checkout, checkout / '.config')
    assert selected == service_setup.configured_services(checkout, checkout / '.config', True)
    assert 'ZENODO_ACCESS_TOKEN' not in service_setup._provider(selected[0][1])
    assert not list(checkout.rglob('owner.json'))
    assert not list(checkout.rglob('candidate'))
    for client in clients:
        client.close.assert_called_once()


@pytest.mark.parametrize(
    'error,description',
    [
        (ssl.SSLCertVerificationError(SECRET), 'certificate verification failed'),
        (ssl.SSLError(SECRET), 'TLS handshake or transport failed'),
        (socket.gaierror(SECRET), 'name resolution failed'),
        (OSError(errno.ENETUNREACH, SECRET), 'no route to host'),
        (PermissionError(SECRET), 'connection denied locally'),
        (ConnectionResetError(SECRET), 'connection interrupted'),
        (http.client.BadStatusLine(SECRET), 'invalid HTTP response'),
    ],
)
def test_claim_transport_diagnostics(checkout, monkeypatch, error, description):
    monkeypatch.setattr(http.client, 'HTTPSConnection', MagicMock(return_value=connection(error)))
    with pytest.raises(ConnectionError) as caught:
        election._registry(VALUES, b'claim')
    report = read_report(json.dumps(diagnostics.blocked('test', caught.value)))
    assert report['attempts'][0]['failure'] == description
    assert report['operation'] == 'claim owner'
    assert 'already have committed' in report['action']
    if isinstance(error, ssl.SSLError):
        assert election.CERT in report['action']
        assert 'if stopped' not in report['action']


def test_secondary_endpoint_succeeds_silently(checkout, monkeypatch, capsys):
    clients = [connection(TimeoutError(SECRET)), connection(404)]
    monkeypatch.setattr(http.client, 'HTTPSConnection', MagicMock(side_effect=clients))
    assert election._registry(VALUES) is None
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    'status,hint', [(403, election.ACCESS), (400, 'candidate'), (503, 'registry.sqlite3'), (502, '/owner')]
)
def test_rejection_is_terminal_and_specific(checkout, monkeypatch, capsys, status, hint):
    create = MagicMock(return_value=connection(status))
    monkeypatch.setattr(http.client, 'HTTPSConnection', create)
    assert service_setup.setup(checkout) == 2
    report = read_report(capsys.readouterr().out)
    assert hint in report['action']
    assert f'HTTP {status}' in report['detail']
    assert 'make telegram-registry' not in report['action']
    create.assert_called_once()


def test_registry_host_missing_checkout_and_existing_state(checkout, monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['registry', 'serve'])
    (checkout / '.env').unlink()
    assert registry.main() == 1
    assert 'repository .env' in read_report(capsys.readouterr().out)['action']
    setup._write(checkout / '.env', setup._environment(VALUES))
    (checkout / '.config/ddos-telegram-registration').mkdir(parents=True)
    assert registry.main() == 1
    assert 'relay.crt' in read_report(capsys.readouterr().out)['action']
    monkeypatch.setattr(sys, 'argv', ['registry', 'prepare'])
    assert registry.main() == 1
    assert 'make telegram-registry' in read_report(capsys.readouterr().out)['action']


def test_missing_marker_and_unknown_errors_are_redacted(checkout, monkeypatch, capsys):
    fields = dict(VALUES)
    del fields[election.ACCESS]
    (checkout / '.env').write_text(setup._environment(fields))
    assert service_setup.setup(checkout) == 2
    assert election.ACCESS in read_report(capsys.readouterr().out)['action']
    monkeypatch.setattr(service_setup, 'configured_services', MagicMock(side_effect=ValueError(SECRET)))
    assert service_setup.setup(checkout) == 2
    assert 'provider' in read_report(capsys.readouterr().out)['stage']


def test_unregistered_status_explains_setup_without_network(checkout, monkeypatch, capsys):
    monkeypatch.setattr(telegram_delivery.os, 'environ', {'HOME': str(checkout)})
    monkeypatch.setattr(election, '_registry', lambda *_: pytest.fail('status must remain offline'))
    with pytest.raises(SystemExit) as stopped:
        telegram_delivery.main(['--env-file', str(checkout / '.env'), 'status'])
    assert stopped.value.code == 1
    assert 'make services-setup' in read_report(capsys.readouterr().err)['action']


def test_busy_port_advice_depends_on_the_service():
    error = OSError(errno.EADDRINUSE, SECRET)
    host = read_report(json.dumps(diagnostics.blocked('registry serve', error)))
    client = read_report(json.dumps(diagnostics.blocked('telegram provider selection and registration', error)))
    assert 'registry port' in host['action']
    assert 'relay port' in client['action']


def test_rejected_request_does_not_report_registry_shutdown(capsys):
    handler = MagicMock()
    registry.Handler._reply(handler, 403)
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == 'REJECTED' and report['http_status'] == 403
    assert 'joining host' in report['action']
    handler.send_response.assert_called_once_with(403)


def test_invalid_registry_certificate_does_not_echo_input(checkout, capsys):
    (checkout / '.env').write_text(setup._environment({**VALUES, election.CERT: SECRET}))
    assert service_setup.setup(checkout) == 2
    assert election.CERT in read_report(capsys.readouterr().out)['action']
