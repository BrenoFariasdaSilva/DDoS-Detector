"""Registry lifecycle with ephemeral homes, synthetic credentials and local OpenSSL only."""

import base64
from contextlib import closing
import io
import os
import sqlite3
import sys
from unittest.mock import patch

import pytest

from utils import boot_registry, service_setup, telegram_bootstrap as bootstrap, telegram_checkout
from utils import telegram_election as election, telegram_handoff as handoff, telegram_registry as registry
from utils import telegram_setup as setup
from utils.telegram_diagnostics import SetupProblem

HOST = '192.168.7.22'
TARGET = 'test@' + HOST
SEED = {'TELEGRAM_API_KEY': '222:synthetic', 'CHAT_ID': '-999', election.USERS: '123,234'}


@pytest.fixture
def machine(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setenv('HOME', str(root))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(root / '.config'))
    monkeypatch.setenv('SSH_CONNECTION', f'client 42 {HOST} 22')
    monkeypatch.delenv('DDOS_REGISTRY_TARGET', raising=False)
    monkeypatch.delenv('DDOS_REGISTRY_RECEIVE', raising=False)
    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'synthetic-host')
    monkeypatch.setattr(setup, 'private_addresses', lambda: [HOST])
    checkout = root / '.env'
    setup._write(checkout, setup._environment(SEED) + '# unrelated\nZENODO_ACCESS_TOKEN=private\n')
    monkeypatch.setattr(registry, 'CHECKOUT_ENV', checkout)
    monkeypatch.setattr(sys, 'argv', ['registry', 'serve'])
    return root / '.config/ddos-telegram-registration', checkout


def previous(machine):
    directory, checkout = machine
    source = directory.parent / 'previous'
    registry.prepare(source, SEED, ['123', '234'])
    old = service_setup._provider(source / '.env')
    checkout.write_text(setup._environment(old) + 'ZENODO_ACCESS_TOKEN=private\n')
    return source, old


def test_one_command_and_repeat(machine, monkeypatch, capsys):
    directory, checkout = machine
    lock = directory.parent / 'ddos-telegram/election/host/setup.lock'
    lock.parent.mkdir(parents=True)
    lock.touch()
    with patch.object(registry, 'serve') as serve:
        assert registry.main() == 0
        serve.assert_called_once()
        new = service_setup._provider(checkout)
        assert election.registration_settings(new) == service_setup._provider(directory / '.env')
        assert new[election.USERS] == '123,234'
        assert new['ZENODO_ACCESS_TOKEN'] == 'private'
        before = [p.read_bytes() for p in (checkout, directory / 'relay.key', directory / 'registry.sqlite3')]
        (directory / '.env').unlink()
        assert registry.main() == 0
        assert [p.read_bytes() for p in (checkout, directory / 'relay.key', directory / 'registry.sqlite3')] == before
    out = capsys.readouterr().out
    assert 'Registry prepared' in out and new[election.ACCESS] not in out and 'private' not in out


@pytest.mark.parametrize('state', ['candidate', 'owner.json', 'producer.conf', 'role', 'authority', 'partial', 'busy'])
def test_conflicting_state_never_prepares(machine, state, capsys):
    directory, checkout = machine
    original = checkout.read_bytes()
    path = directory.parent / 'ddos-telegram/election/host' / state
    if state == 'role':
        path = directory.parent / 'ddos-telegram/authority.env'
    if state == 'authority':
        path = directory.parent.parent / '.local/state/ddos-telegram-authority'
    if state == 'partial':
        path = directory / 'relay.key'
    path.parent.mkdir(parents=True)
    path.touch()
    with patch.object(registry, 'prepare', side_effect=AssertionError):
        if state == 'busy':
            path.unlink()
            with bootstrap.exclusive(directory):
                assert registry.main() == 1
        else:
            assert registry.main() == 1
    assert 'BLOCKED' in capsys.readouterr().out
    assert checkout.read_bytes() == original


def test_interruption_reuses_staged_key(machine, monkeypatch):
    directory, checkout = machine
    original = checkout.read_bytes()
    with patch.object(telegram_checkout, 'install', side_effect=OSError):
        with pytest.raises(OSError):
            bootstrap.bootstrap(directory, checkout)
    staged = directory.with_suffix('.pending')
    key = (staged / 'relay.key').read_bytes()
    assert checkout.read_bytes() == original
    with patch.object(registry, 'prepare', side_effect=AssertionError):
        bootstrap.bootstrap(directory, checkout)
    assert (directory / 'relay.key').read_bytes() == key


def test_foreign_checkout_and_duplicate_setting_block_before_authorization(machine):
    directory, checkout = machine
    previous(machine)
    with pytest.raises(SetupProblem, match='no registry state'):
        bootstrap.bootstrap(directory, checkout)
    assert not directory.exists() and not directory.with_suffix('.pending').exists()
    checkout.write_text(checkout.read_text() + 'CHAT_ID=-999\n')
    with patch.object(handoff, 'receive', side_effect=AssertionError):
        with pytest.raises(SetupProblem, match='duplicate'):
            bootstrap.bootstrap(directory, checkout, receiving=True)


def test_retirement_is_exclusive_and_retryable(machine):
    source, old = previous(machine)
    challenge = 'd' * 64
    request = challenge + ' ' + handoff._proof(old, HOST, challenge)
    with closing(registry._database(source)) as legacy:
        with pytest.raises(SetupProblem):
            handoff.retire(source, old, TARGET, request[:-2] + 'xx')
        assert not handoff.retired(legacy)
        signature = handoff.retire(source, old, TARGET, request)
        assert handoff.retire(source, old, TARGET, request) == signature
        with pytest.raises(sqlite3.IntegrityError), legacy:
            legacy.execute('INSERT OR IGNORE INTO owner VALUES (1,?)', (b'claim',))
        assert not legacy.execute('SELECT * FROM owner').fetchall()
        other = 'e' * 64
        with pytest.raises(SetupProblem, match='already retired'):
            handoff.retire(source, old, TARGET, other + ' ' + handoff._proof(old, HOST, other))
        with pytest.raises(SetupProblem, match='signature'):
            handoff.verify(election.registry_certificate(old), other, signature)
    with pytest.raises(SetupProblem, match='retired'):
        bootstrap.validate(source, old)


def test_owner_wins_before_retirement(machine):
    source, old = previous(machine)
    challenge = 'a' * 64
    with closing(registry._database(source)) as db:
        with db:
            db.execute('INSERT INTO owner VALUES (1,?)', (b'existing',))
        with pytest.raises(SetupProblem, match='existing owner'):
            handoff.retire(source, old, TARGET, challenge + ' ' + handoff._proof(old, HOST, challenge))
        assert not handoff.retired(db)
        assert db.execute('SELECT record FROM owner').fetchone() == (b'existing',)


def test_signed_handoff_recovers_lost_response(machine, monkeypatch):
    directory, checkout = machine
    source, old = previous(machine)
    before = checkout.read_bytes()
    output = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', output)
    monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO()))
    with pytest.raises(SetupProblem, match='interrupted'):
        bootstrap.bootstrap(directory, checkout, receiving=True)
    request = output.getvalue().strip().removeprefix(handoff._REQUEST)
    signature = handoff.retire(source, old, TARGET, request)
    assert checkout.read_bytes() == before
    with pytest.raises(SetupProblem, match='requires the original'):
        bootstrap.bootstrap(directory, checkout)
    monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(base64.b64encode(signature) + b'\n')))
    bootstrap.bootstrap(directory, checkout, receiving=True)
    new = service_setup._provider(checkout)
    assert new[election.CERT] != old[election.CERT]
    assert new['ZENODO_ACCESS_TOKEN'] == 'private'
    assert os.stat(checkout).st_mode & 0o777 == 0o600
    bootstrap.bootstrap(directory, checkout)


@pytest.mark.parametrize(
    'target', ['-oProxyCommand=unexpected', 'host', 'user@127.0.0.1', 'user@192.168.7.22;ls', 'root@8.8.8.8']
)
def test_no_shell_or_public_destinations(target):
    with pytest.raises(SetupProblem):
        handoff.destination(target)


def test_move_through_isolated_ssh_stream(machine, monkeypatch, capsys):
    """Exercise the real child process and signature exchange with no SSH server."""
    from pathlib import Path

    directory, checkout = machine
    source, old = previous(machine)
    ssh = directory.parent / 'ssh-fixture'
    ssh.write_text("""import os, sys
from pathlib import Path
from utils import telegram_registry as r, telegram_setup as s, boot_registry
assert sys.argv[1].startswith('test@') and 'make -s telegram-registry REGISTRY_RECEIVE=1' in sys.argv[2]
os.environ['DDOS_REGISTRY_RECEIVE']='1'
r.CHECKOUT_ENV=Path.home()/'.env'
s.private_addresses=lambda:[os.environ['SSH_CONNECTION'].split()[2]]
boot_registry.host_identity=lambda:'fixture'
def serve(directory, *, receiving):
    assert receiving
    print('listener reached',flush=True)
r.serve=serve
sys.argv=['registry','serve']
sys.exit(r.main())
""")
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[1]))
    monkeypatch.setattr(handoff, '_SSH', [sys.executable, str(ssh)])
    handoff.move(source, old, TARGET)
    output = capsys.readouterr().out
    assert 'listener reached' in output and 'REGISTRY-REQUEST' not in output
    assert old[election.ACCESS] not in output and old['TELEGRAM_API_KEY'] not in output
    new = service_setup._provider(checkout)
    bootstrap.validate(directory, new)
    with closing(registry._database(source)) as db:
        assert handoff.retired(db)
    assert handoff.destination(TARGET) == HOST


@pytest.mark.parametrize('owner', [None, '192.168.7.23', HOST])
def test_join_requires_verified_destination_owner(machine, monkeypatch, owner):
    from types import SimpleNamespace
    import json

    directory, checkout = machine
    _, old = previous(machine)
    original = checkout.read_bytes()
    new = {**old, election.ACCESS: 'c' * 64}
    route = [bootstrap._intent(old, new), new[election.REGISTRY], new[election.CERT], new[election.ACCESS]]
    monkeypatch.setattr(handoff.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps(route)))
    body = json.dumps({election._URL: f'https://{owner}:2345', election._BOT: 'alias', setup.CERT: 'cert'})
    record = json.dumps([body, election._mac(new, 'owner-v1', body)]).encode()
    monkeypatch.setattr(election, '_registry', lambda values: record if owner else None)
    if owner == HOST:
        handoff.join(directory, checkout, TARGET)
        assert service_setup._provider(checkout) == {**new, 'ZENODO_ACCESS_TOKEN': 'private'}
    else:
        with pytest.raises(SetupProblem, match='intended relay'):
            handoff.join(directory, checkout, TARGET)
        assert checkout.read_bytes() == original


def test_legacy_offline_preparation_activates_once(machine):
    directory, checkout = machine
    registry.prepare(directory, SEED, ['123', '234'])
    before = (directory / 'relay.key').read_bytes()
    bootstrap.bootstrap(directory, checkout)
    assert (directory / 'relay.key').read_bytes() == before
    assert election.registration_settings(service_setup._provider(checkout)) == service_setup._provider(
        directory / '.env'
    )


def test_weakened_owner_table_cannot_serve_or_retire(machine):
    source, old = previous(machine)
    with closing(registry._database(source)) as db, db:
        db.execute('DROP TABLE owner')
        db.execute('CREATE TABLE owner(id INTEGER, record BLOB)')
    with pytest.raises(SetupProblem, match='schema'):
        bootstrap.validate(source, old)
    challenge = 'f' * 64
    with pytest.raises(SetupProblem, match='schema'):
        handoff.retire(source, old, TARGET, challenge + ' ' + handoff._proof(old, HOST, challenge))


def test_retry_rejects_ineffective_retirement_trigger(machine):
    source, old = previous(machine)
    challenge = 'c' * 64
    request = challenge + ' ' + handoff._proof(old, HOST, challenge)
    handoff.retire(source, old, TARGET, request)
    with closing(registry._database(source)) as db, db:
        db.execute('DROP TRIGGER stop_claims')
        db.execute('CREATE TRIGGER stop_claims BEFORE INSERT ON owner BEGIN SELECT 1; END')
    with pytest.raises(SetupProblem, match='schema'):
        handoff.retire(source, old, TARGET, request)


def test_local_control_never_converted_by_offline_preparation(machine, monkeypatch):
    directory, checkout = machine
    with checkout.open('a') as stream:
        stream.write('DDOS_TELEGRAM_CONTROL_MODE=local\n')
    original = checkout.read_bytes()
    monkeypatch.setattr(sys, 'argv', ['registry', 'prepare'])
    assert registry.main() == 1 and not directory.exists()
    registry.prepare(directory, SEED, ['123', '234'])
    with pytest.raises(SetupProblem, match='unexpected registration'):
        bootstrap.bootstrap(directory, checkout)
    assert checkout.read_bytes() == original


def test_interrupted_join_does_not_start_services(machine, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['registry', 'join'])
    with patch.object(handoff, 'join', side_effect=KeyboardInterrupt):
        assert registry.main() == 130
