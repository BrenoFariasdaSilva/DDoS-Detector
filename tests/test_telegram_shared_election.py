"""Exercise automatic first-start ownership over isolated loopback TLS."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
import socket
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from utils import service_setup, telegram_election as election, telegram_registry as registry, telegram_setup as setup

LOOPBACK = '127.0.0.1'
TOKEN = '991:synthetic-test'
ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _listen(directory, port=0):
    with registry.Registry((LOOPBACK, port), directory, _provider(directory, port)) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join(timeout=10)
            assert not thread.is_alive()


@pytest.fixture
def installation(tmp_path, monkeypatch):
    """Prepare synthetic credentials without binding a registry to a real interface."""
    root = tmp_path.resolve()
    monkeypatch.setenv('HOME', str(root))
    monkeypatch.setattr(setup, 'private_addresses', lambda: [LOOPBACK])
    monkeypatch.setattr(setup, '_address', lambda: LOOPBACK)
    directory = root / 'registration'
    source = {'TELEGRAM_API_KEY': TOKEN, 'CHAT_ID': '123', 'EXTRA': 'never export'}
    registry.prepare(directory, source, [])
    with pytest.raises(ValueError, match='replace'):
        registry.prepare(directory, source, [])
    assert 'EXTRA' not in service_setup._provider(directory / '.env')
    assert (directory / '.env').stat().st_mode & 0o777 == 0o600
    return directory


def _provider(directory, port):
    values = service_setup._provider(directory / '.env')
    values[election.REGISTRY] = f'https://{LOOPBACK}:{port}/owner'
    return values


_CHILD = """
import os,sys,json
from pathlib import Path
def guard(name,args):
    if name in ('socket.connect','socket.getaddrinfo'):
        address = args[1][0] if name=='socket.connect' else args[0]
        if address != '127.0.0.1':
            raise AssertionError('unexpected network access')
sys.addaudithook(guard)
from utils import boot_registry,service_setup,telegram_setup,telegram_election
home=Path.cwd()
boot_registry.host_identity=lambda:home.name
service_setup._check_candidate=lambda *args:None
telegram_setup._address=lambda:'127.0.0.1'
if os.environ.get('BARRIER'):
    original=telegram_election._registry
    def synchronize(values,data=None):
        result=original(values,data)
        if data is None and result is None:
            print('claim',flush=True)
            input()
        return result
    telegram_election._registry=synchronize
roles=service_setup.configured_services(home,home/'.config',True)
assert roles==service_setup.configured_services(home,home/'.config')
for role,provider in roles:
    if role=='producer':
        values=service_setup._provider(provider)
        identity=telegram_setup.portable_client(values,create=True)[0]
    service_setup.telegram_arguments(role,provider)
print(json.dumps([[role for role,_ in roles],identity]))
"""


def _run(home, barrier=None):
    env = dict(HOME=str(home), PATH=os.environ['PATH'], PYTHONPATH=str(ROOT))
    if barrier:
        env['BARRIER'] = '1'
    with subprocess.Popen(
        [sys.executable, '-B', '-W', 'error', '-c', _CHILD],
        cwd=home,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as worker:
        try:
            if barrier:
                import select

                assert worker.stdout is not None
                assert select.select([worker.stdout], [], [], 30)[0]
                assert worker.stdout.readline().strip() == 'claim'
                barrier.wait(timeout=30)
            output, err = worker.communicate('\n', timeout=45)
            assert worker.returncode == 0 and not err, err
            return json.loads(output)
        finally:
            if worker.poll() is None:
                worker.kill()


def test_first_writer_wins_and_fresh_hosts_follow(installation):
    """Race first-time hosts and repeat offline without transferring another provider."""
    with _listen(installation) as port:
        values = _provider(installation, port)
        common = setup._environment(values)
        homes = [installation.parent / f'host-{i}' for i in range(4)]
        for home in homes:
            home.mkdir(mode=0o700)
            setup._write(home / '.env', common)
        barrier = threading.Barrier(3)
        with ThreadPoolExecutor(max_workers=3) as pool:
            roles = list(pool.map(lambda home: _run(home, barrier), homes[:3]))
        assert sum('relay' in result[0] for result in roles) == 1
        assert all('producer' in result[0] for result in roles)
        record = election._registry(values)
        assert record and TOKEN.encode() not in record and values[election.ACCESS].encode() not in record
        assert b'PRIVATE KEY' not in record
    with pytest.raises(ValueError, match='owner authentication'):
        registry.Registry((LOOPBACK, 0), installation, {**values, 'CHAT_ID': '456'})
    assert [_run(h) for h in homes[:3]] == roles
    with _listen(installation, port):
        roles.append(_run(homes[3]))
        assert roles[-1][0] == ['producer']
        assert len({item[1] for item in roles}) == 4
        assert election._registry(values) == record
    assert all((h / '.env').read_text() == common for h in homes)


def test_lost_claim_reply_and_partition_do_not_promote(installation, monkeypatch):
    """Recover a committed claim after response loss and reject a disconnected newcomer."""
    from utils import boot_registry

    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'owner')
    root = installation.parent / 'host'
    original = election._registry

    def lost(values, data=None):
        result = original(values, data)
        if data is not None:
            raise ConnectionError('lost reply')
        return result

    with _listen(installation) as port:
        values = _provider(installation, port)
        monkeypatch.setattr(election, '_registry', lost)
        with pytest.raises(ConnectionError):
            election.roles(values, root, provision=True)
        monkeypatch.setattr(election, '_registry', original)
        roles = election.roles(values, root, provision=True)
        assert [role for role, _ in roles] == ['relay', 'producer']
        with pytest.raises(ValueError, match='refused'):
            original({**values, election.ACCESS: '0' * 64})
        with pytest.raises(ValueError, match='authentication'):
            election.roles({**values, 'TELEGRAM_API_KEY': '991:wrong'}, root, provision=True)
    assert election.roles(values, root, provision=True) == roles
    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'later')
    with pytest.raises(ConnectionError):
        election.roles(values, root, provision=True)
    assert not list((root / 'election' / f'later-{os.getuid()}').rglob('authority.env'))


def test_unfit_candidate_cannot_publish_or_change_identity(installation, monkeypatch):
    """Refuse a stale retry, lost leader files and stripped checkout settings."""
    from utils import boot_registry

    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'stable')
    root = installation.parent / 'checkout'
    root.mkdir()
    config = root / '.config'
    directory = config / 'ddos-telegram'

    def reject(*args):
        raise ValueError('failed preflight')

    with _listen(installation) as port:
        values = _provider(installation, port)
        with pytest.raises(ValueError, match='failed preflight'):
            election.roles(values, directory, provision=True, check=reject)
        assert election._registry(values) is None
        with pytest.raises(ValueError, match='stale candidate'):
            election.roles({**values, election.USERS: '456'}, directory, provision=True)
        assert election._registry(values) is None
        roles = election.roles(values, directory, provision=True)
        roles[0][1].parent.rename(root / 'detached')
        with pytest.raises(ValueError, match='restore'):
            election.roles(values, directory, provision=True)
    setup._write(root / '.env', f'TELEGRAM_API_KEY={TOKEN}\nCHAT_ID=123\n')
    with pytest.raises(ValueError, match='fallback'):
        service_setup.configured_services(root, config)


def test_interrupted_producer_pin_is_retryable(installation, monkeypatch):
    """A partial staging file must never appear as a successfully installed pin."""
    from utils import boot_registry

    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'stable')
    root = installation.parent / 'host'
    original = setup._write

    def fail(path, text):
        if path.name == 'new':
            original(path, text[:4])
            raise OSError('interrupted pin')
        original(path, text)

    with _listen(installation) as port:
        values = _provider(installation, port)
        monkeypatch.setattr(setup, '_write', fail)
        with pytest.raises(OSError, match='interrupted pin'):
            election.roles(values, root, provision=True)
        assert not list(root.rglob('producer.conf'))
        monkeypatch.setattr(setup, '_write', original)
        assert election.roles(values, root, provision=True)[0][0] == 'relay'


def test_setup_uses_the_cached_registration_without_a_live_registry(installation, monkeypatch):
    """Exercise the Make setup entry point with account service installation intercepted."""
    from utils import boot_registry
    from utils import boot_recovery

    calls = []
    monkeypatch.setattr(service_setup, '_boot_choice', lambda _: None)
    monkeypatch.setattr(service_setup.sys, 'platform', 'linux')
    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'a' * 64)
    monkeypatch.setattr(service_setup.TelegramService, 'preflight', lambda self: None)
    monkeypatch.setattr(service_setup.TelegramService, '_systemd_capability', lambda self, **kw: None)

    def install(service):
        calls.append(service.role)
        return {}

    monkeypatch.setattr(service_setup.TelegramService, 'install', install)
    monkeypatch.setattr(boot_recovery, 'management', lambda *_: pytest.fail('unexpected boot action'))
    root = installation.parent / 'checkout'
    root.mkdir()
    monkeypatch.setenv('XDG_CONFIG_HOME', str(root / '.config'))
    (root / 'config.yaml').write_text('telegram:\n  enabled: true\n')
    with _listen(installation) as port:
        setup._write(root / '.env', setup._environment(_provider(installation, port)) + 'ZENODO_ACCESS_TOKEN=example\n')
        assert service_setup.setup(root) == 0
    assert service_setup.setup(root) == 0
    assert calls == ['relay', 'producer'] * 2


def test_saved_candidate_requires_free_port_until_claim(installation, monkeypatch):
    """Refuse a stale port, then hold it until the registry commits the winner."""
    from utils import boot_registry

    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'retry')
    root = installation.parent / 'host'
    original = election._registry

    addresses: list[tuple[str, int]] = []

    def interrupt(authority, provider):
        settings = service_setup._provider(authority)
        addresses.append(
            (settings['DDOS_TELEGRAM_RELAY_LISTEN_HOST'], int(settings['DDOS_TELEGRAM_RELAY_LISTEN_PORT']))
        )
        raise InterruptedError

    def observe(values, data=None):
        if data is not None:
            with socket.socket() as contender, pytest.raises(OSError):
                contender.bind(addresses[0])
        return original(values, data)

    with _listen(installation) as port:
        values = _provider(installation, port)
        with pytest.raises(InterruptedError):
            election.roles(values, root, provision=True, check=interrupt)
        with socket.socket() as busy:
            busy.bind(addresses[0])
            with pytest.raises(OSError):
                election.roles(values, root, provision=True)
            assert original(values) is None
        monkeypatch.setattr(election, '_registry', observe)
        assert election.roles(values, root, provision=True)[0][0] == 'relay'


def test_registration_cli_reads_the_active_queue_offline(installation, monkeypatch, capsys):
    """Refuse raw submissions and inspect exactly the enrolled service's pending event."""
    from utils import boot_registry, telegram_delivery, telegram_queue

    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'reader')
    root = installation.parent / 'checkout'
    root.mkdir()
    monkeypatch.chdir(root)
    config = root / '.config'
    monkeypatch.setenv('XDG_CONFIG_HOME', str(config))
    with _listen(installation) as port:
        values = _provider(installation, port)
        setup._write(root / '.env', setup._environment(values))
        provider = dict(election.roles(values, config / 'ddos-telegram', provision=True))['producer']
    with telegram_queue.delivery_environment(values), pytest.raises(ValueError, match='resolve'):
        telegram_queue.enqueue(TOKEN, '123', ['unresolved'])
    with service_setup.service_environment(provider):
        assert telegram_queue.enqueue(TOKEN, '123', ['pending'])
    for command in ('status', 'logs'):
        with monkeypatch.context() as clean:
            clean.setattr(os, 'environ', {k: os.environ[k] for k in ('HOME', 'XDG_CONFIG_HOME')})
            assert telegram_delivery.main(['--env-file', '.env', command]) == 0
            assert json.loads(capsys.readouterr().out)['counts'] == {'pending': 1}


def test_mixed_checkout_keeps_publishing_credentials_private(installation, monkeypatch):
    from Scripts import zenodo_publish
    from utils import boot_registry

    root = installation.parent / 'mixed'
    root.mkdir()
    monkeypatch.setattr(zenodo_publish, 'ROOT', root)
    monkeypatch.delenv(zenodo_publish.TOKEN, raising=False)
    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'mixed')
    monkeypatch.setattr(service_setup, '_check_candidate', lambda *_: None)
    path = root / '.env'
    config = root / '.config'
    original = election._registry

    def checked_registry(values, data=None):
        assert set(values) == election.MARKERS | set(setup.seed(values))
        return original(values, data)

    monkeypatch.setattr(election, '_registry', checked_registry)
    with _listen(installation) as port:
        values = _provider(installation, port)
        text = setup._environment(values) + 'ZENODO_ACCESS_TOKEN=fixture-only\n'
        setup._write(path, text)
        roles = service_setup.configured_services(root, config, provision=True)
        assert set(dict(roles)) == {'relay', 'producer'}
    assert path.read_text() == text
    assert zenodo_publish.token() == 'fixture-only'
    path.write_text(text.replace('fixture-only', 'rotated') + 'OTHER_SETTING=example\n')
    assert service_setup.configured_services(root, config) == roles
    assert service_setup.configured_services(root, config, provision=True) == roles
    assert zenodo_publish.token() == 'rotated'
    for file in config.rglob('*'):
        if file.is_file():
            content = file.read_bytes()
            assert b'fixture-only' not in content and b'ZENODO_ACCESS_TOKEN' not in content
            assert b'OTHER_SETTING' not in content


@pytest.mark.parametrize(
    'key',
    [
        'DDOS_TELEGRAM_RELAY_URL',
        'DDOS_TELEGRAM_CONTROL_API_KEY',
        'TELEGRAM_BOT_TOKEN',
        'PTB_TIMEDELTA',
        'XDG_STATE_HOME',
    ],
)
def test_registration_rejects_mixed_routing_before_election(installation, key):
    values = service_setup._provider(installation / '.env')
    directory = installation.parent / 'blocked'
    with pytest.raises(ValueError, match='first-start configuration'):
        election.roles({**values, key: '', 'ZENODO_ACCESS_TOKEN': 'fixture-only'}, directory, provision=True)
    assert not directory.exists()


@pytest.mark.parametrize('stale', [False, True])
def test_serve_only_uses_private_checkout(installation, monkeypatch, stale):
    transfer = installation / '.env'
    settings = service_setup._provider(transfer)
    transfer.unlink()
    if stale:
        setup._write(transfer, 'TELEGRAM_API_KEY=stale\n')
    checkout = installation.parent / '.env'
    monkeypatch.setattr(registry, 'CHECKOUT_ENV', checkout)
    monkeypatch.chdir(installation)
    with pytest.raises(FileNotFoundError):
        registry.serve(installation)
    content = setup._environment(settings) + 'ZENODO_ACCESS_TOKEN=private\n'
    setup._write(checkout, content)
    checkout.chmod(0o644)
    with pytest.raises(ValueError, match='0600'):
        registry.serve(installation)
    checkout.chmod(0o600)

    listener = registry.Registry
    monkeypatch.setattr(registry, 'Registry', lambda address, path, values: listener((address[0], 0), path, values))

    def inspect_listener(selector, timeout=None):
        server = next(iter(selector.get_map().values())).data
        assert server.values == settings
        raise KeyboardInterrupt

    monkeypatch.setattr(registry.selectors.DefaultSelector, 'select', inspect_listener)
    with pytest.raises(KeyboardInterrupt):
        registry.serve(installation)
    assert checkout.read_text() == content
    assert transfer.exists() == stale


@pytest.mark.parametrize(
    'key', [election.REGISTRY, election.CERT, election.ACCESS, election.USERS, 'DDOS_TELEGRAM_CONTROL_MODE']
)
def test_serve_rejects_invalid_checkout(installation, monkeypatch, key):
    checkout = installation.parent / '.env'
    monkeypatch.setattr(registry, 'CHECKOUT_ENV', checkout)
    values = service_setup._provider(installation / '.env')
    invalid = 'http://127.0.0.1:12345/wrong' if key == election.REGISTRY else 'AAAA'
    setup._write(checkout, setup._environment({**values, key: invalid}))
    monkeypatch.setattr(registry, 'Registry', lambda *args: pytest.fail('unexpected listener'))
    with pytest.raises(ValueError):
        registry.serve(installation)


@pytest.mark.parametrize('action', ['prepare', 'serve'])
def test_registry_make_targets_do_not_provision_services(tmp_path, action):
    target = 'telegram-registry' + ('-prepare' if action == 'prepare' else '')
    (tmp_path / target).touch()
    result = subprocess.run(
        ['make', '-s', '-f', str(ROOT / 'Makefile'), target, 'PYTHON=echo'],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == f'-m utils.telegram_registry {action}'


@pytest.mark.parametrize('args,expected', [([], '42,43'), (['--user', '45'], '45')])
def test_registry_prepare_preserves_configured_group_senders(tmp_path, monkeypatch, args, expected):
    root = tmp_path.resolve()
    monkeypatch.setenv('HOME', str(root))
    monkeypatch.setattr(setup, 'private_addresses', lambda: [LOOPBACK])
    monkeypatch.setattr(registry, 'CHECKOUT_ENV', root / '.env')
    monkeypatch.setattr(sys, 'argv', ['telegram_registry', 'prepare', *args])
    content = setup._environment(
        {'TELEGRAM_API_KEY': TOKEN, 'CHAT_ID': '-123', election.USERS: '42,43', 'ZENODO_ACCESS_TOKEN': 'private'}
    )
    setup._write(root / '.env', content)
    assert registry.main() == 0
    transfer = service_setup._provider(root / '.config' / 'ddos-telegram-registration' / '.env')
    assert transfer[election.USERS] == expected
    assert 'ZENODO_ACCESS_TOKEN' not in transfer
    assert (root / '.env').read_text() == content


@pytest.mark.parametrize('failure', ['initial', 'before-write', 'lost-reply', 'verification', 'other-wins'])
def test_deferred_first_claim_resumes_after_outage(installation, monkeypatch, failure):
    """A restored empty registry can elect one waiting peer with the original authenticated write."""
    from utils import boot_registry, telegram_peers as peers, telegram_queue as queue, telegram_delivery

    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'later')
    monkeypatch.setattr(boot_registry, 'bind_state_root', lambda *args, **kwargs: None)
    root = installation.parent / 'checkout'
    root.mkdir()
    monkeypatch.setattr(peers, '__file__', str(root / 'utils/telegram_peers.py'))
    monkeypatch.setattr(setup, '_PRIVATE', (peers.ipaddress.ip_network('127.0.0.0/8'),))
    installed = []
    monkeypatch.setattr(service_setup.TelegramService, 'preflight', lambda self: None)
    monkeypatch.setattr(service_setup.TelegramService, '_systemd_capability', lambda *args, **kwargs: None)
    monkeypatch.setattr(service_setup.TelegramService, 'install', lambda self: installed.append(self.role))
    with _listen(installation) as port:
        settings = _provider(installation, port)
        setup._write(root / '.env', setup._environment(settings) + 'ZENODO_ACCESS_TOKEN=preserve\n')
        original = (root / '.env').read_bytes()
        with monkeypatch.context() as outage:

            registry_call = election._registry
            writes: list[bytes] = []

            def unreachable(values, data=None):
                if failure == 'initial' or (failure == 'verification' and writes):
                    raise election.diagnostics.RegistryUnavailable(False, ['timeout'])
                if data is not None:
                    writes.append(data)
                    if failure in ('before-write', 'other-wins'):
                        raise election.diagnostics.RegistryUnavailable(True, ['timeout'])
                result = registry_call(values, data)
                if data is not None and failure == 'lost-reply':
                    raise election.diagnostics.RegistryUnavailable(True, ['timeout'])
                return result

            outage.setattr(service_setup, '_check_candidate', lambda *args: None)
            outage.setattr(election, '_registry', unreachable)
            selected = service_setup.configured_services(root, root / '.config', True)
        assert [role for role, _ in selected] == ['producer']
        path = selected[0][1]
        values = service_setup._provider(path)
        with queue.delivery_environment(values):
            before = queue.queue_paths(TOKEN, '123')
            assert telegram_delivery.queue_status(TOKEN, '123')['peer_route'] == 'waiting'
        assert election._registry(settings) == (writes[0] if failure in ('verification', 'lost-reply') else None)
        if failure != 'initial':
            assert path.name == 'pending.conf'
            assert service_setup.configured_services(root, root / '.config', True) == selected
            assert not path.with_name('owner.json').exists()
            assert election._claim(settings, path.with_name('candidate')) == writes[0]
        if failure == 'before-write':
            candidate = path.with_name('candidate')
            backup = path.with_name('original')
            candidate.rename(backup)
            setup.initialize(
                setup.seed(settings), candidate, ['123'], enrollment_key=election._mac(settings, 'join-v1', '')
            )
            with pytest.raises(ValueError, match='original claim'):
                peers.recover(path)
            assert election._registry(settings) is None
            candidate.rename(path.with_name('replacement'))
            backup.rename(candidate)
        if failure == 'other-wins':
            with monkeypatch.context() as different:
                different.setattr(boot_registry, 'host_identity', lambda: 'other')
                assert election.roles(settings, root / 'other', provision=True)[0][0] == 'relay'
            winner = election._registry(settings)
            assert winner and winner != writes[0]
            stop = threading.Event()

            def retry(original_path):
                assert original_path == path
                peers.recover(path)
                stop.set()

            monkeypatch.setattr(peers, '_retry', retry)
            monkeypatch.setattr(peers, '_socket', lambda *_: pytest.fail('unexpected multicast'))
            peers.discover(values, stop, path)
            assert not installed
            assert service_setup.configured_services(root, root / '.config', True) == selected
            assert peers.resolve(values)[election._URL] == election._decode(settings, winner)[election._URL]
            with queue.delivery_environment(values):
                assert queue.queue_paths(TOKEN, '123') == before
            return
        with monkeypatch.context() as interrupted:

            def shutdown(self):
                raise OSError('simulated crash before service installation')

            interrupted.setattr(service_setup.TelegramService, 'install', shutdown)
            with pytest.raises(OSError, match='simulated crash'):
                peers.recover(path)
        # Another peer has already observed the committed record. This must not suppress local installation.
        observed = election._registry(settings)
        assert observed
        peers.remember(values, peers.packet(election._decode(settings, observed)))
        peers.recover(path)
        record = election._registry(settings)
        assert record and installed == ['relay']
        if failure != 'initial':
            assert record == writes[0]
        assert peers.resolve(values)[election._URL] == election._decode(settings, record)[election._URL]
        assert (root / '.env').read_bytes() == original
    peers.recover(path)
    assert installed == ['relay']
    with queue.delivery_environment(values):
        assert queue.queue_paths(TOKEN, '123') == before
        assert telegram_delivery.queue_status(TOKEN, '123')['peer_route'] == 'pinned'
    resumed = service_setup.configured_services(root, root / '.config', True)
    assert resumed[1:] == selected and resumed[0][0] == 'relay'
