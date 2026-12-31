"""Verify automatic provisioning without changing account services or sending messages."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from utils import service_setup
from utils.boot_backend import BackendError


def private_env(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(0o600)
    return path


def test_unsupported_platform_has_no_setup_side_effects(tmp_path, monkeypatch):
    monkeypatch.setattr(service_setup.sys, 'platform', 'darwin')
    assert service_setup.setup(tmp_path / 'missing') == 0
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('paused', [False, True])
def test_dependency_setup_installs_boot_without_replay_or_clearing_pause(tmp_path, monkeypatch, paused):
    from utils import boot_recovery, boot_registry

    monkeypatch.setattr(service_setup.sys, 'platform', 'linux')
    (tmp_path / 'config.yaml').write_text('telegram:\n  enabled: false\n')
    calls = []

    class Registry:
        def __init__(self, *args, **kwargs):
            pass

        def control(self):
            return {'maintenance': 'disable' if paused else None}

    monkeypatch.setattr(boot_registry, 'Registry', Registry)
    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'b' * 64)
    monkeypatch.setattr(boot_registry, 'state_path', lambda *args: tmp_path / 'state')

    def install(argv):
        calls.append(argv)
        return 0

    monkeypatch.setattr(boot_recovery, 'management', install)
    assert service_setup.setup(tmp_path) == 0
    assert calls == ([] if paused else [['install', '--backend', 'auto']])


def test_disabling_all_recovery_policies_does_not_install_backend(tmp_path, monkeypatch):
    from utils import boot_recovery

    monkeypatch.setattr(service_setup.sys, 'platform', 'linux')
    (tmp_path / 'config.yaml').write_text(
        'execution:\n  oom_recovery:\n    enabled: false\nstacking:\n  auto_restart_on_oom: false\n'
        'telegram:\n  enabled: false\n'
    )
    monkeypatch.setattr(boot_recovery, 'management', lambda *_: pytest.fail('disabled recovery was installed'))
    assert service_setup.setup(tmp_path) == 0


@pytest.mark.parametrize('failure', [None, 'preflight', 'install'])
def test_setup_and_experiment_use_same_configured_state_root(tmp_path, monkeypatch, failure):
    from utils import boot_recovery, boot_registry

    monkeypatch.setattr(service_setup.sys, 'platform', 'linux')
    (tmp_path / 'config.yaml').write_text('telegram:\n  enabled: true\n')
    state_root = tmp_path / 'producer-state'
    env = private_env(tmp_path / 'local.env', f'TELEGRAM_API_KEY=fake\nCHAT_ID=123\nXDG_STATE_HOME={state_root}\n')
    monkeypatch.setattr(service_setup, 'configured_services', lambda *_: [('local', env)])
    calls = []

    class Registry:
        def __init__(self, *args, **kwargs):
            pass

        def control(self):
            return {'maintenance': None}

    class Service:
        def __init__(self, *args, **kwargs):
            pass

        def preflight(self):
            if failure == 'preflight':
                raise TimeoutError

        def install(self):
            if failure == 'install':
                raise TimeoutError
            return {'active': True}

    def state_path(*args):
        assert os.environ.get('XDG_STATE_HOME') == str(state_root)
        return state_root / 'boot'

    def install(argv):
        calls.append((argv, os.environ.get('XDG_STATE_HOME')))
        return 0

    monkeypatch.setattr(boot_registry, 'Registry', Registry)
    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'b' * 64)
    monkeypatch.setattr(boot_registry, 'state_path', state_path)
    monkeypatch.setattr(boot_recovery, 'management', install)
    monkeypatch.setattr(service_setup, 'TelegramService', Service)
    original = dict(os.environ)
    assert service_setup.setup(tmp_path, experiment=True) == (42 if failure else 0)
    assert calls == [(['install', '--backend', 'auto'], str(state_root))]
    assert dict(os.environ) == original


def test_configured_roles_and_partial_routing_never_select_direct_fallback(tmp_path):
    root = tmp_path / 'config'
    env = private_env(
        root / 'ddos-telegram' / 'producer.env',
        'TELEGRAM_API_KEY=fake\nCHAT_ID=123\nDDOS_TELEGRAM_RELAY_URL=https://relay.example\n',
    )
    assert service_setup.configured_services(tmp_path, root) == [('producer', env)]
    with pytest.raises((ValueError, KeyError)):
        service_setup.telegram_arguments('producer', env)
    with pytest.raises(ValueError):
        service_setup.telegram_arguments('local', env)
    private_env(root / 'ddos-telegram' / 'local.env', 'TELEGRAM_API_KEY=fake\nCHAT_ID=123\n')
    with pytest.raises(ValueError):
        service_setup.configured_services(tmp_path, root)


def test_explicit_private_environment_is_identical_to_runtime_and_restored(tmp_path, monkeypatch):
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_URL', 'https://ambient.invalid')
    monkeypatch.setenv('TELEGRAM_API_KEY', 'ambient')
    env = private_env(tmp_path / 'local.env', 'TELEGRAM_API_KEY=private$literal\nCHAT_ID=123\n')
    original = dict(os.environ)
    arguments = service_setup.telegram_arguments('local', env)
    assert arguments[-2:] == ['--role', 'local']
    with service_setup.service_environment(env):
        assert os.environ['TELEGRAM_API_KEY'] == 'private$literal'
        assert 'DDOS_TELEGRAM_RELAY_URL' not in os.environ
    assert dict(os.environ) == original
    env.chmod(0o644)
    with pytest.raises((ValueError, OSError)):
        service_setup.telegram_arguments('local', env)
    assert env.stat().st_mode & 0o777 == 0o644


def test_routing_key_without_value_is_rejected_instead_of_discarded(tmp_path):
    private_env(tmp_path / '.env', 'TELEGRAM_API_KEY=fake\nCHAT_ID=123\nDDOS_TELEGRAM_RELAY_URL\n')
    with pytest.raises(ValueError):
        service_setup.configured_services(tmp_path, tmp_path / 'config')


def test_malformed_routing_line_cannot_disappear_into_local_mode(tmp_path):
    private_env(tmp_path / '.env', 'TELEGRAM_API_KEY=fake\nCHAT_ID=123\nDDOS_TELEGRAM_RELAY_URL="unterminated\n')
    with pytest.raises(ValueError, match='malformed'):
        service_setup.configured_services(tmp_path, tmp_path / 'config')


def test_provider_snapshot_is_pure_and_rejects_changed_private_input(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2')
    env = private_env(tmp_path / 'local.env', 'TELEGRAM_API_KEY=fake\nCHAT_ID=123\nCUDA_VISIBLE_DEVICES=9\n')
    original = dict(os.environ)
    values, manifest = service_setup.provider_snapshot(env)
    assert 'CUDA_VISIBLE_DEVICES' not in values
    restored = service_setup.load_provider_environment(env, base=original, expected_manifest=manifest)
    assert restored['CUDA_VISIBLE_DEVICES'] == '2'
    assert restored[service_setup.ENV_FILE_MARKER] == str(env)
    assert dict(os.environ) == original
    env.write_text('TELEGRAM_API_KEY=changed\nCHAT_ID=123\n')
    with pytest.raises(ValueError, match='provider changed'):
        service_setup.load_provider_environment(env, base=original, expected_manifest=manifest)


@pytest.fixture
def authority_provider(tmp_path):
    openssl = shutil.which('openssl')
    if openssl is None:
        pytest.skip('OpenSSL CLI is required for the local TLS configuration fixture')
    key, certificate = tmp_path / 'relay.key', tmp_path / 'relay.crt'
    subprocess.run(
        [
            openssl,
            'req',
            '-x509',
            '-newkey',
            'rsa:2048',
            '-nodes',
            '-keyout',
            str(key),
            '-out',
            str(certificate),
            '-subj',
            '/CN=localhost',
            '-days',
            '1',
        ],
        capture_output=True,
        check=True,
        timeout=15,
    )
    key.chmod(0o600)
    certificate.chmod(0o600)
    private_env(
        tmp_path / 'relay.json',
        json.dumps(
            {
                'bots': {'research': {'token_env': 'TELEGRAM_API_KEY', 'default_chat_id': '123'}},
                'producers': {'host-a': {'secret_env': 'RELAY_SECRET', 'destinations': {'research': ['123']}}},
            }
        ),
    )
    return private_env(
        tmp_path / 'authority.env',
        'TELEGRAM_API_KEY=fake\nCHAT_ID=123\nRELAY_SECRET='
        + 'x' * 32
        + '\n'
        f'XDG_STATE_HOME={tmp_path / "state"}\nDDOS_TELEGRAM_RELAY_LISTEN_HOST=127.0.0.1\n'
        'DDOS_TELEGRAM_RELAY_LISTEN_PORT=8443\n',
    )


def test_authority_validation_preserves_existing_relay_state_location_without_starting(authority_provider):
    arguments = service_setup.telegram_arguments('relay', authority_provider)
    state = arguments[arguments.index('--state-dir') + 1]
    assert state == str(authority_provider.parent / 'state' / 'relay')
    assert not Path(state).exists()


def test_encrypted_authority_key_fails_without_interactive_prompt(authority_provider):
    openssl = shutil.which('openssl')
    key = authority_provider.parent / 'relay.key'
    encrypted = key.with_name('encrypted.key')
    subprocess.run(
        [
            str(openssl),
            'pkey',
            '-in',
            str(key),
            '-aes-256-cbc',
            '-passout',
            'pass:fixture-only',
            '-out',
            str(encrypted),
        ],
        capture_output=True,
        check=True,
        timeout=10,
    )
    encrypted.chmod(0o600)
    encrypted.replace(key)
    result = subprocess.run(
        [
            sys.executable,
            '-m',
            'utils.service_setup',
            'run-telegram',
            '--role',
            'relay',
            '--env-file',
            str(authority_provider),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode != 0
    assert 'Enter PEM pass phrase' not in result.stderr


class UserManager:
    def __init__(self):
        self.calls: list[list[str]] = []
        self.unit: Path | None = None
        self.active = False
        self.start_allowed = True

    def __call__(self, argv: list[str], **kwargs: Any):
        self.calls.append(argv)
        code, output = 0, ''
        if argv[0] == 'loginctl':
            output = 'yes\n'
        elif '--property=Version' in argv:
            output = '257\n'
        elif '--property=MainPID' in argv:
            output = 'MainPID=42\nNRestarts=0\n'
        elif 'show' in argv:
            output = f'LoadState=loaded\nFragmentPath={self.unit}\n'
        elif 'is-enabled' in argv:
            output = 'enabled\n'
        elif 'is-active' in argv:
            code, output = (0, 'active\n') if self.active else (3, 'inactive\n')
        elif 'start' in argv:
            self.active = self.start_allowed
            code = 0 if self.start_allowed else 1
        return subprocess.CompletedProcess(argv, code, output, '')


def make_service(tmp_path: Path, manager: UserManager):
    repo = tmp_path / 'checkout with spaces'
    repo.mkdir()
    env = private_env(
        tmp_path / 'private' / 'local.env',
        f'TELEGRAM_API_KEY=secret-not-in-unit\nCHAT_ID=123\nXDG_STATE_HOME={tmp_path / "outbox"}\n',
    )
    service = service_setup.TelegramService(
        repo,
        tmp_path / 'state',
        'a' * 32,
        'b' * 64,
        python=sys.executable,
        runner=manager,
        home=tmp_path,
        platform='linux',
        bootstrap_python=sys.executable,
        role='local',
        env_file=env,
    )
    manager.unit = service.unit_path
    object.__setattr__(service, '_delivery_ready', lambda: True)
    return service


def test_owned_service_is_enabled_started_and_repeat_setup_does_not_restart(tmp_path):
    manager = UserManager()
    service = make_service(tmp_path, manager)
    assert service.install()['active'] is True
    assert sum('start' in call for call in manager.calls) == 1
    assert 'secret-not-in-unit' not in service.unit_path.read_text() + service.bootstrap_path.read_text()
    before = service.unit_path.read_bytes()
    service.install()
    assert service.unit_path.read_bytes() == before
    assert sum('start' in call for call in manager.calls) == 1
    assert not any('restart' in call for call in manager.calls)


@pytest.mark.parametrize('foreign', ['edited', 'symlink'])
def test_foreign_unit_is_preserved_without_start(tmp_path, foreign):
    manager = UserManager()
    service = make_service(tmp_path, manager)
    service.unit_path.parent.mkdir(parents=True)
    if foreign == 'edited':
        service.unit_path.write_text('foreign content\n')
    else:
        target = tmp_path / 'foreign.service'
        target.write_text('foreign content\n')
        service.unit_path.symlink_to(target)
    with pytest.raises(BackendError):
        service.install()
    assert service.unit_path.read_text() == 'foreign content\n'
    assert not any('start' in call or 'enable' in call for call in manager.calls)


def test_failed_service_start_preserves_inspectable_unit(tmp_path):
    manager = UserManager()
    manager.start_allowed = False
    service = make_service(tmp_path, manager)
    with pytest.raises(BackendError):
        service.install()
    assert service.unit_path.is_file()


def test_active_service_configuration_change_requires_planned_restart(tmp_path):
    manager = UserManager()
    service = make_service(tmp_path, manager)
    service.install()
    service.env_file.write_text('TELEGRAM_API_KEY=changed\nCHAT_ID=123\n')
    with pytest.raises(BackendError):
        service.install()
    assert sum('start' in call for call in manager.calls) == 1
    assert not any('restart' in call for call in manager.calls)


def test_service_without_delivery_lease_is_not_reported_ready(tmp_path, monkeypatch):
    manager = UserManager()
    service = make_service(tmp_path, manager)
    monkeypatch.setattr(service, '_delivery_ready', lambda: False)
    monkeypatch.setattr(service_setup, 'STARTUP_TIMEOUT', 0.1)
    with pytest.raises(BackendError, match='stable delivery lease'):
        service.install()
    assert service.unit_path.exists()


def test_service_restart_loop_is_not_reported_ready(tmp_path, monkeypatch):
    class RestartingManager(UserManager):
        restarts = 0

        def __call__(self, argv, **kwargs):
            result = super().__call__(argv, **kwargs)
            if '--property=MainPID' in argv:
                self.restarts += 1
                result.stdout = f'MainPID={42 + self.restarts}\nNRestarts={self.restarts}\n'
            return result

    service = make_service(tmp_path, RestartingManager())
    monkeypatch.setattr(service_setup, 'STARTUP_TIMEOUT', 0.2)
    with pytest.raises(BackendError, match='stable delivery lease'):
        service.install()


def test_delivery_readiness_requires_the_real_queue_service_lock(tmp_path):
    from utils import telegram_queue

    service = make_service(tmp_path, UserManager())
    with service_setup.service_environment(service.env_file):
        path, _ = telegram_queue.queue_paths('secret-not-in-unit', '123')
        assert service_setup.TelegramService._delivery_ready(service) is False
        with telegram_queue.locked(path + '.service.lock'):
            assert service_setup.TelegramService._delivery_ready(service) is True
        assert service_setup.TelegramService._delivery_ready(service) is False


def test_shared_home_foreign_host_guard_exits_before_private_environment_read(tmp_path):
    manager = UserManager()
    service = make_service(tmp_path, manager)
    machine = tmp_path / 'machine-id'
    machine.write_text('1' * 32)
    service.machine_id_path = machine
    assert service.host != hashlib.sha256(machine.read_bytes()).hexdigest()
    bootstrap = tmp_path / 'guard.py'
    bootstrap.write_text(service.bootstrap_text())
    service.env_file.unlink()
    result = subprocess.run([sys.executable, str(bootstrap)], capture_output=True, timeout=10)
    assert result.returncode == 0
    assert not service.state.exists()


@pytest.mark.parametrize('experiment', [True, False])
def test_make_launcher_preserves_argv_and_applies_routing_only_to_experiments(tmp_path, monkeypatch, experiment):
    monkeypatch.setattr(service_setup.sys, 'platform', 'linux')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2')
    monkeypatch.setenv('DDOS_DETECTOR_BOOT_RUN_ID', 'existing-scientific-run')
    repo = Path(__file__).resolve().parents[1]
    script = repo / ('main.py' if experiment else 'Scripts/memory_watcher.py')
    env = private_env(
        tmp_path / 'local.env',
        'TELEGRAM_API_KEY=private\nCHAT_ID=123\nCUDA_VISIBLE_DEVICES=7\nOMP_NUM_THREADS=99\n',
    )
    lookups = []

    def configured(*_):
        lookups.append(True)
        return [('local', env)]

    monkeypatch.setattr(service_setup, 'configured_services', configured)
    captured: dict[str, Any] = {}

    class Executed(Exception):
        pass

    def execute(python, arguments):
        captured.update(
            python=python,
            arguments=arguments,
            token=os.environ.get('TELEGRAM_API_KEY'),
            cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),
            run_id=os.environ.get('DDOS_DETECTOR_BOOT_RUN_ID'),
        )
        raise Executed

    monkeypatch.setattr(service_setup.os, 'execv', execute)
    with pytest.raises(Executed):
        service_setup.run_experiment([str(script), '--name=argument with spaces'])
    assert captured['python'] == sys.executable
    assert captured['arguments'] == [sys.executable, str(script), '--name=argument with spaces']
    assert bool(lookups) == experiment
    assert captured['cuda'] == '2'
    assert captured['run_id'] == 'existing-scientific-run'
    if experiment:
        assert captured['token'] == 'private'


@pytest.mark.skipif(os.name != 'posix' or shutil.which('make') is None, reason='POSIX Make fixture')
@pytest.mark.parametrize('failure', ['none', 'pip', 'setup'])
def test_dependencies_provision_after_install_and_propagate_failures(tmp_path, failure):
    repo = Path(__file__).resolve().parents[1]
    interpreter = tmp_path / 'fake python'
    log = tmp_path / 'commands.jsonl'
    interpreter.write_text(
        '#!/usr/bin/env python3\nimport json,sys\n'
        f'with open({str(log)!r}, "a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
        f'raise SystemExit(19 if ({failure!r} == "pip" and "pip" in sys.argv) or '
        f'({failure!r} == "setup" and "utils.service_setup" in sys.argv) else 0)\n'
    )
    interpreter.chmod(0o700)
    result = subprocess.run(
        ['make', '--no-print-directory', 'dependencies', f'PYTHON={interpreter}', f'VENV={tmp_path}'],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=20,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls[0][:3] == ['-m', 'pip', 'install']
    if failure == 'pip':
        assert len(calls) == 1
    else:
        assert [call[:2] for call in calls] == [
            ['-m', 'pip'],
            ['-m', 'utils.table_images'],
            ['-m', 'utils.service_setup'],
        ]
    assert (result.returncode == 0) == (failure == 'none')
    lines = (repo / 'Makefile').read_text().splitlines()
    assert sum(line.startswith('.PHONY:') for line in lines) == 1
    assert lines[-1].startswith('.PHONY:') and 'services-setup' in lines[-1].split()


def test_local_provider_cannot_clear_shared_intent(tmp_path, monkeypatch):
    """A missing producer file must not silently switch the Make launcher to local polling."""
    monkeypatch.setattr(service_setup.sys, 'platform', 'linux')
    monkeypatch.setenv('DDOS_TELEGRAM_CONTROL_MODE', 'shared')
    local = private_env(tmp_path / 'local.env', 'TELEGRAM_API_KEY=private\nCHAT_ID=123\n')
    monkeypatch.setattr(service_setup, 'configured_services', lambda *_: [('local', local)])
    script = Path(__file__).resolve().parents[1] / 'stacking.py'
    launched = []
    monkeypatch.setattr(service_setup.os, 'execv', lambda *args: launched.append(dict(os.environ)))
    assert service_setup.run_experiment([str(script)]) == 0
    assert len(launched) == 1 and launched[0]['DDOS_NOTIFICATIONS_DISABLED'] == '1'
    assert not set(launched[0]).intersection({'TELEGRAM_API_KEY', 'CHAT_ID', 'DDOS_TELEGRAM_CONTROL_MODE'})


def test_explicit_role_does_not_mask_portable_intent(tmp_path):
    """Keep unrelated checkout settings separate and refuse local polling with a shared seed."""
    config = tmp_path / 'config'
    local = private_env(config / 'ddos-telegram' / 'local.env', 'TELEGRAM_API_KEY=fake\nCHAT_ID=123\n')
    checkout = tmp_path / '.env'
    checkout.write_text('UNRELATED=example\n')
    checkout.chmod(0o644)
    assert service_setup.configured_services(tmp_path, config) == [('local', local)]
    checkout.write_text('DDOS_TELEGRAM_CONTROL_MODE=shared\n')
    with pytest.raises(ValueError, match='conflicting'):
        service_setup.configured_services(tmp_path, config)


@pytest.mark.parametrize('boot_result', [0, 2, 42])
def test_experiment_telegram_failure_still_installs_required_recovery(tmp_path, monkeypatch, capsys, boot_result):
    from utils import boot_registry, boot_recovery

    monkeypatch.setattr(sys, 'platform', 'linux')
    (tmp_path / 'config.yaml').write_text('telegram: {enabled: true}\n')
    monkeypatch.setattr(service_setup, '_boot_choice', lambda _: 'auto')
    calls = []

    class Registry:
        def __init__(self, *_):
            pass

        def control(self):
            return {'maintenance': False}

    def fail(*_):
        raise BackendError('private-token-not-for-output')

    monkeypatch.setattr(service_setup, 'configured_services', fail)
    monkeypatch.setattr(boot_registry, 'Registry', Registry)
    monkeypatch.setattr(boot_registry, 'host_identity', lambda: 'fixture')
    monkeypatch.setattr(boot_registry, 'bind_state_root', lambda *args, **kwargs: None)

    def install(args):
        calls.append(args)
        return boot_result

    monkeypatch.setattr(boot_recovery, 'management', install)
    result = service_setup.setup(tmp_path, experiment=True)
    assert result == (2 if boot_result else service_setup.NOTIFICATIONS_UNAVAILABLE)
    assert calls == [['install', '--backend', 'auto']]
    output = capsys.readouterr()
    assert 'private-token' not in output.err + output.out
    assert json.loads(output.err)['status'] == 'WARNING'


@pytest.mark.parametrize('problem', ['selection', 'provider', 'setup'])
def test_unavailable_run_isolated_without_masking_exec_failure(tmp_path, monkeypatch, capsys, problem):
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '4')
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_SECRET_FILE', 'private-test-marker')
    monkeypatch.setenv('TELEGRAM_API_KEY', 'private-test-marker')
    monkeypatch.setenv('CHAT_ID', '123')
    if problem == 'setup':
        monkeypatch.setenv('DDOS_NOTIFICATION_SETUP_FAILED', '1')

    def selection(*_):
        if problem == 'setup':
            pytest.fail('attempted to select a provider after failed preparation')
        if problem == 'selection':
            raise OSError('private-test-marker')
        return [('producer', tmp_path / 'missing')]

    monkeypatch.setattr(service_setup, 'configured_services', selection)
    script = Path(__file__).resolve().parents[1] / 'stacking.py'
    args = [str(script), '--process-name', 'sample run']
    before = dict(os.environ)
    calls = []

    def execute(python, argv):
        calls.append(argv)
        assert os.environ['DDOS_NOTIFICATIONS_DISABLED'] == '1'
        assert os.environ['CUDA_VISIBLE_DEVICES'] == '4'
        assert not any(k.startswith(('DDOS_TELEGRAM_', 'TELEGRAM_')) or k == 'CHAT_ID' for k in os.environ)
        raise OSError('scientific launch failed')

    monkeypatch.setattr(os, 'execv', execute)
    with pytest.raises(OSError, match='scientific launch failed'):
        service_setup.run_experiment(args)
    assert calls == [[sys.executable, *args]]
    assert dict(os.environ) == before
    output = capsys.readouterr()
    assert 'private-test-marker' not in output.err + output.out
    assert 'Scientific execution continues' in output.err


@pytest.mark.skipif(os.name != 'posix' or shutil.which('make') is None, reason='POSIX Make fixture')
@pytest.mark.parametrize(
    'detached,setup_result,scientific_result', [(False, 42, 0), (True, 42, 0), (False, 2, 0), (False, 42, 13)]
)
def test_make_experiment_isolates_optional_failure(tmp_path, detached, setup_result, scientific_result):
    repo = Path(__file__).resolve().parents[1]
    python = tmp_path / 'fixture python'
    marker = tmp_path / 'calls'
    logs = tmp_path / 'logs'
    (tmp_path / 'stacking.py').write_text(
        'import sys, os, json\n'
        'assert os.environ["DDOS_NOTIFICATION_SETUP_FAILED"] == "1"\n'
        'assert os.environ["XDG_STATE_HOME"] == "/tmp/state root"\n'
        'with open("calls", "a") as out: out.write(json.dumps(sys.argv)+"\\n")\n'
        'print("launch continues", flush=True)\n'
        f'sys.exit({scientific_result})\n'
    )
    python.write_text(
        '#!/usr/bin/env python3\nimport json,sys,os\n'
        'if sys.argv[2] in ("utils.detached", "utils.service_setup") and "prepare-experiment" not in sys.argv:\n'
        '    assert sys.argv[1] == "-m"\n'
        '    os.execv(sys.executable, [sys.executable, "-m", *sys.argv[2:]])\n'
        f'with open({str(marker)!r}, "a") as out: out.write(json.dumps(sys.argv[1:])+"\\n")\n'
        f'if "prepare-experiment" in sys.argv: os.write(3,b"/tmp/state root"); sys.exit({setup_result})\n'
    )
    python.chmod(0o700)
    result = subprocess.run(
        [
            'make',
            '--silent',
            '-f',
            str(repo / 'Makefile'),
            'stacking',
            f'PYTHON={python}',
            f'VENV={tmp_path}',
            f'LOG_DIR={logs}',
            'LOG_FILE=session.log',
            'CLEAR_CMD=true',
            'DETACH=True' if detached else 'DETACH=',
            'ARGS=--name "a b"',
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            'PYTHONPATH': str(repo),
            'PATH': str(Path(sys.executable).parent) + ':' + os.environ['PATH'],
        },
        capture_output=True,
        text=True,
        timeout=12,
    )
    calls = [json.loads(line) for line in marker.read_text().splitlines()]
    assert calls[2] == ['-m', 'utils.service_setup', 'prepare-experiment']
    if setup_result == 42:
        assert calls[3:] == [['./stacking.py', '--name', 'a b']]
        assert 'launch continues' in ((logs / 'session.log').read_text() if detached else result.stdout)
    else:
        assert len(calls) == 3
    assert (result.returncode == 0) == (setup_result == 42 and not scientific_result)
