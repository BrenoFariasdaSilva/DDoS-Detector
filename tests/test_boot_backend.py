"""Exercise real installer logic without touching account services or crontab."""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from utils.boot_backend import Backend


class Host:
    """A deterministic command boundary, not a substitute installer."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], str | None]] = []
        self.linger = True
        self.linger_allowed = True
        self.manager = True
        self.cron = True
        self.cron_allowed = True
        self.crontab = '# another project\n15 * * * * /bin/true\n'
        self.enabled = False
        self.enable_allowed = True
        self.race = False
        self.cron_reads = 0
        self.load_state = 'loaded'
        self.unit_fragment = ''

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((argv, kwargs.get('input')))
        status, output, error = 0, '', ''
        if argv[0] == 'loginctl':
            if 'show-user' in argv:
                output = 'yes\n' if self.linger else 'no\n'
            elif self.linger_allowed:
                self.linger = True
            else:
                status = 1
        elif argv[:2] == ['systemctl', 'is-active']:
            status, output = (0, 'active\n') if self.cron else (3, 'inactive\n')
        elif argv[:2] == ['systemctl', '--user']:
            if not self.manager:
                status, error = 1, 'Failed to connect to bus'
            elif 'show' in argv:
                if '--property=Version' in argv:
                    output = '257\n'
                else:
                    output = f'LoadState={self.load_state}\nFragmentPath={self.unit_fragment}\n'
            elif 'enable' in argv:
                self.enabled = self.enable_allowed
                status = 0 if self.enable_allowed else 1
            elif 'disable' in argv:
                self.enabled = False
            elif 'is-enabled' in argv:
                status, output = (0, 'enabled\n') if self.enabled else (1, 'disabled\n')
        elif argv == ['crontab', '-l']:
            self.cron_reads += 1
            if self.race and self.cron_reads == 2:
                self.crontab += '# concurrent edit\n'
            output = self.crontab
        elif argv == ['crontab', '-']:
            if self.cron_allowed:
                self.crontab = kwargs['input']
            else:
                status = 1
        else:
            raise AssertionError(f'unexpected command: {argv}')
        return subprocess.CompletedProcess(argv, status, output, error)


def installer(tmp_path: Path, host: Host, **kwargs: Any) -> Backend:
    if os.name == 'nt':
        pytest.skip('Linux installer fixtures require POSIX ownership and fcntl locks')
    (tmp_path / 'repo with spaces é $ %').mkdir(exist_ok=True)
    backend = Backend(
        tmp_path / 'repo with spaces é $ %',
        tmp_path / 'state',
        'test_scope',
        'machine_123',
        python=sys.executable,
        runner=host,
        home=tmp_path / 'home',
        platform='linux',
        **kwargs,
    )
    host.unit_fragment = str(backend.unit_path)
    return backend


def test_fresh_systemd_install_is_idempotent_and_never_starts_jobs(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    assert backend.ensure()['operational'] is True
    assert backend.ensure()['backend'] == 'systemd'
    assert backend.status()['operational'] is True
    assert backend.unit_path.read_text() == backend.unit_text()
    assert json.loads(backend.metadata.read_text())['backend'] == 'systemd'
    assert backend.unit_path.stat().st_mode & 0o777 == 0o600
    assert backend.state.stat().st_mode & 0o777 == 0o700
    assert not any('start' in argv or '--now' in argv or 'restart' in argv for argv, _ in host.calls)
    assert not any(argv[0] == 'crontab' for argv, _ in host.calls)
    assert backend.status()['boot_proven'] is False


def test_linger_is_enabled_only_during_install(tmp_path: Path) -> None:
    host = Host()
    host.linger = False
    backend = installer(tmp_path, host)
    assert backend.ensure('systemd')['operational']
    assert host.linger
    calls = [argv for argv, _ in host.calls if 'enable-linger' in argv]
    assert len(calls) == 1
    assert '--no-ask-password' in calls[0]
    assert not any('sudo' in argv for argv, _ in host.calls)
    host.linger = False
    host.calls.clear()
    assert not backend.status()['operational']
    assert not any('enable-linger' in argv for argv, _ in host.calls)


@pytest.mark.parametrize('failure', ['manager', 'linger'])
def test_fallback_cron_and_uninstall_preserve_unrelated_jobs(tmp_path: Path, failure: str) -> None:
    host = Host()
    if failure == 'manager':
        host.manager = False
    else:
        host.linger = host.linger_allowed = False
    original = host.crontab
    backend = installer(tmp_path, host)
    result = backend.ensure()
    assert result['backend'] == 'cron' and result['operational']
    assert host.crontab == original + backend.cron_text()
    assert backend.ensure()['operational']
    assert host.crontab.count(backend.cron_marker) == 1
    assert backend.status()['operational']
    assert backend.uninstall()['success']
    assert host.crontab == original
    assert backend.uninstall()['success']
    assert host.crontab == original


def test_failed_systemd_enable_rolls_back_before_cron(tmp_path: Path) -> None:
    host = Host()
    host.enable_allowed = False
    backend = installer(tmp_path, host)
    assert backend.ensure()['backend'] == 'cron'
    assert not backend.unit_path.exists()
    assert not host.enabled
    operations = [argv[3] for argv, _ in host.calls if argv[:2] == ['systemctl', '--user']]
    assert operations.index('disable') > operations.index('enable')


@pytest.mark.parametrize('mismatch', ['not-found', 'foreign-fragment', 'missing-fragment'])
def test_manager_must_load_exact_owned_unit_before_success(tmp_path: Path, mismatch: str) -> None:
    host = Host()
    backend = installer(tmp_path, host, config_home=tmp_path / 'custom-config')
    if mismatch == 'not-found':
        host.load_state = 'not-found'
    elif mismatch == 'foreign-fragment':
        host.unit_fragment = str(tmp_path / 'other.service')
    else:
        host.unit_fragment = ''
    result = backend.ensure()
    assert result['backend'] == 'cron' and result['operational']
    assert not backend.unit_path.exists() and not host.enabled
    assert backend.cron_marker in host.crontab
    assert not any('start' in argv or '--now' in argv for argv, _ in host.calls)


def test_status_rechecks_manager_loaded_fragment_without_starting_work(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    assert backend.ensure('systemd')['operational']
    host.unit_fragment = str(tmp_path / 'wrong.service')
    result = backend.status()
    assert result['backend'] == 'systemd' and result['installed'] and result['enabled']
    assert not result['operational'] and 'exact owned unit' in result['reason']


def test_existing_backend_never_switches_implicitly(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    assert backend.ensure()['backend'] == 'systemd'
    host.manager = False
    assert not backend.ensure()['operational']
    assert backend.cron_marker not in host.crontab
    assert not backend.ensure('cron')['operational']
    assert backend.cron_marker not in host.crontab


def test_status_separates_installed_enabled_and_operational(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    assert backend.ensure()['operational']
    host.manager = False
    result = backend.status()
    assert result['backend'] == 'systemd' and result['installed'] is True
    assert result['enabled'] is None and result['operational'] is False
    wants = backend.unit_path.parent / 'default.target.wants'
    wants.mkdir()
    (wants / backend.unit_name).symlink_to(backend.unit_path)
    result = backend.status()
    assert result['enabled'] is True and result['operational'] is False
    host.manager = True
    host.enabled = False
    result = backend.status()
    assert result['installed'] is True and result['enabled'] is False and result['operational'] is False


def test_cron_inactive_status_retains_installed_and_enabled_hook(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    assert backend.ensure('cron')['operational']
    host.cron = False
    result = backend.status()
    assert result['backend'] == 'cron' and result['installed'] is True and result['enabled'] is True
    assert result['operational'] is False
    assert not backend.ensure('cron')['operational']
    assert backend.cron_marker in host.crontab


def test_uninstall_systemd_preserves_linger_and_active_work(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    assert backend.ensure()['operational']
    host.calls.clear()
    assert backend.uninstall()['success']
    assert host.linger and not host.enabled
    assert not backend.unit_path.exists() and not backend.metadata.exists()
    assert not any('stop' in argv or 'terminate-user' in argv or 'disable-linger' in argv for argv, _ in host.calls)
    assert not any(argv[0] == 'crontab' for argv, _ in host.calls)


@pytest.mark.parametrize('failure', ['cron', 'cron_allowed'])
def test_no_backend_is_truthfully_blocked(tmp_path: Path, failure: str) -> None:
    host = Host()
    host.manager = False
    setattr(host, failure, False)
    backend = installer(tmp_path, host)
    result = backend.ensure()
    assert not result['operational']
    assert 'systemd:' in result['reason'] and 'cron:' in result['reason']
    assert not backend.unit_path.exists()


def test_crontab_concurrent_edit_is_detected_before_replacement(tmp_path: Path) -> None:
    host = Host()
    host.race = True
    backend = installer(tmp_path, host)
    result = backend.ensure('cron')
    assert not result['operational'] and 'concurrently' in result['reason']
    assert '# concurrent edit' in host.crontab
    assert not any(argv == ['crontab', '-'] for argv, _ in host.calls)


def test_other_host_hooks_and_unrelated_units_are_preserved(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    other = Backend(
        backend.repo,
        tmp_path / 'other-state',
        backend.scope,
        'another_host',
        runner=host,
        home=backend.home,
        platform='linux',
    )
    assert backend.unit_name != other.unit_name
    host.crontab += other.cron_text()
    original = host.crontab
    assert backend.ensure('cron')['operational']
    assert backend.uninstall()['success']
    assert host.crontab == original
    backend.unit_path.parent.mkdir(parents=True, exist_ok=True)
    unrelated = backend.unit_path.parent / 'unrelated.service'
    unrelated.write_text('unrelated')
    assert backend.ensure('systemd')['operational']
    assert backend.uninstall()['success']
    assert unrelated.read_text() == 'unrelated'


def test_partial_install_intent_reuses_same_backend(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    backend._private_directory(backend.state)
    backend._save('cron')
    assert backend.ensure()['backend'] == 'cron'
    assert not backend.unit_path.exists()
    assert not any(argv[0] == 'loginctl' for argv, _ in host.calls)


def test_owned_bootstrap_policy_updates_and_default_status_use_stored_generation(tmp_path: Path) -> None:
    host = Host()
    initial = installer(tmp_path, host, readiness_attempts=2, retry_seconds=1)
    assert initial.ensure('cron')['operational']
    first = initial.bootstrap_path.read_text()
    updated = installer(tmp_path, host, readiness_attempts=4, retry_seconds=7)
    assert updated.status()['operational']
    assert updated.bootstrap_path.read_text() == first
    assert updated.ensure()['operational']
    current = updated.bootstrap_path.read_text()
    assert current != first and "'readiness_attempts': 4" in current and "'retry_seconds': 7" in current
    record = json.loads(updated.metadata.read_text())
    assert record['bootstrap_sha256'] == hashlib.sha256(current.encode()).hexdigest()
    defaults = installer(tmp_path, host)
    assert defaults.status()['operational']
    assert defaults.bootstrap_path.read_text() == current
    assert defaults.ensure()['operational']
    assert defaults.bootstrap_path.read_text() == defaults.bootstrap_text()
    assert host.crontab.count(defaults.cron_marker) == 1
    assert not any('start' in argv or '--now' in argv for argv, _ in host.calls)


def test_modified_managed_cron_is_not_overwritten_or_removed(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    assert backend.ensure('cron')['operational']
    host.crontab = host.crontab.replace('bootstrap.py', 'custom_controller.py')
    modified = host.crontab
    assert not backend.ensure()['operational']
    assert not backend.uninstall()['success']
    assert host.crontab == modified


def test_explicit_configuration_root_and_invalid_relative_root(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host, config_home=tmp_path / 'config')
    assert backend.ensure()['operational']
    assert backend.unit_path.parent == tmp_path / 'config' / 'systemd' / 'user'
    with pytest.raises(ValueError, match='absolute'):
        installer(tmp_path, host, config_home=Path('relative'))


def test_foreign_or_corrupt_state_and_modified_unit_fail_closed(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    assert backend.ensure()['operational']
    backend.unit_path.write_text('[Service]\nExecStart=/bin/false\n')
    assert not backend.ensure()['operational']
    assert not backend.uninstall()['success']
    assert backend.unit_path.exists()
    backend.metadata.write_text('{broken')
    assert not backend.ensure()['operational']
    backend.metadata.write_text(json.dumps({**backend._identity(), 'host': 'foreign', 'backend': 'systemd'}))
    assert not backend.ensure()['operational']


def test_unit_and_cron_escape_paths_and_preserve_exact_arguments(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    backend.home = tmp_path / 'home $ %'
    text = backend.unit_text()
    assert 'WantedBy=default.target' in text
    assert 'Type=simple' in text and 'Restart=on-failure' in text and 'Restart=always' not in text
    assert '$$' in text and '%%' in text
    assert 'KillMode=mixed' in text
    cron = backend.cron_text()
    assert cron.count('@reboot') == 1 and '%' not in cron
    assert '--host' in backend.bootstrap_text() and '--scope' in backend.bootstrap_text()
    assert '--state' in backend.bootstrap_text()
    assert 'WorkingDirectory=/' in text and str(backend.repo) not in text
    assert 'cd ' not in cron and str(backend.repo) not in cron


@pytest.mark.skipif(os.name == 'nt', reason='generated cron and bootstrap require POSIX shell and ownership')
def test_real_generated_cron_command_preserves_shell_metacharacters(tmp_path: Path) -> None:
    host = Host()
    repo = tmp_path / 'repo é \\%\'"$`$(touch injected)`'
    (repo / 'utils').mkdir(parents=True)
    (repo / 'utils' / '__init__.py').write_text('')
    (repo / 'utils' / 'boot_recovery.py').write_text(
        'import json, os, sys\nprint(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd()}))\n'
    )
    machine_path = tmp_path / 'machine-id'
    machine_path.write_text('1' * 32)
    machine = hashlib.sha256(('1' * 32).encode()).hexdigest()
    scope = hashlib.sha256(f'{machine}\0{os.getuid()}\0{repo}'.encode()).hexdigest()[:32]
    backend = Backend(
        repo,
        tmp_path / 'state',
        scope,
        machine,
        runner=host,
        home=tmp_path / 'home',
        platform='linux',
        machine_id_path=machine_path,
        bootstrap_python=sys.executable,
    )
    assert backend.ensure('cron')['operational']
    command = backend.cron_text().splitlines()[1].removeprefix('@reboot ')
    result = subprocess.run(['/bin/sh', '-c', command], text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    observed = json.loads((backend.state / 'backend.log').read_text().splitlines()[-1])
    assert observed == {'argv': backend.argv[3:], 'cwd': str(repo)}
    assert not (repo / 'injected').exists() and not (tmp_path / 'injected').exists()


def guarded_backend(tmp_path: Path, **kwargs: Any) -> Backend:
    if os.name == 'nt':
        pytest.skip('Linux bootstrap fixtures require POSIX ownership, signals and fcntl locks')
    repo = tmp_path / 'repo'
    repo.mkdir()
    machine_path = tmp_path / 'machine-id'
    machine_path.write_text('2' * 32)
    machine = hashlib.sha256(('2' * 32).encode()).hexdigest()
    scope = hashlib.sha256(f'{machine}\0{os.getuid()}\0{repo}'.encode()).hexdigest()[:32]
    backend = Backend(
        repo,
        tmp_path / 'state',
        scope,
        machine,
        runner=Host(),
        home=tmp_path / 'home',
        platform='linux',
        machine_id_path=machine_path,
        bootstrap_python=sys.executable,
        readiness_attempts=2,
        retry_seconds=1,
        **kwargs,
    )
    assert backend.ensure('cron')['operational']
    return backend


def publish_dummy(repo: Path, source: str = 'print("controller started")\n') -> None:
    (repo / 'utils').mkdir(exist_ok=True)
    (repo / 'utils' / '__init__.py').write_text('')
    (repo / 'utils' / 'boot_recovery.py').write_text(source)


@pytest.mark.parametrize('dependency', ['module', 'repository', 'interpreter'])
@pytest.mark.skipif(os.name == 'nt', reason='Linux bootstrap prerequisites use POSIX executable symlinks')
def test_dispatcher_retries_delayed_prerequisites_before_start(tmp_path: Path, dependency: str) -> None:
    interpreter = tmp_path / 'python'
    interpreter.symlink_to(sys.executable)
    backend = guarded_backend(tmp_path, python=str(interpreter))
    parked = tmp_path / 'parked'
    if dependency == 'repository':
        publish_dummy(backend.repo)
        backend.repo.rename(parked)
    elif dependency == 'interpreter':
        publish_dummy(backend.repo)
        interpreter.unlink()

    def ready() -> None:
        if dependency == 'module':
            publish_dummy(backend.repo)
        elif dependency == 'repository':
            parked.rename(backend.repo)
        else:
            interpreter.symlink_to(sys.executable)

    observed = threading.Event()

    def restore_after_deferral() -> None:
        deadline = time.monotonic() + 3
        log = backend.state / 'backend.log'
        while time.monotonic() < deadline:
            if log.exists() and 'readiness attempt' in log.read_text():
                observed.set()
                ready()
                return
            time.sleep(0.01)

    restorer = threading.Thread(target=restore_after_deferral)
    restorer.start()
    try:
        result = subprocess.run(
            [sys.executable, str(backend.bootstrap_path)], capture_output=True, text=True, timeout=5, check=False
        )
    finally:
        restorer.join()
    assert observed.is_set()
    assert result.returncode == 0, result.stderr
    logs = (backend.state / 'backend.log').read_text()
    assert 'readiness attempt 1/2' in logs and logs.count('controller started') == 1


def test_dispatcher_exhaustion_and_signal_do_not_launch_controller(tmp_path: Path) -> None:
    backend = guarded_backend(tmp_path)
    result = subprocess.run(
        [sys.executable, str(backend.bootstrap_path)], capture_output=True, text=True, timeout=4, check=False
    )
    assert result.returncode == 75
    logs = (backend.state / 'backend.log').read_text()
    assert logs.count('readiness attempt') == 2 and 'readiness exhausted' in logs
    (backend.state / 'backend.log').unlink()
    with subprocess.Popen(
        [sys.executable, str(backend.bootstrap_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as child:
        deadline = time.monotonic() + 2
        log = backend.state / 'backend.log'
        while time.monotonic() < deadline:
            if log.exists() and 'readiness attempt' in log.read_text():
                break
            time.sleep(0.01)
        child.terminate()
        child.communicate(timeout=4)
        assert child.returncode == 143
    assert 'controller started' not in (backend.state / 'backend.log').read_text()


@pytest.mark.parametrize('mismatch', ['host', 'account', 'scope'])
def test_dispatcher_guard_precedes_waiting_logging_and_import(tmp_path: Path, mismatch: str) -> None:
    backend = guarded_backend(tmp_path)
    text = backend.bootstrap_text()
    if mismatch == 'host':
        backend.machine_id_path.write_text('3' * 32)
    elif mismatch == 'account':
        text = text.replace(f"'uid': {os.getuid()}", f"'uid': {os.getuid() + 1}")
    else:
        text = text.replace(f"'scope': '{backend.scope}'", "'scope': 'foreign'")
    backend.bootstrap_path.write_text(text)
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, str(backend.bootstrap_path)], capture_output=True, text=True, timeout=2, check=False
    )
    assert result.returncode == 0 and time.monotonic() - started < 1
    assert not (backend.state / 'backend.log').exists()


def test_dispatcher_rotates_controller_output_and_preserves_exit_status(tmp_path: Path) -> None:
    backend = guarded_backend(tmp_path)
    publish_dummy(backend.repo, 'import sys\nfor _ in range(3000): print("x" * 1000)\nsys.exit(7)\n')
    result = subprocess.run(
        [sys.executable, str(backend.bootstrap_path)], capture_output=True, text=True, timeout=5, check=False
    )
    assert result.returncode == 7
    logs = list(backend.state.glob('backend.log*'))
    assert len(logs) == 2
    assert all(path.stat().st_size <= 1024 * 1024 + 65536 for path in logs)


@pytest.mark.parametrize('platform', ['darwin', 'win32'])
def test_unsupported_platform_performs_no_discovery_or_mutation(tmp_path: Path, platform: str) -> None:
    host = Host()
    backend = Backend(tmp_path, tmp_path / 'state', 'scope', 'host', runner=host, platform=platform)
    assert not backend.ensure()['operational']
    assert not backend.status()['operational']
    assert not backend.uninstall()['operational']
    assert not host.calls and not backend.state.exists()


@pytest.mark.parametrize('value', ['bad\npath', 'bad\tpath', 'bad\x00path'])
def test_control_characters_are_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(ValueError, match='control'):
        Backend(tmp_path / value, tmp_path / 'state', 'scope', 'host')


def test_missing_interpreter_blocks_without_installing(tmp_path: Path) -> None:
    host = Host()
    backend = installer(tmp_path, host)
    backend.python = str(tmp_path / 'missing-python')
    assert not backend.ensure()['operational']
    assert not host.calls and not backend.state.exists()


def test_no_crontab_and_unavailable_commands(tmp_path: Path) -> None:
    host = Host()

    def no_crontab(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if argv == ['crontab', '-l'] and not host.crontab:
            return subprocess.CompletedProcess(argv, 1, '', 'no crontab for test')
        return host(argv, **kwargs)

    host.crontab = ''
    backend = installer(tmp_path, host)
    backend.runner = no_crontab
    assert backend.ensure('cron')['operational']
    assert backend.uninstall()['success']
    assert host.crontab == ''

    def unavailable(argv: list[str], **kwargs: Any) -> Any:
        raise FileNotFoundError(argv[0])

    backend.runner = unavailable
    assert not backend.ensure()['operational']
    assert 'unavailable' in backend.ensure()['reason']
