"""Install a user-owned, host-scoped no-login recovery backend.

Installation never starts the controller. The controller validates its host and
installation arguments before reading jobs; shared-home startup hooks are inert
on other hosts. Crontab has no compare-and-swap API: rereads detect concurrent
edits except an unavoidable race inside the final crontab replacement.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from typing import Any


class BackendError(RuntimeError):
    """A safe installation or ownership check failed."""


def _text(value: object) -> str:
    result = str(value)
    if any(ord(character) < 32 or ord(character) == 127 for character in result):
        raise ValueError('backend paths and identities cannot contain control characters')
    return result


def _unit_quote(value: str, *, command: bool = False) -> str:
    value = _text(value).replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%')
    if command:
        value = value.replace('$', '$$')
    return '"' + value + '"'


def _cron_quote(value: str) -> str:
    # Avoid cron's percent-to-stdin grammar even next to literal backslashes.
    return '"$(printf \'\\045\')"'.join(shlex.quote(part) for part in value.split('%'))


def _bootstrap_main(config: dict) -> int:
    """Run from a private durable copy using only the system Python library."""
    import hashlib
    import logging
    from logging.handlers import RotatingFileHandler
    import os
    from pathlib import Path
    import signal
    import stat
    import subprocess
    import threading

    try:
        machine = Path(config['machine_id_path']).read_text(encoding='ascii').strip()
        if len(machine) != 32 or any(character not in '0123456789abcdefABCDEF' for character in machine):
            return 2
        host = hashlib.sha256(machine.encode('ascii')).hexdigest()
        repo = Path(config['repo'])
        scope = hashlib.sha256(f'{host}\0{os.getuid()}\0{repo}'.encode()).hexdigest()[:32]
        if machine == '0' * 32 or host != config['host'] or os.getuid() != config['uid'] or scope != config['scope']:
            return 0  # Shared-home hooks are deliberately inert on another host/account.
        state = Path(config['state'])
        info = state.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return 2
    except (OSError, ValueError):
        return 2

    class PrivateLog(RotatingFileHandler):
        def _open(self):
            descriptor = os.open(self.baseFilename, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                os.close(descriptor)
                raise ValueError('unsafe bootstrap log')
            return os.fdopen(descriptor, 'a', encoding='utf-8')

    logger = logging.getLogger('boot-bootstrap')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = PrivateLog(state / 'backend.log', maxBytes=1024 * 1024, backupCount=1, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(handler)
    stopped = threading.Event()
    child = None

    def stop(signum, _frame):
        stopped.set()
        if child is not None and child.poll() is None:
            try:
                child.send_signal(signum)
            except ProcessLookupError:
                pass

    previous = {signum: signal.signal(signum, stop) for signum in (signal.SIGTERM, signal.SIGINT)}
    try:
        for attempt in range(config['readiness_attempts']):
            module = repo / 'utils' / 'boot_recovery.py'
            try:
                ready = (
                    repo.is_dir()
                    and repo.resolve() == repo
                    and stat.S_ISREG(module.lstat().st_mode)
                    and Path(config['argv'][0]).is_file()
                    and os.access(config['argv'][0], os.X_OK)
                )
            except OSError:
                ready = False
            if stopped.is_set():
                return 143
            if ready:
                break
            logger.warning(
                'bootstrap prerequisites unavailable; readiness attempt %s/%s',
                attempt + 1,
                config['readiness_attempts'],
            )
            if attempt + 1 == config['readiness_attempts']:
                logger.error('bootstrap readiness exhausted; restore repository/interpreter then resume explicitly')
                return 75
            if stopped.wait(config['retry_seconds']):
                return 143
        child = subprocess.Popen(
            config['argv'],
            cwd=repo,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
        )
        try:
            if stopped.is_set():
                child.terminate()
            assert child.stdout is not None
            # Read bounded pieces even if a damaged controller emits an unterminated line.
            while block := child.stdout.readline(65536):
                logger.info('%s', block.rstrip('\n'))
            status = child.wait()
            return status if status >= 0 else 128 - status
        finally:
            if child.stdout is not None:
                child.stdout.close()
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    finally:
        for signum, original in previous.items():
            signal.signal(signum, original)
        logger.removeHandler(handler)
        handler.close()


class Backend:
    """Manage only this account, host and installation's boot integration."""

    def __init__(
        self,
        repo: Path,
        state: Path,
        scope: str,
        host: str,
        python: str = sys.executable,
        runner: Callable[..., Any] = subprocess.run,
        *,
        home: Path | None = None,
        config_home: Path | None = None,
        platform: str = sys.platform,
        readiness_attempts: int = 12,
        retry_seconds: float = 30.0,
        bootstrap_python: str = '/usr/bin/python3',
        machine_id_path: Path = Path('/etc/machine-id'),
    ) -> None:
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', scope):
            raise ValueError('invalid recovery scope')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', host):
            raise ValueError('invalid recovery host')
        self.repo = Path(_text(repo)).absolute()
        self.state = Path(_text(state)).absolute()
        self.home = Path(_text(home if home is not None else Path.home())).absolute()
        self.python = _text(python)
        if not Path(self.python).is_absolute():
            raise ValueError('backend interpreter must be absolute')
        self.scope, self.host = scope, host
        self.uid = os.getuid() if hasattr(os, 'getuid') else -1
        suffix = hashlib.sha256(f'{self.uid}:{host}:{scope}'.encode()).hexdigest()[:24]
        self.unit_name = f'ddos-recovery-{suffix}.service'
        default_config = os.environ.get('XDG_CONFIG_HOME') if home is None else None
        config_root = Path(_text(config_home if config_home is not None else default_config or self.home / '.config'))
        if not config_root.is_absolute():
            raise ValueError('backend configuration directory must be absolute')
        self.unit_path = config_root / 'systemd' / 'user' / self.unit_name
        self.cron_marker = f'# ddos-detector boot recovery {suffix}'
        self.metadata = self.state / 'backend.json'
        self.bootstrap_path = self.state / 'bootstrap.py'
        self.bootstrap_python = _text(bootstrap_python)
        if not Path(self.bootstrap_python).is_absolute():
            raise ValueError('bootstrap interpreter must be absolute')
        if type(readiness_attempts) is not int or not 1 <= readiness_attempts <= 100:
            raise ValueError('bootstrap readiness attempts must be an integer between 1 and 100')
        if (
            isinstance(retry_seconds, bool)
            or not isinstance(retry_seconds, (int, float))
            or not math.isfinite(retry_seconds)
            or not 1 <= retry_seconds <= 3600
        ):
            raise ValueError('bootstrap retry seconds must be between 1 and 3600')
        self.readiness_attempts, self.retry_seconds = readiness_attempts, retry_seconds
        self.machine_id_path = Path(_text(machine_id_path)).absolute()
        self.runner, self.platform = runner, platform

    @property
    def argv(self) -> list[str]:
        """Return structured controller arguments shared by both backends."""
        return [
            self.python,
            '-m',
            'utils.boot_recovery',
            'daemon',
            '--scope',
            self.scope,
            '--host',
            self.host,
            '--repo',
            str(self.repo),
            '--state',
            str(self.state),
        ]

    def unit_text(self) -> str:
        """Render an escaped user unit with bounded manager restarts."""
        command = [
            '/usr/bin/env',
            '-i',
            f'HOME={self.home}',
            'PATH=/usr/bin:/bin',
            'PYTHONUNBUFFERED=1',
            self.bootstrap_python,
            str(self.bootstrap_path),
        ]
        return (
            f'# {self.cron_marker[2:]}\n'
            '[Unit]\nDescription=DDoS experiment boot recovery\n'
            'StartLimitIntervalSec=300\nStartLimitBurst=3\n\n'
            '[Service]\nType=simple\n'
            'WorkingDirectory=/\n'
            f'ExecStart={" ".join(_unit_quote(value, command=True) for value in command)}\n'
            'Restart=on-failure\nRestartSec=15\nKillMode=mixed\nTimeoutStopSec=30\n'
            'UMask=0077\nStandardOutput=journal\nStandardError=journal\n\n'
            '[Install]\nWantedBy=default.target\n'
        )

    def cron_text(self) -> str:
        """Render one marked cron block, preserving literal percent signs."""
        command = [
            '/usr/bin/env',
            '-i',
            f'HOME={self.home}',
            'PATH=/usr/bin:/bin',
            'PYTHONUNBUFFERED=1',
            self.bootstrap_python,
            str(self.bootstrap_path),
        ]
        shell = f'exec {" ".join(_cron_quote(value) for value in command)}'
        return self.cron_marker + '\n@reboot ' + shell + '\n'

    def bootstrap_text(self) -> str:
        """Freeze the host guard and bounded bootstrap independently of repo mounts."""
        config = {
            'host': self.host,
            'uid': self.uid,
            'scope': self.scope,
            'repo': str(self.repo),
            'state': str(self.state),
            'argv': self.argv,
            'machine_id_path': str(self.machine_id_path),
            'readiness_attempts': self.readiness_attempts,
            'retry_seconds': self.retry_seconds,
        }
        return (
            'from __future__ import annotations\n\n'
            + inspect.getsource(_bootstrap_main)
            + f'\nraise SystemExit(_bootstrap_main({config!r}))\n'
        )

    def _owned_bootstrap(self, record: dict[str, Any]) -> bool:
        if not self.bootstrap_path.exists() and not self.bootstrap_path.is_symlink():
            return False
        info = self.bootstrap_path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != self.uid or info.st_mode & 0o077:
            raise BackendError('unsafe bootstrap dispatcher')
        text = self.bootstrap_path.read_text(encoding='utf-8')
        if text != self.bootstrap_text() and hashlib.sha256(text.encode()).hexdigest() != record.get(
            'bootstrap_sha256'
        ):
            raise BackendError('bootstrap dispatcher changed; inspect before replacing')
        return True

    def _install_bootstrap(self, record: dict[str, Any]) -> None:
        if self._owned_bootstrap(record) and self.bootstrap_path.read_text(encoding='utf-8') == self.bootstrap_text():
            return
        self._atomic_text(self.bootstrap_path, self.bootstrap_text())

    def _run(self, argv: list[str], *, input: str | None = None) -> Any:
        try:
            return self.runner(
                argv,
                input=input,
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
                env={**os.environ, 'LC_ALL': 'C', 'SYSTEMD_PAGER': 'cat'},
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise BackendError(f'{argv[0]} unavailable or timed out') from error

    def _systemctl(self, *args: str) -> Any:
        return self._run(['systemctl', '--user', '--no-ask-password', *args])

    @staticmethod
    def _private_directory(path: Path) -> None:
        path.mkdir(parents=True, mode=0o700, exist_ok=True)
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise BackendError('recovery state must be an owned private directory')

    @contextmanager
    def _lock(self, path: Path, *, blocking: bool = True) -> Iterator[None]:
        import fcntl

        self._private_directory(path.parent)
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, 'a+b') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != self.uid or info.st_mode & 0o077:
                raise BackendError('unsafe backend lock')
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _identity(self) -> dict[str, Any]:
        return {'schema': 1, 'repo': str(self.repo), 'scope': self.scope, 'host': self.host, 'uid': self.uid}

    def _read_metadata(self) -> dict[str, Any]:
        if not self.metadata.exists() and not self.metadata.is_symlink():
            return {}
        info = self.metadata.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != self.uid or info.st_mode & 0o077:
            raise BackendError('unsafe backend metadata')
        try:
            record = json.loads(self.metadata.read_text())
        except (ValueError, OSError) as error:
            raise BackendError('invalid backend metadata; inspect before repairing') from error
        if not isinstance(record, dict) or any(record.get(key) != value for key, value in self._identity().items()):
            raise BackendError('backend belongs to another host, account or installation')
        if record.get('backend') not in {'systemd', 'cron'}:
            raise BackendError('unknown installed backend')
        return record

    @staticmethod
    def _atomic_text(path: Path, value: str) -> None:
        if path.is_symlink():
            raise BackendError('refusing to replace a symbolic link')
        descriptor, name = tempfile.mkstemp(prefix='.recovery-', dir=path.parent)
        staged = Path(name)
        try:
            with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
                stream.write(value)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            staged.unlink(missing_ok=True)

    def _save(self, backend: str) -> None:
        record = {
            **self._identity(),
            'backend': backend,
            'bootstrap_sha256': hashlib.sha256(self.bootstrap_text().encode()).hexdigest(),
        }
        self._atomic_text(self.metadata, json.dumps(record, sort_keys=True))

    def _systemd_capability(self, *, enable_linger: bool = False) -> None:
        linger = self._run(['loginctl', 'show-user', str(self.uid), '--property=Linger', '--value'])
        if linger.returncode != 0 or linger.stdout.strip() != 'yes':
            if not enable_linger:
                raise BackendError('user lingering is not verified; install may enable it without sudo')
            enabled = self._run(['loginctl', '--no-ask-password', 'enable-linger', str(self.uid)])
            linger = self._run(['loginctl', 'show-user', str(self.uid), '--property=Linger', '--value'])
            if enabled.returncode != 0 or linger.returncode != 0 or linger.stdout.strip() != 'yes':
                raise BackendError('lingering denied; ask the administrator or use user cron')
        manager = self._systemctl('show', '--property=Version', '--value')
        if manager.returncode != 0 or not manager.stdout.strip():
            raise BackendError('user systemd manager unavailable; check the user bus or use cron')

    def _crontab(self) -> str:
        result = self._run(['crontab', '-l'])
        if result.returncode == 0:
            return result.stdout
        if result.returncode == 1 and 'no crontab for' in result.stderr.lower():
            return ''
        raise BackendError('user crontab cannot be read; check account cron policy')

    def _cron_capability(self) -> None:
        active = False
        for service in ('cron', 'crond'):
            result = self._run(['systemctl', 'is-active', service])
            active = active or (result.returncode == 0 and result.stdout.strip() == 'active')
        if not active:
            raise BackendError('no active system cron service verified')

    def _without_managed_cron(self, text: str) -> str:
        lines = text.splitlines(keepends=True)
        output: list[str] = []
        index = 0
        while index < len(lines):
            line = lines[index]
            if line.rstrip('\r\n') == self.cron_marker:
                expected = self.cron_text().splitlines()[1]
                if index + 1 >= len(lines) or lines[index + 1].rstrip('\r\n') != expected:
                    raise BackendError('damaged managed cron block; inspect before repairing')
                index += 2
            else:
                output.append(line)
                index += 1
        return ''.join(output)

    def _edit_cron(self, *, remove: bool = False) -> None:
        common_lock = self.home / '.local' / 'state' / 'ddos-detector' / 'crontab.lock'
        with self._lock(common_lock):
            before = self._crontab()
            unrelated = self._without_managed_cron(before)
            updated = unrelated if remove else unrelated + ('\n' if unrelated and not unrelated.endswith('\n') else '')
            if not remove:
                updated += self.cron_text()
            if updated == before:
                return
            if self._crontab() != before:
                raise BackendError('crontab changed concurrently; retry after the other editor finishes')
            result = self._run(['crontab', '-'], input=updated)
            if result.returncode != 0:
                raise BackendError('user crontab installation rejected')
            if self._crontab() != updated:
                raise BackendError('crontab verification conflict; inspect manually before retrying')

    def _owned_unit(self) -> bool:
        if not self.unit_path.exists() and not self.unit_path.is_symlink():
            return False
        info = self.unit_path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != self.uid:
            raise BackendError('unsafe or foreign recovery unit')
        if self.unit_path.read_text(encoding='utf-8') != self.unit_text():
            raise BackendError('recovery unit differs from this installation; inspect before replacing')
        return True

    def _install_systemd(self) -> None:
        self._systemd_capability(enable_linger=True)
        self.unit_path.parent.mkdir(parents=True, exist_ok=True)
        if self.unit_path.parent.is_symlink() or self.unit_path.parent.stat().st_uid != self.uid:
            raise BackendError('unsafe user systemd directory')
        if not self._owned_unit():
            self._atomic_text(self.unit_path, self.unit_text())
        if self._systemctl('daemon-reload').returncode != 0:
            raise BackendError('user systemd daemon-reload failed')
        if self._systemctl('enable', self.unit_name).returncode != 0:
            raise BackendError('user systemd enable failed')
        enabled = self._systemctl('is-enabled', self.unit_name)
        if enabled.returncode != 0 or enabled.stdout.strip() != 'enabled':
            raise BackendError('user systemd durable enablement not verified')
        self._verify_loaded_unit()

    def _verify_loaded_unit(self) -> None:
        result = self._systemctl('show', self.unit_name, '--property=LoadState', '--property=FragmentPath')
        properties = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        fragment = properties.get('FragmentPath', '')
        if (
            result.returncode != 0
            or properties.get('LoadState') != 'loaded'
            or not Path(fragment).is_absolute()
            or Path(fragment).resolve() != self.unit_path.resolve()
        ):
            raise BackendError('user manager did not load the exact owned unit; verify its configuration search path')

    def _remove_systemd(self) -> None:
        if not self._owned_unit():
            return
        if self._systemctl('disable', self.unit_name).returncode != 0:
            raise BackendError('cannot disable owned user unit; integration preserved for inspection')
        self.unit_path.unlink()
        if self._systemctl('daemon-reload').returncode != 0:
            raise BackendError('unit removed but user manager reload failed; retry uninstall')

    def ensure(self, choice: str = 'auto') -> dict[str, Any]:
        """Install or verify one backend; never switch an existing backend implicitly."""
        if choice not in {'auto', 'systemd', 'cron'}:
            raise ValueError('backend must be auto, systemd or cron')
        if self.platform != 'linux':
            return self._result(None, False, 'boot recovery requires Linux')
        if not self.repo.is_dir() or not Path(self.python).is_file() or not os.access(self.python, os.X_OK):
            return self._result(None, False, 'repository or executable interpreter is unavailable')
        if not Path(self.bootstrap_python).is_file() or not os.access(self.bootstrap_python, os.X_OK):
            return self._result(None, False, 'system bootstrap Python is unavailable; install the OS python3 package')
        try:
            with self._lock(self.state / 'backend.lock'):
                record = self._read_metadata()
                installed = record.get('backend')
                if installed and choice not in {'auto', installed}:
                    raise BackendError('backend switch requires deliberate uninstall then enable')
                self._install_bootstrap(record)
                choices = [installed] if installed else ['systemd', 'cron'] if choice == 'auto' else [choice]
                reasons = []
                for backend in choices:
                    try:
                        # Durable intent prevents a crash between hook installation and
                        # metadata publication from selecting a second backend later.
                        self._save(backend)
                        if backend == 'systemd':
                            self._install_systemd()
                        else:
                            self._cron_capability()
                            self._edit_cron()
                        self._save(backend)
                        return self._result(backend, True, 'enabled for next boot; no-login boot unproven')
                    except BackendError as error:
                        reasons.append(f'{backend}: {error}')
                        if backend == 'systemd' and not installed:
                            self._remove_systemd()
                            self.metadata.unlink(missing_ok=True)
                return self._result(installed, False, '; '.join(reasons))
        except (BackendError, OSError) as error:
            return self._result(None, False, str(error))

    def status(self) -> dict[str, Any]:
        """Inspect capabilities and integration without installation or job startup."""
        if self.platform != 'linux':
            return self._result(None, False, 'boot recovery requires Linux')
        backend = None
        installed = False
        enabled: bool | None = None
        try:
            record = self._read_metadata()
            backend = record.get('backend')
            if not backend:
                return self._result(None, False, 'not installed')
            if backend == 'systemd':
                installed = self._owned_unit()
                if not installed:
                    raise BackendError('owned unit missing')
                wants = self.unit_path.parent / 'default.target.wants' / self.unit_name
                if wants.is_symlink() and wants.resolve() == self.unit_path.resolve():
                    enabled = True
                self._systemd_capability()
                result = self._systemctl('is-enabled', self.unit_name)
                enabled = result.returncode == 0 and result.stdout.strip() == 'enabled'
                if not enabled:
                    raise BackendError('owned user unit is not enabled')
                self._verify_loaded_unit()
            else:
                text = self._crontab()
                installed = enabled = text.count(self.cron_text()) == 1
                if not installed:
                    raise BackendError('exact managed cron block not verified')
                self._cron_capability()
            if not self._owned_bootstrap(record):
                raise BackendError('bootstrap dispatcher missing')
            return self._result(backend, True, 'enabled; actual no-login boot execution unproven')
        except (BackendError, OSError) as error:
            return self._result(backend, False, str(error), installed=installed, enabled=enabled)

    def uninstall(self) -> dict[str, Any]:
        """Remove only owned hooks, preserving jobs, history, active work and linger."""
        if self.platform != 'linux':
            return self._result(None, False, 'boot recovery requires Linux')
        try:
            with self._lock(self.state / 'backend.lock'):
                record = self._read_metadata()
                owned_bootstrap = self._owned_bootstrap(record)
                self._remove_systemd()
                if record.get('backend') == 'cron':
                    self._edit_cron(remove=True)
                if owned_bootstrap:
                    self.bootstrap_path.unlink()
                self.metadata.unlink(missing_ok=True)
                return self._result(None, False, 'uninstalled; maintenance marker must remain set', success=True)
        except (BackendError, OSError) as error:
            return self._result(None, False, str(error), success=False)

    @staticmethod
    def _result(backend: str | None, operational: bool, reason: str, **extra: Any) -> dict[str, Any]:
        return {
            'backend': backend,
            'installed': backend is not None,
            'enabled': operational,
            'operational': operational,
            'boot_proven': False,
            'reason': reason,
            **extra,
        }
