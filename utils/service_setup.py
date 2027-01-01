"""Provision configured user services after dependency installation succeeds.

Recovery installation never replays experiments. Telegram service launchers read
one explicit private provider after the existing machine/account/checkout guard.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import re
import ssl
import sys
import time
from typing import Any, Callable, Iterator

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.service_cli import ROLES, parse_cli

if __name__ == '__main__':
    # Exit for inspection before importing service managers or external packages.
    _launch_arguments = parse_cli()

from dotenv import dotenv_values
from dotenv.parser import parse_stream
import yaml

from utils import telegram_diagnostics as diagnostics
from utils import telegram_election, telegram_peers, telegram_setup
from utils.boot_backend import Backend, BackendError

ROUTING_VARIABLES = (
    telegram_election.MARKERS
    | telegram_setup.PORTABLE
    | {telegram_peers.PEER}
    | {
        'DDOS_TELEGRAM_CONTROL_MODE',
        'DDOS_TELEGRAM_RELAY_URL',
        'DDOS_TELEGRAM_RELAY_PRODUCER',
        'DDOS_TELEGRAM_RELAY_SECRET_FILE',
        'DDOS_TELEGRAM_RELAY_CA_FILE',
        'DDOS_TELEGRAM_RELAY_BOT',
    }
)
ENV_FILE_MARKER = 'DDOS_TELEGRAM_ENV_FILE'
STARTUP_TIMEOUT = 5.0
STARTUP_STABILITY = 1.0


def _private_text(path: Path) -> str:
    from utils.boot_registry import private_open

    try:
        descriptor = private_open(path, os.O_RDONLY)
    except ValueError as exc:
        raise diagnostics.SetupProblem(
            'private service file requires mode 0600',
            'Check that the provider is an owned regular file with mode 0600. For the checkout, run chmod 600 .env.',
        ) from exc
    with os.fdopen(descriptor, encoding='utf-8') as stream:
        content = stream.read(1024 * 1024 + 1)
    if len(content) > 1024 * 1024:
        raise diagnostics.SetupProblem('private service configuration exceeds supported size', diagnostics.PROVIDER)
    return content


def _provider(env_file: Path) -> dict[str, str]:
    if not env_file.is_absolute() or env_file.resolve() != env_file:
        raise diagnostics.SetupProblem('service environment must be absolute without symlinks', diagnostics.PROVIDER)
    content = _private_text(env_file)
    if any(binding.error for binding in parse_stream(StringIO(content))):
        raise diagnostics.SetupProblem(
            'malformed service environment; routing must not be discarded', diagnostics.PROVIDER
        )
    parsed = dotenv_values(stream=StringIO(content), interpolate=False)
    if any(value is None for value in parsed.values()):
        raise diagnostics.SetupProblem('service environment entries require explicit values', diagnostics.PROVIDER)
    return {name: value for name, value in parsed.items() if value is not None}


def telegram_settings(values: dict[str, str]) -> dict[str, str]:
    """Select the service namespace without changing a shared checkout environment."""
    return {
        key: value
        for key, value in values.items()
        if key.startswith(('TELEGRAM_', 'DDOS_TELEGRAM_')) or key in {'CHAT_ID', 'PTB_TIMEDELTA', 'XDG_STATE_HOME'}
    }


def provider_snapshot(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Read immutable notification inputs without changing the calling thread's environment."""
    from utils.boot_registry import digest

    path = Path(path)
    before = digest(path)
    values = _provider(path)
    if digest(path) != before:
        raise diagnostics.SetupProblem('notification provider changed while being read', diagnostics.PROVIDER)
    manifest = {str(path): before}
    for key in ('DDOS_TELEGRAM_RELAY_SECRET_FILE', 'DDOS_TELEGRAM_RELAY_CA_FILE'):
        if values.get(key):
            source = Path(values[key])
            if not source.is_absolute() or source.resolve() != source:
                raise diagnostics.SetupProblem(
                    'notification provider references must be canonical absolute files', diagnostics.PROVIDER
                )
            fingerprint = digest(source)
            if key == 'DDOS_TELEGRAM_RELAY_SECRET_FILE':
                _private_text(source)
            if digest(source) != fingerprint:
                raise diagnostics.SetupProblem(
                    'notification provider input changed while being read', diagnostics.PROVIDER
                )
            manifest[str(source)] = fingerprint
    if telegram_setup.PORTABLE.intersection(values):
        identity = telegram_setup.identity_path()
        _private_text(identity)
        manifest[str(identity)] = digest(identity)
    selected = telegram_settings(values)
    selected[ENV_FILE_MARKER] = str(path)
    return selected, manifest


def load_provider_environment(
    path: Path, *, base: dict[str, str], expected_manifest: dict[str, Any] | None = None
) -> dict[str, str]:
    """Restore only notification configuration; never overwrite scientific controls."""
    if expected_manifest is not None:
        from utils.boot_registry import digest

        if expected_manifest.get(str(path)) != digest(path):
            raise diagnostics.SetupProblem(
                'notification provider changed; explicit recovery review required', diagnostics.PROVIDER
            )
    values, manifest = provider_snapshot(path)
    if expected_manifest is not None and any(expected_manifest.get(key) != value for key, value in manifest.items()):
        raise diagnostics.SetupProblem(
            'notification provider changed; explicit recovery review required', diagnostics.PROVIDER
        )
    result = {
        key: value
        for key, value in base.items()
        if key != 'CHAT_ID' and not key.startswith(('TELEGRAM_', 'DDOS_TELEGRAM_'))
    }
    result.update(values)
    return result


@contextmanager
def service_environment(env_file: Path, *, preserve_scientific: bool = False) -> Iterator[dict[str, str]]:
    """Load exactly one provider, isolating credentials and restoring the caller."""
    values = _provider(Path(env_file))
    original = dict(os.environ)
    safe = {
        key: value
        for key, value in original.items()
        if (preserve_scientific and key != 'CHAT_ID' and not key.startswith(('TELEGRAM_', 'DDOS_TELEGRAM_')))
        or (
            not preserve_scientific
            and key in {'HOME', 'PATH', 'LANG', 'LC_ALL', 'XDG_RUNTIME_DIR', 'DBUS_SESSION_BUS_ADDRESS', 'TMPDIR'}
        )
    }
    safe.setdefault('HOME', str(Path.home()))
    safe.setdefault('PATH', os.defpath)
    if preserve_scientific:
        safe = load_provider_environment(env_file, base=original)
    try:
        os.environ.clear()
        os.environ.update(safe)
        if not preserve_scientific:
            os.environ.update(values)
        yield values
    finally:
        os.environ.clear()
        os.environ.update(original)


def configured_services(repo: Path, config_home: Path, provision: bool = False) -> list[tuple[str, Path]]:
    """Select explicit roles, or infer one role from a private checkout provider."""
    directory = Path(config_home) / 'ddos-telegram'
    selected = [
        (role, directory / filename)
        for role, filename in (('relay', 'authority.env'), ('producer', 'producer.env'), ('local', 'local.env'))
        if (directory / filename).exists() or (directory / filename).is_symlink()
    ]
    enrolled = (directory / 'election').exists()
    if enrolled and (selected or not (repo / '.env').is_file()):
        raise diagnostics.SetupProblem(
            'existing first-start registration requires its original checkout settings', diagnostics.OWNERSHIP
        )
    if any(role == 'local' for role, _ in selected) and len(selected) != 1:
        raise diagnostics.SetupProblem('local delivery conflicts with distributed roles', diagnostics.ROUTING)
    if selected:
        checkout = repo / '.env'
        keys = set()
        if checkout.is_file():
            with checkout.open(encoding='utf-8') as source:
                keys = {item.key for item in parse_stream(source) if item.key}
        if telegram_election.MARKERS.intersection(keys):
            raise diagnostics.SetupProblem(
                'first-start mode conflicts with an existing service provider', diagnostics.ROUTING
            )
        if selected[0][0] == 'local' and ROUTING_VARIABLES.intersection(keys):
            raise diagnostics.SetupProblem('conflicting local service and shared checkout', diagnostics.ROUTING)
        if telegram_setup.PORTABLE.intersection(keys):
            transfer = directory / 'transfer' / '.env'
            if (
                [role for role, _ in selected] != ['relay']
                or not transfer.is_file()
                or (_provider(transfer) != _provider(checkout))
            ):
                raise diagnostics.SetupProblem(
                    'conflicting service providers for portable enrollment', diagnostics.ROUTING
                )
            selected.append(('producer', checkout))
        return selected
    fallback = Path(repo) / '.env'
    if fallback.exists() or fallback.is_symlink():
        values = _provider(fallback)
        if telegram_peers.is_seed(values):
            return telegram_peers.seed_roles(values, directory, provision=provision)
        if telegram_election.MARKERS.intersection(values):
            return telegram_election.roles(
                values,
                directory,
                provision=provision,
                defer=True,
                check=lambda authority, producer: _check_candidate(repo, config_home, authority, producer),
            )
        if enrolled:
            raise diagnostics.SetupProblem(
                'refusing local fallback after first-start registration', diagnostics.OWNERSHIP
            )
        return [('producer' if ROUTING_VARIABLES.intersection(values) else 'local', fallback)]
    return []


def telegram_arguments(role: str, env_file: Path) -> list[str]:
    """Validate a role without sending or starting services; return runtime argv."""
    if role not in ROLES:
        raise diagnostics.SetupProblem('unknown Telegram service role', diagnostics.ROLE)
    env_file = Path(env_file)
    with service_environment(env_file) as values:
        from utils.telegram_relay import _client_settings, validate_config

        if not values.get('TELEGRAM_API_KEY') or not values.get('CHAT_ID'):
            raise diagnostics.SetupProblem('Telegram credentials are required', diagnostics.CREDENTIALS)
        from utils.telegram_queue import validate_destination

        validate_destination(values['CHAT_ID'])
        configured_routing = bool(ROUTING_VARIABLES.intersection(values))
        if configured_routing != (role == 'producer'):
            raise diagnostics.SetupProblem(
                'Telegram service role conflicts with routing configuration', diagnostics.ROUTING
            )
        state = values.get('XDG_STATE_HOME')
        if state is not None and (not state or not Path(state).is_absolute()):
            raise diagnostics.SetupProblem('service state must be absolute', diagnostics.ROLE)
        if role == 'producer':
            if values.get('DDOS_TELEGRAM_CONTROL_MODE', 'shared') != 'shared':
                raise diagnostics.SetupProblem('unsupported Telegram control mode', diagnostics.ROLE)
            if 'DDOS_TELEGRAM_CONTROL_MODE' in values and values.get('DDOS_TELEGRAM_CONTROL_API_KEY'):
                raise diagnostics.SetupProblem('choose shared control or a dedicated control bot', diagnostics.ROLE)
            if telegram_peers.PEER in values:
                telegram_peers.validate(values)
                telegram_setup.host_credential(values)
                return ['-m', 'utils.telegram_delivery', 'serve', '--role', role]
            if not telegram_setup.PORTABLE.intersection(values):
                secret = Path(values.get('DDOS_TELEGRAM_RELAY_SECRET_FILE', ''))
                if not secret.is_absolute():
                    raise diagnostics.SetupProblem('producer secret path must be absolute', diagnostics.ROLE)
                _private_text(secret)
            _client_settings()
            if not values.get('DDOS_TELEGRAM_RELAY_BOT', '').strip():
                raise diagnostics.SetupProblem('producer bot alias is required', diagnostics.ROLE)
        if role != 'relay':
            return ['-m', 'utils.telegram_delivery', 'serve', '--role', role]
        if state is None:
            raise diagnostics.SetupProblem('authority state must be explicit', diagnostics.ROLE)
        host = values.get('DDOS_TELEGRAM_RELAY_LISTEN_HOST', '')
        if not host or not re.fullmatch(r'[A-Za-z0-9_.:%-]+', host):
            raise diagnostics.SetupProblem('authority listen host is required', diagnostics.ROLE)
        raw_port = values.get('DDOS_TELEGRAM_RELAY_LISTEN_PORT', '')
        if not raw_port.isdecimal() or not 1024 <= int(raw_port) <= 65535:
            raise diagnostics.SetupProblem('authority listen port must be unprivileged', diagnostics.ROLE)
        directory = env_file.parent
        configuration, certificate, key = (directory / name for name in ('relay.json', 'relay.crt', 'relay.key'))
        validate_config(json.loads(_private_text(configuration)))
        _private_text(key)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(str(certificate), str(key), password=lambda: '')
        return [
            '-m',
            'utils.telegram_relay',
            'serve',
            '--state-dir',
            str(Path(state) / 'relay'),
            '--config',
            str(configuration),
            '--host',
            host,
            '--port',
            raw_port,
            '--cert',
            str(certificate),
            '--key',
            str(key),
        ]


class TelegramService(Backend):
    """Own one role-specific service using the existing durable guarded bootstrap."""

    def __init__(self, *args: Any, role: str, env_file: Path, **kwargs: Any) -> None:
        if role not in ROLES:
            raise diagnostics.SetupProblem('unknown Telegram service role', diagnostics.ROLE)
        super().__init__(*args, **kwargs)
        self.role = role
        self.env_file = Path(env_file)
        if not self.env_file.is_absolute():
            raise diagnostics.SetupProblem('service environment must be absolute', diagnostics.ROLE)
        suffix = hashlib.sha256(f'{self.uid}:{self.host}:{self.scope}'.encode()).hexdigest()[:24]
        self.unit_name = f'ddos-telegram-{role}-{suffix}.service'
        self.unit_path = self.unit_path.with_name(self.unit_name)
        self.cron_marker = f'# ddos-detector Telegram {role} {suffix}'

    @property
    def argv(self) -> list[str]:
        return [
            self.python,
            '-m',
            'utils.service_setup',
            'run-telegram',
            '--role',
            self.role,
            '--env-file',
            str(self.env_file),
        ]

    def _identity(self) -> dict[str, Any]:
        return {**super()._identity(), 'role': self.role, 'env_file': str(self.env_file)}

    def unit_text(self) -> str:
        return (
            super()
            .unit_text()
            .replace('Description=DDoS experiment boot recovery', f'Description=DDoS Telegram {self.role} delivery')
        )

    def preflight(self) -> None:
        """Reject foreign/manual ownership before any service is enabled."""
        for role in ROLES:
            legacy = self.unit_path.with_name(f'ddos-telegram-{role}.service')
            if legacy.exists() or legacy.is_symlink():
                raise BackendError('manual Telegram unit requires deliberate migration')
        record = self._read_metadata()
        if record.get('backend') not in (None, 'systemd'):
            raise BackendError('Telegram delivery requires its owned systemd backend')
        self._owned_unit()
        active = self._systemctl('is-active', self.unit_name)
        if active.returncode == 0 and active.stdout.strip() == 'active':
            if not record or record.get('configuration_sha256') != self._configuration_digest():
                raise BackendError('active Telegram configuration changed; plan an explicit restart')

    def _configuration_digest(self) -> str:
        from utils.boot_registry import digest

        values = _provider(self.env_file)
        files = [self.env_file]
        if self.role == 'relay':
            files.extend(self.env_file.parent / name for name in ('relay.json', 'relay.crt', 'relay.key'))
        elif self.role == 'producer':
            if telegram_setup.PORTABLE.intersection(values):
                files.append(telegram_setup.identity_path())
            files.extend(
                Path(values[name])
                for name in ('DDOS_TELEGRAM_RELAY_SECRET_FILE', 'DDOS_TELEGRAM_RELAY_CA_FILE')
                if values.get(name)
            )
        manifest = {str(path): digest(path) for path in files}
        return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()

    def _save(self, backend: str) -> None:
        super()._save(backend)
        record = self._read_metadata()
        record['configuration_sha256'] = self._configuration_digest()
        self._atomic_text(self.metadata, json.dumps(record, sort_keys=True))

    def _delivery_ready(self) -> bool:
        from utils.telegram_delivery import _owned_process
        from utils.telegram_queue import queue_paths

        with service_environment(self.env_file) as values:
            if self.role == 'relay':
                lock = Path(values['XDG_STATE_HOME']) / 'relay' / 'relay.sqlite3.authority.lock'
            else:
                path, _ = queue_paths(values['TELEGRAM_API_KEY'], values['CHAT_ID'])
                lock = Path(path + '.service.lock')
            return _owned_process(str(lock))

    def _wait_ready(self) -> None:
        """Require a stable owned main process and actual delivery-role lease."""
        deadline = time.monotonic() + STARTUP_TIMEOUT
        observed: tuple[str, str] | None = None
        stable_since = time.monotonic()
        while time.monotonic() < deadline:
            active = self._systemctl('is-active', self.unit_name)
            process = self._systemctl('show', self.unit_name, '--property=MainPID', '--property=NRestarts')
            properties = dict(line.split('=', 1) for line in process.stdout.splitlines() if '=' in line)
            identity = (properties.get('MainPID', '0'), properties.get('NRestarts', ''))
            if active.returncode != 0 or active.stdout.strip() != 'active' or process.returncode != 0:
                raise BackendError('Telegram service exited during startup; inspect its user journal')
            if not identity[0].isdecimal() or int(identity[0]) == 0:
                raise BackendError('Telegram service main process cannot be verified')
            if identity != observed:
                observed, stable_since = identity, time.monotonic()
            if self._delivery_ready() and time.monotonic() - stable_since >= STARTUP_STABILITY:
                return
            time.sleep(0.1)
        raise BackendError('Telegram service did not acquire a stable delivery lease; inspect its user journal')

    def install(self) -> dict[str, Any]:
        """Enable and start an inactive owned unit; preserve active services and failures."""
        if self.platform != 'linux':
            raise BackendError('Telegram service provisioning requires Linux')
        telegram_arguments(self.role, self.env_file)
        with self._lock(self.state / 'backend.lock', blocking=False):
            self.preflight()
            record = self._read_metadata()
            self._install_bootstrap(record)
            self._save('systemd')
            self._install_systemd()
            active = self._systemctl('is-active', self.unit_name)
            started = False
            if active.returncode != 0 or active.stdout.strip() != 'active':
                if active.stdout.strip() in {'activating', 'reloading', 'deactivating'}:
                    raise BackendError('Telegram service is transitioning; inspect before retrying')
                if active.returncode not in {0, 3, 4}:
                    raise BackendError('Telegram service activity cannot be verified')
                if self._systemctl('start', self.unit_name).returncode != 0:
                    raise BackendError('Telegram service start failed; owned unit retained')
                started = True
                active = self._systemctl('is-active', self.unit_name)
            if active.returncode != 0 or active.stdout.strip() != 'active':
                raise BackendError('Telegram service did not become active; owned unit retained')
            self._wait_ready()
            self._save('systemd')
        return {'role': self.role, 'unit': self.unit_name, 'active': True, 'started': started, 'boot_proven': False}


def _check_candidate(repo: Path, config_home: Path, authority: Path, producer: Path) -> None:
    """Check the local manager and service ownership before publishing a permanent claim."""
    from utils import boot_registry

    host = boot_registry.host_identity()
    state = boot_registry.state_path(repo, host)
    boot_registry.bind_state_root(state, host, create=False)
    scope = boot_registry.scope_identity(repo, host)
    for role, path in [('relay', authority), ('producer', producer)]:
        service = TelegramService(
            repo, state / 'telegram' / role, scope, host, role=role, env_file=path, config_home=config_home
        )
        service.preflight()
    service._systemd_capability(enable_linger=True)


def _boot_choice(config: dict[str, Any]) -> str | None:
    from utils.boot_policy import resolve_boot_policy
    from utils.boot_recovery import EXPERIMENTS
    from utils.oom_policy import resolve_restart_policy

    requested = []
    for script in sorted(EXPERIMENTS):
        section = 'extra_trees' if script == 'extratrees' else script
        policy = resolve_boot_policy(config, section)
        if policy.requested(resolve_restart_policy(config, section)):
            requested.append(policy.backend)
    explicit = set(requested) - {'auto'}
    if len(explicit) > 1:
        raise diagnostics.SetupProblem('requested boot backends conflict', diagnostics.CONFIG)
    return next(iter(explicit), 'auto') if requested else None


# Only the experiment launcher recognizes this status. Management commands remain strict.
NOTIFICATIONS_UNAVAILABLE = 42


def _warning(stage: str, error: Exception | None = None) -> None:
    report = diagnostics.blocked(stage, error) if error is not None else {'stage': stage}
    if isinstance(error, BackendError):
        report['reason'] = 'Telegram service backend unavailable'
    if isinstance(error, (BlockingIOError, TimeoutError)):
        report['action'] = 'Check for a busy Telegram service or writer. Preserve queue and ownership files.'
    report.update(
        service='telegram',
        status='WARNING',
        effect='Telegram unavailable for this run. Scientific execution continues. Check make services-setup.',
    )
    print(json.dumps(report), file=sys.stderr, flush=True)


def setup(repo: Path, *, experiment: bool = False, boot_only: bool = False) -> int:
    """Provision eligible services without enrolling, enabling or replaying jobs."""
    if sys.platform != 'linux':
        print(json.dumps({'status': 'SKIP', 'reason': 'automatic user services require Linux'}))
        return 0
    repo = Path(repo).resolve()
    config_file = repo / 'config.yaml'
    if not config_file.is_file():
        print(json.dumps({'status': 'SKIP', 'reason': 'repository configuration is unavailable'}))
        return 0
    stage = 'configuration'
    state_root = None
    try:
        from utils import boot_recovery, boot_registry

        with config_file.open(encoding='utf-8') as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, dict):
            raise diagnostics.SetupProblem('configuration must be a mapping', diagnostics.CONFIG)
        boot_choice = _boot_choice(config)
        telegram = config.get('telegram', {})
        if not isinstance(telegram, dict) or type(telegram.get('enabled', True)) is not bool:
            raise diagnostics.SetupProblem('Telegram enabled must be boolean', diagnostics.CONFIG)
        config_home = Path(os.environ.get('XDG_CONFIG_HOME', str(Path.home() / '.config')))
        if not config_home.is_absolute():
            raise diagnostics.SetupProblem(
                'configuration directory must be absolute',
                'Check HOME and XDG_CONFIG_HOME for absolute paths without symlinks on this account.',
            )
        stage = 'telegram provider selection and registration'
        selected = (
            configured_services(repo, config_home, True) if not boot_only and telegram.get('enabled', True) else []
        )
        # Create only the host credential before validation. No service starts until all checks pass.
        for role, env_file in selected:
            stage = f'telegram {role} validation'
            if role == 'producer':
                values = _provider(env_file)
                if telegram_peers.PEER in values:
                    telegram_peers.validate(values)
                    telegram_setup.host_credential(values, create=True)
                elif telegram_setup.PORTABLE.intersection(values):
                    telegram_setup.portable_client(values, create=True)
        for role, env_file in selected:
            stage = f'telegram {role} validation'
            telegram_arguments(role, env_file)
        services = []
        providers = {role: env_file for role, env_file in selected}
        experiment_provider = providers.get('producer', providers.get('local'))
        boot_environment = (
            service_environment(experiment_provider, preserve_scientific=True)
            if experiment_provider is not None
            else nullcontext()
        )
        with boot_environment:
            # Boot enrollment and the launched experiment must see the same state root.
            # Service placement belongs to the invoking user's configured manager path.
            if experiment_provider is not None:
                os.environ['XDG_CONFIG_HOME'] = str(config_home)
            if boot_choice is not None or selected:
                stage = 'boot and service state'
                host = boot_registry.host_identity()
                state = boot_registry.state_path(repo, host)
                boot_registry.bind_state_root(state, host, create=False)
                state_root = os.environ.get('XDG_STATE_HOME')
                if experiment and state_root and os.environ.get('DDOS_CAPTURE_STATE_ROOT') == '1':
                    if '\n' in state_root:
                        raise ValueError('recovery state root must be a single line')
                    with os.fdopen(os.dup(3), 'w') as channel:
                        channel.write(state_root)
                scope = boot_registry.scope_identity(repo, host)
                for role, env_file in selected:
                    stage = f'telegram {role} preflight'
                    service = TelegramService(
                        repo,
                        state / 'telegram' / role,
                        scope,
                        host,
                        role=role,
                        env_file=env_file,
                        config_home=config_home,
                    )
                    service.preflight()
                    services.append((role, service))
            if boot_choice is not None:
                stage = 'boot installation'
                registry = boot_registry.Registry(state, repo, host)
                if registry.control()['maintenance']:
                    print(json.dumps({'service': 'boot', 'status': 'SKIP', 'reason': 'maintenance pause retained'}))
                else:
                    result = boot_recovery.management(['install', '--backend', boot_choice])
                    if result:
                        print(
                            json.dumps(
                                {
                                    'service': 'boot',
                                    'status': 'BLOCKED',
                                    'reason': 'backend unavailable',
                                    'action': 'Check make boot-recovery-status and user service availability.',
                                }
                            )
                        )
                        return 2 if result == NOTIFICATIONS_UNAVAILABLE else result
        if boot_only:
            return 0
        if not selected:
            print(
                json.dumps(
                    {
                        'service': 'telegram',
                        'status': 'NOT CONFIGURED' if telegram.get('enabled', True) else 'SKIP',
                        'reason': (
                            'private role provider required'
                            if telegram.get('enabled', True)
                            else 'notifications disabled'
                        ),
                    }
                )
            )
        for role, service in services:
            stage = f'telegram {role} installation'
            print(json.dumps({'service': 'telegram', 'status': 'ACTIVE', **service.install()}, sort_keys=True))
        return 0
    except Exception as error:
        if experiment and (
            stage.startswith('telegram ') or (stage == 'boot and service state' and boot_choice is None)
        ):
            _warning(stage, error)
            # A Telegram preflight failure must not skip a requested boot installation.
            if boot_choice is not None and not stage.endswith(' installation'):
                previous = os.environ.get('XDG_STATE_HOME')
                try:
                    if state_root:
                        os.environ['XDG_STATE_HOME'] = state_root
                    result = setup(repo, boot_only=True)
                finally:
                    if previous is None:
                        os.environ.pop('XDG_STATE_HOME', None)
                    else:
                        os.environ['XDG_STATE_HOME'] = previous
                if result:
                    return result
            return NOTIFICATIONS_UNAVAILABLE
        print(json.dumps(diagnostics.blocked(stage, error)))
        return 2


def _launch_environment(repo: Path, base: dict[str, str]) -> dict[str, str]:
    config_home = Path(base.get('XDG_CONFIG_HOME', str(Path.home() / '.config')))
    providers = dict(configured_services(repo, config_home))
    role = 'producer' if 'producer' in providers else 'local' if 'local' in providers else None
    if role is None:
        if providers:
            raise diagnostics.SetupProblem(
                'coordinator experiments require a separate producer environment', diagnostics.ROUTING
            )
        if ROUTING_VARIABLES.intersection(base) or not (base.get('TELEGRAM_API_KEY') and base.get('CHAT_ID')):
            raise diagnostics.SetupProblem('no verified notification provider', diagnostics.PROVIDER)
        return base
    if role == 'local' and ROUTING_VARIABLES.intersection(base):
        raise diagnostics.SetupProblem(
            'refusing to replace producer routing with a local provider', diagnostics.ROUTING
        )
    provider = providers[role]
    telegram_arguments(role, provider)
    return load_provider_environment(provider, base=base)


def _disabled_environment(base: dict[str, str]) -> dict[str, str]:
    clean = {k: v for k, v in base.items() if k != 'CHAT_ID' and not k.startswith(('TELEGRAM_', 'DDOS_TELEGRAM_'))}
    clean['DDOS_NOTIFICATIONS_DISABLED'] = '1'
    return clean


def run_experiment(arguments: list[str], *, before_exec: Callable[[], None] | None = None) -> int:
    """Replace this process while preserving the original scientific invocation."""

    def execute() -> None:
        if before_exec is not None:
            before_exec()
        os.execv(sys.executable, [sys.executable, *arguments])

    if not arguments:
        raise ValueError('an experiment or maintenance script is required')
    from utils.boot_recovery import EXPERIMENTS, INSPECTION

    repo = Path(__file__).resolve().parents[1]
    script = Path(arguments[0]).resolve()
    eligible = script.parent == repo and script.name in {name + '.py' for name in EXPERIMENTS | {'telegram_bot'}}
    if sys.platform != 'linux' or not eligible or INSPECTION.intersection(arguments[1:]):
        execute()
        return 0
    config_path = repo / 'config.yaml'
    config = yaml.safe_load(config_path.read_text(encoding='utf-8')) if config_path.is_file() else {}
    if not isinstance(config, dict) or not isinstance(config.get('telegram', {}), dict):
        raise diagnostics.SetupProblem('configuration must contain valid mappings', diagnostics.CONFIG)
    if config.get('telegram', {}).get('enabled', True) is False:
        execute()
        return 0
    base = dict(os.environ)
    failed = base.pop('DDOS_NOTIFICATION_SETUP_FAILED', '') == '1'
    if failed or base.get('DDOS_NOTIFICATIONS_DISABLED') == '1':
        _warning('telegram service setup')
        environment = _disabled_environment(base)
    else:
        try:
            environment = _launch_environment(repo, base)
        except Exception as error:
            if script.name == 'telegram_bot.py':
                raise
            _warning('telegram launch provider', error)
            environment = _disabled_environment(base)
    # Never retry a failed exec or mistake a scientific exit for a transport error.
    original = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(environment)
        execute()
    finally:
        os.environ.clear()
        os.environ.update(original)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse explicit arguments or sys.argv and return the requested service operation's status."""
    return _dispatch(parse_cli(argv))


def _dispatch(args: argparse.Namespace) -> int:
    """Run one parsed operation, returning its status or 2 for a blocked launch.

    Experiment launch replaces the process on success. Producer dispatch owns
    peer shutdown and service_environment restores credentials on return.
    """
    if args.command in (None, 'prepare-experiment'):
        return setup(Path(__file__).resolve().parents[1], experiment=args.command == 'prepare-experiment')
    try:
        if args.command == 'run-experiment':
            return run_experiment(args.arguments)
        arguments = telegram_arguments(args.role, args.env_file)
        with service_environment(args.env_file) as settings:
            if args.role == 'relay':
                from utils.telegram_relay import main as dispatch
            else:
                from utils.telegram_delivery import main as dispatch
            if args.role == 'producer':
                import threading

                stop = threading.Event()
                telegram_peers.start(args.env_file, settings, stop)
                try:
                    return dispatch(arguments[2:])
                finally:
                    stop.set()
            return dispatch(arguments[2:])
    except Exception as error:
        print(json.dumps(diagnostics.blocked(args.command, error)))
        return 2


if __name__ == '__main__':
    raise SystemExit(_dispatch(_launch_arguments))
