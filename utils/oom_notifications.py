"""Durable recovery lifecycle notices using the existing Telegram outbound queue.

Scientific processes only commit local queue records and launch the existing
outbound drainer. They never contact Telegram or wait for network delivery.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import socket
import stat
import subprocess
import sys
from threading import Thread
import time
from typing import Any
import uuid

from utils.notification_context import escape_markdown_v2, notification_stream_id, strip_ansi
from utils import telegram_queue

CONTEXT_ENV = 'DDOS_DETECTOR_RECOVERY_NOTICE_CONTEXT'
START_REASON_ENV = 'DDOS_DETECTOR_RECOVERY_START_REASON'
EXECUTION_ENV = 'DDOS_DETECTOR_OOM_EXECUTION_ID'
PROGRESS_ENV = 'DDOS_DETECTOR_RECOVERY_PROGRESS_FILE'
HEADERS = {
    'normal_start': 'NORMAL START',
    'confirmed_oom': 'OOM DETECTED',
    'restart_scheduled': 'OOM RESTART SCHEDULED',
    'oom_restarted': 'OOM RESTARTED',
    'boot_detected': 'SERVER RESTART DETECTED',
    'boot_started': 'BOOT RECOVERY STARTED',
    'boot_resumed': 'BOOT RECOVERY RESUMED',
    'recovered': 'RECOVERY COMPLETED',
    'boot_completed': 'RECOVERY COMPLETED',
    'boot_deferred': 'RECOVERY DEFERRED',
    'boot_failed': 'RECOVERY FAILED',
    'restart_failed': 'RECOVERY FAILED',
    'unrecoverable_failure': 'RECOVERY FAILED',
    'boot_blocked': 'RECOVERY BLOCKED',
    'launch_refused': 'RECOVERY BLOCKED',
    'boot_exhausted': 'RECOVERY EXHAUSTED',
    'retry_exhausted': 'RECOVERY EXHAUSTED',
}
_DRAINER: subprocess.Popen | None = None
CONTEXT_FIELDS = {
    'execution_id',
    'script',
    'cwd',
    'telegram_enabled',
    'max_attempts',
    'oom_max_attempts',
    'boot_max_attempts',
    'created_at',
    'boot_attempt',
    'oom_attempt',
    'attempt',
    'dataset',
    'configuration',
    'reason',
    'recovery_kind',
    'previous_pid',
    'checkpoint',
    'progress',
    'progress_at',
    'native_notice_queued',
}


def _diagnostic(reason: str) -> None:
    try:
        print(f'[RECOVERY NOTIFICATION] {reason}', file=sys.stderr, flush=True)
    except Exception:
        pass


def _context() -> dict[str, Any]:
    try:
        raw = telegram_queue.environment().get(CONTEXT_ENV, '{}')
        value = json.loads(raw) if len(raw) <= 16384 else {}
        if not isinstance(value, dict):
            return {}
        return {
            key: item
            for key, item in value.items()
            if key in CONTEXT_FIELDS and isinstance(item, (str, bool, int, float))
        }
    except (ValueError, TypeError):
        return {}


def _clean(value: object, limit: int = 300) -> str:
    text = strip_ansi(str(value))
    text = text.encode('utf-8', errors='replace').decode('utf-8')
    text = re.sub(r'[\x00-\x1f\x7f]', ' ', text)
    text = re.sub(r'(?i)(token|password|secret|api[_-]?key|authorization)(\s*[:=]\s*)\S+', r'\1\2[redacted]', text)
    text = re.sub(r'\b\d{5,}:[A-Za-z0-9_-]{15,}\b', '[redacted]', text)
    text = re.sub(r'(https?://)[^/\s:@]+:[^/\s@]+@', r'\1[redacted]@', text)
    return text[:limit]


def _summary(config: dict, script: str) -> dict[str, str]:
    from utils.boot_context import _options, _value

    options = _options(sys.argv[1:])
    section = config.get(script, {})
    section = section if isinstance(section, dict) else {}
    execution = section.get('execution', {})
    execution = execution if isinstance(execution, dict) else {}
    dataset = next(
        (
            source[key]
            for source in (execution, section)
            for key in ('dataset_path', 'csv_path', 'input_dir')
            if isinstance(source.get(key), str)
        ),
        None,
    )
    dataset = _value(options, '--csv', '--dataset-path', '--csv-path', '--input', '-i') or dataset
    summary = {}
    if dataset:
        summary['dataset'] = _clean(Path(dataset).name, 100)
    else:
        configured = section.get('datasets')
        if script == 'stacking' and not isinstance(configured, dict):
            shared = config.get('dataset', {})
            configured = shared.get('datasets') if isinstance(shared, dict) else None
        if script == 'main':
            from utils.boot_context import _literal_datasets

            configured = _literal_datasets(Path(__file__).resolve().parents[1] / 'main.py')
        if isinstance(configured, dict) and configured:
            summary['dataset'] = 'Configured: ' + ', '.join(_clean(label, 50) for label in list(configured)[:3])
        elif script == 'genetic_algorithm':
            paths = config.get('paths', {})
            selected = paths.get('csv_path') if isinstance(paths, dict) else None
            if isinstance(selected, str):
                summary['dataset'] = _clean(Path(selected).name, 100)
    values = []
    for key in ('seed', 'random_state', 'mode', 'n_components', 'n_select', 'parallel', 'max_workers'):
        value = execution.get(key, section.get(key, config.get(key)))
        option = '--' + key.replace('_', '-')
        if option in options:
            value = options[option]
        if '--no-' + key.replace('_', '-') in options:
            value = False
        if isinstance(value, (str, bool, int, float)):
            values.append(f'{key}={_clean(value, 60)}')
    if values:
        summary['configuration'] = ', '.join(values)[:350]
    return summary


def prepare_launch_notifications(config: dict, script_name: str, cwd: str | None = None, *, cli: Any = None) -> None:
    """Capture nonsecret original context once before supervisor handoffs."""
    try:
        from utils.oom_policy import resolve_restart_policy

        context = _context()
        execution_id = os.environ.get(EXECUTION_ENV)
        runtime = config.get('runtime', {})
        if not execution_id and isinstance(runtime, dict):
            execution_id = runtime.get('execution_id')
        if not isinstance(execution_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{2,64}', execution_id):
            execution_id = uuid.uuid4().hex
        execution_id = execution_id.upper()
        os.environ[EXECUTION_ENV] = execution_id
        telegram = config.get('telegram', {})
        enabled = (
            not telegram_queue.notifications_disabled()
            and isinstance(telegram, dict)
            and telegram.get('enabled', True) is True
        )
        context.update(
            execution_id=execution_id,
            script=script_name,
            cwd=str(Path(cwd or os.getcwd()).resolve()),
            telegram_enabled=enabled,
            oom_max_attempts=resolve_restart_policy(config, script_name, cli).max_restart_attempts,
            recovery_kind=os.environ.get(START_REASON_ENV, context.get('recovery_kind', 'normal')),
        )
        context.setdefault('created_at', time.time())
        context.setdefault('boot_attempt', 0)
        context.setdefault('oom_attempt', 0)
        context.setdefault('attempt', 0)
        if context['recovery_kind'] != 'boot':
            context['max_attempts'] = context['oom_max_attempts']
        else:
            context.setdefault('max_attempts', context.get('boot_max_attempts', context['oom_max_attempts']))
        try:
            context.update(_summary(config, script_name))
        except Exception:
            _diagnostic('optional experiment summary unavailable; lifecycle notices remain enabled')
        os.environ[CONTEXT_ENV] = json.dumps(context, sort_keys=True)
    except Exception:
        _diagnostic('context unavailable; scientific execution continues')


def prepare_attempt(reason: str, attempt: int, max_attempts: int, previous_pid: int | None = None) -> None:
    """Preserve one logical ID while describing a particular physical attempt."""
    try:
        if reason not in {'normal', 'oom', 'boot'}:
            raise ValueError('unknown recovery reason')
        context = _context()
        context.update(attempt=attempt, max_attempts=max_attempts, recovery_kind=reason)
        context.pop('progress', None)
        context.pop('checkpoint', None)
        context.pop('native_notice_queued', None)
        context.pop('progress_at', None)
        if reason == 'oom':
            context['oom_attempt'] = attempt
        elif reason == 'boot':
            context['boot_attempt'] = attempt
        if previous_pid is not None:
            context['previous_pid'] = previous_pid
        context['reason'] = {
            'normal': 'Manually initiated experiment',
            'oom': 'Confirmed out-of-memory interruption',
            'boot': 'Host boot ID changed; prior unfinished experiment',
        }[reason]
        os.environ[CONTEXT_ENV] = json.dumps(context, sort_keys=True)
        os.environ[START_REASON_ENV] = reason
    except Exception:
        _diagnostic('attempt context unavailable; scientific execution continues')


def _checkout_environment(cwd: str) -> dict[str, str]:
    """Resolve direct-launch delivery settings before picking an outbox or starting a worker."""
    from dotenv import dotenv_values

    values = dict(telegram_queue.environment())
    if telegram_queue.notifications_disabled():
        return values
    provider = Path(cwd) / '.env'
    if 'DDOS_TELEGRAM_ENV_FILE' not in values and provider.is_file():
        for key, value in dotenv_values(provider).items():
            if key in ('CHAT_ID', 'TELEGRAM_API_KEY', 'XDG_STATE_HOME') or key.startswith('DDOS_TELEGRAM_'):
                values.setdefault(key, value or '')
    return values


def _credentials(cwd: str) -> tuple[str, str] | None:
    if telegram_queue.notifications_disabled():
        return None
    delivery = telegram_queue.environment()
    if delivery.get('TELEGRAM_API_KEY') and delivery.get('CHAT_ID'):
        return delivery['TELEGRAM_API_KEY'], delivery['CHAT_ID']
    values: dict[str, Any] = {}
    provider = Path(cwd) / '.env'
    if provider.is_file():
        from dotenv import dotenv_values

        values = dict(dotenv_values(provider))
    token = delivery.get('TELEGRAM_API_KEY') or values.get('TELEGRAM_API_KEY')
    chat = delivery.get('CHAT_ID') or values.get('CHAT_ID')
    return (str(token), str(chat)) if token and chat else None


def _local_ip() -> str | None:
    """Read an available interface address locally, without DNS or connectivity probes."""
    try:
        import psutil

        addresses = psutil.net_if_addrs()
        for entries in addresses.values():
            for entry in entries:
                if entry.family == socket.AF_INET and not entry.address.startswith('127.'):
                    return entry.address
    except Exception:
        pass
    return None


def _boot_id() -> str:
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()
    except OSError:
        return 'non-linux'


def format_recovery_event(event: dict[str, Any]) -> str | None:
    """Format factual lifecycle metadata with an immediately recognizable heading."""
    kind = str(event.get('event', ''))
    header = HEADERS.get(kind)
    if header is None:
        return None
    now = event.get('timestamp_epoch', time.time())
    timestamp = datetime.fromtimestamp(float(now)).astimezone().isoformat(timespec='seconds')
    hostname = event.get('hostname') or socket.gethostname()
    ip = event.get('ip') or _local_ip()
    server = f'{_clean(hostname, 100)} ({_clean(ip, 80)})' if ip else _clean(hostname, 100)
    script = str(event.get('script', 'unknown'))
    script = 'extratrees' if script == 'extra_trees' else script
    if not script.endswith('.py'):
        script += '.py'
    status = {
        'RECOVERY COMPLETED': 'COMPLETED',
        'RECOVERY FAILED': 'FAILED',
        'RECOVERY BLOCKED': 'BLOCKED',
        'RECOVERY EXHAUSTED': 'EXHAUSTED',
        'RECOVERY DEFERRED': 'DEFERRED',
        'OOM DETECTED': 'INTERRUPTED',
        'OOM RESTART SCHEDULED': 'SCHEDULED',
        'SERVER RESTART DETECTED': 'INTERRUPTED',
    }.get(header, 'RUNNING')
    lines = [
        f'[{header}]',
        '',
        f'Server: {server}',
        f'OS: {_clean(event.get("os") or platform.system(), 60)}',
        f'Script: {_clean(script, 100)}',
        f'Execution ID: {_clean(event.get("execution_id", "unavailable"), 64)}',
        f'Reason: {_clean(event.get("reason") or event.get("evidence") or header)}',
        f'Timestamp: {timestamp}',
    ]
    if kind != 'normal_start':
        attempt = event.get('next_attempt') if kind == 'restart_scheduled' else event.get('attempt')
        if attempt is not None:
            lines.append(f'Recovery attempt: {_clean(attempt, 20)}/{_clean(event.get("max_attempts", "unknown"), 20)}')
    for key, title in (
        ('previous_pid', 'Previous PID'),
        ('child_pid', 'Current PID'),
        ('process_role', 'Process'),
        ('exact_skip_rule', 'Exact skipped combination'),
        ('dataset', 'Dataset'),
        ('configuration', 'Configuration'),
        ('checkpoint', 'Validated checkpoint/cache'),
        ('progress', 'Recovered progress'),
    ):
        if event.get(key) is not None:
            lines.append(f'{title}: {_clean(event[key])}')
    if kind == 'boot_resumed':
        mode = 'Resume from validated native checkpoint/cache'
    elif event.get('progress'):
        mode = 'Validated native progress reused'
    elif kind == 'normal_start':
        mode = 'Manual launch; native reuse not yet confirmed'
    elif kind in {'oom_restarted', 'boot_started', 'recovered', 'boot_completed'}:
        mode = 'Entry-point restart; native reuse not yet confirmed'
    else:
        mode = 'Native reuse not yet confirmed'
    lines.append(f'Recovery mode: {mode}')
    interrupted = event.get('interrupted_at')
    if event.get('downtime_verified') is True and isinstance(interrupted, (int, float)) and 0 <= interrupted <= now:
        lines.append(f'Estimated downtime: {float(now) - interrupted:.1f}s since verified interruption')
    lines.append(f'Status: {status}')
    if sum(len(line) + 1 for line in lines) > 1900:
        lines = [line if len(line) <= 100 else line[:99] + '…' for line in lines]
    return '\n'.join(lines)


def _event_id(event: dict[str, Any]) -> str:
    header = HEADERS[str(event['event'])]
    key = [event.get('execution_id'), event.get('script'), event.get('boot_id') or _boot_id(), header]
    if header != 'SERVER RESTART DETECTED':
        key.extend([event.get('boot_attempt', 0), event.get('oom_attempt', 0)])
    if header in {'RECOVERY BLOCKED', 'RECOVERY DEFERRED'}:
        key.append(_clean(event.get('reason', '')))
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def _kick_drainer(cwd: str, credentials: tuple[str, str] | None = None) -> None:
    from utils.telegram_queue import notify_worker

    if telegram_queue.notifications_disabled():
        return
    resolved = credentials or _credentials(cwd)
    if resolved is None:
        return
    token, chat = resolved
    notify_worker(token, chat)
    try:
        _spawn_drainer(cwd, token, chat)
    except TimeoutError:
        _diagnostic('queue writer busy. Queued notices remain durable and execution continues.')


def _spawn_drainer(cwd: str, token: str, chat: str) -> None:
    global _DRAINER
    from utils.telegram_queue import worker_launch

    with worker_launch(token, chat, bounded=True) as lease:
        if lease is None:
            return
        descriptor = lease.fileno()
        env = dict(telegram_queue.environment())
        env['TELEGRAM_API_KEY'], env['CHAT_ID'] = token, chat
        env['DDOS_DETECTOR_TELEGRAM_DRAIN_FD'] = str(descriptor)
        env.setdefault('PTB_TIMEDELTA', 'true')
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
        _DRAINER = subprocess.Popen(
            [sys.executable, '-m', 'utils.oom_notifications', '--drain'],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            pass_fds=(descriptor,),
        )
        Thread(target=_DRAINER.wait, daemon=True, name='recovery-telegram-reaper').start()


class OomNotificationCallback:
    """Commit lifecycle messages before asynchronously attempting existing-queue delivery."""

    def __init__(self, script_name: str, cwd: str | None = None, environment: dict[str, str] | None = None):
        self.environment = dict(environment) if environment is not None else None
        self.script_name = script_name
        self.cwd = str(Path(cwd or os.getcwd()).resolve())
        self.saw_oom = False
        self.sent: set[str] = set()

    def __call__(self, event: dict[str, Any]) -> bool:
        try:
            provider = self.environment if self.environment is not None else _checkout_environment(self.cwd)
            with telegram_queue.delivery_environment(provider):
                return self._publish(event)
        except (OSError, ValueError):
            _diagnostic('notification provider unavailable; notice not queued')
            return False

    def _publish(self, event: dict[str, Any]) -> bool:
        try:
            kind = str(event.get('event'))
            if kind == 'confirmed_oom':
                self.saw_oom = True
            if (
                kind == 'unrecoverable_failure'
                and not self.saw_oom
                and telegram_queue.environment().get(START_REASON_ENV, _context().get('recovery_kind'))
                not in {'oom', 'boot'}
            ):
                return False
            if kind in {'started', 'restart_started'}:
                return False  # Trusted entry acknowledgements, not Popen, own launch notices.
            payload = {**_context(), 'script': self.script_name, **event}
            if 'reason' not in event:
                reasons = {
                    'confirmed_oom': 'Confirmed out-of-memory interruption',
                    'restart_scheduled': 'Retry after confirmed out-of-memory interruption',
                    'retry_exhausted': 'Maximum automatic OOM restart attempts reached',
                    'recovered': 'Recovered experiment exited successfully',
                }
                if kind in reasons:
                    payload['reason'] = reasons[kind]
            if kind == 'confirmed_oom':
                payload['previous_pid'] = payload.pop('child_pid', payload.get('previous_pid'))
            if payload.get('next_attempt') is not None and kind == 'restart_scheduled':
                payload['oom_attempt'] = payload['next_attempt']
            message = format_recovery_event(payload)
            if message is None:
                return False
            event_id = _event_id(payload)
            credentials = _credentials(self.cwd)
            if credentials is None:
                _diagnostic('credentials unavailable; notice not queued')
                return False
            from utils.telegram_queue import enqueue

            token, chat = credentials
            enqueue(
                token,
                chat,
                [escape_markdown_v2(message)],
                event_id=event_id,
                stream_id=notification_stream_id(self.script_name, str(payload.get('execution_id', ''))),
                context={'script': self.script_name, 'execution_id': payload.get('execution_id'), 'event_kind': kind},
                bounded=True,
            )
            self.sent.add(event_id)
            try:
                _kick_drainer(self.cwd, credentials)
            except Exception:
                _diagnostic('notice queued; outbound drainer unavailable')
            return True
        except Exception:
            _diagnostic('queue unavailable; notice not acknowledged, scientific execution continues')
            return False

    def close(self) -> None:
        """Leave queued work to the independent existing outbound drainer."""


def build_oom_notification_callback(
    config: dict, script_name: str, cwd: str | None = None, environment: dict[str, str] | None = None
) -> OomNotificationCallback | None:
    """Respect Telegram configuration and resolve existing environment/file providers."""
    try:
        telegram = config.get('telegram', {})
        if not isinstance(telegram, dict) or telegram.get('enabled', True) is not True:
            return None
        directory = str(Path(cwd or os.getcwd()).resolve())
        with telegram_queue.delivery_environment(environment):
            if _credentials(directory) is None:
                _diagnostic('credentials unavailable; lifecycle notices not queued')
                return None
        return OomNotificationCallback(script_name, directory, environment)
    except Exception:
        _diagnostic('notification provider unavailable; scientific execution continues')
        return None


def emit_recovery_event(kind: str, **fields: Any) -> bool:
    """Best-effort local durable publication; never propagate transport failures."""
    try:
        context = _context()
        if not context.get('telegram_enabled') or not context.get('execution_id'):
            return False
        callback = OomNotificationCallback(str(context.get('script', 'unknown')), context.get('cwd'))
        return callback({'event': kind, **fields})
    except Exception:
        _diagnostic('lifecycle notice unavailable; scientific execution continues')
        return False


def notify_entry_started() -> None:
    """Acknowledge execution of the trusted Python entry point, not a queued launch."""
    reason = os.environ.get(START_REASON_ENV, 'normal')
    kind = {'normal': 'normal_start', 'oom': 'oom_restarted', 'boot': 'boot_started'}.get(reason)
    if kind:
        emit_recovery_event(kind, child_pid=os.getpid(), entry_ack=True)


def _publish_transient_progress(proof: dict[str, Any], context: dict[str, Any]) -> None:
    """Publish optional parent metadata independently of registry/queue availability."""
    marker = os.environ.get('DDOS_DETECTOR_OOM_MARKER')
    destination = os.environ.get(PROGRESS_ENV)
    if marker and destination:
        path = Path(destination)
        parent = path.parent
        info = parent.lstat()
        if (
            path.parent == Path(marker).parent
            and path.name == f'native-progress-{context.get("oom_attempt", 0)}.json'
            and parent.name.startswith('ddos-oom-')
            and stat.S_ISDIR(info.st_mode)
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o700
        ):
            temporary = parent / f'.notice-{os.getpid()}-{uuid.uuid4().hex}'
            descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                with os.fdopen(descriptor, 'w') as stream:
                    json.dump(proof, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)


def notify_native_progress(checkpoint: str, progress: str) -> None:
    """Acknowledge only native progress the caller has successfully validated and consumed."""
    try:
        context = _context()
        if os.environ.get(START_REASON_ENV) not in {'oom', 'boot'} or not context.get('telegram_enabled'):
            return
        if context.get('progress'):
            if os.environ.get(START_REASON_ENV) == 'boot' and not context.get('native_notice_queued'):
                if emit_recovery_event(
                    'boot_resumed', child_pid=os.getpid(), timestamp_epoch=context.get('progress_at', time.time())
                ):
                    context['native_notice_queued'] = True
                    os.environ[CONTEXT_ENV] = json.dumps(context, sort_keys=True)
            return
        proof = {
            'observed_at': time.time(),
            'recovery_kind': os.environ.get(START_REASON_ENV),
            'execution_id': context.get('execution_id'),
            'checkpoint': _clean(Path(str(checkpoint)).name, 150),
            'progress': _clean(progress, 250),
            'boot_attempt': context.get('boot_attempt', 0),
            'oom_attempt': context.get('oom_attempt', 0),
        }
        context.update(checkpoint=proof['checkpoint'], progress=proof['progress'], progress_at=proof['observed_at'])
        os.environ[CONTEXT_ENV] = json.dumps(context, sort_keys=True)
        try:
            _publish_transient_progress(proof, context)
        except Exception:
            _diagnostic('transient progress metadata unavailable; other notification channels continue')
        try:
            from utils.boot_recovery import inherited_registry

            inherited = inherited_registry()
            if inherited is not None:
                registry, run_id = inherited
                registry.transition(run_id, notification_progress=proof)
        except Exception:
            _diagnostic('validated progress unavailable to owner; scientific execution continues')
        if os.environ.get(START_REASON_ENV) == 'boot':
            if emit_recovery_event('boot_resumed', child_pid=os.getpid(), timestamp_epoch=proof['observed_at']):
                context['native_notice_queued'] = True
                os.environ[CONTEXT_ENV] = json.dumps(context, sort_keys=True)
    except Exception:
        _diagnostic('native recovery notice unavailable; scientific execution continues')


def read_native_progress(path: Path) -> dict[str, str]:
    """Read bounded transient notification proof, preserving strict artifact guards."""
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 4096 or info.st_uid != os.getuid():
            return {}
        value = json.loads(path.read_text())
        if not isinstance(value, dict) or value.get('execution_id') != os.environ.get(EXECUTION_ENV):
            return {}
        context = _context()
        if any(value.get(key) != context.get(key, 0) for key in ('boot_attempt', 'oom_attempt')):
            return {}
        if not all(isinstance(value.get(key), str) for key in ('checkpoint', 'progress')):
            return {}
        return {key: value[key] for key in ('checkpoint', 'progress')}
    except (OSError, ValueError, TypeError):
        return {}


def notify_recovery_completed() -> None:
    """Publish factual success for recovery paths without an owning supervisor."""
    if (
        'DDOS_DETECTOR_BOOT_RUN_ID' not in os.environ
        and os.environ.get('DDOS_DETECTOR_OOM_SUPERVISED') != '1'
        and os.environ.get(START_REASON_ENV) in {'oom', 'boot'}
    ):
        emit_recovery_event('recovered', child_pid=os.getpid())


def _run_worker() -> None:
    """Retain delivery compatibility for already-running legacy pipe producers."""
    from utils.telegram_queue import enqueue

    for line in sys.stdin:
        try:
            event = json.loads(line)
            if 'event' in event:
                OomNotificationCallback(event['script'])(event)
                continue
            credentials = _credentials(os.getcwd())
            if credentials is None:
                _diagnostic('legacy notification credentials unavailable; record not queued')
                continue
            token, chat = credentials
            message = (
                f"DDoS-Detector {event.get('recovery_kind', 'OOM')} recovery - {event['script']} - "
                f"Execution ID: {event['execution_id']}: {event['message']}"
            )
            identity = event.get('event_id') or uuid.uuid4().hex  # Equal text alone does not prove a duplicate.
            enqueue(
                token,
                chat,
                [escape_markdown_v2(strip_ansi(message))],
                event_id=identity,
                stream_id=notification_stream_id(event['script'], event['execution_id']),
            )
            _kick_drainer(os.getcwd(), credentials)
        except Exception:
            _diagnostic('legacy notification record unavailable')


def _drain_worker() -> None:
    """Own one existing-queue retry lifecycle without exit/enqueue races."""
    import telegram_bot
    from utils.telegram_queue import WorkerWakeup, release_worker, worker_launch, worker_next_due

    credentials = _credentials(os.getcwd())
    if credentials is None:
        _diagnostic('outbound credentials unavailable; pending messages remain durable')
        return
    token, chat = credentials
    raw_descriptor = os.environ.pop('DDOS_DETECTOR_TELEGRAM_DRAIN_FD', None)
    descriptor: int | None
    if raw_descriptor is None:
        with worker_launch(token, chat) as lease:
            if lease is None:
                return
            descriptor = os.dup(lease.fileno())
    else:
        descriptor = int(raw_descriptor)
    wakeup = None
    try:
        wakeup = WorkerWakeup(token, chat)
        # The parent already selected a provider and leased this exact queue.
        bot = (
            telegram_bot.TelegramBot(env_file=os.devnull) if raw_descriptor is not None else telegram_bot.TelegramBot()
        )
        while True:
            due = worker_next_due(token, chat, descriptor)
            if due is None:
                descriptor = None
                return
            if due > time.time():
                wakeup.wait(min(30.0, max(0.1, due - time.time())))
                continue
            try:
                if telegram_bot.drain_telegram_queue(bot) is False:
                    time.sleep(1.0)
            except Exception:
                _diagnostic('outbound delivery unavailable; pending messages remain durable')
                time.sleep(5.0)
    finally:
        if wakeup is not None:
            wakeup.close()
        if descriptor is not None:
            release_worker(token, chat, descriptor)


if __name__ == '__main__':
    if 'DDOS_DETECTOR_TELEGRAM_DRAIN_FD' not in os.environ:
        os.environ.update(_checkout_environment(os.getcwd()))
    if sys.argv[1:] == ['--worker']:
        _run_worker()
    elif sys.argv[1:] == ['--drain']:
        _drain_worker()
    else:
        raise SystemExit(2)
