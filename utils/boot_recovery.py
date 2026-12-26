"""Enroll top-level experiments and recover prior-boot work without a login.

Importing this module does not install services, inspect processes or start work.
The registry is authoritative for intent; a held inherited run lock is the live
ownership proof. A changed boot ID permits replay, never an absent PID alone.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import uuid

from utils.boot_policy import BootPolicy, resolve_boot_policy
from utils.boot_registry import (
    Registry,
    RUN_ID,
    TERMINAL,
    bind_state_root,
    boot_identity,
    host_identity,
    private_open,
    require_local_storage,
    scope_identity,
    state_path,
)
from utils.oom_policy import RestartPolicy

RUN_ENV = 'DDOS_DETECTOR_BOOT_RUN_ID'
STATE_ENV = 'DDOS_DETECTOR_BOOT_STATE'
LOCK_ENV = 'DDOS_DETECTOR_BOOT_LOCK_FD'
REPLAY_ENV = 'DDOS_DETECTOR_BOOT_REPLAY'
EXPERIMENTS = {
    'stacking',
    'main',
    'wgangp',
    'genetic_algorithm',
    'hyperparameters_optimization',
    'dataset_converter',
    'dataset_descriptor',
    'extratrees',
    'pca',
    'rfe',
}
INSPECTION = {
    '-h',
    '--help',
    '--version',
    '--dry-run',
    '--cache-statistics-only',
    '--cache-recovery-only',
    '--prune-completed-models',
}


def announce(event: str, **fields: Any) -> None:
    """Emit bounded operational metadata, never complete argv/config/environment."""
    print('[BOOT RECOVERY] ' + json.dumps({'event': event, **fields}, sort_keys=True), file=sys.stderr, flush=True)


def _notice_diagnostic(event: str, **fields: Any) -> None:
    try:
        announce(event, **fields)
    except Exception:
        pass


def boot_notice(
    registry: Registry, run_id: str, event: str, *, current_boot: str | None = None, reason_override: str | None = None
) -> None:
    """Acknowledge a notice only after acceptance by the existing durable queue."""
    try:
        from utils.oom_notifications import CONTEXT_ENV, build_oom_notification_callback

        record = registry.read(run_id)
        if event == 'completed' and (
            record.get('notification_cleanup_verified') is not True or record.get('cleanup_blocked')
        ):
            return
        context = record['context']
        raw = context.get('environment', {}).get(CONTEXT_ENV, '{}')
        notice = json.loads(raw)
        if not isinstance(notice, dict):
            notice = {}
        note_reason = reason_override if reason_override is not None else record.get('reason')
        proof = record.get('notification_progress')
        verified_progress = (
            isinstance(proof, dict)
            and proof.get('execution_id') == notice.get('execution_id', run_id.upper())
            and proof.get('boot_attempt') == record['attempts']
            and proof.get('oom_attempt') == record.get('oom_attempt', 0)
            and isinstance(proof.get('checkpoint'), str)
            and isinstance(proof.get('progress'), str)
            and bool(proof['progress'])
        )
        if event == 'resumed' and (
            not verified_progress or not isinstance(proof, dict) or proof.get('recovery_kind') != 'boot'
        ):
            return
        stamps = record.get('notice_events', {})
        stamp = stamps.get(event, {})
        matching_stamp = (
            stamp.get('boot_attempt') == record['attempts']
            and stamp.get('oom_attempt') == record.get('oom_attempt', 0)
            and stamp.get('reason') == note_reason
        )
        boot = current_boot or (stamp.get('boot') if matching_stamp else None) or record['boot']
        key = [event, boot, record['attempts'], record.get('oom_attempt', 0), note_reason]
        if record.get('last_notice') == key or key in record.get('notice_receipts', []):
            return
        if not matching_stamp or stamp.get('boot') != boot:
            timestamp = record.get('completed_at', time.time()) if event in {'completed', 'failed'} else time.time()
            if event == 'resumed' and isinstance(proof, dict):
                timestamp = proof.get('observed_at', timestamp)
            stamp = {
                'boot': boot,
                'boot_attempt': record['attempts'],
                'oom_attempt': record.get('oom_attempt', 0),
                'reason': note_reason,
                'timestamp': timestamp,
            }
            registry.transition(run_id, notice_events={**stamps, event: stamp})
        if record.get('last_local_notice') != key:
            registry.transition(run_id, last_local_notice=key)
            _notice_diagnostic(event, run_id=run_id, attempt=record['attempts'], reason=note_reason)
        if 'telegram_enabled' in notice:
            config = {'telegram': {'enabled': notice['telegram_enabled']}}
        else:
            # Legacy records have no notification snapshot; do not trust edited YAML.
            from utils.boot_registry import digest
            import yaml

            config_file = context.get('config_file')
            if config_file is None:
                return
            path = Path(config_file)
            if context.get('provider_manifest', {}).get(str(path)) != digest(path):
                return
            config = yaml.safe_load(path.read_text())
            if not isinstance(config, dict):
                return
        from utils.boot_context import TELEGRAM_PROVIDER_ENV, replay_environment

        provider = context.get('environment', {}).get(TELEGRAM_PROVIDER_ENV)
        if provider is None:
            callback = build_oom_notification_callback(config, context['script_name'], context['cwd'])
        else:
            callback = build_oom_notification_callback(
                config, context['script_name'], context['cwd'], replay_environment(context)
            )
        if callback is None:
            return
        oom_attempt = record.get('oom_attempt', 0)
        payload = {
            **notice,
            'event': f'boot_{event}',
            'execution_id': notice.get('execution_id', run_id.upper()),
            'boot_id': boot,
            'timestamp_epoch': stamp['timestamp'],
            'attempt': record['attempts'],
            'boot_attempt': record['attempts'],
            'oom_attempt': oom_attempt,
            'max_attempts': record['boot_policy']['max_attempts'],
            'previous_pid': record.get('previous_pid'),
            'child_pid': record.get('last_child_pid'),
            'reason': note_reason or 'Host boot ID changed; prior unfinished experiment',
        }
        if record.get('notification_start_reason') == 'oom' and (
            event in {'completed', 'failed'} or (event == 'blocked' and current_boot is None)
        ):
            payload['attempt'] = oom_attempt
            payload['max_attempts'] = record['oom_policy']['max_restart_attempts']
        if event in {'detected', 'started'}:
            payload['reason'] = 'Host boot ID changed; prior unfinished experiment'
        elif event == 'completed':
            payload['reason'] = 'Recovered experiment exited successfully'
        if verified_progress and isinstance(proof, dict):
            payload.update({key: proof[key] for key in ('checkpoint', 'progress') if key in proof})
            if event == 'resumed' and isinstance(proof.get('observed_at'), (int, float)):
                payload['timestamp_epoch'] = proof['observed_at']
        try:
            accepted = callback(payload)
        finally:
            callback.close()
        if accepted is True:
            receipts = record.get('notice_receipts', [])
            registry.transition(run_id, last_notice=key, notice_receipts=[*receipts, key][-100:])
        else:
            _notice_diagnostic('notification_unavailable', run_id=run_id, reason='notice not durably acknowledged')
    except Exception:
        _notice_diagnostic('notification_unavailable', run_id=run_id)


def reconcile_notifications(registry: Registry) -> None:
    """Retry durable progress evidence and wake the same outbound queue after boot."""
    from utils.oom_notifications import CONTEXT_ENV, _checkout_environment, _kick_drainer

    from utils.boot_context import TELEGRAM_PROVIDER_ENV, replay_environment
    from utils.telegram_queue import delivery_environment

    directories: dict[tuple[str, str, str], dict[str, str] | None] = {}
    for record in registry.records():
        try:
            context = record['context']
            notice = json.loads(context.get('environment', {}).get(CONTEXT_ENV, '{}'))
            if notice.get('telegram_enabled'):
                provider = context.get('environment', {}).get(TELEGRAM_PROVIDER_ENV)
                restored = replay_environment(context) if provider is not None else None
                key = (context['cwd'], provider or '', (restored or {}).get('XDG_STATE_HOME', ''))
                directories[key] = restored
            proof = record.get('notification_progress')
            if isinstance(proof, dict) and record['attempts'] > 0 and proof.get('boot_attempt') == record['attempts']:
                boot_notice(registry, record['run_id'], 'resumed')
            if record['attempts'] > 0 or record.get('oom_attempt', 0) > 0:
                if record.get('cleanup_blocked'):
                    boot_notice(registry, record['run_id'], 'blocked')
                elif record['state'] in {'completed', 'failed', 'blocked', 'exhausted', 'deferred'}:
                    boot_notice(registry, record['run_id'], record['state'])
        except Exception:
            _notice_diagnostic('notification_unavailable', run_id=record.get('run_id'))
    for (directory, _, _), environment in directories.items():
        try:
            provider_env = environment if environment is not None else _checkout_environment(directory)
            with delivery_environment(provider_env):
                _kick_drainer(directory)
        except Exception:
            _notice_diagnostic('notification_unavailable', reason='pending outbound queue remains durable')


def process_identity(pid: int) -> str | None:
    """Use the kernel process start tick, not a potentially recycled PID alone."""
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def child_descriptors() -> tuple[int, ...]:
    """Explicitly retain ownership through existing OOM subprocess boundaries."""
    if RUN_ENV not in os.environ:
        return ()
    descriptor = int(os.environ[LOCK_ENV])
    os.fstat(descriptor)
    return (descriptor,)


def inherited_registry() -> tuple[Registry, str] | None:
    """Validate inherited enrollment before honoring worker/replay markers."""
    run_id = os.environ.get(RUN_ENV)
    if run_id is None:
        return None
    if not RUN_ID.fullmatch(run_id):
        raise ValueError('invalid inherited boot run ID')
    repo = Path(__file__).resolve().parents[1]
    host = host_identity()
    state = Path(os.environ[STATE_ENV])
    registry = Registry(state, repo, host)
    record = registry.read(run_id)
    descriptor = int(os.environ[LOCK_ENV])
    actual = os.fstat(descriptor)
    expected = (state / f'run-{run_id}.lock').stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise ValueError('inherited recovery ownership descriptor mismatch')
    excluded_live = record['state'] == 'cancelled' and not record.get('terminate_requested') and record['started']
    if (
        (record['state'] in TERMINAL and not excluded_live)
        or record['boot'] != boot_identity()
        or record.get('accept_children', True) is not True
    ):
        raise ValueError('inherited recovery is terminal or from a different boot')
    return registry, run_id


def child_handshake() -> None:
    """Durably acknowledge a real launch before computational imports/work."""
    if RUN_ENV not in os.environ:
        return
    inherited = inherited_registry()
    assert inherited is not None
    registry, run_id = inherited
    from utils.oom_notifications import CONTEXT_ENV, START_REASON_ENV

    with registry.lock('registry'):
        record = registry.read(run_id)
        excluded_live = record['state'] == 'cancelled' and not record.get('terminate_requested') and record['started']
        if record.get('accept_children', True) is not True or (record['state'] in TERMINAL and not excluded_live):
            raise ValueError('execution closed before child handshake; no scientific work was started')
        pid, group, session = os.getpid(), os.getpgrp(), os.getsid(0)
        identity = process_identity(pid)
        groups = record.setdefault('owned_groups', [])
        known_group = any(entry['pgid'] == group and entry['boot'] == record['boot'] for entry in groups)
        if identity is None or (group != pid and not known_group):
            raise ValueError('child process ownership cannot be verified before scientific work')
        entry = {'pid': pid, 'pgid': group, 'sid': session, 'start': identity, 'boot': record['boot']}
        if entry not in groups:
            groups.append(entry)
        if record['state'] in {'registered', 'starting'}:
            record.update(state='running', started=True, started_at=time.time(), readiness_failures=0)
        record['last_child_pid'] = pid
        record['notification_start_reason'] = os.environ.get(START_REASON_ENV, 'normal')
        try:
            notice_context = json.loads(os.environ.get(CONTEXT_ENV, '{}'))
            previous_pid = notice_context.get('previous_pid')
            if type(previous_pid) is int and previous_pid > 0:
                record['previous_pid'] = previous_pid
        except (ValueError, TypeError, AttributeError):
            pass
        registry.write(run_id, record)

    if os.environ.get(START_REASON_ENV) == 'boot':
        boot_notice(registry, run_id, 'started')


def persist_oom_attempt(attempt: int, *, argv: list[str] | None = None) -> None:
    """Keep OOM exhaustion durable without charging the boot attempt budget."""
    inherited = inherited_registry()
    if inherited is not None:
        registry, run_id = inherited
        registry.transition(
            run_id,
            oom_attempt=attempt,
            notification_progress=None,
            notification_start_reason='oom',
            notification_cleanup_verified=False,
            **({'next_argv': argv, 'handoff': None} if argv is not None else {}),
        )


def schedule_owned_restart(argv: list[str], cwd: str, attempt: int, delay: float) -> dict[str, Any] | None:
    """Let the boot owner retain Stacking's existing detached OOM handoff."""
    inherited = inherited_registry()
    if inherited is None:
        return None
    registry, run_id = inherited
    from utils.oom_supervisor import HANDOFF_ENV, validate_stacking_handoff

    handoff = {'argv': argv, 'cwd': cwd, 'attempt': attempt, 'delay': delay}
    if os.environ.get(HANDOFF_ENV):
        record = registry.read(run_id)
        validate_stacking_handoff(
            handoff,
            record.get('next_argv', record['context']['argv']),
            record['context']['cwd'],
            record['oom_attempt'],
            record['oom_policy']['max_restart_attempts'],
        )
        handoff['owner'] = 'shared'
        handoff['pid'] = os.getpid()
    registry.transition(run_id, handoff=handoff)
    return {'scheduled': True, 'pid': os.getpid(), 'attempt': attempt}


def _overlap(left: str, right: str) -> bool:
    a, b = Path(left), Path(right)
    return a == b or a in b.parents or b in a.parents


def check_output_ownership(registry: Registry, record: dict[str, Any]) -> None:
    """Caller holds the host/account admission lock across checking/enrollment."""
    claims = record['context']['output_claims']
    for claim in claims:
        require_local_storage(Path(claim))
    for path in registry.path.parent.iterdir():
        if not path.is_dir() or not RUN_ID.fullmatch(path.name):
            continue
        if path == registry.path:
            other = registry
        else:
            candidates = [entry for entry in path.glob('*.json') if RUN_ID.fullmatch(entry.stem)]
            if not candidates:
                continue
            with os.fdopen(private_open(candidates[0], os.O_RDONLY), 'rb') as stream:
                metadata = json.load(stream)['record']
            other_repo = Path(metadata['repo'])
            if scope_identity(other_repo, registry.host) != path.name:
                raise ValueError('foreign installation recovery scope mismatch')
            other = Registry(path, other_repo, registry.host)
        for existing in other.records():
            if existing['run_id'] == record['run_id']:
                continue
            if existing['state'] in TERMINAL and not cleanup_barrier(existing):
                if not other.claim_held(existing['run_id']):
                    continue
            other_claims = existing['context']['output_claims']
            if not claims or not other_claims or any(_overlap(a, b) for a in claims for b in other_claims):
                raise ValueError(
                    f'output ownership conflicts with unfinished run {existing["run_id"]}; inspect/cancel it'
                )


def _backend(registry: Registry, policy: BootPolicy | None = None):
    from utils.boot_backend import Backend

    limits = policy or BootPolicy()
    return Backend(
        registry.repo,
        registry.path,
        registry.scope,
        registry.host,
        readiness_attempts=limits.readiness_attempts,
        retry_seconds=limits.retry_seconds,
    )


def enroll(
    registry: Registry,
    context: dict[str, Any],
    oom: RestartPolicy,
    policy: BootPolicy,
    *,
    boot: str,
    ensure: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Persist original policy before launching; maintenance never self-clears."""
    record: dict[str, Any] = {
        'run_id': uuid.uuid4().hex,
        'state': 'registered',
        'started': False,
        'context': context,
        'oom_policy': asdict(oom),
        'boot_policy': asdict(policy),
        'boot_requested': policy.requested(oom),
        'boot': boot,
        'created_at': time.time(),
        'attempts': 0,
        'readiness_failures': 0,
        'oom_attempt': 0,
        'history': [],
        'owned_groups': [],
        'accept_children': True,
        'notification_cleanup_verified': False,
        'owner_pid': os.getpid(),
        'owner_start': process_identity(os.getpid()),
    }
    if not record['boot_requested']:
        raise ValueError('cannot enroll an ineligible experiment')
    with registry.lock('admission'):
        check_output_ownership(registry, record)
        with registry.lock('registry'):
            maintenance = registry.control()['maintenance']
        if maintenance:
            backend = {'operational': False, 'reason': f'account installation maintenance: {maintenance}'}
        else:
            try:
                backend = (ensure or _backend(registry, policy).ensure)(policy.backend)
            except RuntimeError as error:
                backend = {'operational': False, 'reason': str(error)}
        record['backend'] = backend
        record['protection'] = 'ready' if backend.get('operational') and not context.get('unsafe_reason') else 'blocked'
        record['reason'] = context.get('unsafe_reason') or backend.get('reason')
        with registry.lock('registry'):
            registry.write(record['run_id'], record)
    announce(
        'enrolled', run_id=record['run_id'], requested=True, protection=record['protection'], reason=record['reason']
    )
    if record['protection'] == 'blocked':
        boot_notice(registry, record['run_id'], 'blocked')
    return record


def maybe_boot_launch(
    script_path: str,
    script_name: str,
    config_path: Path,
    config: dict,
    cli: argparse.Namespace,
    oom: RestartPolicy,
) -> None:
    """Activate only an eligible genuine top-level supported Linux launch."""
    policy = resolve_boot_policy(config, script_name, cli)
    from utils.oom_notifications import emit_recovery_event

    def blocked_notice(reason: str) -> None:
        emit_recovery_event('boot_blocked', reason=reason, attempt=0, max_attempts=policy.max_attempts)

    requested = policy.requested(oom)
    if not requested or RUN_ENV in os.environ:
        return
    if any(arg.split('=', 1)[0] in INSPECTION for arg in sys.argv[1:]):
        return
    if sys.platform != 'linux':
        announce('unavailable', requested=True, reason='boot recovery requires supported Linux; workload runs normally')
        blocked_notice('Automatic boot recovery requires supported Linux; normal experiment continues')
        return
    from utils.boot_context import capture_context
    from utils.oom_restart import capture_execution_context

    repo = Path(__file__).resolve().parents[1]
    invocation = capture_execution_context(script_path)
    if not invocation.get('ok'):
        blocked_notice(str(invocation.get('reason')))
        raise ValueError(str(invocation.get('reason')))
    try:
        host = host_identity()
        boot = boot_identity()
        state = state_path(repo, host)
    except (OSError, ValueError) as error:
        announce(
            'BLOCKED', requested=True, reason=str(error), remediation='provide persistent Linux machine and boot IDs'
        )
        blocked_notice(str(error))
        return
    try:
        bind_state_root(state, host, create=False)
    except (ValueError, OSError) as error:
        blocked_notice(str(error))
        raise
    try:
        registry = Registry(state, repo, host)
    except (OSError, ValueError) as error:
        if state.exists():
            blocked_notice(str(error))
            raise ValueError(f'cannot safely inspect existing recovery ownership: {error}') from error
        announce(
            'BLOCKED',
            requested=True,
            reason=str(error),
            remediation='configure private persistent local XDG_STATE_HOME',
        )
        blocked_notice(str(error))
        return
    try:
        bind_state_root(state, host, create=True)
    except (ValueError, OSError) as error:
        blocked_notice(str(error))
        raise
    try:
        context = capture_context(
            repo, Path(script_path), script_name, config_path, config, invocation['argv'], Path(invocation['cwd'])
        )
    except (OSError, ValueError) as error:
        blocked_notice(str(error))
        if any(record['state'] not in TERMINAL for record in registry.records()):
            raise ValueError('unsafe context with existing unfinished ownership; cannot launch safely') from error
        announce('BLOCKED', requested=True, reason=str(error), remediation='repair immutable execution context')
        return
    record = enroll(registry, context, oom, policy, boot=boot)
    from utils.stacking.process_titles import supervisor_title

    with supervisor_title(script_name, 'Boot Supervisor', config, getattr(cli, 'process_name', None)):
        raise SystemExit(run_record(registry, record['run_id'], replay=False))


def stacking_recovery_requested(script_path: str, argv: list[str] | None = None, *, preflight: bool = False) -> bool:
    """Recognize read-only intent and validate run selection before any supervision or logging."""
    arguments = sys.argv[1:] if argv is None else argv
    if '--cache-recovery-only' in arguments:
        return True
    import yaml

    from utils.stacking.run_selection import RunSelectionError, load_yaml, validate_launch

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', default=str(Path(script_path).parent / 'config.yaml'))
    parsed, _ = parser.parse_known_args(arguments)
    path = Path(parsed.config)
    try:
        config = load_yaml(path.read_text()) if path.is_file() else {}
    except RunSelectionError as error:
        parser.error(str(error))
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return False  # Normal configuration validation reports unreadable or malformed files.
    if not isinstance(config, dict):
        return False
    execution = config.get('execution')
    if isinstance(execution, dict) and execution.get('cache_recovery_only') is True:
        return True
    if preflight:
        try:
            validate_launch(config, arguments)
        except ValueError as error:
            parser.error(str(error))
    return False


def maybe_stacking_boot_launch(script_path: str) -> None:
    """Enter shared supervision before Stacking's scientific imports."""
    arguments = sys.argv[1:]
    if any(arg in {'-h', '--help', '--version', '--dry-run'} for arg in arguments):
        return
    if stacking_recovery_requested(script_path, preflight=True) or any(
        arg.split('=', 1)[0] in INSPECTION for arg in arguments
    ):
        return
    from utils.oom_supervisor import maybe_supervise

    maybe_supervise(script_path, 'stacking', default_config_paths=(str(Path(script_path).parent / 'config.yaml'),))


def _stop_group(child: subprocess.Popen, sig: int = signal.SIGTERM) -> None:
    """Signal only the session created by this owner and reap the direct child."""
    if child.returncode is not None:
        return  # Registered descendant cleanup verifies survivors after reaping.
    try:
        os.killpg(child.pid, sig)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def cleanup_owned_groups(registry: Registry, record: dict[str, Any]) -> list[int]:
    """Release registered descendants even if their OOM parent was SIGKILLed.

    A matching boot, kernel start identity and session leader are mandatory.
    Unverifiable survivors retain an output barrier instead of risking a signal
    to another process. The terminal handshake gate is closed before this call.
    """
    current_boot = boot_identity()
    blocked = []
    groups: dict[int, list[dict[str, Any]]] = {}
    for member in record.get('owned_groups', []):
        if member['boot'] != current_boot:
            continue
        pid, group = member['pid'], member['pgid']
        if type(pid) is not int or pid < 1 or type(group) is not int or group < 1:
            raise ValueError('invalid registered process group')
        groups.setdefault(group, []).append(member)
    for group, members in groups.items():
        try:
            verified = False
            for member in members:
                verified = verified_group_member(member, group)
                if verified:
                    break
            if not verified:
                if group_active(group):
                    blocked.append(group)
                continue
            os.killpg(group, signal.SIGTERM)
            deadline = time.monotonic() + 2
            while group_active(group) and time.monotonic() < deadline:
                time.sleep(0.05)
            if group_active(group):
                # Reverify authority after waiting; never signal a recycled group.
                verified = any(verified_group_member(member, group) for member in members)
                if verified:
                    os.killpg(group, signal.SIGKILL)
                    deadline = time.monotonic() + 2
                    while group_active(group) and time.monotonic() < deadline:
                        time.sleep(0.05)
                if group_active(group):
                    blocked.append(group)
        except ProcessLookupError:
            continue
        except PermissionError:
            blocked.append(group)
    return blocked


def verified_group_member(member: dict[str, Any], group: int) -> bool:
    """Require the same kernel process and session before every signal."""
    try:
        pid = member['pid']
        return (
            group != os.getpgrp()
            and member['start'] is not None
            and process_identity(pid) == member['start']
            and os.getpgid(pid) == group
            and os.getsid(pid) == member.get('sid', group)
        )
    except ProcessLookupError:
        return False


def group_active(group: int) -> bool:
    """Treat zombie-only groups as closed; unknown live membership fails closed."""
    if sys.platform == 'darwin':
        try:
            observed = subprocess.run(
                ['/bin/ps', '-axo', 'pgid=,stat='], capture_output=True, text=True, check=True, timeout=2
            )
            rows = [line.split() for line in observed.stdout.splitlines()]
            if not rows or any(len(row) != 2 or not row[0].isdecimal() for row in rows):
                return True
            return any(int(row[0]) == group and not row[1].startswith('Z') for row in rows)
        except (OSError, subprocess.SubprocessError):
            return True
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        candidates = list(Path('/proc').iterdir())
    except OSError:
        return True
    found = False
    for path in candidates:
        if not path.name.isdecimal():
            continue
        try:
            if path.stat().st_uid != os.getuid():
                continue
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == group:
                found = True
                if fields[0] != 'Z':
                    return True
        except PermissionError:
            return True
        except (OSError, ValueError, IndexError):
            continue
    if found:
        return False
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def cleanup_barrier(record: dict[str, Any]) -> bool:
    """Release historical uncertainty only once all registered groups are gone."""
    return bool(
        record.get('cleanup_blocked')
        and record['boot'] == boot_identity()
        and any(group_active(member['pgid']) for member in record.get('owned_groups', []))
    )


def _log_stream(stream, logger: logging.Logger) -> None:
    """Drain recovered output in bounded chunks to a rotating private log."""
    try:
        while chunk := stream.read(8192):
            logger.info('%s', chunk.decode('utf-8', errors='replace').rstrip('\n'))
    finally:
        stream.close()


class PrivateRotatingFileHandler(RotatingFileHandler):
    """Keep new files private after rollover, independently of inherited umask."""

    def _open(self):
        descriptor = private_open(Path(self.baseFilename), os.O_CREAT | os.O_WRONLY | os.O_APPEND)
        return os.fdopen(descriptor, 'a', encoding=self.encoding, errors=self.errors)


def run_record(registry: Registry, run_id: str, *, replay: bool, stop: threading.Event | None = None) -> int:
    """Own one run through scientific work and native OOM handoffs."""
    with registry.lock(f'run-{run_id}', blocking=False) as descriptor:
        record = registry.read(run_id)
        observed = record
        if record['state'] in TERMINAL:
            return 0
        pending = record.get('handoff')
        if replay and pending and pending.get('owner') == 'shared':
            from utils.oom_supervisor import validate_stacking_handoff

            try:
                validate_stacking_handoff(
                    pending,
                    record.get('next_argv', record['context']['argv']),
                    record['context']['cwd'],
                    record['oom_attempt'],
                    record['oom_policy']['max_restart_attempts'],
                )
            except ValueError as error:
                registry.transition(run_id, state='blocked', reason=str(error))
                boot_notice(registry, run_id, 'blocked')
                return 78
            record = registry.transition(
                run_id, next_argv=pending['argv'], oom_attempt=pending['attempt'], handoff=None
            )
        env = dict(record['context']['environment']) if replay else os.environ.copy()
        env.update({RUN_ENV: run_id, STATE_ENV: str(registry.path), LOCK_ENV: str(descriptor)})
        from utils.oom_notifications import CONTEXT_ENV, EXECUTION_ENV, START_REASON_ENV

        notice = json.loads(record['context']['environment'].get(CONTEXT_ENV, '{}'))
        notice.update(
            execution_id=notice.get('execution_id', run_id.upper()),
            boot_attempt=record['attempts'],
            oom_attempt=record['oom_attempt'],
            attempt=record['attempts'] if replay else record['oom_attempt'],
            max_attempts=(
                record['boot_policy']['max_attempts'] if replay else record['oom_policy']['max_restart_attempts']
            ),
            boot_max_attempts=record['boot_policy']['max_attempts'],
            oom_max_attempts=record['oom_policy']['max_restart_attempts'],
            previous_pid=record.get('previous_pid'),
            recovery_kind='boot' if replay else 'normal',
        )
        env[CONTEXT_ENV] = json.dumps(notice, sort_keys=True)
        env[EXECUTION_ENV] = notice['execution_id']
        env[START_REASON_ENV] = 'boot' if replay else 'normal'
        if replay:
            env[REPLAY_ENV] = '1'
        env['DDOS_DETECTOR_AUTO_RESTART_ATTEMPT'] = str(record['oom_attempt'])
        if not record['oom_policy']['enabled']:
            env['DDOS_DETECTOR_OOM_SUPERVISED'] = '1'
            env['DDOS_DETECTOR_AUTO_RESTART_ATTEMPT'] = str(max(record['oom_attempt'], int(replay)))
        argv = record.get('next_argv', record['context']['argv'])
        cwd = record['context']['cwd']
        interrupted = False
        cancelled = False
        child: subprocess.Popen | None = None
        finished_notice: str | None = None
        old_handlers = {}

        def signal_owner(sig, _frame):
            nonlocal interrupted, cancelled
            if sig == signal.SIGINT:
                cancelled = True
            else:
                interrupted = True
            # A handler can interrupt a registry transaction or Popen. Blocking
            # work is deferred until the owner has released every held lock.

        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                old_handlers[sig] = signal.signal(sig, signal_owner)
        registry.transition(run_id, owner_pid=os.getpid(), owner_start=process_identity(os.getpid()))
        logger = logging.getLogger(f'boot-run.{run_id}')
        logger.propagate = False
        logger.setLevel(logging.INFO)
        handler = None
        if replay:
            log_path = registry.path / f'{run_id}.log'
            os.close(private_open(log_path, os.O_CREAT | os.O_WRONLY | os.O_APPEND))
            handler = PrivateRotatingFileHandler(log_path, maxBytes=10 * 1024 * 1024, backupCount=2, encoding='utf-8')
            logger.addHandler(handler)
        try:
            first_launch = True
            next_progress_notice = 0.0
            while True:
                if interrupted or cancelled or (stop is not None and stop.is_set()):
                    registry.transition(run_id, state='cancelled' if cancelled else 'interrupted')
                    return 130 if cancelled else 143
                from utils.boot_context import (
                    TELEGRAM_PROVIDER_ENV,
                    ContextNotReady,
                    replay_environment,
                    validate_context,
                )

                if (first_launch and (replay or record.get('protection') == 'ready')) or (
                    replay and TELEGRAM_PROVIDER_ENV in record['context']['environment']
                ):
                    try:
                        if first_launch:
                            validate_context(record['context'], registry.repo)
                        if replay:
                            env = {**replay_environment(record['context']), **env}
                    except (ValueError, OSError) as error:
                        latest = registry.read(run_id)
                        failures = latest['readiness_failures'] + 1
                        temporary = isinstance(error, ContextNotReady)
                        deferred = replay and temporary and failures < record['boot_policy']['readiness_attempts']
                        updated = registry.transition(
                            run_id,
                            state='deferred' if deferred else 'blocked',
                            boot=latest.get('claim_from_boot', latest['boot']) if replay else latest['boot'],
                            attempts=max(0, latest['attempts'] - int(replay)),
                            readiness_failures=failures,
                            reason=f'pre-launch context: {error}',
                            next_at=time.time() + record['boot_policy']['retry_seconds'],
                        )
                        if updated['state'] in TERMINAL:
                            return 130 if updated['state'] == 'cancelled' else 0
                        boot_notice(registry, run_id, 'deferred' if deferred else 'blocked')
                        return 75 if temporary else 78
                try:
                    with registry.lock('admission'), registry.lock('registry'):
                        current = registry.read(run_id)
                        observed = current
                        active_exclusion = (
                            current['state'] == 'cancelled'
                            and not current.get('terminate_requested')
                            and not first_launch
                        )
                        if current['state'] in TERMINAL and not active_exclusion:
                            return 130 if current['state'] == 'cancelled' else 0
                        if cancelled or interrupted or (stop is not None and stop.is_set()):
                            if current['state'] not in TERMINAL:
                                current.update(state='cancelled' if cancelled else 'interrupted')
                                registry.write(run_id, current)
                            return 130 if cancelled else 143
                        if replay and first_launch and registry.control()['maintenance']:
                            current.update(
                                state='deferred',
                                boot=current.get('claim_from_boot', current['boot']),
                                attempts=max(0, current['attempts'] - 1),
                                reason='maintenance pause before launch',
                            )
                            registry.write(run_id, current)
                            return 0
                        child = subprocess.Popen(
                            argv,
                            cwd=cwd,
                            env=env,
                            start_new_session=True,
                            pass_fds=(descriptor,),
                            stdin=subprocess.DEVNULL if replay else None,
                            stdout=subprocess.PIPE if replay else None,
                            stderr=subprocess.STDOUT if replay else None,
                        )
                        first_launch = False
                except OSError as error:
                    if replay:
                        latest = registry.read(run_id)
                        registry.transition(
                            run_id,
                            state='deferred',
                            boot=latest.get('claim_from_boot', latest['boot']),
                            reason=f'launch failed before scientific work: {error}',
                            next_at=time.time() + record['boot_policy']['retry_seconds'],
                        )
                    else:
                        registry.transition(run_id, state='failed', reason=f'launch failed: {error}')
                    boot_notice(registry, run_id, 'deferred' if replay else 'failed')
                    return 127
                reader = None
                if replay:
                    reader = threading.Thread(target=_log_stream, args=(child.stdout, logger), daemon=True)
                    reader.start()
                while child.poll() is None:
                    current = registry.read(run_id)
                    observed = current
                    if replay and current.get('notification_progress') and time.monotonic() >= next_progress_notice:
                        boot_notice(registry, run_id, 'resumed')
                        next_progress_notice = time.monotonic() + 5.0
                    if cancelled or (current['state'] == 'cancelled' and current.get('terminate_requested')):
                        cancelled = True
                        registry.transition(run_id, state='cancelled', reason='explicit cancellation')
                        _stop_group(child, signal.SIGINT)
                    elif interrupted or (stop is not None and stop.is_set()):
                        interrupted = True
                        registry.transition(
                            run_id, state='interrupted', reason='controller stopped; later boot required'
                        )
                        _stop_group(child)
                    else:
                        time.sleep(0.1)
                status = child.wait()
                if reader is not None:
                    reader.join(timeout=10)
                    if reader.is_alive():
                        _stop_group(child)
                        reader.join(timeout=10)
                        if reader.is_alive():
                            raise RuntimeError('owned child output pipe remained open after process cleanup')
                record = registry.read(run_id)
                observed = record
                if cancelled and record['state'] != 'cancelled':
                    record = registry.transition(run_id, state='cancelled', reason='explicit cancellation')
                handoff = record.get('handoff')
                excluded_handoff = record['state'] == 'cancelled' and not record.get('terminate_requested') and handoff
                if (record['state'] == 'cancelled' or cancelled) and not excluded_handoff:
                    return 130 if cancelled else (status if status >= 0 else 128 - status)
                if interrupted or status in {-signal.SIGTERM, 143}:
                    registry.transition(
                        run_id, state='interrupted', reason='termination ambiguous; later boot required'
                    )
                    return 143
                if status in {-signal.SIGINT, 130}:
                    registry.transition(run_id, state='cancelled', reason='interactive cancellation')
                    return 130
                if handoff:
                    if handoff['cwd'] != cwd or handoff['attempt'] <= record['oom_attempt']:
                        registry.transition(
                            run_id,
                            state='blocked',
                            reason='invalid native OOM handoff',
                            notification_start_reason='oom',
                        )
                        boot_notice(registry, run_id, 'blocked')
                        return 78
                    if handoff.get('owner') == 'shared':
                        from utils.oom_supervisor import validate_stacking_handoff

                        try:
                            validate_stacking_handoff(
                                handoff, argv, cwd, record['oom_attempt'], record['oom_policy']['max_restart_attempts']
                            )
                        except ValueError as error:
                            registry.transition(run_id, state='blocked', reason=str(error))
                            boot_notice(registry, run_id, 'blocked')
                            return 78
                        registry.transition(run_id, accept_children=False)
                        _stop_group(child)
                        blocked = cleanup_owned_groups(registry, registry.read(run_id))
                        if blocked:
                            registry.transition(
                                run_id, state='blocked', reason='native OOM descendant cleanup unverified'
                            )
                            boot_notice(registry, run_id, 'blocked')
                            return 78
                        registry.transition(run_id, accept_children=True, owned_groups=[])
                    argv = handoff['argv']
                    env['DDOS_DETECTOR_AUTO_RESTART_ATTEMPT'] = str(handoff['attempt'])
                    notice.update(
                        oom_attempt=handoff['attempt'],
                        attempt=handoff['attempt'],
                        previous_pid=record.get('last_child_pid'),
                        recovery_kind='oom',
                        max_attempts=record['oom_policy']['max_restart_attempts'],
                    )
                    env[CONTEXT_ENV] = json.dumps(notice, sort_keys=True)
                    env[START_REASON_ENV] = 'oom'
                    registry.transition(
                        run_id,
                        next_argv=argv,
                        oom_attempt=handoff['attempt'],
                        handoff=None,
                        notification_progress=None,
                        notification_start_reason='oom',
                        notification_cleanup_verified=False,
                    )
                    deadline = time.monotonic() + handoff['delay']
                    while time.monotonic() < deadline and not interrupted and not cancelled:
                        if registry.read(run_id).get('terminate_requested'):
                            cancelled = True
                            break
                        time.sleep(min(0.1, max(0, deadline - time.monotonic())))
                    continue
                if record['context'].get('script_name') == 'genetic_algorithm' and status in {75, 78, 79}:
                    reason = (
                        'GA output lock admission refused'
                        if status == 75
                        else (
                            'GA output lock unavailable'
                            if status == 78
                            else 'GA configuration or script changed before launch'
                        )
                    )
                    registry.transition(
                        run_id,
                        state='blocked',
                        reason=f'{reason}; inspect the output scope before retry' if status != 79 else reason,
                        exit_status=status,
                        attempts=max(0, record['attempts'] - int(replay)),
                    )
                    boot_notice(registry, run_id, 'blocked')
                    return status
                finished = registry.transition(
                    run_id,
                    state='completed' if status == 0 else 'failed',
                    exit_status=status if status >= 0 else 128 - status,
                    completed_at=time.time(),
                )
                outcome = 'cancelled' if finished['state'] == 'cancelled' else 'completed' if status == 0 else 'failed'
                announce(outcome, run_id=run_id, exit_status=status)
                if replay or record['oom_attempt'] > 0:
                    finished_notice = outcome
                return status if status >= 0 else 128 - status
        finally:
            closed = observed
            closure_committed = False
            try:
                try:
                    closed = registry.transition(run_id, accept_children=False)
                    closure_committed = True
                finally:
                    try:
                        if child is not None:
                            _stop_group(child)
                    finally:
                        blocked = cleanup_owned_groups(registry, closed)
                    if blocked:
                        try:
                            registry.transition(
                                run_id,
                                cleanup_blocked=True,
                                reason='descendant cleanup needs verified manual resolution',
                            )
                            boot_notice(registry, run_id, 'blocked')
                        finally:
                            announce(
                                'BLOCKED', run_id=run_id, reason='cannot verify descendant cleanup', groups=blocked
                            )
                    elif closure_committed and finished_notice is not None:
                        try:
                            registry.transition(run_id, notification_cleanup_verified=True, cleanup_blocked=False)
                        except Exception:
                            _notice_diagnostic(
                                'notification_unavailable', reason='cleanup proof publication unavailable'
                            )
                        else:
                            if replay:
                                boot_notice(registry, run_id, 'resumed')
                            boot_notice(registry, run_id, finished_notice)
            finally:
                for sig, previous in old_handlers.items():
                    signal.signal(sig, previous)
                if handler is not None:
                    logger.removeHandler(handler)
                    handler.close()


def prepare_replay(
    registry: Registry,
    run_id: str,
    boot: str,
    *,
    validate: Callable[[dict[str, Any], Path], None] | None = None,
    clock: Callable[[], float] = time.time,
) -> bool:
    """Claim only previously acknowledged work after a verified boot boundary."""
    from utils.boot_context import ContextNotReady, validate_context

    with registry.lock('admission'):
        with registry.lock('registry'):
            record = registry.read(run_id)
            if registry.control()['maintenance'] or record['state'] in TERMINAL | {'blocked', 'exhausted'}:
                return False
            if record['boot'] == boot or not record['started'] or not record['boot_requested']:
                return False
            if clock() < record.get('next_at', 0):
                return False
            policy = BootPolicy(**record['boot_policy'])
            if record['attempts'] >= policy.max_attempts:
                record.update(state='exhausted', reason='boot launch attempt budget exhausted; explicit retry required')
                registry.write(run_id, record)
                exhausted = True
            else:
                exhausted = False
        boot_notice(registry, run_id, 'detected', current_boot=boot)
        if exhausted:
            boot_notice(registry, run_id, 'exhausted', current_boot=boot)
            return False
        try:
            check_output_ownership(registry, record)
            (validate or validate_context)(record['context'], registry.repo)
        except ContextNotReady as error:
            failures = record['readiness_failures'] + 1
            registry.transition(
                run_id,
                state='blocked' if failures >= policy.readiness_attempts else 'deferred',
                readiness_failures=failures,
                reason=str(error),
                next_at=clock() + policy.retry_seconds,
            )
            boot_notice(
                registry, run_id, 'blocked' if failures >= policy.readiness_attempts else 'deferred', current_boot=boot
            )
            return False
        except (ValueError, OSError) as error:
            registry.transition(run_id, state='blocked', reason=str(error))
            boot_notice(registry, run_id, 'blocked', current_boot=boot)
            return False
        with registry.lock('registry'):
            current = registry.read(run_id)
            if registry.control()['maintenance'] or current['state'] in TERMINAL:
                return False
            history = deque(current['history'], maxlen=100)
            history.append({'from_boot': current['boot'], 'to_boot': boot, 'at': clock(), 'reason': 'boot boundary'})
            current.update(
                state='starting',
                owned_groups=[],
                accept_children=True,
                claim_from_boot=current['boot'],
                previous_pid=current.get('last_child_pid', current.get('owner_pid')),
                notification_progress=None,
                notification_start_reason='boot',
                notification_cleanup_verified=False,
                boot=boot,
                attempts=current['attempts'] + 1,
                history=list(history),
                next_at=0,
            )
            registry.write(run_id, current)
        return True


def recover(
    registry: Registry,
    *,
    dry_run: bool = False,
    run_id: str | None = None,
    daemon: bool = False,
    stop: threading.Event | None = None,
) -> dict[str, Any]:
    """Admission is bounded; deferred runs progress without another login."""
    stop = stop or threading.Event()
    boot = boot_identity()
    with registry.lock('controller', blocking=False):
        records = registry.records()
        if run_id is not None:
            records = [record for record in records if record['run_id'] == run_id]
            if not records:
                raise ValueError('unknown run ID')
        if dry_run:
            return {
                'dry_run': True,
                'runs': [
                    {'run_id': record['run_id'], 'state': record['state'], 'prior_boot': record['boot'] != boot}
                    for record in records
                ],
            }
        reconcile_notifications(registry)
        active: dict[str, Future] = {}
        launched = []
        next_notice_reconciliation = time.monotonic() + 30.0
        with ThreadPoolExecutor(max_workers=100, thread_name_prefix='boot-run') as executor:
            while not stop.is_set():
                if time.monotonic() >= next_notice_reconciliation:
                    reconcile_notifications(registry)
                    next_notice_reconciliation = time.monotonic() + 30.0
                for key, future in list(active.items()):
                    if future.done():
                        future.result()
                        del active[key]
                records = registry.records()
                occupied, capacity = recovery_admission(registry, records, boot, set(active))
                if registry.control()['maintenance'] == 'uninstall' and not occupied:
                    break
                for record in records:
                    identity = record['run_id']
                    if run_id is not None and identity != run_id:
                        continue
                    if identity in active or record['state'] in TERMINAL:
                        continue
                    if len(occupied) >= capacity:
                        if (
                            record['boot'] != boot
                            and record['started']
                            and record['boot_requested']
                            and record['state'] not in TERMINAL | {'blocked', 'exhausted'}
                            and not registry.control()['maintenance']
                        ):
                            boot_notice(registry, identity, 'detected', current_boot=boot)
                            boot_notice(
                                registry,
                                identity,
                                'deferred',
                                current_boot=boot,
                                reason_override='Awaiting an available recovery admission slot',
                            )
                        continue
                    try:
                        with registry.lock(f'run-{identity}', blocking=False):
                            ready = prepare_replay(registry, identity, boot)
                    except BlockingIOError:
                        continue
                    if ready:
                        launched.append(identity)
                        occupied.add(identity)
                        active[identity] = executor.submit(run_record, registry, identity, replay=True, stop=stop)
                if not daemon and not active:
                    break
                stop.wait(1)
        return {'launched': launched, 'boot': boot}


def recovery_admission(
    registry: Registry,
    records: list[dict[str, Any]],
    boot: str,
    active: set[str],
) -> tuple[set[str], int]:
    """Count surviving inherited claims after a controller crash before admitting work."""
    occupied = set(active)
    limits = []
    for record in records:
        run_id = record['run_id']
        live = run_id in active
        if cleanup_barrier(record):
            live = True
            occupied.add(run_id)
        if record['boot'] == boot and record['attempts'] > 0 and not live:
            if registry.claim_held(run_id):
                live = True
                occupied.add(run_id)
        eligible = (
            record['boot'] != boot
            and record['started']
            and record['boot_requested']
            and record['state'] not in TERMINAL | {'blocked', 'exhausted'}
        )
        if live or eligible:
            limits.append(BootPolicy(**record['boot_policy']).max_concurrent)
    return occupied, min(limits, default=1)


def _script_entries(repo: Path, arguments: list[str]) -> set[str]:
    entries = set()
    for name in ' '.join(arguments).split():
        path = Path(name)
        entry = (repo / path).resolve()
        if (
            name.endswith(('/', '/.'))
            or path.is_absolute()
            or '..' in path.parts
            or entry != repo / path
            or entry.suffix != '.py'
            or not entry.is_file()
        ):
            raise ValueError(f'invalid repository script: {name}')
        entries.add(str(entry))
    if not entries:
        raise ValueError('stop-experiments requires at least one script filename in ARGS')
    return entries


def _stop_experiments(registry: Registry, entries: set[str], *, all_runs: bool = False) -> int:
    """Close admission before requesting shutdown, then let each owner reap its children."""
    if all_runs == bool(entries):
        raise ValueError('select scripts or explicitly request all experiments')
    selected = []
    with registry.lock('admission'), registry.lock('registry'):
        for record in registry.records():
            if not all_runs and record['context']['entry'] not in entries:
                continue
            run_id = record['run_id']
            if record['state'] in TERMINAL and not (registry.claim_held(run_id) or cleanup_barrier(record)):
                if record['state'] != 'cancelled' or not any(
                    member['boot'] == boot_identity() and verified_group_member(member, member['pgid'])
                    for member in record.get('owned_groups', [])
                ):
                    continue
            if record['state'] not in TERMINAL:
                record['state'] = 'cancelled'
            record.update(
                terminate_requested=True,
                accept_children=False,
                cleanup_blocked=bool(record.get('owned_groups')),
                reason='explicit management cancellation',
            )
            registry.write(run_id, record)
            selected.append(record)
    if not selected:
        print('No matching managed experiments.')
        return 0

    deadline = time.monotonic() + 30
    failed = False
    for record in selected:
        run_id = record['run_id']
        while registry.claim_held(run_id) and time.monotonic() < deadline:
            if (
                record['boot'] == boot_identity()
                and record.get('owner_start')
                and process_identity(record['owner_pid']) != record['owner_start']
            ):
                break
            time.sleep(0.1)
        # Orphans may outlive both the supervisor and its inherited descriptor.
        current = registry.read(run_id)
        if cleanup_barrier(current):
            cleanup_owned_groups(registry, current)
        with registry.lock('admission'):
            current = registry.read(run_id)
            if registry.claim_held(run_id) or cleanup_barrier(current) or current['state'] not in TERMINAL:
                print(f'{run_id}: cannot verify shutdown or ownership release', file=sys.stderr)
                failed = True
                continue
            if current.get('cleanup_blocked'):
                registry.update(run_id, cleanup_blocked=False)
            try:
                check_output_ownership(registry, current)
            except ValueError as error:
                print(f'{run_id}: {error}', file=sys.stderr)
                failed = True
                continue
            print(f"{run_id}: {current['state']} {current['context']['entry']}")
    return 2 if failed else 0


def management(argv: list[str] | None = None) -> int:
    """Keep diagnostics read-only; administrative controls persist explicitly."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in {'stop-experiments', 'stop-all-experiments'}:
        repo = Path(__file__).resolve().parents[1]
        all_runs = argv[0] == 'stop-all-experiments'
        arguments = argv[1:]
        if arguments[:1] == ['--']:
            # Make strips leading spaces and hides earlier assignments. Verify its original ARGS.
            import psutil

            try:
                raw = [arg[5:] for arg in psutil.Process(os.getppid()).cmdline() if arg.startswith('ARGS=')]
            except psutil.Error as error:
                raise ValueError('cannot verify Make arguments') from error
            if len(raw) != 1 or len(arguments) != 2 or raw[0].lstrip(' \t') != arguments[1]:
                raise ValueError('supply a single literal ARGS assignment')
            arguments = raw
        if all_runs:
            if arguments and arguments != ['']:
                raise ValueError('stop-all-experiments does not accept arguments')
            entries: set[str] = set()
        else:
            entries = _script_entries(repo, arguments)
        if sys.platform != 'linux':
            print('No managed boot experiments on this platform.')
            return 0
        host = host_identity()
        state = state_path(repo, host)
        bind_state_root(state, host, create=False)
        if not state.exists():
            print('No matching managed experiments.')
            return 0
        return _stop_experiments(Registry(state, repo, host, create=False), entries, all_runs=all_runs)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'action',
        choices=(
            'install',
            'enable',
            'disable',
            'uninstall',
            'status',
            'logs',
            'resume',
            'cancel',
            'daemon',
            'test',
        ),
    )
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--state', type=Path)
    parser.add_argument('--host')
    parser.add_argument('--scope')
    parser.add_argument('--backend', choices=('auto', 'systemd', 'cron'), default='auto')
    parser.add_argument('--run-id')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--retry', action='store_true', help='Retry a blocked/exhausted run after remediation')
    parser.add_argument('--terminate', action='store_true', help='Cancel and signal only a verified owned process')
    args = parser.parse_args(argv)
    if args.terminate and args.action != 'cancel':
        parser.error('--terminate requires cancel --run-id')
    if args.retry and (args.action != 'resume' or not args.run_id or args.dry_run):
        parser.error('--retry requires resume --run-id and cannot be used with --dry-run')
    if args.dry_run and args.action != 'resume':
        parser.error('--dry-run is supported only by resume')
    if args.run_id is not None and not RUN_ID.fullmatch(args.run_id):
        parser.error('--run-id must be a registered 32-character hexadecimal identity')
    if args.action == 'test':
        if sys.platform == 'win32':
            print(json.dumps({'status': 'BLOCKED', 'reason': 'isolated registry diagnostic requires POSIX file locks'}))
            return 2
        import tempfile

        with tempfile.TemporaryDirectory(prefix='ddos-boot-diagnostic-') as temporary:
            root = Path(temporary)
            registry = Registry(root / 'scope', root, 'isolated-diagnostic', check_storage=False)
            with registry.lock('registry'):
                registry.write('control', {'maintenance': 'diagnostic'})
            assert registry.control()['maintenance'] == 'diagnostic'
            print(json.dumps({'isolated_registry': 'passed', 'boot_execution_proven': False}))
        return 0
    if sys.platform != 'linux':
        print(json.dumps({'status': 'BLOCKED', 'reason': 'no-login boot recovery requires supported Linux'}))
        return 2
    host = host_identity()
    repo = args.repo.resolve()
    if repo != Path(__file__).resolve().parents[1] or (args.host is not None and args.host != host):
        print(json.dumps({'status': 'BLOCKED', 'reason': 'host or checkout guard mismatch'}))
        return 2
    if args.scope is not None and args.scope != scope_identity(repo, host):
        raise ValueError('installation guard mismatch')
    state = args.state or state_path(repo, host)
    bind_state_root(state, host, create=False)
    if args.action in {'status', 'logs', 'resume', 'cancel', 'disable', 'uninstall'} and not state.exists():
        if args.action in {'status', 'logs'}:
            print(json.dumps({'installed': False, 'registered': [], 'boot_execution_proven': False}))
            return 0
    registry = Registry(state, repo, host, create=args.action in {'install', 'enable', 'disable', 'uninstall'})
    if args.action in {'install', 'enable'}:
        bind_state_root(state, host, create=True)
    backend = _backend(registry)
    if args.action in {'install', 'enable'}:
        with registry.lock('admission'):
            with registry.lock('registry'):
                if args.action == 'install' and registry.control()['maintenance']:
                    raise ValueError('maintenance pause is persistent; use enable explicitly')
                if args.action == 'enable':
                    registry.write('control', {'maintenance': None})
            result = backend.ensure(args.backend)
        print(json.dumps(result, sort_keys=True))
        return 0 if result.get('operational') else 2
    if args.action in {'disable', 'uninstall'}:
        with registry.lock('admission'):
            with registry.lock('registry'):
                registry.write('control', {'maintenance': args.action, 'at': time.time()})
            result = backend.uninstall() if args.action == 'uninstall' else {'maintenance': 'disable'}
        print(json.dumps(result, sort_keys=True))
        return 0 if result.get('success', True) else 2
    if args.action == 'status':
        records = registry.records()
        print(
            json.dumps(
                {
                    'backend': backend.status(),
                    'maintenance': registry.control()['maintenance'],
                    'boot': boot_identity(),
                    'scope': registry.scope,
                    'boot_execution_proven': False,
                    'registered': [
                        {
                            key: record.get(key)
                            for key in (
                                'run_id',
                                'state',
                                'boot',
                                'started',
                                'boot_requested',
                                'oom_policy',
                                'boot_policy',
                                'protection',
                                'reason',
                                'attempts',
                                'readiness_failures',
                                'history',
                                'exit_status',
                            )
                        }
                        | {
                            'script': record['context'].get('script_name'),
                            'live_owned': registry.claim_held(record['run_id']),
                            'owner_pid': record.get('owner_pid'),
                            'cleanup_blocked': cleanup_barrier(record),
                            'owned_groups': record.get('owned_groups', []),
                        }
                        for record in records
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.action == 'logs':
        paths = sorted(registry.path.glob('*.log'))
        if args.run_id:
            if not RUN_ID.fullmatch(args.run_id):
                raise ValueError('invalid run ID')
            paths = [registry.path / f'{args.run_id}.log']
        for path in paths:
            if path.is_file():
                with path.open('rb') as stream:
                    stream.seek(max(0, path.stat().st_size - 65536))
                    print(stream.read().decode('utf-8', errors='replace'))
        return 0
    if args.action == 'cancel':
        if not args.run_id:
            raise ValueError('cancel requires --run-id')
        record = registry.update(args.run_id, state='cancelled', reason='explicit management cancellation')
        if args.terminate:
            if (
                record['boot'] != boot_identity()
                or not record.get('owner_start')
                or process_identity(record['owner_pid']) != record['owner_start']
            ):
                raise ValueError('cancellation persisted; live process ownership cannot be proven, no signal sent')
            registry.update(args.run_id, terminate_requested=True)
        return 0
    if args.retry:
        if args.action != 'resume' or not args.run_id or args.dry_run:
            raise ValueError('--retry requires resume --run-id and cannot be used with --dry-run')
        record = registry.read(args.run_id)
        if record['state'] not in {'blocked', 'exhausted', 'deferred'}:
            raise ValueError('retry is restricted to remediated blocked/exhausted/deferred runs')
        registry.update(args.run_id, state='deferred', attempts=0, readiness_failures=0, next_at=0)
    stop = threading.Event()
    old_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        old_handlers[sig] = signal.signal(sig, lambda _sig, _frame: stop.set())
    try:
        result = recover(registry, dry_run=args.dry_run, run_id=args.run_id, daemon=args.action == 'daemon', stop=stop)
        print(json.dumps(result, sort_keys=True))
        return 0
    finally:
        for sig, previous in old_handlers.items():
            signal.signal(sig, previous)


if __name__ == '__main__':
    try:
        raise SystemExit(management())
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        announce('BLOCKED', reason=str(error))
        raise SystemExit(2) from error
